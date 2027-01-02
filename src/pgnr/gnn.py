"""Trainable relation-aware GNN — the core engine (pure NumPy backprop).

Owner's mandate: everything runs through the GNN.  Graph embeddings,
propagation, retrieval ranking, feedback training, skill routing and
query expansion all consume this encoder's representations.  PPR/APPNP
survive only as initialisation/control signals; BM25/vector are seed
recall and cold-start fallback.  The ``gnn`` feature carries the highest
reranker weight by construction (``SearchConfig.gnn_dominant``).

Architecture (deliberately lightweight, no autograd framework):

- Input projection ``H0 = X @ W_in`` over the pipeline's node embeddings,
  plus a **trainable document embedding** added to document rows only.
  ``doc_emb`` can memorise links between documents seen in training, so
  for honest held-out evaluation freeze the judged documents first
  (``freeze_docs`` / ``frozen_doc_ids``): their ``doc_emb`` rows and the
  gradient flowing into their node rows are held constant (stop-grad),
  and report a ``use_doc_emb=False`` ablation alongside.
- ``layers`` rounds of relation-aware message passing.  Each relation
  ``r`` has a trainable scalar gate; the active gates are
  ``n_active * softmax(g)`` — they compete for a fixed budget (sum =
  number of active relations), so the model can learn e.g. that
  doc-entity edges matter more than doc-category edges, but a single
  active relation's gate is pinned at 1 and cannot learn::

      M  = sum_r gate_r * (A_r @ H)
      H' = teleport * H0 + (1 - teleport) * tanh(M @ W_layer)

  The teleport term back to ``H0`` is the APPNP-style guard against
  over-smoothing, same idea as the propagation core.  Self-loops are
  dropped at construction; aggregation is over neighbours only.
- Document rows of the final ``H`` are L2-normalised (zero rows stay
  zero); a link score is ``scale * cos(z_a, z_b) + bias`` with trainable
  ``scale``/``bias``.  Query/document scoring additionally has a learned
  interaction term, and ``score_query_docs`` is the single canonical
  implementation of that score — the feedback loss trains exactly it::

      score(q, z) = scale * cos(q, z) + (q * z) . W_fb + b_fb + bias

  ``W_fb``/``b_fb`` and the other scalar heads are frozen during
  feedback fine-tuning, so a feedback event can only move the encoder
  (``W_in`` + the involved ``doc_emb`` rows), never just recalibrate a
  head that ranking does not use.  Plain cosine ranking therefore sees
  everything feedback training changed.

Training objective: link prediction (focal-weighted binary
cross-entropy with negative sampling, positive/negative classes
balanced) on *known* fact edges.  Anti-leak rules:

1. The ``doc-doc-fact`` relation is excluded from message passing
   (``exclude_relations``), so a training edge is never its own input.
   Unknown or malformed ``exclude_relations`` raise instead of silently
   leaking fact edges in.
2. Held-out (judged) fact pairs are passed as ``forbidden_pairs`` and
   are excluded from negative sampling, and are never used as positives.
3. The category head trains only on explicitly supplied
   ``anchor_indices`` (never on all documents by default), and while it
   is on, ``doc-category`` edges are excluded from message passing so
   the head cannot read its own answer off the graph.  Label ``-1``
   means unlabelled and is masked out.

The query-anchor loss (``anchor_weight``, on by default) aligns
``encode_query(query_text_embedding)`` with its own document by
in-batch contrastive learning (InfoNCE over anchor documents,
``anchor_temperature``; ``anchor_mode="bce"`` keeps the older
one-negative form for ablation) — no ``W_fb`` interaction term, so the
alignment target is exactly the cosine geometry ranking uses.  The
query path optionally has an identity-initialised adapter ``W_q``
(``query_adapter``, off by default — it hurt held-out alignment in
ablation) trained only by anchor/feedback losses.
``query_features`` rows are indexed by document id, i.e. shape
``(n_docs, d_in)``, everywhere (``loss_and_grads`` and
``fit_attention`` alike).

Optimisation is full-batch AdamW (decoupled weight decay, global-norm
gradient clipping, ``log_scale`` clipped) with hand-derived gradients
(verified by finite differences in ``tests/test_gnn.py``) and early
stopping on a validation slice of the training pairs, restoring the
best parameters.  Initialisation, edge sampling, training negatives
and the fixed validation negatives each use an independent RNG stream,
so evaluation frequency never perturbs training.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

_LOG_SCALE_MIN, _LOG_SCALE_MAX = -2.0, 3.0  # scale in [0.14, 20]
_GRAD_CLIP = 5.0
_NORM_EPS = 1e-8
# Mixed precision: master parameters and the Adam state stay float64;
# activations, adjacency weights and matmuls run in the compute dtype.
# "auto" picks float32 once the graph is large enough for it to pay
# (and for float32 rounding to be irrelevant next to sampling noise),
# float64 below that so small-graph training and finite-difference
# gradient checks stay exact — a float32 loss cannot resolve the
# 1e-6 perturbations a gradient check differentiates.
_FLOAT32_MIN_NODES = 512


@dataclass
class GNNConfig:
    hidden_dim: int = 128
    layers: int = 3
    epochs: int = 300
    lr: float = 0.01
    weight_decay: float = 1e-4
    neg_per_pos: int = 5
    # 0.6 (not the APPNP-typical 0.1-0.3): with 3 layers on a small
    # personal graph, stronger teleport keeps doc embeddings in the
    # query-reachable projection space and limits over-smoothing.
    # 5-seed held-out ablation: pure-GNN test Hit@5 0.358 -> 0.417
    # combined with anchor_temperature=0.2 and query_adapter off.
    teleport: float = 0.6
    seed: int = 20270101
    # Query-anchor alignment is on by default: without it the query
    # projection used at retrieval is never trained into doc space.
    anchor_weight: float = 0.5
    # Relations never used as message-passing input.  Fact edges are the
    # training target; feeding them in would make link prediction trivial.
    exclude_relations: tuple[str, ...] = ("doc-doc-fact",)
    val_fraction: float = 0.2
    patience: int = 60  # epochs without val-AUC improvement
    use_doc_emb: bool = True       # ablation switch for trainable doc emb
    category_weight: float = 0.3   # multi-task head 2: category prediction
    feedback_weight: float = 1.0   # multi-task head 3: feedback prediction
    max_edges_per_relation: int = 0  # >0: deterministic edge sampling cap
    lr_schedule: str = "cosine"    # cosine decay to min_lr_ratio * lr
    min_lr_ratio: float = 0.1
    focal_gamma: float = 1.0  # hard-example focus (link loss)
    # Query-anchor objective: "infonce" contrasts each query against all
    # anchor documents in batch (temperature below); "bce" is the older
    # one-positive/one-negative form kept for ablation.
    anchor_mode: str = "infonce"
    # 0.2: softer contrast than 0.1 generalised better in the same
    # 5-seed ablation (val MRR 0.244 -> 0.282 in the final combo).
    anchor_temperature: float = 0.2
    # Query-side adapter W_q (identity init) applied after W_in on the
    # query path only.  Off by default: 5-seed ablation (synthetic
    # corpus, held-out protocol) showed the free adapter drifts the
    # query projection away from the doc manifold (pure-GNN val
    # Hit@5 0.411 -> 0.453, test 0.358 -> 0.420 with it off); the
    # shared W_in anchor alignment generalises better.  Opt in only
    # with evidence on the target corpus.
    query_adapter: bool = False
    # Scale on the trainable doc embedding inside H0 (<1 limits how far
    # documents can drift from the query-reachable projection space).
    doc_emb_scale: float = 1.0
    # Mask training fact-pair partners out of the InfoNCE denominator:
    # the query of doc A must rank its fact partner B high, so B is a
    # false negative in the anchor contrast, not a negative.
    anchor_mask_positives: bool = False
    # Stop-gradient on the document side of the anchor loss: only the
    # query projection (W_in/W_q) moves toward the doc manifold, the
    # link-trained doc embeddings are not pulled toward raw text.
    anchor_stopgrad_doc: bool = False
    # Symmetric InfoNCE: also contrast each document against all
    # anchor queries (mean of the two directions).
    anchor_symmetric: bool = False
    # Compute dtype for activations/matmul: "auto" (float32 at
    # >= _FLOAT32_MIN_NODES nodes, else float64), or force
    # "float32" / "float64".  Master weights stay float64 either way.
    compute_dtype: str = "auto"
    # Neighbour-sampling cap (GraphSAGE-style fanout): per relation and
    # source node, at most this many neighbours enter aggregation,
    # sampled deterministically without replacement and renormalised
    # by the kept degree.  0 = off (small-graph behaviour unchanged).
    # Sampling is static per edge set, so gradients stay exact for the
    # sampled graph; add_edges/remove_edges resample the touched
    # relation deterministically from its final edge set.
    max_neighbors_per_node: int = 0

    def __post_init__(self) -> None:
        def _bad(name: str, value: object, rule: str) -> None:
            raise ValueError(f"GNNConfig.{name}={value!r} violates {rule}")

        if not isinstance(self.hidden_dim, (int, np.integer)) or self.hidden_dim < 1:
            _bad("hidden_dim", self.hidden_dim, ">= 1")
        # layers=0 is the MLP ablation (projection only, no message passing).
        if not isinstance(self.layers, (int, np.integer)) or self.layers < 0:
            _bad("layers", self.layers, ">= 0")
        if not isinstance(self.epochs, (int, np.integer)) or self.epochs < 1:
            _bad("epochs", self.epochs, ">= 1")
        if not np.isfinite(self.lr) or self.lr <= 0:
            _bad("lr", self.lr, "> 0")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            _bad("weight_decay", self.weight_decay, ">= 0")
        if not isinstance(self.neg_per_pos, (int, np.integer)) or self.neg_per_pos < 1:
            _bad("neg_per_pos", self.neg_per_pos, ">= 1")
        if not (0.0 <= self.teleport <= 1.0):
            _bad("teleport", self.teleport, "in [0, 1]")
        if not isinstance(self.seed, (int, np.integer)):
            _bad("seed", self.seed, "int")
        if not np.isfinite(self.anchor_weight) or self.anchor_weight < 0:
            _bad("anchor_weight", self.anchor_weight, ">= 0")
        if isinstance(self.exclude_relations, str) or not isinstance(
                self.exclude_relations, tuple):
            raise TypeError(
                "GNNConfig.exclude_relations must be a tuple of relation "
                f"names, got {type(self.exclude_relations).__name__}; a bare "
                "string would be split into characters and leak fact edges")
        if not all(isinstance(r, str) and r for r in self.exclude_relations):
            _bad("exclude_relations", self.exclude_relations,
                 "tuple of non-empty strings")
        if not (0.0 <= self.val_fraction < 1.0):
            _bad("val_fraction", self.val_fraction, "in [0, 1)")
        if not isinstance(self.patience, (int, np.integer)) or self.patience < 1:
            _bad("patience", self.patience, ">= 1")
        if not isinstance(self.use_doc_emb, bool):
            _bad("use_doc_emb", self.use_doc_emb, "bool")
        for name in ("category_weight", "feedback_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                _bad(name, value, ">= 0")
        if (not isinstance(self.max_edges_per_relation, (int, np.integer))
                or self.max_edges_per_relation < 0):
            _bad("max_edges_per_relation", self.max_edges_per_relation, ">= 0")
        if self.lr_schedule not in ("cosine", "none"):
            _bad("lr_schedule", self.lr_schedule, "'cosine' or 'none'")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            _bad("min_lr_ratio", self.min_lr_ratio, "in [0, 1]")
        if not np.isfinite(self.focal_gamma) or self.focal_gamma < 0:
            _bad("focal_gamma", self.focal_gamma, ">= 0")
        if self.anchor_mode not in ("infonce", "bce"):
            _bad("anchor_mode", self.anchor_mode, "'infonce' or 'bce'")
        if not np.isfinite(self.anchor_temperature) or self.anchor_temperature <= 0:
            _bad("anchor_temperature", self.anchor_temperature, "> 0")
        if not isinstance(self.query_adapter, bool):
            _bad("query_adapter", self.query_adapter, "bool")
        if not np.isfinite(self.doc_emb_scale) or self.doc_emb_scale < 0:
            _bad("doc_emb_scale", self.doc_emb_scale, ">= 0")
        if not isinstance(self.anchor_mask_positives, bool):
            _bad("anchor_mask_positives", self.anchor_mask_positives, "bool")
        for name in ("anchor_stopgrad_doc", "anchor_symmetric"):
            if not isinstance(getattr(self, name), bool):
                _bad(name, getattr(self, name), "bool")
        if self.compute_dtype not in ("auto", "float32", "float64"):
            _bad("compute_dtype", self.compute_dtype,
                 "'auto', 'float32' or 'float64'")
        if (not isinstance(self.max_neighbors_per_node, (int, np.integer))
                or self.max_neighbors_per_node < 0):
            _bad("max_neighbors_per_node", self.max_neighbors_per_node,
                 ">= 0")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _safe_normalise_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row L2-normalise; near-zero rows map to zero (never amplified).

    Returns (normalised, norms, safe_mask).  The backward pass must use
    the same mask so a zero row produces zero gradient, not dz/1e-12.
    """
    # Norms accumulate in float64 even for float32 rows: the sum of
    # squares is the one place float32 rounding/overflow bites first.
    norms64 = np.sqrt(np.sum(x * x, axis=1, keepdims=True,
                             dtype=np.float64))
    safe = (norms64[:, 0] > _NORM_EPS)
    norms = norms64.astype(x.dtype, copy=False)
    out = np.zeros_like(x)
    if safe.any():
        out[safe] = x[safe] / norms[safe]
    return out, norms, safe


def _clip_grads(grads: dict[str, np.ndarray],
                names: Iterable[str],
                max_norm: float = _GRAD_CLIP) -> float:
    """Global-norm gradient clipping in place over ``names``."""
    names = list(names)
    total = math.sqrt(sum(float(np.sum(grads[n] ** 2, dtype=np.float64))
                          for n in names if n in grads))
    if total > max_norm:
        factor = max_norm / total
        for n in names:
            if n in grads:
                grads[n] = grads[n] * factor
    return total


class RelationGNN:
    """Relation-gated message-passing encoder over a heterogeneous graph.

    Parameters
    ----------
    node_features: ``(n_nodes, d_in)`` float array; document nodes must be
        the first ``n_docs`` rows (the pipeline's layout).
    edge_src/edge_dst/edge_type: parallel edge arrays; both directions of
        an undirected edge should be present (the pipeline emits both).
        Aggregation for node ``i`` averages neighbours ``j`` over edges
        ``(i, j)`` per relation.  Self-loops are dropped.
    relation_names: name per edge-type id.
    doc_labels: optional ``(n_docs,)`` category labels; ``-1`` = unlabelled.
    frozen_doc_ids: judged/held-out documents whose ``doc_emb`` rows and
        incoming node-row gradients are frozen (stop-grad) so evaluation
        cannot leak through trainable embeddings.
    """

    def __init__(self, node_features: np.ndarray, edge_src: np.ndarray,
                 edge_dst: np.ndarray, edge_type: np.ndarray,
                 relation_names: list[str], n_docs: int,
                 config: GNNConfig | None = None,
                 doc_labels: np.ndarray | None = None,
                 frozen_doc_ids: Iterable[int] | np.ndarray | None = None
                 ) -> None:
        self.config = config or GNNConfig()
        cfg = self.config
        features64 = np.asarray(node_features, dtype=np.float64)
        if features64.ndim != 2:
            raise ValueError(
                f"node_features must be 2-D, got {features64.shape}")
        if not np.all(np.isfinite(features64)):
            raise ValueError("node_features contains non-finite values")
        self.n_nodes, self.d_in = features64.shape
        if cfg.compute_dtype == "auto":
            use_f32 = self.n_nodes >= _FLOAT32_MIN_NODES
        else:
            use_f32 = cfg.compute_dtype == "float32"
        self._dtype = np.dtype(np.float32 if use_f32 else np.float64)
        self.X = features64.astype(self._dtype, copy=False)
        if not np.all(np.isfinite(self.X)):
            raise ValueError(
                "node_features overflow the float32 compute dtype")
        if not (0 <= int(n_docs) <= self.n_nodes):
            raise ValueError(
                f"n_docs={n_docs} out of range for {self.n_nodes} nodes")
        self.n_docs = int(n_docs)
        self.relation_names = list(relation_names)
        if (not self.relation_names
                or len(set(self.relation_names)) != len(self.relation_names)
                or not all(isinstance(r, str) and r
                           for r in self.relation_names)):
            raise ValueError("relation_names must be unique non-empty strings")
        unknown = set(cfg.exclude_relations) - set(self.relation_names)
        if unknown:
            raise ValueError(
                f"unknown exclude_relations {sorted(unknown)}; known: "
                f"{self.relation_names} (a typo would silently feed the "
                "excluded relation into message passing)")
        src_all = np.asarray(edge_src)
        dst_all = np.asarray(edge_dst)
        type_all = np.asarray(edge_type)
        if not (len(src_all) == len(dst_all) == len(type_all)):
            raise ValueError("edge_src/edge_dst/edge_type length mismatch")
        if len(src_all):
            for name, arr in (("edge_src", src_all), ("edge_dst", dst_all)):
                if arr.min() < 0 or arr.max() >= self.n_nodes:
                    raise ValueError(f"{name} endpoint out of range "
                                     f"[0, {self.n_nodes})")
            if type_all.min() < 0 or type_all.max() >= len(self.relation_names):
                raise ValueError("edge_type id out of range for relation_names")
        if doc_labels is None:
            self.doc_labels = None
            self.n_categories = 0
        else:
            labels = np.asarray(doc_labels)
            if labels.shape != (self.n_docs,):
                raise ValueError(
                    f"doc_labels shape {labels.shape} != ({self.n_docs},)")
            if not np.all(np.equal(labels, np.floor(labels))):
                raise ValueError("doc_labels must be integers (-1 = unlabelled)")
            self.doc_labels = labels.astype(int)
            if len(self.doc_labels) and self.doc_labels.min() < -1:
                raise ValueError("doc_labels below -1 are invalid")
            self.n_categories = (int(self.doc_labels.max()) + 1
                                 if len(self.doc_labels)
                                 and self.doc_labels.max() >= 0 else 0)
        self._frozen_docs = np.zeros(self.n_docs, dtype=bool)
        if frozen_doc_ids is not None:
            self.freeze_docs(frozen_doc_ids)
        # Validation slice frozen by fit() for the finetune rollback gate.
        self._val_pairs_fixed: np.ndarray | None = None
        self._val_negatives_fixed: np.ndarray | None = None
        self._forbidden_pairs: set[tuple[int, int]] = set()

        rng = np.random.RandomState(cfg.seed)

        # While the category head is on, doc-category edges are excluded
        # from message passing: otherwise the head reads its label off
        # the category node instead of learning a representation.
        excluded = set(cfg.exclude_relations)
        if (cfg.category_weight > 0 and self.doc_labels is not None
                and "doc-category" in self.relation_names):
            excluded.add("doc-category")
        self._excluded_relations = frozenset(excluded)

        # Master directed edge list (self-loops dropped; duplicates as
        # supplied are kept, so constructor semantics are unchanged).
        # add_edges/remove_edges mutate this and rebuild only the
        # touched relations — no full reconstruction, no retraining.
        keep = src_all != dst_all
        self._edge_src = src_all[keep].astype(np.int64)
        self._edge_dst = dst_all[keep].astype(np.int64)
        self._edge_type = type_all[keep].astype(np.int64)

        # Per-relation row-normalised adjacency as edge lists, pre-sorted
        # for segment-sum aggregation (np.add.reduceat) in both directions;
        # np.add.at over every edge each epoch is the slow path.
        self._rel_edges: list[dict[str, Any] | None] = [
            self._build_relation(r)
            for r in range(len(self.relation_names))]
        self._active = np.array([e is not None for e in self._rel_edges])

        h = cfg.hidden_dim
        self.params: dict[str, np.ndarray] = {
            "W_in": rng.randn(self.d_in, h) * math.sqrt(2.0 / (self.d_in + h)),
            "doc_emb": np.zeros((self.n_docs, h)),
            # Softmax gates: 0 = uniform over active relations.
            "gates": np.zeros(len(self.relation_names)),
            "log_scale": np.array([math.log(5.0)]),
            "bias": np.array([-1.0]),
        }
        for layer in range(cfg.layers):
            self.params[f"W_{layer}"] = (
                0.5 * np.eye(h) + rng.randn(h, h) * 0.01)
        # Multi-task heads: category prediction + feedback prediction,
        # plus query-conditioned relation attention.
        self.params["W_cat"] = rng.randn(h, max(self.n_categories, 1)) * 0.01
        self.params["W_q"] = np.eye(h)
        self.params["W_fb"] = np.zeros(h)
        self.params["b_fb"] = np.zeros(1)
        self.params["W_att"] = np.zeros((h, len(self.relation_names)))
        self.params["b_att"] = np.zeros(len(self.relation_names))
        self.history: list[dict[str, Any]] = []

    # ------------------------------------------------------------ freezing
    def freeze_docs(self, doc_ids: Iterable[int] | np.ndarray) -> None:
        """Freeze judged documents: no ``doc_emb`` update, no gradient
        into their node rows (stop-grad) during any training.  Call
        before ``fit`` for an honest held-out evaluation."""
        ids = self._validate_indices(doc_ids, "frozen_doc_ids")
        self._frozen_docs[ids] = True

    @property
    def frozen_doc_ids(self) -> np.ndarray:
        return np.flatnonzero(self._frozen_docs)

    # ---------------------------------------------------------- validation
    def _validate_indices(self, ids: Iterable[int] | np.ndarray,
                          name: str) -> np.ndarray:
        arr = np.asarray(list(ids) if not isinstance(ids, np.ndarray)
                         else ids, dtype=np.int64).reshape(-1)
        if len(arr) and (arr.min() < 0 or arr.max() >= self.n_docs):
            raise ValueError(
                f"{name} contains doc id outside [0, {self.n_docs}); "
                "negative ids would silently wrap")
        return arr.astype(int)

    def _validate_pairs(
            self, pairs: Iterable[tuple[int, int]] | np.ndarray,
            name: str) -> np.ndarray:
        arr = np.asarray(pairs, dtype=np.int64)
        if arr.size == 0:
            return np.empty((0, 2), dtype=int)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"{name} must have shape (n, 2), got {arr.shape}")
        if arr.min() < 0 or arr.max() >= self.n_docs:
            raise ValueError(
                f"{name} contains doc id outside [0, {self.n_docs}); "
                "negative ids would silently wrap")
        return arr.astype(int)

    def _validate_query_features(
            self, query_features: np.ndarray,
            name: str = "query_features") -> np.ndarray:
        qf = np.asarray(query_features, dtype=self._dtype)
        if qf.shape != (self.n_docs, self.d_in):
            raise ValueError(
                f"{name} must have shape (n_docs={self.n_docs}, "
                f"d_in={self.d_in}) with rows indexed by doc id, "
                f"got {qf.shape}")
        if not np.all(np.isfinite(qf)):
            raise ValueError(f"{name} contains non-finite values")
        return qf

    def _segment_index(
            self, keys: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sort order + reduceat starts for summing rows grouped by node."""
        order = np.argsort(keys, kind="stable")
        counts = np.bincount(keys, minlength=self.n_nodes)
        starts = np.concatenate([[0], np.cumsum(counts)])
        present = counts > 0
        return order, starts[:-1][present], present

    def _aggregate(
            self,
            segment: tuple[np.ndarray, np.ndarray, np.ndarray],
            values: np.ndarray) -> np.ndarray:
        order, starts, present = segment
        out = np.zeros((self.n_nodes, values.shape[1]), dtype=values.dtype)
        if len(starts):
            out[present] = np.add.reduceat(values[order], starts, axis=0)
        return out

    # ------------------------------------------------- incremental edges
    @property
    def dtype(self) -> np.dtype:
        """Resolved compute dtype (activations/matmul), not master weights."""
        return self._dtype

    def _cast(self, arr: np.ndarray) -> np.ndarray:
        return arr.astype(self._dtype, copy=False)

    def _build_relation(self, r: int) -> dict[str, Any] | None:
        """(Re)build one relation's aggregation structure from the
        master edge list, applying the sampling caps.  Sampling uses a
        per-relation RNG stream, so rebuilding after add_edges gives
        exactly what a fresh constructor on the final edge set gives."""
        cfg = self.config
        if self.relation_names[r] in self._excluded_relations:
            return None
        mask = self._edge_type == r
        src = self._edge_src[mask].astype(int)
        dst = self._edge_dst[mask].astype(int)
        if len(src) == 0:
            return None
        rng = np.random.RandomState(cfg.seed + 7919 + 104729 * r)
        fanout = cfg.max_neighbors_per_node
        if fanout:
            # Neighbour sampling: cap each source node's fanout.
            order = np.argsort(src, kind="stable")
            counts = np.bincount(src, minlength=self.n_nodes)
            starts = np.concatenate([[0], np.cumsum(counts)])
            keep_mask = np.ones(len(src), dtype=bool)
            for node in np.flatnonzero(counts > fanout):
                group = order[starts[node]:starts[node + 1]]
                chosen = rng.choice(len(group), fanout, replace=False)
                drop = np.ones(len(group), dtype=bool)
                drop[chosen] = False
                keep_mask[group[drop]] = False
            src, dst = src[keep_mask], dst[keep_mask]
        cap = cfg.max_edges_per_relation
        if cap and len(src) > cap:  # large-corpus edge sampling
            # Sample undirected pairs as atoms so (i, j) and (j, i)
            # are kept or dropped together (symmetry preserved).
            lo = np.minimum(src, dst)
            hi = np.maximum(src, dst)
            pair_key = lo.astype(np.int64) * max(self.n_nodes, 1) + hi
            uniq_keys, inverse = np.unique(pair_key, return_inverse=True)
            n_pairs = max(cap // 2, 1)
            if len(uniq_keys) > n_pairs:
                chosen = rng.choice(len(uniq_keys), n_pairs,
                                    replace=False)
                keep_mask = np.isin(inverse, chosen)
                src, dst = src[keep_mask], dst[keep_mask]
        degree = np.bincount(src, minlength=self.n_nodes).astype(np.float64)
        degree[degree == 0] = 1.0
        w = (1.0 / degree[src]).astype(self._dtype, copy=False)
        return {"src": src, "dst": dst, "w": w,
                "fwd": self._segment_index(src),
                "bwd": self._segment_index(dst)}

    def _validate_edge_arrays(
            self, edge_src: Iterable[int] | np.ndarray,
            edge_dst: Iterable[int] | np.ndarray,
            edge_type: Iterable[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = np.asarray(edge_src, dtype=np.int64).reshape(-1)
        dst = np.asarray(edge_dst, dtype=np.int64).reshape(-1)
        typ = np.asarray(edge_type, dtype=np.int64).reshape(-1)
        if not (len(src) == len(dst) == len(typ)):
            raise ValueError("edge_src/edge_dst/edge_type length mismatch")
        if len(src):
            for name, arr in (("edge_src", src), ("edge_dst", dst)):
                if arr.min() < 0 or arr.max() >= self.n_nodes:
                    raise ValueError(f"{name} endpoint out of range "
                                     f"[0, {self.n_nodes})")
            if typ.min() < 0 or typ.max() >= len(self.relation_names):
                raise ValueError(
                    "edge_type id out of range for relation_names")
        keep = src != dst  # self-loops never enter message passing
        return src[keep], dst[keep], typ[keep]

    def _edge_keys(self, src: np.ndarray, dst: np.ndarray,
                   typ: np.ndarray) -> np.ndarray:
        return ((src * max(self.n_nodes, 1) + dst)
                * len(self.relation_names) + typ)

    def _rebuild_relations(self, relations: Iterable[int]) -> None:
        for r in sorted(set(int(x) for x in relations)):
            self._rel_edges[r] = self._build_relation(r)
        self._active = np.array([e is not None for e in self._rel_edges])

    def edge_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Copies of the master directed (src, dst, type) edge arrays."""
        return (self._edge_src.copy(), self._edge_dst.copy(),
                self._edge_type.copy())

    def add_edges(self, edge_src: Iterable[int] | np.ndarray,
                  edge_dst: Iterable[int] | np.ndarray,
                  edge_type: Iterable[int] | np.ndarray) -> int:
        """Add directed edges without rebuilding the encoder.

        Both directions of an undirected edge should be supplied, as
        in the constructor.  Self-loops are dropped and edges already
        present are not duplicated; only the touched relations are
        rebuilt (sampling caps re-applied deterministically).
        Excluded relations are stored but stay out of message passing.
        Returns the number of directed edges actually added.
        Parameters and training state are untouched — call ``fit`` /
        ``finetune_feedback`` explicitly if the new edges should also
        train the encoder."""
        src, dst, typ = self._validate_edge_arrays(
            edge_src, edge_dst, edge_type)
        if len(src) == 0:
            return 0
        keys = self._edge_keys(src, dst, typ)
        _, first = np.unique(keys, return_index=True)
        src, dst, typ, keys = src[first], dst[first], typ[first], keys[first]
        existing = self._edge_keys(self._edge_src, self._edge_dst,
                                   self._edge_type)
        fresh = ~np.isin(keys, existing)
        if not fresh.any():
            return 0
        src, dst, typ = src[fresh], dst[fresh], typ[fresh]
        self._edge_src = np.concatenate([self._edge_src, src])
        self._edge_dst = np.concatenate([self._edge_dst, dst])
        self._edge_type = np.concatenate([self._edge_type, typ])
        self._rebuild_relations(typ)
        return int(len(src))

    def remove_edges(self, edge_src: Iterable[int] | np.ndarray,
                     edge_dst: Iterable[int] | np.ndarray,
                     edge_type: Iterable[int] | np.ndarray) -> int:
        """Remove directed edges (all copies); rebuild touched
        relations only.  Returns directed edges removed."""
        src, dst, typ = self._validate_edge_arrays(
            edge_src, edge_dst, edge_type)
        if len(src) == 0 or len(self._edge_src) == 0:
            return 0
        drop_keys = np.unique(self._edge_keys(src, dst, typ))
        keys = self._edge_keys(self._edge_src, self._edge_dst,
                               self._edge_type)
        drop = np.isin(keys, drop_keys)
        if not drop.any():
            return 0
        touched = self._edge_type[drop]
        keep = ~drop
        self._edge_src = self._edge_src[keep]
        self._edge_dst = self._edge_dst[keep]
        self._edge_type = self._edge_type[keep]
        self._rebuild_relations(touched)
        return int(drop.sum())

    def update_edges(
            self,
            add: tuple[Iterable[int] | np.ndarray,
                       Iterable[int] | np.ndarray,
                       Iterable[int] | np.ndarray] | None = None,
            remove: tuple[Iterable[int] | np.ndarray,
                          Iterable[int] | np.ndarray,
                          Iterable[int] | np.ndarray] | None = None,
    ) -> dict[str, int]:
        """Apply removals then additions in one call (an edge named in
        both ends up present).  Each side is a ``(src, dst, type)``
        triple of parallel arrays.  Returns directed-edge counts."""
        removed = self.remove_edges(*remove) if remove is not None else 0
        added = self.add_edges(*add) if add is not None else 0
        return {"added": added, "removed": removed}

    # ------------------------------------------------------------- forward
    def _forward(self, gate_scale: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Return (normalised doc embeddings, cache for backprop).

        Zero/near-zero document rows stay zero; consumers must use
        cosine-style scoring, never raw dot products on unnormalised
        rows (isolated docs shrink by ``teleport ** layers`` before
        normalisation).
        """
        cfg, p = self.config, self.params
        h0 = self.X @ self._cast(p["W_in"])
        if cfg.use_doc_emb:
            h0[:self.n_docs] += cfg.doc_emb_scale * self._cast(p["doc_emb"])
        gates = self._normalised_gates()
        if gate_scale is not None:
            gates = gates * np.asarray(gate_scale, dtype=self._dtype)
        hidden = h0
        layer_caches = []
        layer_weights = []
        for layer in range(cfg.layers):
            messages = np.zeros_like(hidden)
            per_relation = []
            for r, edges in enumerate(self._rel_edges):
                if edges is None:
                    per_relation.append(None)
                    continue
                agg = self._aggregate(
                    edges["fwd"], edges["w"][:, None] * hidden[edges["dst"]])
                per_relation.append(agg)
                messages += gates[r] * agg
            w_layer = self._cast(p[f"W_{layer}"])
            layer_weights.append(w_layer)
            pre = messages @ w_layer
            act = np.tanh(pre)
            hidden = cfg.teleport * h0 + (1.0 - cfg.teleport) * act
            layer_caches.append(
                {"per_relation": per_relation, "messages": messages,
                 "act": act})
        raw = hidden[:self.n_docs]
        z, norms, safe = _safe_normalise_rows(raw)
        cache = {"h0": h0, "gates": gates, "hidden": hidden,
                 "layers": layer_caches, "weights": layer_weights,
                 "raw": raw, "norms": norms, "safe": safe, "z": z}
        return z, cache

    def encode_docs(self) -> np.ndarray:
        """L2-normalised document embeddings (zero rows stay zero)."""
        z, _ = self._forward()
        return z.astype(np.float32)

    def _normalised_gates(self) -> np.ndarray:
        """Relation gates: ``n_active * softmax(gates[active])``.

        Active gates sum to the number of active relations, so message
        magnitude is unchanged and gates compete for a fixed budget —
        interpretable, but a single active relation's gate is pinned
        at 1 (zero gradient) by construction.
        """
        # Softmax in float64 (tiny vector, gate stability), then cast.
        raw = self.params["gates"]
        gates = np.zeros(len(raw))
        if self._active.any():
            shifted = raw[self._active] - raw[self._active].max()
            exp = np.exp(shifted)
            gates[self._active] = self._active.sum() * exp / exp.sum()
        return gates.astype(self._dtype, copy=False)

    def encode_nodes(self) -> np.ndarray:
        """L2-normalised embeddings for *all* nodes (docs/entities/persons)."""
        _, cache = self._forward()
        full, _, _ = _safe_normalise_rows(cache["hidden"])
        return full.astype(np.float32)

    def relation_doc_embeddings(self) -> dict[str, np.ndarray]:
        """Doc embeddings with only one relation active (attention basis)."""
        gates = self._normalised_gates()
        out = {}
        for r, name in enumerate(self.relation_names):
            if self._rel_edges[r] is None:
                continue
            scale = np.zeros(len(gates))
            scale[r] = gates.sum() / max(gates[r], 1e-9)
            z, _ = self._forward(gate_scale=scale)
            out[name] = z.astype(np.float32)
        return out

    def _project_query(self, query_emb: np.ndarray) -> np.ndarray:
        """Unnormalised query projection: W_in then optional W_q adapter."""
        q = (np.asarray(query_emb, dtype=self._dtype)
             @ self._cast(self.params["W_in"]))
        if self.config.query_adapter:
            q = q @ self._cast(self.params["W_q"])
        return q

    def attention_weights(self, query_emb: np.ndarray) -> np.ndarray:
        """Query-conditioned relation attention: (n_queries, n_relations).

        The query projection is L2-normalised exactly as in
        ``encode_query``/``fit_attention``, so training and inference
        see the same logits.
        """
        qe = np.asarray(query_emb, dtype=self._dtype)
        if qe.ndim != 2 or qe.shape[1] != self.d_in:
            raise ValueError(
                f"query_emb must have shape (n, {self.d_in}), got {qe.shape}")
        q, _, _ = _safe_normalise_rows(self._project_query(qe))
        logits = (q @ self._cast(self.params["W_att"])
                  + self._cast(self.params["b_att"]))
        if not self._active.any():
            return np.zeros_like(logits)
        logits[:, ~self._active] = -1e9
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def encode_query(self, query_emb: np.ndarray) -> np.ndarray:
        """Project text-query embeddings into the document space.

        This is a projection, not message passing: the query does not
        enter the graph.  It is trained into doc space by the anchor
        loss (on by default) during ``fit``.
        """
        qe = np.asarray(query_emb, dtype=self._dtype)
        if qe.ndim != 2 or qe.shape[1] != self.d_in:
            raise ValueError(
                f"query_emb must have shape (n, {self.d_in}), got {qe.shape}")
        q, _, _ = _safe_normalise_rows(self._project_query(qe))
        return q.astype(np.float32)

    def score_query_docs(
            self, query_emb: np.ndarray,
            doc_indices: Iterable[int] | np.ndarray | None = None
    ) -> np.ndarray:
        """Canonical query-document score, identical to the feedback
        training objective: ``scale*cos + (q*z).W_fb + b_fb + bias``.

        ``query_emb`` is a single ``(d_in,)`` text embedding (or
        ``(1, d_in)``).  Returns one score per selected document.
        """
        qe = np.asarray(query_emb, dtype=self._dtype).reshape(-1)
        if qe.shape != (self.d_in,):
            raise ValueError(
                f"query_emb must have shape ({self.d_in},), got {qe.shape}")
        q_raw = self._project_query(qe[None, :])[0]
        norm = np.linalg.norm(q_raw)
        q = q_raw / norm if norm > _NORM_EPS else np.zeros_like(q_raw)
        z, _ = self._forward()
        if doc_indices is not None:
            z = z[self._validate_indices(doc_indices, "doc_indices")]
        p = self.params
        scale = float(np.exp(np.clip(p["log_scale"][0],
                                     _LOG_SCALE_MIN, _LOG_SCALE_MAX)))
        return (scale * (z @ q)
                + (z * q[None, :]) @ self._cast(p["W_fb"])
                + float(p["b_fb"][0]) + float(p["bias"][0]))

    def relation_gates(self) -> dict[str, float]:
        """Learned per-relation gate values (excluded relations omitted)."""
        gates = self._normalised_gates()
        return {name: round(float(gates[r]), 4)
                for r, name in enumerate(self.relation_names)
                if self._rel_edges[r] is not None}

    # -------------------------------------------------------- loss + grads
    def _forbidden_keys(self, forbidden: set[tuple[int, int]]) -> np.ndarray:
        if not forbidden:
            return np.empty(0, dtype=np.int64)
        pairs = np.array(sorted(forbidden), dtype=np.int64)
        lo = np.minimum(pairs[:, 0], pairs[:, 1])
        hi = np.maximum(pairs[:, 0], pairs[:, 1])
        return np.unique(lo * max(self.n_docs, 1) + hi)

    def _sample_negatives(self, positives: np.ndarray,
                          forbidden: set[tuple[int, int]],
                          rng: np.random.RandomState) -> np.ndarray:
        """Vectorised uniform negative pairs: no self-pairs, no forbidden
        pairs, exactly ``neg_per_pos * len(positives)`` of them or raise
        (silently returning fewer would skew the class balance)."""
        n_neg = len(positives) * self.config.neg_per_pos
        if n_neg == 0:
            return np.empty((0, 2), dtype=int)
        if self.n_docs < 2:
            raise ValueError("negative sampling needs at least 2 documents")
        forb_keys = self._forbidden_keys(forbidden)
        total_pairs = self.n_docs * (self.n_docs - 1) // 2
        if total_pairs - len(forb_keys) <= 0:
            raise RuntimeError(
                "no allowable negative pairs: forbidden set covers every "
                "document pair")
        chunks: list[np.ndarray] = []
        filled = 0
        for _ in range(200):
            if filled >= n_neg:
                break
            need = n_neg - filled
            batch = min(max(2 * need, 256), 2_000_000)
            ab = rng.randint(0, self.n_docs, size=(batch, 2))
            lo = np.minimum(ab[:, 0], ab[:, 1])
            hi = np.maximum(ab[:, 0], ab[:, 1])
            key = lo.astype(np.int64) * self.n_docs + hi
            ok = (lo != hi) & ~np.isin(key, forb_keys)
            kept = np.stack([lo[ok], hi[ok]], axis=1)
            chunks.append(kept)
            filled += len(kept)
        if filled < n_neg:
            raise RuntimeError(
                f"could only sample {filled}/{n_neg} negatives; forbidden "
                "set too dense for rejection sampling")
        return np.concatenate(chunks)[:n_neg].astype(int)

    def _sample_anchor_negatives(
            self, owners: np.ndarray,
            forbidden: set[tuple[int, int]],
            rng: np.random.RandomState
    ) -> tuple[np.ndarray, np.ndarray]:
        """One negative doc per owner: never the owner, never forbidden.

        Owners for whom every other document is forbidden are dropped
        (returned owners are the kept subset)."""
        if len(owners) == 0 or self.n_docs < 2:
            return owners[:0], np.empty(0, dtype=int)
        forb_keys = self._forbidden_keys(forbidden)
        negs = rng.randint(0, self.n_docs, size=len(owners))
        for _ in range(100):
            lo = np.minimum(owners, negs)
            hi = np.maximum(owners, negs)
            key = lo.astype(np.int64) * self.n_docs + hi
            bad = (negs == owners) | np.isin(key, forb_keys)
            if not bad.any():
                return owners, negs.astype(int)
            negs[bad] = rng.randint(0, self.n_docs, size=int(bad.sum()))
        # Deterministic fallback for the stubborn remainder.
        keep_owners, keep_negs = [], []
        forb_set = {(min(a, b), max(a, b)) for a, b in forbidden}
        for i, j in zip(owners, negs):
            if j != i and (min(i, j), max(i, j)) not in forb_set:
                keep_owners.append(i); keep_negs.append(j)
                continue
            for cand in range(self.n_docs):
                if cand != i and (min(i, cand), max(i, cand)) not in forb_set:
                    keep_owners.append(i); keep_negs.append(cand)
                    break
        return (np.array(keep_owners, dtype=int),
                np.array(keep_negs, dtype=int))

    def loss_and_grads(self, positives: np.ndarray,
                       forbidden: set[tuple[int, int]],
                       rng: np.random.RandomState,
                       query_features: np.ndarray | None = None,
                       negatives: np.ndarray | None = None,
                       anchor_negatives: np.ndarray | None = None,
                       anchor_indices: np.ndarray | None = None,
                       feedback_query: np.ndarray | None = None,
                       feedback_pos: list[int] | None = None,
                       feedback_neg: list[int] | None = None,
                       apply_cat: bool = True,
                       ) -> tuple[float, dict[str, np.ndarray]]:
        """Full-batch link-prediction loss and analytic gradients.

        ``negatives``/``anchor_negatives`` may be supplied to make the
        loss a deterministic function of the parameters (gradient checks).
        ``query_features`` rows are indexed by doc id: shape
        ``(n_docs, d_in)``.  The category head runs only when
        ``apply_cat`` and ``anchor_indices`` are both given — it never
        trains on all documents by default, so held-out labels cannot
        leak through a forgotten argument.  Weight decay is *not* part
        of this loss; ``fit`` applies it decoupled (AdamW).
        """
        cfg, p = self.config, self.params
        positives = self._validate_pairs(positives, "positives")
        if negatives is None:
            negatives = self._sample_negatives(positives, forbidden, rng)
        else:
            negatives = self._validate_pairs(negatives, "negatives")
        anchor_idx = (None if anchor_indices is None else
                      self._validate_indices(anchor_indices, "anchor_indices"))

        z, cache = self._forward()
        scale = float(np.exp(np.clip(p["log_scale"][0],
                                     _LOG_SCALE_MIN, _LOG_SCALE_MAX)))
        bias = float(p["bias"][0])

        pairs = (np.vstack([positives, negatives])
                 if len(positives) or len(negatives)
                 else np.empty((0, 2), dtype=int))
        labels = np.concatenate([np.ones(len(positives)),
                                 -np.ones(len(negatives))]).astype(
                                     self._dtype, copy=False)
        cos = np.sum(z[pairs[:, 0]] * z[pairs[:, 1]], axis=1)
        scores = scale * cos + bias
        if len(pairs):
            # Class-balanced weights: positives are 1/(1+neg_per_pos) of
            # the batch but carry half the loss.
            weights = np.empty(len(pairs), dtype=self._dtype)
            if len(positives) and len(negatives):
                weights[:len(positives)] = 0.5 / len(positives)
                weights[len(positives):] = 0.5 / len(negatives)
            else:
                weights[:] = 1.0 / len(pairs)
            gamma = cfg.focal_gamma
            bce = np.logaddexp(0.0, -labels * scores)
            p_err = _sigmoid(-labels * scores)
            if gamma == 0.0:
                loss = float(np.sum(weights * bce, dtype=np.float64))
                dscores = weights * p_err * (-labels)
            else:
                focal_w = p_err ** gamma
                loss = float(np.sum(weights * focal_w * bce,
                                    dtype=np.float64))
                # Exact derivative incl. focal weight's own derivative.
                dw = gamma * focal_w * (1.0 - p_err) * (-labels)
                dscores = weights * (dw * bce + focal_w * p_err * (-labels))
        else:
            loss, dscores = 0.0, np.empty(0)

        dz = np.zeros_like(z)
        np.add.at(dz, pairs[:, 0], (dscores * scale)[:, None] * z[pairs[:, 1]])
        np.add.at(dz, pairs[:, 1], (dscores * scale)[:, None] * z[pairs[:, 0]])
        grads: dict[str, np.ndarray] = {
            "log_scale": np.array([np.sum(dscores * (scores - bias),
                                          dtype=np.float64)]),
            "bias": np.array([np.sum(dscores, dtype=np.float64)]),
        }

        # Query-anchor loss: align the query projection with its own
        # document in the cosine geometry ranking uses (no W_fb term).
        # Default InfoNCE contrasts each anchor query against every
        # anchor document in batch; "bce" keeps one sampled negative.
        dq_raw = None
        qf = None
        q_pre = None
        if cfg.anchor_weight > 0 and query_features is not None:
            qf = self._validate_query_features(query_features)
            q_pre = qf @ self._cast(p["W_in"])
            q_raw_all = (q_pre @ self._cast(p["W_q"])
                         if cfg.query_adapter else q_pre)
            q, q_norms, q_safe = _safe_normalise_rows(q_raw_all)
            # Anchor trains on training-side documents only
            # (anchor_indices); held-out judged docs never anchor.
            # Default (no anchor_indices): every non-frozen document —
            # frozen/judged docs are excluded even if the caller
            # forgot to pass anchor_indices.
            owners_all = (np.flatnonzero(~self._frozen_docs)
                          if anchor_idx is None else anchor_idx)
            if anchor_negatives is not None:
                supplied = self._validate_indices(
                    anchor_negatives, "anchor_negatives")
                if len(supplied) != len(owners_all):
                    raise ValueError(
                        "anchor_negatives must align with anchor owners "
                        f"({len(owners_all)}), got {len(supplied)}")
                if np.any(supplied == owners_all):
                    raise ValueError(
                        "anchor negative equals its owner document")
            else:
                supplied = None
            dq = np.zeros_like(q)
            if cfg.anchor_mode == "infonce" and len(owners_all) >= 2:
                owners = owners_all
                tau = cfg.anchor_temperature
                n_anchor = len(owners)
                # Row-chunked exact InfoNCE: the full owners x owners
                # logit matrix is quadratic memory on large corpora.
                mask_pairs = []
                if cfg.anchor_mask_positives and len(positives):
                    pos_of = {int(d): i for i, d in enumerate(owners)}
                    for a, b in positives:
                        ia, ib = pos_of.get(int(a)), pos_of.get(int(b))
                        if ia is not None and ib is not None and ia != ib:
                            mask_pairs.append((ia, ib))
                            mask_pairs.append((ib, ia))
                q_own, z_own = q[owners], z[owners]
                chunk = max(1, int(4_000_000 // max(n_anchor, 1)))
                directions = [(q_own, z_own, True)]
                if cfg.anchor_symmetric:
                    directions.append((z_own, q_own, False))
                weight = cfg.anchor_weight / len(directions)
                anchor_loss = 0.0
                for rows_emb, cols_emb, rows_are_query in directions:
                    for start in range(0, n_anchor, chunk):
                        stop = min(start + chunk, n_anchor)
                        logits = (rows_emb[start:stop] @ cols_emb.T) / tau
                        for ia, ib in mask_pairs:
                            if start <= ia < stop:
                                logits[ia - start, ib] = -1e9
                        logits -= logits.max(axis=1, keepdims=True)
                        exp = np.exp(logits)
                        probs = exp / exp.sum(axis=1, keepdims=True)
                        rows = np.arange(stop - start)
                        anchor_loss += float(-np.sum(
                            np.log(np.maximum(
                                probs[rows, start + rows], 1e-12)),
                            dtype=np.float64))
                        dlogits = probs
                        dlogits[rows, start + rows] -= 1.0
                        dlogits *= weight / (n_anchor * tau)
                        d_rows = dlogits @ cols_emb
                        d_cols = dlogits.T @ rows_emb[start:stop]
                        if rows_are_query:
                            np.add.at(dq, owners[start:stop], d_rows)
                            if not cfg.anchor_stopgrad_doc:
                                np.add.at(dz, owners, d_cols)
                        else:
                            if not cfg.anchor_stopgrad_doc:
                                np.add.at(dz, owners[start:stop], d_rows)
                            np.add.at(dq, owners, d_cols)
                loss += weight * anchor_loss / n_anchor
            else:
                if supplied is None:
                    owners, anchor_negs = self._sample_anchor_negatives(
                        owners_all, forbidden, rng)
                else:
                    owners, anchor_negs = owners_all, supplied
                n_anchor = len(owners)
                if n_anchor:
                    a_pairs = np.vstack([
                        np.stack([owners, owners], axis=1),
                        np.stack([owners, anchor_negs], axis=1)])
                    a_labels = np.concatenate(
                        [np.ones(n_anchor),
                         -np.ones(n_anchor)]).astype(self._dtype, copy=False)
                    a_cos = np.sum(q[a_pairs[:, 0]] * z[a_pairs[:, 1]],
                                   axis=1)
                    a_scores = scale * a_cos + bias
                    loss += cfg.anchor_weight * float(np.mean(
                        np.logaddexp(0.0, -a_labels * a_scores),
                        dtype=np.float64))
                    da = (cfg.anchor_weight
                          * _sigmoid(-a_labels * a_scores)
                          * (-a_labels) / len(a_pairs))
                    np.add.at(dq, a_pairs[:, 0],
                              (da * scale)[:, None] * z[a_pairs[:, 1]])
                    if not cfg.anchor_stopgrad_doc:
                        np.add.at(dz, a_pairs[:, 1],
                                  (da * scale)[:, None] * q[a_pairs[:, 0]])
                    grads["log_scale"] += np.array([np.sum(
                        da * (a_scores - bias), dtype=np.float64)])
                    grads["bias"] += np.array(
                        [np.sum(da, dtype=np.float64)])
            dq_raw = np.zeros_like(q)
            if q_safe.any():
                dq_raw[q_safe] = (
                    (dq - q * np.sum(dq * q, axis=1, keepdims=True))
                    / q_norms)[q_safe]

        # Explicit feedback loss: query should land on used docs, away
        # from rejected docs, under the canonical score_query_docs score.
        grads.setdefault("W_fb", np.zeros_like(p["W_fb"]))
        grads.setdefault("b_fb", np.zeros_like(p["b_fb"]))
        if feedback_query is not None and (feedback_pos or feedback_neg):
            fq_vec = np.asarray(feedback_query,
                                dtype=self._dtype).reshape(-1)
            if fq_vec.shape != (self.d_in,):
                raise ValueError(
                    f"feedback_query must have shape ({self.d_in},), "
                    f"got {fq_vec.shape}")
            pos = self._validate_indices(feedback_pos or [], "feedback_pos")
            neg = self._validate_indices(feedback_neg or [], "feedback_neg")
            if set(pos.tolist()) & set(neg.tolist()):
                raise ValueError("doc in both feedback_pos and feedback_neg")
            fq_pre = fq_vec @ self._cast(p["W_in"])
            fq_raw = (fq_pre @ self._cast(p["W_q"])
                      if cfg.query_adapter else fq_pre)
            fq_norm = np.linalg.norm(fq_raw)
            fq = (fq_raw / fq_norm if fq_norm > _NORM_EPS
                  else np.zeros_like(fq_raw))
            f_docs = np.concatenate([pos, neg])
            f_labels = np.concatenate([np.ones(len(pos)),
                                       -np.ones(len(neg))]).astype(
                                           self._dtype, copy=False)
            f_weights = np.empty(len(f_docs), dtype=self._dtype)
            if len(pos) and len(neg):
                f_weights[:len(pos)] = 0.5 / len(pos)
                f_weights[len(pos):] = 0.5 / len(neg)
            else:
                f_weights[:] = 1.0 / len(f_docs)
            f_cos = z[f_docs] @ fq
            f_inter = np.sum(
                z[f_docs] * fq[None, :] * self._cast(p["W_fb"])[None, :],
                axis=1) + float(p["b_fb"][0])
            f_scores = scale * f_cos + f_inter + bias
            w_fb_loss = cfg.feedback_weight
            loss += w_fb_loss * float(np.sum(
                f_weights * np.logaddexp(0.0, -f_labels * f_scores),
                dtype=np.float64))
            df = (w_fb_loss * f_weights
                  * _sigmoid(-f_labels * f_scores) * (-f_labels))
            grads["log_scale"] += np.array([np.sum(
                df * (f_scores - bias - f_inter), dtype=np.float64)])
            grads["bias"] += np.array([np.sum(df, dtype=np.float64)])
            grads["W_fb"] = grads["W_fb"] + np.sum(
                df[:, None] * fq[None, :] * z[f_docs], axis=0)
            grads["b_fb"] = grads["b_fb"] + np.array(
                [np.sum(df, dtype=np.float64)])
            w_fb = self._cast(p["W_fb"])
            np.add.at(dz, f_docs, df[:, None] * (
                scale * fq[None, :] + w_fb[None, :] * fq[None, :]))
            dfq = np.sum(df[:, None] * (
                scale * z[f_docs] + w_fb[None, :] * z[f_docs]), axis=0)
            if fq_norm > _NORM_EPS:
                dfq_raw = (dfq - fq * float(dfq @ fq)) / fq_norm
                if cfg.query_adapter:
                    grads["W_q"] = grads.get(
                        "W_q", np.zeros_like(p["W_q"])) + np.outer(
                            fq_pre, dfq_raw)
                    dfq_raw = dfq_raw @ self._cast(p["W_q"]).T
                grads["_feedback_W_in"] = np.outer(fq_vec, dfq_raw)

        # Category-prediction head (multi-task) on the *unnormalised*
        # doc rows, so its gradient is not confined to the cosine
        # tangent space.  Explicit anchor_indices required (anti-leak);
        # label -1 is masked.
        grads.setdefault("W_cat", np.zeros_like(p["W_cat"]))
        draw_extra = np.zeros_like(cache["raw"])
        if (apply_cat and cfg.category_weight > 0
                and self.doc_labels is not None and self.n_categories > 1
                and anchor_idx is not None and len(anchor_idx)):
            cat_docs = anchor_idx[self.doc_labels[anchor_idx] >= 0]
            if len(cat_docs):
                raw_docs = cache["raw"][cat_docs]
                logits = raw_docs @ self._cast(p["W_cat"])
                logits -= logits.max(axis=1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True)
                labels_cat = self.doc_labels[cat_docs]
                loss += cfg.category_weight * float(-np.mean(
                    np.log(np.maximum(
                        probs[np.arange(len(cat_docs)), labels_cat], 1e-12)),
                    dtype=np.float64))
                dlogits = probs.copy()
                dlogits[np.arange(len(cat_docs)), labels_cat] -= 1.0
                dlogits *= cfg.category_weight / len(cat_docs)
                grads["W_cat"] = raw_docs.T @ dlogits
                np.add.at(draw_extra, cat_docs,
                          dlogits @ self._cast(p["W_cat"]).T)

        # Backprop through document normalisation (zero rows: no grad).
        raw, norms, safe = cache["raw"], cache["norms"], cache["safe"]
        draw = draw_extra
        if safe.any():
            draw[safe] += ((dz - z * np.sum(dz * z, axis=1, keepdims=True))
                           / norms)[safe]
        frozen_rows = np.flatnonzero(self._frozen_docs)
        dhidden = np.zeros_like(cache["h0"])
        dhidden[:self.n_docs] = draw
        if len(frozen_rows):
            dhidden[frozen_rows] = 0.0  # stop-grad into judged docs
        dh0 = np.zeros_like(cache["h0"])
        dgates_raw = np.zeros(len(self.relation_names))
        gates = cache["gates"]
        for layer in reversed(range(cfg.layers)):
            lc = cache["layers"][layer]
            dh0 += cfg.teleport * dhidden
            dact = (1.0 - cfg.teleport) * dhidden
            dpre = dact * (1.0 - lc["act"] ** 2)
            grads[f"W_{layer}"] = lc["messages"].T @ dpre
            dmessages = dpre @ cache["weights"][layer].T
            dprev = np.zeros_like(dhidden)
            for r, edges in enumerate(self._rel_edges):
                if edges is None:
                    continue
                agg = lc["per_relation"][r]
                dgates_raw[r] += float(np.sum(dmessages * agg))
                # A_r^T @ dmessages: node dst receives w * dmessages[src].
                dprev += gates[r] * self._aggregate(
                    edges["bwd"],
                    edges["w"][:, None] * dmessages[edges["src"]])
            dhidden = dprev
            if len(frozen_rows):
                dhidden[frozen_rows] = 0.0
        dh0 += dhidden  # gradient into H0 as the first layer's input
        if len(frozen_rows):
            dh0[frozen_rows] = 0.0
        # Normalised-gate Jacobian: g = A * softmax(raw_active).
        grad_gates = np.zeros(len(p["gates"]))
        if self._active.any():
            g_act = gates[self._active]
            d_act = dgates_raw[self._active]
            grad_gates[self._active] = g_act * (
                d_act - float(d_act @ g_act) / self._active.sum())
        grads["gates"] = grad_gates
        grads["doc_emb"] = (cfg.doc_emb_scale * dh0[:self.n_docs]
                            if cfg.use_doc_emb
                            else np.zeros_like(p["doc_emb"],
                                               dtype=self._dtype))
        if len(frozen_rows):
            grads["doc_emb"][frozen_rows] = 0.0
        grads["W_in"] = self.X.T @ dh0
        if "_feedback_W_in" in grads:
            grads["W_in"] += grads.pop("_feedback_W_in")
        grads.setdefault("W_q", np.zeros_like(p["W_q"]))
        grads.setdefault("W_att", np.zeros_like(p["W_att"]))
        grads.setdefault("b_att", np.zeros_like(p["b_att"]))
        if dq_raw is not None and qf is not None:
            if cfg.query_adapter:
                grads["W_q"] = grads["W_q"] + q_pre.T @ dq_raw
                dq_raw = dq_raw @ self._cast(p["W_q"]).T
            grads["W_in"] += qf.T @ dq_raw
        return loss, grads

    @staticmethod
    def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
        """Mann-Whitney AUC via rank sums — O(n log n), no P x N matrix."""
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        neg_sorted = np.sort(neg)
        left = np.searchsorted(neg_sorted, pos, side="left")
        right = np.searchsorted(neg_sorted, pos, side="right")
        wins = left + 0.5 * (right - left)
        return float(wins.sum() / (len(pos) * len(neg)))

    def _link_auc(self, positives: np.ndarray,
                  forbidden: set[tuple[int, int]],
                  rng: np.random.RandomState,
                  negatives: np.ndarray | None = None,
                  z: np.ndarray | None = None) -> float:
        positives = self._validate_pairs(positives, "positives")
        if negatives is None:
            negatives = self._sample_negatives(positives, forbidden, rng)
        else:
            negatives = self._validate_pairs(negatives, "negatives")
        if len(positives) == 0 or len(negatives) == 0:
            return 0.5
        if z is None:
            z, _ = self._forward()
        pos = np.sum(z[positives[:, 0]] * z[positives[:, 1]], axis=1)
        neg = np.sum(z[negatives[:, 0]] * z[negatives[:, 1]], axis=1)
        return self._auc(pos, neg)

    # ----------------------------------------------------------------- fit
    def fit(self, train_pairs: list[tuple[int, int]],
            forbidden_pairs: list[tuple[int, int]] | None = None,
            query_features: np.ndarray | None = None,
            log: Callable[[str], None] | None = None,
            anchor_indices: list[int] | np.ndarray | None = None
    ) -> list[dict[str, Any]]:
        """Train on known fact edges; judged pairs stay untouched.

        ``forbidden_pairs`` (held-out judged links) are excluded from
        negative sampling so the model is never taught they are non-links.
        ``query_features`` rows are indexed by doc id (``(n_docs, d_in)``);
        without it the anchor loss is skipped for this run.  Early
        stopping watches link AUC on a validation slice of the *training*
        pairs against negatives sampled once from an independent RNG
        stream, and restores the best parameters seen.  The frozen
        validation slice is kept for the feedback rollback gate.
        """
        cfg = self.config
        # Independent streams: training, split, validation negatives.
        rng = np.random.RandomState(cfg.seed + 101)
        split_rng = np.random.RandomState(cfg.seed + 202)
        val_rng = np.random.RandomState(cfg.seed + 303)
        raw_pairs = self._validate_pairs(
            np.array(list(train_pairs), dtype=np.int64)
            if len(train_pairs) else np.empty((0, 2), dtype=int),
            "train_pairs")
        positives = np.array(sorted({(min(a, b), max(a, b))
                                     for a, b in raw_pairs.tolist()
                                     if a != b}), dtype=int)
        if len(positives) == 0:
            raise ValueError("no training fact pairs for GNN link prediction")
        forbidden_raw = self._validate_pairs(
            np.array(list(forbidden_pairs), dtype=np.int64)
            if forbidden_pairs else np.empty((0, 2), dtype=int),
            "forbidden_pairs")
        forbidden = {(min(a, b), max(a, b)) for a, b in
                     raw_pairs.tolist() + forbidden_raw.tolist()}
        self._forbidden_pairs = set(forbidden)
        if query_features is not None:
            query_features = self._validate_query_features(query_features)
        anchor_idx = (None if anchor_indices is None else
                      self._validate_indices(anchor_indices, "anchor_indices"))

        order = split_rng.permutation(len(positives))
        if cfg.val_fraction <= 0 or len(positives) <= 4:
            n_val = 0
        else:
            n_val = int(round(len(positives) * cfg.val_fraction))
            n_val = min(max(n_val, 1), len(positives) - 1)
        val_pairs = positives[order[:n_val]] if n_val else positives[:0]
        fit_pairs = positives[order[n_val:]] if n_val else positives
        # Fixed validation negatives: sampled once, never resampled, and
        # drawn from their own stream so eval cannot perturb training.
        val_negatives = (self._sample_negatives(val_pairs, forbidden, val_rng)
                         if n_val else np.empty((0, 2), dtype=int))
        self._val_pairs_fixed = val_pairs.copy() if n_val else None
        self._val_negatives_fixed = val_negatives.copy() if n_val else None

        adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        decay_names = {"W_in", "doc_emb"} | {f"W_{i}"
                                             for i in range(cfg.layers)}
        best_auc, best_params, best_epoch = -1.0, None, None
        stale, last_eval_epoch = 0, 0
        self.history = []
        for epoch in range(1, cfg.epochs + 1):
            loss, grads = self.loss_and_grads(
                fit_pairs, forbidden, rng, query_features=query_features,
                anchor_indices=anchor_idx)
            if not np.isfinite(loss):
                if best_params is not None:
                    self.params = best_params
                self.history.append({"epoch": epoch, "loss": float(loss),
                                     "diverged": True,
                                     "restored_epoch": best_epoch})
                break
            _clip_grads(grads, list(self.params))
            # Cosine LR schedule to min_lr_ratio * lr.
            if cfg.lr_schedule == "cosine" and cfg.epochs > 1:
                frac = (epoch - 1) / (cfg.epochs - 1)
                lr_now = cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio)
                                   * 0.5 * (1 + math.cos(math.pi * frac)))
            else:
                lr_now = cfg.lr
            for name, param in self.params.items():
                grad = grads.get(name)
                if grad is None:
                    continue
                if name in decay_names and cfg.weight_decay:
                    # AdamW: decoupled decay, not through the gradient.
                    param -= lr_now * cfg.weight_decay * param
                adam_m[name] = 0.9 * adam_m[name] + 0.1 * grad
                adam_v[name] = 0.999 * adam_v[name] + 0.001 * grad ** 2
                m_hat = adam_m[name] / (1.0 - 0.9 ** epoch)
                v_hat = adam_v[name] / (1.0 - 0.999 ** epoch)
                param -= lr_now * m_hat / (np.sqrt(v_hat) + 1e-8)
            np.clip(self.params["log_scale"], _LOG_SCALE_MIN, _LOG_SCALE_MAX,
                    out=self.params["log_scale"])
            if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
                z_now, _ = self._forward()  # one forward for AUC + stats
                auc = (self._link_auc(val_pairs, forbidden, val_rng,
                                      negatives=val_negatives, z=z_now)
                       if n_val else float("nan"))
                sample = z_now[:min(300, self.n_docs)]
                denom = max(len(sample) * (len(sample) - 1), 1)
                mean_cos = float(((sample @ sample.T).sum() - len(sample))
                                 / denom)
                record = {"epoch": epoch, "loss": round(loss, 4),
                          "lr": round(float(lr_now), 6),
                          "doc_mean_cos": round(mean_cos, 4),
                          "val_link_auc": round(auc, 4) if n_val else None}
                self.history.append(record)
                if log:
                    log(f"gnn epoch {epoch} loss={loss:.4f} "
                        f"val_link_auc={record['val_link_auc']}")
                if n_val and np.isfinite(auc):
                    if best_params is None or auc > best_auc + 1e-4:
                        best_auc, stale = auc, 0
                        best_epoch = epoch
                        best_params = copy.deepcopy(self.params)
                    else:
                        stale += epoch - last_eval_epoch
                        if stale >= cfg.patience:
                            last_eval_epoch = epoch
                            break
                last_eval_epoch = epoch
        if best_params is not None:
            self.params = best_params
            if self.history:
                self.history[-1]["restored_epoch"] = best_epoch
        return self.history

    # ------------------------------------------- attention + feedback tune
    def fit_attention(self, query_features: np.ndarray,
                      anchor_indices: np.ndarray,
                      steps: int = 200,
                      lr: float = 0.05) -> dict[str, Any]:
        """Train query-conditioned relation attention (W_att/b_att).

        Relation-specific doc embeddings are frozen; only the attention
        projection learns, on training-side anchor docs: the attended
        mixture should score the anchor doc above a random other doc.
        ``query_features`` rows are indexed by doc id (``(n_docs, d_in)``);
        a legacy pre-sliced ``(len(anchor_indices), d_in)`` array aligned
        with ``anchor_indices`` is also accepted when its length differs
        from ``n_docs``.  Negatives are redrawn every step (never the
        owner, never a forbidden pair); if the final loss on fixed
        evaluation negatives is worse than the initial one, the
        attention parameters roll back.
        """
        if steps < 1 or lr <= 0:
            raise ValueError("fit_attention needs steps >= 1 and lr > 0")
        owners = self._validate_indices(anchor_indices, "anchor_indices")
        qf = np.asarray(query_features, dtype=self._dtype)
        if qf.ndim != 2 or qf.shape[1] != self.d_in:
            raise ValueError(
                f"query_features must have shape (n, {self.d_in}), "
                f"got {qf.shape}")
        if qf.shape[0] == self.n_docs:
            qf_rows = qf[owners]
        elif qf.shape[0] == len(owners):
            qf_rows = qf  # legacy pre-sliced, row k <-> owners[k]
        else:
            raise ValueError(
                f"query_features has {qf.shape[0]} rows; expected n_docs="
                f"{self.n_docs} (rows indexed by doc id) or "
                f"len(anchor_indices)={len(owners)} (pre-sliced)")
        rng = np.random.RandomState(self.config.seed + 7)
        rel_embs = self.relation_doc_embeddings()
        names = [n for n in self.relation_names if n in rel_embs]
        if not names or len(owners) == 0:
            return {"trained": False}
        rel_idx = [self.relation_names.index(n) for n in names]
        z_rel = np.stack([rel_embs[n] for n in names]).astype(
            self._dtype, copy=False)
        # Query projection computed once; normalised as at inference.
        q, _, _ = _safe_normalise_rows(self._project_query(qf_rows))
        scale = float(np.exp(np.clip(self.params["log_scale"][0],
                                     _LOG_SCALE_MIN, _LOG_SCALE_MAX)))
        bias = float(self.params["bias"][0])
        cos_pos = np.stack([np.sum(q * z_rel[r][owners], axis=1)
                            for r in range(len(names))], axis=1)

        def _alpha() -> np.ndarray:
            logits = (q @ self._cast(self.params["W_att"])[:, rel_idx]
                      + self._cast(self.params["b_att"])[rel_idx])
            logits = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            return exp / exp.sum(axis=1, keepdims=True)

        def _loss_with(negs: np.ndarray) -> float:
            alpha = _alpha()
            cos_neg = np.stack([np.sum(q * z_rel[r][negs], axis=1)
                                for r in range(len(names))], axis=1)
            s_pos = scale * np.sum(alpha * cos_pos, axis=1) + bias
            s_neg = scale * np.sum(alpha * cos_neg, axis=1) + bias
            scores = np.concatenate([s_pos, s_neg])
            labels = np.concatenate([np.ones(len(owners)),
                                     -np.ones(len(owners))]).astype(
                                         self._dtype, copy=False)
            return float(np.mean(np.logaddexp(0.0, -labels * scores),
                                 dtype=np.float64))

        eval_owners, eval_negs = self._sample_anchor_negatives(
            owners, self._forbidden_pairs,
            np.random.RandomState(self.config.seed + 17))
        if len(eval_owners) != len(owners):
            eval_negs = (owners + 1) % max(self.n_docs, 1)
        loss_before = _loss_with(eval_negs)
        saved = {k: self.params[k].copy() for k in ("W_att", "b_att")}
        m = {k: np.zeros_like(self.params[k]) for k in ("W_att", "b_att")}
        v = {k: np.zeros_like(self.params[k]) for k in ("W_att", "b_att")}
        loss = loss_before
        for step in range(1, steps + 1):
            _, negs = self._sample_anchor_negatives(
                owners, self._forbidden_pairs, rng)
            if len(negs) != len(owners):
                negs = (owners + 1) % max(self.n_docs, 1)
            alpha = _alpha()
            cos_neg = np.stack([np.sum(q * z_rel[r][negs], axis=1)
                                for r in range(len(names))], axis=1)
            s_pos = scale * np.sum(alpha * cos_pos, axis=1) + bias
            s_neg = scale * np.sum(alpha * cos_neg, axis=1) + bias
            scores = np.concatenate([s_pos, s_neg])
            labels = np.concatenate([np.ones(len(owners)),
                                     -np.ones(len(owners))]).astype(
                                         self._dtype, copy=False)
            loss = float(np.mean(np.logaddexp(0.0, -labels * scores),
                                 dtype=np.float64))
            d = _sigmoid(-labels * scores) * (-labels) / len(scores)
            dalpha = scale * (d[:len(owners), None] * cos_pos
                              + d[len(owners):, None] * cos_neg)
            dlogits = alpha * (dalpha - np.sum(dalpha * alpha, axis=1,
                                               keepdims=True))
            grads = {"W_att": np.zeros_like(self.params["W_att"]),
                     "b_att": np.zeros_like(self.params["b_att"])}
            grads["W_att"][:, rel_idx] = q.T @ dlogits
            grads["b_att"][rel_idx] = dlogits.sum(axis=0)
            _clip_grads(grads, list(grads))
            for k in ("W_att", "b_att"):
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                self.params[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (
                    np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        loss_after = _loss_with(eval_negs)  # final params, fixed negatives
        rolled_back = not np.isfinite(loss_after) or loss_after > loss_before
        if rolled_back:
            for k in ("W_att", "b_att"):
                self.params[k] = saved[k]
            loss_after = loss_before
        return {"trained": True, "loss": round(float(loss_after), 4),
                "loss_before": round(float(loss_before), 4),
                "rolled_back": rolled_back, "relations": names}

    def _feedback_loss(self, query_feature: np.ndarray,
                       pos: np.ndarray, neg: np.ndarray) -> float:
        """Feedback-only loss (no weight decay / category / anchor terms)
        under the canonical score — the finetune rollback criterion."""
        scores = self.score_query_docs(
            query_feature, np.concatenate([pos, neg]))
        labels = np.concatenate([np.ones(len(pos)),
                                 -np.ones(len(neg))]).astype(
                                     self._dtype, copy=False)
        weights = np.empty(len(labels), dtype=self._dtype)
        if len(pos) and len(neg):
            weights[:len(pos)] = 0.5 / len(pos)
            weights[len(pos):] = 0.5 / len(neg)
        else:
            weights[:] = 1.0 / len(labels)
        return self.config.feedback_weight * float(np.sum(
            weights * np.logaddexp(0.0, -labels * scores),
            dtype=np.float64))

    def finetune_feedback(self, query_feature: np.ndarray,
                          used: list[int], rejected: list[int],
                          steps: int = 25,
                          lr: float = 0.02) -> dict[str, Any]:
        """Incremental GNN fine-tune from one learn() feedback event.

        Plain SGD with global-norm clipping — not Adam, whose
        sign-like steps would move every parameter by ~lr per step and
        erase prior training from a single click.  Only ``W_in`` and
        the involved documents' ``doc_emb`` rows update; scalar heads
        (``log_scale``/``bias``/``W_fb``/``b_fb``), ``W_cat`` and the
        attention head are frozen, and neither the category head nor
        weight decay runs, so the loss cannot drop through parameters
        ranking never sees.  An L2 anchor (lambda=1) to the
        pre-feedback parameters limits drift.

        Rollback gate, evaluated on the *final* parameters: the
        feedback-only loss must improve, and validation link AUC on
        the fixed slice frozen by ``fit`` (when available) must not
        drop by more than 0.01.  Otherwise all parameters restore.
        """
        if steps < 1 or lr <= 0:
            raise ValueError("finetune_feedback needs steps >= 1 and lr > 0")
        pos = self._validate_indices(used or [], "used")
        neg = self._validate_indices(rejected or [], "rejected")
        if set(pos.tolist()) & set(neg.tolist()):
            raise ValueError("doc in both used and rejected")
        if len(pos) == 0 and len(neg) == 0:
            return {"steps": 0}
        qf = np.asarray(query_feature, dtype=np.float64).reshape(-1)
        if qf.shape != (self.d_in,):
            raise ValueError(
                f"query_feature must have shape ({self.d_in},), got {qf.shape}")
        rng = np.random.RandomState(self.config.seed + 11)
        anchor_params = {k: v.copy() for k, v in self.params.items()}
        involved = np.unique(np.concatenate([pos, neg]))
        first = self._feedback_loss(qf, pos, neg)
        val_before = None
        if self._val_pairs_fixed is not None and len(self._val_pairs_fixed):
            val_before = self._link_auc(
                self._val_pairs_fixed, self._forbidden_pairs, rng,
                negatives=self._val_negatives_fixed)
        for _step in range(steps):
            _loss, grads = self.loss_and_grads(
                np.empty((0, 2), dtype=int), set(), rng,
                feedback_query=qf, feedback_pos=pos.tolist(),
                feedback_neg=neg.tolist(), apply_cat=False)
            # Restrict the update surface, then anchor + clip.
            update = {"W_in": grads["W_in"]
                      + 1.0 * (self.params["W_in"] - anchor_params["W_in"])}
            if self.config.query_adapter:
                update["W_q"] = grads["W_q"] + 1.0 * (
                    self.params["W_q"] - anchor_params["W_q"])
            if self.config.use_doc_emb:
                doc_grad = np.zeros_like(self.params["doc_emb"])
                # Frozen (judged) docs never move, even if feedback
                # names them.
                involved = involved[~self._frozen_docs[involved]]
                doc_grad[involved] = (
                    grads["doc_emb"][involved]
                    + 1.0 * (self.params["doc_emb"][involved]
                             - anchor_params["doc_emb"][involved]))
                update["doc_emb"] = doc_grad
            _clip_grads(update, list(update), max_norm=1.0)
            for name, grad in update.items():
                self.params[name] -= lr * grad
        last = self._feedback_loss(qf, pos, neg)  # final parameters
        val_after = None
        if val_before is not None:
            val_after = self._link_auc(
                self._val_pairs_fixed, self._forbidden_pairs, rng,
                negatives=self._val_negatives_fixed)
        # Trust region: one feedback event must not move the encoder
        # arbitrarily far, even if the single-sample loss improves
        # (a huge lr can "win" the sample by destroying the space).
        drift = math.sqrt(sum(
            float(np.sum((self.params[k] - anchor_params[k]) ** 2))
            for k in ("W_in", "W_q", "doc_emb")))
        rolled_back = (not np.isfinite(last) or last >= first
                       or drift > 2.0
                       or (val_after is not None
                           and val_after < val_before - 0.01))
        if rolled_back:
            self.params = anchor_params
            last = first
            val_after = val_before
        result = {"steps": steps, "loss_before": round(float(first), 4),
                  "loss_after": round(float(last), 4),
                  "rolled_back": rolled_back}
        if val_before is not None:
            result["val_auc_before"] = round(float(val_before), 4)
            result["val_auc_after"] = round(float(val_after), 4)
        return result
