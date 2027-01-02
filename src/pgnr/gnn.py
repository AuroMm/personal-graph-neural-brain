"""Trainable relation-aware graph encoder (pure NumPy, hand-written backprop).

This is the genuinely-neural layer that sits *beside* the propagation +
learned-reranker core in :mod:`pgnr.pipeline`, not a replacement for it.
The pipeline's personalised-PageRank / APPNP propagation and coordinate-
ascent reranker keep working exactly as before; when enabled, this encoder
contributes one extra reranker feature (``gnn``) whose weight is learned on
validation queries like every other feature, so a useless encoder is
weighted to ~0 instead of silently degrading results.

Architecture (deliberately lightweight, no autograd framework):

- Input projection ``H0 = X @ W_in`` over the pipeline's node embeddings,
  plus a **trainable document embedding** added to document rows only.
- ``layers`` rounds of relation-aware message passing.  Each relation
  ``r`` has its own trainable scalar gate ``softplus(g_r)`` scaling its
  row-normalised adjacency, so the model can learn e.g. that doc-entity
  edges matter more than doc-category edges::

      M  = sum_r softplus(g_r) * (A_r @ H)
      H' = teleport * H0 + (1 - teleport) * tanh(M @ W_layer)

  The teleport term back to ``H0`` is the APPNP-style guard against
  over-smoothing, same idea as the propagation core.
- Document rows of the final ``H`` are L2-normalised; a link score is
  ``scale * cos(z_a, z_b) + bias`` with trainable ``scale``/``bias``.

Training objective: link prediction (binary cross-entropy with negative
sampling) on *known* fact edges.  Two anti-leak rules are enforced by the
caller contract and by this module's defaults:

1. The ``doc-doc-fact`` relation is excluded from message passing
   (``exclude_relations``), so a training edge is never its own input —
   the encoder must predict it from text/entity/category structure.
2. Held-out (judged) fact pairs are passed as ``forbidden_pairs`` and are
   excluded from negative sampling, and are never used as positives.
   Training on the judged edges would leak the evaluation; this module
   refuses nothing, but the pipeline/ablation wiring never does it.

An optional query-anchor loss (``anchor_weight > 0``) additionally pulls
``encode_query(query_text_embedding)`` toward its own document, which
calibrates the text-query projection used at retrieval time.

Optimisation is full-batch Adam with hand-derived gradients (verified by
finite differences in ``tests/test_gnn.py``) and early stopping on a
validation slice of the training pairs, restoring the best parameters.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class GNNConfig:
    hidden_dim: int = 64
    layers: int = 2
    epochs: int = 300
    lr: float = 0.01
    weight_decay: float = 1e-4
    neg_per_pos: int = 5
    teleport: float = 0.3
    seed: int = 20270101
    anchor_weight: float = 0.0
    # Relations never used as message-passing input.  Fact edges are the
    # training target; feeding them in would make link prediction trivial.
    exclude_relations: tuple[str, ...] = ("doc-doc-fact",)
    val_fraction: float = 0.2
    patience: int = 60


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class RelationGNN:
    """Relation-gated message-passing encoder over a heterogeneous graph.

    Parameters
    ----------
    node_features: ``(n_nodes, d_in)`` float array; document nodes must be
        the first ``n_docs`` rows (the pipeline's layout).
    edge_src/edge_dst/edge_type: parallel edge arrays; both directions of
        an undirected edge should be present (the pipeline emits both).
        Aggregation for node ``i`` averages neighbours ``j`` over edges
        ``(i, j)`` per relation.
    relation_names: name per edge-type id.
    """

    def __init__(self, node_features: np.ndarray, edge_src: np.ndarray,
                 edge_dst: np.ndarray, edge_type: np.ndarray,
                 relation_names: list[str], n_docs: int,
                 config: GNNConfig | None = None):
        self.config = config or GNNConfig()
        cfg = self.config
        self.X = np.asarray(node_features, dtype=np.float64)
        self.n_nodes, self.d_in = self.X.shape
        self.n_docs = int(n_docs)
        self.relation_names = list(relation_names)
        rng = np.random.RandomState(cfg.seed)

        # Per-relation row-normalised adjacency as edge lists, pre-sorted
        # for segment-sum aggregation (np.add.reduceat) in both directions;
        # np.add.at over every edge each epoch is the slow path.
        self._rel_edges: list[dict | None] = []
        excluded = set(cfg.exclude_relations)
        for r, name in enumerate(self.relation_names):
            if name in excluded:
                self._rel_edges.append(None)
                continue
            mask = np.asarray(edge_type) == r
            src = np.asarray(edge_src)[mask].astype(int)
            dst = np.asarray(edge_dst)[mask].astype(int)
            if len(src) == 0:
                self._rel_edges.append(None)
                continue
            degree = np.bincount(src, minlength=self.n_nodes).astype(np.float64)
            degree[degree == 0] = 1.0
            w = 1.0 / degree[src]
            self._rel_edges.append({
                "src": src, "dst": dst, "w": w,
                "fwd": self._segment_index(src),
                "bwd": self._segment_index(dst),
            })

        h = cfg.hidden_dim
        self.params: dict[str, np.ndarray] = {
            "W_in": rng.randn(self.d_in, h) * math.sqrt(2.0 / (self.d_in + h)),
            "doc_emb": np.zeros((self.n_docs, h)),
            "gates": np.full(len(self.relation_names), -0.5),
            "log_scale": np.array([math.log(5.0)]),
            "bias": np.array([-1.0]),
        }
        for layer in range(cfg.layers):
            self.params[f"W_{layer}"] = (
                0.5 * np.eye(h) + rng.randn(h, h) * 0.01)
        self.history: list[dict] = []

    def _segment_index(self, keys: np.ndarray):
        """Sort order + reduceat starts for summing rows grouped by node."""
        order = np.argsort(keys, kind="stable")
        counts = np.bincount(keys, minlength=self.n_nodes)
        starts = np.concatenate([[0], np.cumsum(counts)])
        present = counts > 0
        return order, starts[:-1][present], present

    def _aggregate(self, segment, values: np.ndarray) -> np.ndarray:
        order, starts, present = segment
        out = np.zeros((self.n_nodes, values.shape[1]))
        if len(starts):
            out[present] = np.add.reduceat(values[order], starts, axis=0)
        return out

    # ------------------------------------------------------------- forward
    def _forward(self) -> tuple[np.ndarray, dict]:
        """Return (normalised doc embeddings, cache for backprop)."""
        cfg, p = self.config, self.params
        h0 = self.X @ p["W_in"]
        h0[:self.n_docs] += p["doc_emb"]
        gates = _softplus(p["gates"])
        hidden = h0
        layer_caches = []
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
            pre = messages @ p[f"W_{layer}"]
            act = np.tanh(pre)
            hidden = cfg.teleport * h0 + (1.0 - cfg.teleport) * act
            layer_caches.append(
                {"per_relation": per_relation, "messages": messages,
                 "act": act})
        raw = hidden[:self.n_docs]
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        z = raw / norms
        cache = {"h0": h0, "gates": gates, "layers": layer_caches,
                 "raw": raw, "norms": norms, "z": z}
        return z, cache

    def encode_docs(self) -> np.ndarray:
        """L2-normalised document embeddings from the trained encoder."""
        z, _ = self._forward()
        return z.astype(np.float32)

    def encode_query(self, query_emb: np.ndarray) -> np.ndarray:
        """Project text-query embeddings into the document space."""
        q = np.asarray(query_emb, dtype=np.float64) @ self.params["W_in"]
        norms = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        return (q / norms).astype(np.float32)

    def relation_gates(self) -> dict[str, float]:
        """Learned per-relation gate values (excluded relations omitted)."""
        gates = _softplus(self.params["gates"])
        return {name: round(float(gates[r]), 4)
                for r, name in enumerate(self.relation_names)
                if self._rel_edges[r] is not None}

    # -------------------------------------------------------- loss + grads
    def _sample_negatives(self, positives: np.ndarray,
                          forbidden: set[tuple[int, int]],
                          rng: np.random.RandomState) -> np.ndarray:
        n_neg = len(positives) * self.config.neg_per_pos
        negs = np.empty((n_neg, 2), dtype=int)
        filled = 0
        attempts = 0
        while filled < n_neg and attempts < n_neg * 50 + 100:
            batch = rng.randint(0, self.n_docs, size=(n_neg - filled, 2))
            attempts += len(batch)
            for a, b in batch:
                if a == b or (min(a, b), max(a, b)) in forbidden:
                    continue
                negs[filled] = (a, b)
                filled += 1
                if filled >= n_neg:
                    break
        return negs[:filled]

    def loss_and_grads(self, positives: np.ndarray,
                       forbidden: set[tuple[int, int]],
                       rng: np.random.RandomState,
                       query_features: np.ndarray | None = None,
                       negatives: np.ndarray | None = None,
                       anchor_negatives: np.ndarray | None = None,
                       ) -> tuple[float, dict[str, np.ndarray]]:
        """Full-batch BCE link-prediction loss and analytic gradients.

        ``negatives``/``anchor_negatives`` may be supplied to make the
        loss a deterministic function of the parameters (gradient checks).
        """
        cfg, p = self.config, self.params
        z, cache = self._forward()
        scale = float(np.exp(p["log_scale"][0]))
        bias = float(p["bias"][0])

        if negatives is None:
            negatives = self._sample_negatives(positives, forbidden, rng)
        pairs = np.vstack([positives, negatives])
        labels = np.concatenate([np.ones(len(positives)),
                                 -np.ones(len(negatives))])
        cos = np.sum(z[pairs[:, 0]] * z[pairs[:, 1]], axis=1)
        scores = scale * cos + bias
        loss = float(np.mean(np.logaddexp(0.0, -labels * scores)))
        dscores = _sigmoid(-labels * scores) * (-labels) / len(pairs)

        dz = np.zeros_like(z)
        np.add.at(dz, pairs[:, 0], (dscores * scale)[:, None] * z[pairs[:, 1]])
        np.add.at(dz, pairs[:, 1], (dscores * scale)[:, None] * z[pairs[:, 0]])
        grads: dict[str, np.ndarray] = {
            "log_scale": np.array([np.sum(dscores * (scores - bias))]),
            "bias": np.array([np.sum(dscores)]),
        }

        # Optional query-anchor loss: query projection should land on its
        # own document, not on a random unrelated one.
        dq_raw = None
        if cfg.anchor_weight > 0 and query_features is not None:
            qf = np.asarray(query_features, dtype=np.float64)
            q_raw = qf @ p["W_in"]
            q_norms = np.maximum(
                np.linalg.norm(q_raw, axis=1, keepdims=True), 1e-12)
            q = q_raw / q_norms
            if anchor_negatives is None:
                anchor_negatives = np.empty(self.n_docs, dtype=int)
                for i in range(self.n_docs):
                    for _ in range(100):
                        j = int(rng.randint(0, self.n_docs))
                        if j != i and (min(i, j), max(i, j)) not in forbidden:
                            break
                    anchor_negatives[i] = j
            anchor_negatives = np.asarray(anchor_negatives, dtype=int)
            n_anchor = min(len(anchor_negatives), self.n_docs)
            anchor_negatives = anchor_negatives[:n_anchor]
            owners = np.arange(n_anchor)
            a_pairs = np.vstack([
                np.stack([owners, owners], axis=1),
                np.stack([owners, anchor_negatives], axis=1)])
            a_labels = np.concatenate([np.ones(n_anchor),
                                       -np.ones(n_anchor)])
            a_cos = np.sum(q[a_pairs[:, 0]] * z[a_pairs[:, 1]], axis=1)
            a_scores = scale * a_cos + bias
            loss += cfg.anchor_weight * float(
                np.mean(np.logaddexp(0.0, -a_labels * a_scores)))
            da = (cfg.anchor_weight * _sigmoid(-a_labels * a_scores)
                  * (-a_labels) / len(a_pairs))
            dq = np.zeros_like(q)
            np.add.at(dq, a_pairs[:, 0],
                      (da * scale)[:, None] * z[a_pairs[:, 1]])
            np.add.at(dz, a_pairs[:, 1],
                      (da * scale)[:, None] * q[a_pairs[:, 0]])
            grads["log_scale"] += np.array(
                [np.sum(da * (a_scores - bias))])
            grads["bias"] += np.array([np.sum(da)])
            dq_raw = (dq - q * np.sum(dq * q, axis=1, keepdims=True)) / q_norms

        # Backprop through document normalisation.
        raw, norms = cache["raw"], cache["norms"]
        draw = (dz - z * np.sum(dz * z, axis=1, keepdims=True)) / norms
        dhidden = np.zeros_like(cache["h0"])
        dhidden[:self.n_docs] = draw
        dh0 = np.zeros_like(cache["h0"])
        dgates_raw = np.zeros(len(self.relation_names))
        gates = cache["gates"]
        for layer in reversed(range(cfg.layers)):
            lc = cache["layers"][layer]
            dh0 += cfg.teleport * dhidden
            dact = (1.0 - cfg.teleport) * dhidden
            dpre = dact * (1.0 - lc["act"] ** 2)
            grads[f"W_{layer}"] = lc["messages"].T @ dpre
            dmessages = dpre @ p[f"W_{layer}"].T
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
        dh0 += dhidden  # gradient into H0 as the first layer's input
        dgates_raw *= _sigmoid(p["gates"])  # softplus derivative
        grads["gates"] = dgates_raw
        grads["doc_emb"] = dh0[:self.n_docs].copy()
        grads["W_in"] = self.X.T @ dh0
        if dq_raw is not None:
            grads["W_in"] += np.asarray(query_features,
                                         dtype=np.float64).T @ dq_raw

        # Weight decay on matrices/embeddings only.
        wd = cfg.weight_decay
        if wd:
            for name in ["W_in", "doc_emb"] + [f"W_{i}"
                                               for i in range(cfg.layers)]:
                loss += wd * float(np.sum(p[name] ** 2))
                grads[name] += 2.0 * wd * p[name]
        return loss, grads

    def _link_auc(self, positives: np.ndarray,
                  forbidden: set[tuple[int, int]],
                  rng: np.random.RandomState) -> float:
        z, _ = self._forward()
        negatives = self._sample_negatives(positives, forbidden, rng)
        if len(positives) == 0 or len(negatives) == 0:
            return 0.5
        pos = np.sum(z[positives[:, 0]] * z[positives[:, 1]], axis=1)
        neg = np.sum(z[negatives[:, 0]] * z[negatives[:, 1]], axis=1)
        wins = float(np.sum(pos[:, None] > neg[None, :])
                     + 0.5 * np.sum(pos[:, None] == neg[None, :]))
        return wins / (len(pos) * len(neg))

    # ----------------------------------------------------------------- fit
    def fit(self, train_pairs: list[tuple[int, int]],
            forbidden_pairs: list[tuple[int, int]] | None = None,
            query_features: np.ndarray | None = None,
            log=None) -> list[dict]:
        """Train on known fact edges; judged pairs stay untouched.

        ``forbidden_pairs`` (held-out judged links) are excluded from
        negative sampling so the model is never taught they are non-links.
        Early stopping watches link AUC on a validation slice of the
        *training* pairs and restores the best parameters seen.
        """
        cfg = self.config
        rng = np.random.RandomState(cfg.seed)
        positives = np.array(sorted({(min(a, b), max(a, b))
                                     for a, b in train_pairs
                                     if a != b}), dtype=int)
        if len(positives) == 0:
            raise ValueError("no training fact pairs for GNN link prediction")
        forbidden = {(min(a, b), max(a, b)) for a, b in
                     list(train_pairs) + list(forbidden_pairs or [])}

        order = rng.permutation(len(positives))
        n_val = int(round(len(positives) * cfg.val_fraction))
        n_val = min(max(n_val, 1), len(positives) - 1) if len(positives) > 4 else 0
        val_pairs = positives[order[:n_val]] if n_val else positives[:0]
        fit_pairs = positives[order[n_val:]] if n_val else positives

        adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        best_auc, best_params, stale = -1.0, None, 0
        self.history = []
        for epoch in range(1, cfg.epochs + 1):
            loss, grads = self.loss_and_grads(
                fit_pairs, forbidden, rng, query_features=query_features)
            for name, param in self.params.items():
                grad = grads[name]
                adam_m[name] = 0.9 * adam_m[name] + 0.1 * grad
                adam_v[name] = 0.999 * adam_v[name] + 0.001 * grad ** 2
                m_hat = adam_m[name] / (1.0 - 0.9 ** epoch)
                v_hat = adam_v[name] / (1.0 - 0.999 ** epoch)
                param -= cfg.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            if epoch == 1 or epoch % 20 == 0 or epoch == cfg.epochs:
                auc = (self._link_auc(val_pairs, forbidden, rng)
                       if n_val else float("nan"))
                record = {"epoch": epoch, "loss": round(loss, 4),
                          "val_link_auc": round(auc, 4) if n_val else None}
                self.history.append(record)
                if log:
                    log(f"gnn epoch {epoch} loss={loss:.4f} "
                        f"val_link_auc={record['val_link_auc']}")
                if n_val:
                    if auc > best_auc:
                        best_auc, stale = auc, 0
                        best_params = copy.deepcopy(self.params)
                    else:
                        stale += 20
                        if stale >= cfg.patience:
                            break
        if best_params is not None:
            self.params = best_params
        return self.history
