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
    hidden_dim: int = 128
    layers: int = 3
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
    patience: int = 60  # epochs without val-AUC improvement
    use_doc_emb: bool = True       # ablation switch for trainable doc emb
    category_weight: float = 0.3   # multi-task head 2: category prediction
    feedback_weight: float = 1.0   # multi-task head 3: feedback prediction
    max_edges_per_relation: int = 0  # >0: deterministic edge sampling cap
    lr_schedule: str = "cosine"    # cosine decay to min_lr_ratio * lr
    min_lr_ratio: float = 0.1
    focal_gamma: float = 1.0  # AML-style hard-example focus (link loss)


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
                 config: GNNConfig | None = None,
                 doc_labels: np.ndarray | None = None):
        self.config = config or GNNConfig()
        cfg = self.config
        self.X = np.asarray(node_features, dtype=np.float64)
        self.n_nodes, self.d_in = self.X.shape
        self.n_docs = int(n_docs)
        self.relation_names = list(relation_names)
        self.doc_labels = (None if doc_labels is None
                           else np.asarray(doc_labels, dtype=int))
        self.n_categories = (int(self.doc_labels.max()) + 1
                             if self.doc_labels is not None
                             and len(self.doc_labels) else 0)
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
            cap = cfg.max_edges_per_relation
            if cap and len(src) > cap:  # large-corpus edge sampling
                keep = np.sort(rng.choice(len(src), cap, replace=False))
                src, dst = src[keep], dst[keep]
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
        # Multi-task heads: category prediction + feedback prediction,
        # plus query-conditioned relation attention.
        self.params["W_cat"] = rng.randn(h, max(self.n_categories, 1)) * 0.01
        self.params["W_fb"] = np.zeros(h)
        self.params["b_fb"] = np.zeros(1)
        self.params["W_att"] = np.zeros((h, len(self.relation_names)))
        self.params["b_att"] = np.zeros(len(self.relation_names))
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
    def _forward(self, gate_scale: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Return (normalised doc embeddings, cache for backprop)."""
        cfg, p = self.config, self.params
        h0 = self.X @ p["W_in"]
        if cfg.use_doc_emb:
            h0[:self.n_docs] += p["doc_emb"]
        gates = self._normalised_gates()
        if gate_scale is not None:
            gates = gates * np.asarray(gate_scale, dtype=np.float64)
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
        cache = {"h0": h0, "gates": gates, "hidden": hidden, "layers": layer_caches,
                 "raw": raw, "norms": norms, "z": z}
        return z, cache

    def encode_docs(self) -> np.ndarray:
        """L2-normalised document embeddings from the trained encoder."""
        z, _ = self._forward()
        return z.astype(np.float32)

    def _normalised_gates(self) -> np.ndarray:
        """Relation gates normalised: active gates sum to n_active.

        Softmax over active relations (scaled by count so the message
        magnitude is unchanged) prevents one relation's gate from
        exploding and drowning the rest — gates compete for a fixed
        budget, which is what makes them interpretable.
        """
        raw = self.params["gates"]
        active = np.array([e is not None for e in self._rel_edges])
        gates = np.zeros(len(raw))
        if active.any():
            shifted = raw[active] - raw[active].max()
            exp = np.exp(shifted)
            gates[active] = active.sum() * exp / exp.sum()
        return gates

    def encode_nodes(self) -> np.ndarray:
        """L2-normalised embeddings for *all* nodes (docs/entities/persons)."""
        _, cache = self._forward()
        hidden = cache["h0"] if False else None
        # Recompute final hidden via doc path cache: raw is doc slice of
        # final hidden; store full hidden in cache instead.
        full = cache["hidden"]
        norms = np.maximum(np.linalg.norm(full, axis=1, keepdims=True), 1e-12)
        return (full / norms).astype(np.float32)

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

    def attention_weights(self, query_emb: np.ndarray) -> np.ndarray:
        """Query-conditioned relation attention: (n_queries, n_relations)."""
        q = np.asarray(query_emb, dtype=np.float64) @ self.params["W_in"]
        logits = q @ self.params["W_att"] + self.params["b_att"]
        active = np.array([e is not None for e in self._rel_edges])
        logits[:, ~active] = -1e9
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def encode_query(self, query_emb: np.ndarray) -> np.ndarray:
        """Project text-query embeddings into the document space."""
        q = np.asarray(query_emb, dtype=np.float64) @ self.params["W_in"]
        norms = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        return (q / norms).astype(np.float32)

    def relation_gates(self) -> dict[str, float]:
        """Learned per-relation gate values (excluded relations omitted)."""
        gates = self._normalised_gates()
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
                       anchor_indices: np.ndarray | None = None,
                       feedback_query: np.ndarray | None = None,
                       feedback_pos: list[int] | None = None,
                       feedback_neg: list[int] | None = None,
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
        positives = np.asarray(positives, dtype=int).reshape(-1, 2)
        if len(positives) == 0 and negatives is None:
            negatives = np.empty((0, 2), dtype=int)
        pairs = (np.vstack([positives, negatives]) if len(positives) or len(negatives)
                 else np.empty((0, 2), dtype=int))
        labels = np.concatenate([np.ones(len(positives)),
                                 -np.ones(len(negatives))])
        cos = np.sum(z[pairs[:, 0]] * z[pairs[:, 1]], axis=1)
        scores = scale * cos + bias
        if len(pairs):
            # Focal loss (AML hard-example mining): easy links down-weighted.
            gamma = cfg.focal_gamma
            bce = np.logaddexp(0.0, -labels * scores)
            p_err = _sigmoid(-labels * scores)
            focal_w = p_err ** gamma
            loss = float(np.mean(focal_w * bce))
            # Exact derivative incl. focal weight's own derivative.
            dw = gamma * focal_w * (1.0 - p_err) * (-labels) if gamma else 0.0
            dscores = (dw * bce + focal_w * p_err * (-labels)) / len(pairs)
        else:
            loss, dscores = 0.0, np.empty(0)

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
            # Anchor loss trains on training-side documents only
            # (anchor_indices); held-out judged docs never anchor, so
            # their query text cannot leak into the encoder.  Using all
            # docs would be a transductive component.
            owners_all = (np.arange(self.n_docs) if anchor_indices is None
                          else np.asarray(anchor_indices, dtype=int))
            if anchor_negatives is None:
                anchor_negatives = np.empty(len(owners_all), dtype=int)
                for k, i in enumerate(owners_all):
                    j = int(i)
                    for _ in range(100):
                        j = int(rng.randint(0, self.n_docs))
                        if j != i and (min(i, j), max(i, j)) not in forbidden:
                            break
                    anchor_negatives[k] = j
            anchor_negatives = np.asarray(anchor_negatives, dtype=int)
            n_anchor = min(len(anchor_negatives), len(owners_all))
            anchor_negatives = anchor_negatives[:n_anchor]
            owners = owners_all[:n_anchor]
            a_pairs = np.vstack([
                np.stack([owners, owners], axis=1),
                np.stack([owners, anchor_negatives], axis=1)])
            a_labels = np.concatenate([np.ones(n_anchor),
                                       -np.ones(n_anchor)])
            a_cos = np.sum(q[a_pairs[:, 0]] * z[a_pairs[:, 1]], axis=1)
            # Feedback-prediction head: learned interaction term.
            a_inter = np.sum((q[a_pairs[:, 0]] * z[a_pairs[:, 1]])
                             * p["W_fb"][None, :], axis=1) + p["b_fb"][0]
            a_scores = scale * a_cos + a_inter + bias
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
                [np.sum(da * (a_scores - bias - a_inter))])
            grads["bias"] += np.array([np.sum(da)])
            grads["W_fb"] = np.sum(
                da[:, None] * q[a_pairs[:, 0]] * z[a_pairs[:, 1]], axis=0)
            grads["b_fb"] = np.array([np.sum(da)])
            np.add.at(dq, a_pairs[:, 0],
                      da[:, None] * p["W_fb"][None, :] * z[a_pairs[:, 1]])
            np.add.at(dz, a_pairs[:, 1],
                      da[:, None] * p["W_fb"][None, :] * q[a_pairs[:, 0]])
            dq_raw = (dq - q * np.sum(dq * q, axis=1, keepdims=True)) / q_norms

        # Explicit feedback loss: query should land on used docs, away
        # from rejected docs (feedback-prediction head, same scoring).
        if feedback_query is not None and (feedback_pos or feedback_neg):
            fq_raw = np.asarray(feedback_query, dtype=np.float64) @ p["W_in"]
            fq_norm = max(np.linalg.norm(fq_raw), 1e-12)
            fq = fq_raw / fq_norm
            f_docs = list(feedback_pos or []) + list(feedback_neg or [])
            f_labels = np.array([1.0] * len(feedback_pos or [])
                                + [-1.0] * len(feedback_neg or []))
            f_cos = z[f_docs] @ fq
            f_inter = np.sum(z[f_docs] * fq[None, :] * p["W_fb"][None, :],
                             axis=1) + p["b_fb"][0]
            f_scores = scale * f_cos + f_inter + bias
            w_fb_loss = cfg.feedback_weight
            loss += w_fb_loss * float(
                np.mean(np.logaddexp(0.0, -f_labels * f_scores)))
            df = w_fb_loss * _sigmoid(-f_labels * f_scores) * (-f_labels) / len(f_docs)
            grads["log_scale"] = grads.get("log_scale", np.zeros(1)) + np.array(
                [np.sum(df * (f_scores - bias - f_inter))])
            grads["bias"] = grads.get("bias", np.zeros(1)) + np.array([np.sum(df)])
            grads["W_fb"] = grads.get("W_fb", np.zeros_like(p["W_fb"])) + np.sum(
                df[:, None] * fq[None, :] * z[f_docs], axis=0)
            grads["b_fb"] = grads.get("b_fb", np.zeros(1)) + np.array([np.sum(df)])
            np.add.at(dz, f_docs, df[:, None] * (
                scale * fq[None, :] + p["W_fb"][None, :] * fq[None, :]))
            dfq = np.sum(df[:, None] * (
                scale * z[f_docs] + p["W_fb"][None, :] * z[f_docs]), axis=0)
            dfq_raw = (dfq - fq * float(dfq @ fq)) / fq_norm
            grads["_feedback_W_in"] = np.outer(
                np.asarray(feedback_query, dtype=np.float64), dfq_raw)

        # Category-prediction head (multi-task): doc embedding -> label.
        grads.setdefault("W_cat", np.zeros_like(p["W_cat"]))
        if (cfg.category_weight > 0 and self.doc_labels is not None
                and self.n_categories > 1):
            cat_docs = (np.arange(self.n_docs) if anchor_indices is None
                        else np.asarray(anchor_indices, dtype=int))
            logits = z[cat_docs] @ p["W_cat"]
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
            labels_cat = self.doc_labels[cat_docs]
            loss += cfg.category_weight * float(
                -np.mean(np.log(np.maximum(
                    probs[np.arange(len(cat_docs)), labels_cat], 1e-12))))
            dlogits = probs.copy()
            dlogits[np.arange(len(cat_docs)), labels_cat] -= 1.0
            dlogits *= cfg.category_weight / len(cat_docs)
            grads["W_cat"] = z[cat_docs].T @ dlogits
            np.add.at(dz, cat_docs, dlogits @ p["W_cat"].T)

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
        # Normalised-gate Jacobian: g = A * softmax(raw_active).
        active = np.array([e is not None for e in self._rel_edges])
        grad_gates = np.zeros(len(p["gates"]))
        if active.any():
            g_act = gates[active]
            d_act = dgates_raw[active]
            grad_gates[active] = g_act * (
                d_act - float(d_act @ g_act) / active.sum())
        grads["gates"] = grad_gates
        grads["doc_emb"] = (dh0[:self.n_docs].copy() if cfg.use_doc_emb
                            else np.zeros_like(p["doc_emb"]))
        grads["W_in"] = self.X.T @ dh0
        if "_feedback_W_in" in grads:
            grads["W_in"] += grads.pop("_feedback_W_in")
        grads.setdefault("W_fb", np.zeros_like(p["W_fb"]))
        grads.setdefault("b_fb", np.zeros_like(p["b_fb"]))
        grads.setdefault("W_att", np.zeros_like(p["W_att"]))
        grads.setdefault("b_att", np.zeros_like(p["b_att"]))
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
            log=None,
            anchor_indices: list[int] | np.ndarray | None = None) -> list[dict]:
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
        anchor_idx = (None if anchor_indices is None
                      else np.asarray(anchor_indices, dtype=int))
        for epoch in range(1, cfg.epochs + 1):
            loss, grads = self.loss_and_grads(
                fit_pairs, forbidden, rng, query_features=query_features,
                anchor_indices=anchor_idx)
            # Cosine LR schedule to min_lr_ratio * lr.
            if cfg.lr_schedule == "cosine" and cfg.epochs > 1:
                frac = (epoch - 1) / (cfg.epochs - 1)
                lr_now = cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio)
                                   * 0.5 * (1 + math.cos(math.pi * frac)))
            else:
                lr_now = cfg.lr
            for name, param in self.params.items():
                grad = grads[name]
                adam_m[name] = 0.9 * adam_m[name] + 0.1 * grad
                adam_v[name] = 0.999 * adam_v[name] + 0.001 * grad ** 2
                m_hat = adam_m[name] / (1.0 - 0.9 ** epoch)
                v_hat = adam_v[name] / (1.0 - 0.999 ** epoch)
                param -= lr_now * m_hat / (np.sqrt(v_hat) + 1e-8)
            if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
                auc = (self._link_auc(val_pairs, forbidden, rng)
                       if n_val else float("nan"))
                z_now = self.encode_docs()
                sample = z_now[:min(300, self.n_docs)]
                mean_cos = float((sample @ sample.T).sum()
                                 / max(len(sample) * (len(sample) - 1), 1)
                                 - len(sample) / max(len(sample) * (len(sample) - 1), 1))
                record = {"epoch": epoch, "loss": round(loss, 4),
                          "lr": round(float(lr_now), 6),
                          "doc_mean_cos": round(mean_cos, 4),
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
                        stale += 10  # patience counted in epochs
                        if stale >= cfg.patience:
                            break
        if best_params is not None:
            self.params = best_params
        return self.history


    # ------------------------------------------- attention + feedback tune
    def fit_attention(self, query_features: np.ndarray,
                      anchor_indices: np.ndarray,
                      steps: int = 200, lr: float = 0.05) -> dict:
        """Train query-conditioned relation attention (W_att/b_att).

        Relation-specific doc embeddings are frozen; only the attention
        projection learns, on training-side anchor docs: the attended
        mixture should score the anchor doc above a random other doc.
        """
        rng = np.random.RandomState(self.config.seed + 7)
        rel_embs = self.relation_doc_embeddings()
        names = [n for n in self.relation_names if n in rel_embs]
        if not names or len(anchor_indices) == 0:
            return {"trained": False}
        rel_idx = [self.relation_names.index(n) for n in names]
        z_rel = np.stack([rel_embs[n] for n in names]).astype(np.float64)
        q = (np.asarray(query_features, dtype=np.float64)
             @ self.params["W_in"])
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        owners = np.asarray(anchor_indices, dtype=int)
        negs = np.array([rng.randint(0, self.n_docs) for _ in owners])
        scale = float(np.exp(self.params["log_scale"][0]))
        bias = float(self.params["bias"][0])
        m = {k: np.zeros_like(self.params[k]) for k in ("W_att", "b_att")}
        v = {k: np.zeros_like(self.params[k]) for k in ("W_att", "b_att")}
        loss = None
        for step in range(1, steps + 1):
            alpha_full = self.attention_weights(query_features)
            alpha = alpha_full[:, rel_idx]           # (n_anchor, R)
            cos_pos = np.stack([np.sum(q * z_rel[r][owners], axis=1)
                                for r in range(len(names))], axis=1)
            cos_neg = np.stack([np.sum(q * z_rel[r][negs], axis=1)
                                for r in range(len(names))], axis=1)
            s_pos = scale * np.sum(alpha * cos_pos, axis=1) + bias
            s_neg = scale * np.sum(alpha * cos_neg, axis=1) + bias
            scores = np.concatenate([s_pos, s_neg])
            labels = np.concatenate([np.ones(len(owners)),
                                     -np.ones(len(owners))])
            loss = float(np.mean(np.logaddexp(0.0, -labels * scores)))
            d = _sigmoid(-labels * scores) * (-labels) / len(scores)
            dalpha = scale * (d[:len(owners), None] * cos_pos
                              + d[len(owners):, None] * cos_neg)
            dlogits = alpha * (dalpha - np.sum(dalpha * alpha, axis=1,
                                               keepdims=True))
            q_raw = np.asarray(query_features, dtype=np.float64) @ self.params["W_in"]
            grads = {"W_att": np.zeros_like(self.params["W_att"]),
                     "b_att": np.zeros_like(self.params["b_att"])}
            grads["W_att"][:, rel_idx] = q_raw.T @ dlogits
            grads["b_att"][rel_idx] = dlogits.sum(axis=0)
            for k in ("W_att", "b_att"):
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                self.params[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (
                    np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        return {"trained": True, "loss": round(float(loss), 4),
                "relations": names}

    def finetune_feedback(self, query_feature: np.ndarray,
                          used: list[int], rejected: list[int],
                          steps: int = 25, lr: float = 0.005) -> dict:
        """Incremental GNN fine-tune from one learn() feedback event.

        Small Adam steps on the feedback-prediction loss only (link
        pairs empty): used docs pull toward the query, rejected push
        away, through the full encoder — not just affinity counters.
        """
        if not used and not rejected:
            return {"steps": 0}
        rng = np.random.RandomState(self.config.seed + 11)
        anchor_params = {k: v.copy() for k, v in self.params.items()}
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        first = last = None
        for step in range(1, steps + 1):
            loss, grads = self.loss_and_grads(
                np.empty((0, 2), dtype=int), set(), rng,
                feedback_query=np.asarray(query_feature, dtype=np.float64),
                feedback_pos=list(used), feedback_neg=list(rejected))
            if first is None:
                first = loss
            last = loss
            for name, param in self.params.items():
                if name in ("W_att", "b_att"):
                    continue
                grad = grads.get(name)
                if grad is None:
                    continue
                # L2 anchoring to pre-feedback params (anti-catastrophic
                # forgetting) + replay via anchor keeps old knowledge.
                grad = grad + 0.01 * (param - anchor_params[name])
                m[name] = 0.9 * m[name] + 0.1 * grad
                v[name] = 0.999 * v[name] + 0.001 * grad ** 2
                param -= lr * (m[name] / (1 - 0.9 ** step)) / (
                    np.sqrt(v[name] / (1 - 0.999 ** step)) + 1e-8)
        rolled_back = False
        if last is not None and first is not None and last > first:
            self.params = anchor_params  # rollback gate
            rolled_back = True
        return {"steps": steps, "loss_before": round(float(first), 4),
                "loss_after": round(float(last), 4),
                "rolled_back": rolled_back}
