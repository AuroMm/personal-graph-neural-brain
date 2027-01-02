"""Ranking: affinity boost, trust, MMR, explanation (split from personal.py)."""

from __future__ import annotations

import datetime as _dt
import logging
import math
from typing import Any

import numpy as np
from scipy import sparse as _sparse

from .corpus import Document
from .pipeline import GraphRetriever, tokenise
from .trust import doc_trust, is_seed_skill, is_skill_doc

from .personal_storage import _read_locked

logger = logging.getLogger(__name__)

def _parse_as_of(as_of: float | str) -> float:
    """Bi-temporal cutoff as epoch seconds.

    Naive ISO strings are read as UTC so results do not depend on the
    host timezone.  Shared by rank() and recommend_skills() — the two
    copies used to be free to drift apart.
    """
    if isinstance(as_of, str):
        parsed = _dt.datetime.fromisoformat(
            as_of.replace("Z", "+00:00").replace("z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_dt.timezone.utc)
        return parsed.timestamp()
    return float(as_of)


def _trust_factors(documents: list[Document],
                   include_seed_skills: bool) -> np.ndarray:
    """Per-document trust multiplier (seed skills isolated x0.25)."""
    return np.array([
        (0.35 + 0.65 * doc_trust(doc))
        * (0.25 if is_seed_skill(doc) and not include_seed_skills else 1.0)
        for doc in documents], dtype=np.float64)


def _apply_trust(scores: np.ndarray,
                 trust_factor: np.ndarray) -> np.ndarray:
    """Discount positive scores by trust; push negative scores further
    down — multiplying a negative by <1 would lift low-trust material
    above trusted material."""
    return np.where(scores > 0, scores * trust_factor,
                    scores / np.maximum(trust_factor, 0.1))


def _canonical_entity_name(merges: dict[str, str], name: str) -> str:
    seen: set[str] = set()
    while name in merges and name not in seen:  # chains + cycle guard
        seen.add(name)
        name = merges[name]
    return name


class RankingMixin:
    """Mixin for PersonalBrain; see personal.py facade."""

    # Instance attributes initialised by PersonalBrain.__init__.
    state: dict[str, Any]
    documents: list[Document]
    retriever: GraphRetriever
    model: dict[str, Any]
    _doc_index: dict[str, int]
    learning_rate: float
    include_seed_skills: bool
    _affinity_cache: dict[str, Any] | None
    _label_cache: Any
    _trust_cache: Any
    _neighbours_cache: Any

    def _canonical_entity_matrix(self) -> tuple[Any, list[str], np.ndarray]:
        """(binary doc x canonical-entity matrix, canonical names,
        1/sqrt(entity count) per doc), cached.

        Alias-merged entities share one column, so a document holding
        both alias and canonical counts the affinity ONCE.  The old
        code re-sliced CSR columns once per canonical entity on every
        rank() — O(nnz) per entity; this is one sparse build, cached
        until the retriever or the merge map changes, then each query
        is a single sparse matrix-vector product.
        """
        retriever = self.retriever
        merges = self.state.get("entity_merges", {}) or {}
        key = (tuple(sorted(merges.items())),
               tuple(retriever.entity_names))
        cache = getattr(self, "_affinity_cache", None)
        if (cache is not None and cache["key"] == key
                and cache["doc_entity"] is retriever.doc_entity):
            return cache["matrix"], cache["canonicals"], cache["inv_sqrt"]
        canonicals: list[str] = []
        column_of: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        for j, name in enumerate(retriever.entity_names):
            canonical = _canonical_entity_name(merges, name)
            if canonical not in column_of:
                column_of[canonical] = len(canonicals)
                canonicals.append(canonical)
            rows.append(j)
            cols.append(column_of[canonical])
        transform = _sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float64), (rows, cols)),
            shape=(len(retriever.entity_names), len(canonicals)))
        matrix = (retriever.doc_entity.astype(np.float64)
                  @ transform).tocsr()
        matrix.data = np.clip(matrix.data, 0.0, 1.0)  # presence, once
        counts = np.asarray(
            retriever.doc_entity.sum(axis=1), dtype=np.float64).ravel()
        counts = np.where(counts == 0, 1.0, counts)
        inv_sqrt = 1.0 / np.sqrt(counts)
        self._affinity_cache = {"key": key,
                                "doc_entity": retriever.doc_entity,
                                "matrix": matrix,
                                "canonicals": canonicals,
                                "inv_sqrt": inv_sqrt}
        return matrix, canonicals, inv_sqrt

    def _affinity_boost(self) -> np.ndarray:
        boost = np.zeros(self.retriever.nd, dtype=np.float64)
        for doc_id, value in self.state["doc_affinity"].items():
            idx = self._doc_index.get(doc_id)
            if idx is not None and math.isfinite(value):
                boost[idx] += value
        cat = self.state["category_affinity"]
        if cat:
            cache = getattr(self, "_label_cache", None)
            if cache is None or cache[0] is not self.documents:
                labels = sorted({d.label for d in self.documents})
                code_of = {label: i for i, label in enumerate(labels)}
                codes = np.array([code_of[d.label] for d in self.documents])
                cache = (self.documents, labels, codes)
                self._label_cache = cache
            _, labels, codes = cache
            cat_vec = np.array([cat.get(label, 0.0) for label in labels],
                               dtype=np.float64)
            if np.any(cat_vec):
                boost += cat_vec[codes] * 0.6
        ent = self.state["entity_affinity"]
        if ent and self.retriever.entity_names:
            matrix, canonicals, inv_sqrt = self._canonical_entity_matrix()
            ent_vec = np.array([ent.get(name, 0.0) for name in canonicals],
                               dtype=np.float64)
            if np.any(ent_vec):
                boost += (np.asarray(matrix @ ent_vec).ravel()
                          * inv_sqrt * 0.8)
        return boost

    def _trust_factor(self, include_seed_skills: bool) -> np.ndarray:
        """Cached trust factors: document trust is static per corpus."""
        cache: tuple[list[Document], dict[bool, np.ndarray]] | None = \
            getattr(self, "_trust_cache", None)
        if cache is None or cache[0] is not self.documents:
            cache = (self.documents, {})
            self._trust_cache = cache
        factors = cache[1].get(include_seed_skills)
        if factors is None:
            factors = _trust_factors(self.documents, include_seed_skills)
            cache[1][include_seed_skills] = factors
        return factors

    def _canonical_entity(self, name: str) -> str:
        return _canonical_entity_name(
            self.state.get("entity_merges", {}) or {}, name)

    @_read_locked
    def rank(self, query: str, *, top_k: int = 8,
             diversity: float = 0.15, explore: bool = False,
             include_seed_skills: bool | None = None,
             as_of: float | str | None = None) -> list[dict[str, Any]]:
        """Rank with learned personalisation applied, and explain each hit.

        ``explore=True`` reserves the last slot for one low-exposure
        document (never/rarely shown in a context pack, low affinity —
        typically new material) labelled ``exploration=True``, so feedback
        can discover value the current ranking would never surface.
        Default is OFF: ranking stays deterministic and purely
        relevance+affinity ordered unless the caller opts in, which keeps
        evaluation and smoke queries reproducible; agents that want the
        discovery loop turn it on explicitly.
        """
        if top_k <= 0 or not self.documents:
            return []
        scores, features = self.retriever.query_features(query, self.model)
        # Bi-temporal as_of: only documents known by then may rank.
        # Naive ISO strings are read as UTC; unknown mtime (<=0) counts
        # as future — unprovenanced time does not get the benefit.
        future = np.zeros(len(self.documents), dtype=bool)
        if as_of is not None:
            cutoff = _parse_as_of(as_of)
            future = np.array([not d.mtime or d.mtime <= 0
                               or d.mtime > cutoff
                               for d in self.documents], dtype=bool)
            scores = np.where(future, -1e18, scores)
            features = {k: np.where(future, 0.0, v)
                        for k, v in features.items()}
        weights = dict(self.model["weights"])
        for key, delta in self.state["weight_deltas"].items():
            if not isinstance(delta, (int, float)) or not math.isfinite(delta):
                continue  # a poisoned delta must not NaN the whole ranking
            base = weights.get(key, 0.0)
            # Learned deltas may tune a weight, never flip its sign.
            weights[key] = max(0.0, base + delta) if base >= 0 else base + delta
        adjusted = np.zeros(len(self.documents), dtype=np.float64)
        for key, values in features.items():
            values = np.asarray(values, dtype=np.float64)
            if len(values) == len(adjusted):
                adjusted = adjusted + weights.get(key, 0.0) * values
        boost = self._affinity_boost()
        # Scale affinities to the score range: one feedback step (0.15)
        # should move a document by ~10% of the top score, not ~1%.
        # Capped at 35% of top so feedback cannot drown relevance.
        # Scaling baseline over *visible* documents only: future docs
        # were zeroed above, and their 0.0 must not become the top
        # when every visible score is negative.
        visible = adjusted[~future] if future.any() else adjusted
        top = float(np.max(visible)) if len(visible) else 0.0
        if top > 0:
            boost = np.clip(
                boost * (0.10 * top / max(self.learning_rate, 1e-6)),
                -0.35 * top, 0.35 * top)
        else:
            boost = np.clip(boost, -0.35, 0.35)
        final = adjusted + boost
        # Trust-weighted propagation: low-trust material (external imports,
        # injection-flagged notes) still ranks, but its positive score is
        # discounted by source trust so it cannot out-propagate the owner's
        # own material on text match alone.  Seed skills are isolated the
        # same way (extra x0.25) unless explicitly included.
        if include_seed_skills is None:
            include_seed_skills = getattr(self, "include_seed_skills", False)
        trust_factor = self._trust_factor(include_seed_skills)
        if len(trust_factor) != len(final):
            raise RuntimeError("trust/documents misaligned: "
                               f"{len(trust_factor)} != {len(final)}")
        final = _apply_trust(final, trust_factor)
        if future.any():
            # Mask AFTER boost+trust: affinity can never resurrect a
            # document that did not exist yet at as_of.
            final = np.where(future, -np.inf, final)
        query_terms = set(tokenise(query))
        # Maximal-marginal-relevance reordering: a context brief full of
        # near-identical documents wastes the agent's attention.
        # Pool via argpartition (O(N), not a full argsort); redundancy
        # maintained incrementally — one pool-vs-chosen product per
        # pick instead of recomputing against every chosen document.
        finite_idx = np.flatnonzero(np.isfinite(final))
        pool_size = min(max(top_k * 4, top_k), len(finite_idx))
        if pool_size < len(finite_idx):
            part = np.argpartition(-final[finite_idx],
                                   pool_size - 1)[:pool_size]
            pool_idx = finite_idx[part]
        else:
            pool_idx = finite_idx
        pool_idx = pool_idx[np.argsort(-final[pool_idx], kind="stable")]
        pool = [int(i) for i in pool_idx]
        order: list[int] = []
        if pool:
            pool_final = final[pool_idx]
            exposure = self.state.get("doc_exposure", {})
            # Exposure penalty only in explore mode: default ranking
            # is deterministic across repeated calls/context packs.
            penalty = (np.array([
                0.02 * abs(final[i]) * min(
                    exposure.get(self.documents[i].doc_id, 0), 10) / 10
                for i in pool], dtype=np.float64)
                if explore else np.zeros(len(pool), dtype=np.float64))
            max_sim = np.zeros(len(pool), dtype=np.float64)
            alive = np.ones(len(pool), dtype=bool)
            pool_emb = self.retriever.doc_emb[pool_idx]
            while len(order) < top_k and alive.any():
                values = (pool_final
                          - diversity * np.maximum(0.0, max_sim)
                          * np.abs(pool_final) - penalty)
                values = np.where(alive, values, -np.inf)
                best_pos = int(np.argmax(values))
                if not np.isfinite(values[best_pos]):
                    break
                best_idx = pool[best_pos]
                order.append(best_idx)
                alive[best_pos] = False
                if diversity:
                    max_sim = np.maximum(
                        max_sim, pool_emb @ self.retriever.doc_emb[best_idx])
        exploration_idx: int | None = None
        if explore and top_k >= 2 and len(order) >= 2 and self.retriever.nd > top_k - 1:
            keep = order[:top_k - 1]
            chosen = set(keep)
            exposure = self.state.get("doc_exposure", {})
            affinity = self.state.get("doc_affinity", {})

            def low_exposure(i: int) -> bool:
                doc_id = self.documents[i].doc_id
                return (exposure.get(doc_id, 0) == 0
                        and affinity.get(doc_id, 0.0) <= 0.05)

            ranked = [int(i) for i in np.argsort(-final)
                      if int(i) not in chosen and np.isfinite(final[i])]
            top_final = float(final[order[0]]) if order else 0.0
            # Prefer a genuinely new face: outside the normal top-k,
            # low-exposure, and still plausibly relevant (>=20% of top).
            candidate = next(
                (i for i in ranked if i not in order and low_exposure(i)
                 and (top_final <= 0 or final[i] >= 0.2 * top_final)), None)
            if candidate is None:  # else any low-exposure remainder
                candidate = next((i for i in ranked if low_exposure(i)), None)
            if candidate is None and ranked:  # else least-exposed remainder
                candidate = min(ranked[:max(top_k * 4, top_k)],
                                key=lambda i: (exposure.get(
                                    self.documents[i].doc_id, 0),
                                    affinity.get(self.documents[i].doc_id, 0.0),
                                    -final[i]))
            if candidate is None and len(order) >= 2:
                # Corpus smaller than top_k: label the least-exposed
                # document beyond the head as the exploration slot.
                tail = [i for i in order[1:] if low_exposure(i)] or order[1:]
                candidate = min(tail, key=lambda i: (
                    exposure.get(self.documents[i].doc_id, 0), -final[i]))
                keep = [i for i in order if i != candidate][:top_k - 1]
            if candidate is not None:
                exploration_idx = int(candidate)
                order = keep + [exploration_idx]
        results = []
        for idx in order:
            doc = self.documents[int(idx)]
            contributions = sorted(
                ((k, float(weights.get(k, 0.0) * features[k][idx])) for k in features),
                key=lambda kv: -kv[1])[:3]
            reasons = [f"{k} signal" for k, v in contributions if v > 0]
            if boost[idx] > 0.02:
                reasons.append("you found similar material useful before")
            elif boost[idx] < -0.02:
                reasons.append("down-weighted from your past feedback")
            shared = [name for name in self._doc_entities(int(idx))
                      if name.lower() in query.lower()
                      or set(tokenise(name)) & query_terms][:4]
            if shared:
                reasons.append("shared concepts: " + ", ".join(shared))
            is_exploration = exploration_idx is not None and int(idx) == exploration_idx
            if is_exploration:
                reasons.append("exploration slot: low-exposure document, "
                               "shown so feedback can judge new material")
            trust = doc_trust(doc)
            if is_seed_skill(doc):
                reasons.append("seed skill (isolated namespace, not a "
                               "personal fact)")
            elif trust < 0.5:
                reasons.append(f"low-trust source (trust {trust:.2f}), "
                               "down-weighted")
            if getattr(doc, "risk", 0.0):
                reasons.append("injection-pattern risk flags: "
                               + ", ".join(getattr(doc, "risk_flags", ())))
            results.append({
                "doc_id": doc.doc_id, "title": doc.title, "label": doc.label,
                "score": round(float(final[idx]), 4),
                "base_score": round(float(scores[idx]), 4),
                "personal_boost": round(float(boost[idx]), 4),
                "exploration": is_exploration,
                "trust": round(trust, 4),
                "source": getattr(doc, "source", "owner_file"),
                "risk": getattr(doc, "risk", 0.0),
                "risk_flags": list(getattr(doc, "risk_flags", ())),
                "seed_skill": is_seed_skill(doc),
                "why": reasons,
                "path": self._explain_path(query, int(idx), shared, features),
            })
        return results

    def _explain_path(self, query: str, idx: int, shared_entities: list[str],
                      features: dict[str, Any]) -> dict[str, Any]:
        """Best-effort explanation of how the graph reached this document.

        Honest scope: this reconstructs a plausible route (direct text
        match, shared entity, or doc-doc edges from the strongest text
        hits) — it is an audit aid, not a causal trace of propagation.
        ``hops`` is None when no route within 3 doc-doc edges was found.
        """
        from .pipeline import RELATION_ORDER
        doc = self.documents[idx]
        via: list[str] = []
        hops: int | None = None
        if shared_entities:
            via.append("shared entity: " + ", ".join(shared_entities))
            hops = 1
        if features.get("bm25") is not None and features["bm25"][idx] > 0.5:
            via.append("direct text match (BM25)")
            hops = 0
        if hops is None:
            # BFS over doc-doc edges (fact/similar/temporal) from the
            # top-3 BM25 documents, at most 3 edges.
            retriever = self.retriever
            # Instance-level cache: hanging it on the retriever used to
            # pickle it into retriever.pkl and never invalidate it.
            cached = getattr(self, "_neighbours_cache", None)
            if cached is not None and cached[0] is retriever:
                neighbours = cached[1]
            else:
                neighbours = {}
                for a, b, t in zip(retriever.edge_src, retriever.edge_dst,
                                   retriever.edge_type):
                    if a < retriever.nd and b < retriever.nd:
                        neighbours.setdefault(int(a), []).append(
                            (int(b), RELATION_ORDER[int(t)]))
                self._neighbours_cache = (retriever, neighbours)
            bm25 = features.get("bm25")
            # No positive text match -> no seeds; never fabricate a route
            # from arbitrary documents 0/1/2.
            seeds = ([int(i) for i in np.argsort(-bm25)[:3] if bm25[i] > 0]
                     if bm25 is not None else [])
            frontier = {int(s): [self.documents[int(s)].doc_id] for s in seeds}
            seen = set(frontier)
            for depth in range(1, 4):
                nxt: dict[int, list[str]] = {}
                for node, route in frontier.items():
                    for nb, rel in neighbours.get(node, []):
                        if nb == idx:
                            via.append(f"{rel} edge from {route[-1]}")
                            hops = depth
                            frontier = {}
                            break
                        if nb not in seen:
                            seen.add(nb)
                            nxt[nb] = route + [self.documents[nb].doc_id]
                    if hops is not None:
                        break
                if hops is not None:
                    break
                frontier = nxt
                if not frontier:
                    break
        if hops is None:
            via.append("no short graph route found; ranked by text/vector "
                       "similarity or personal affinity")
        return {"hops": hops, "via": via, "entities": shared_entities,
                "category": doc.label,
                "note": "reconstructed route for audit, not a causal trace"}

    def _doc_entities(self, idx: int) -> list[str]:
        if not self.retriever.entity_names:
            return []
        row = self.retriever.doc_entity.getrow(idx)
        return [self.retriever.entity_names[j] for j in row.indices]

    @_read_locked
    def recommend_skills(self, query: str, *, top_k: int = 3,
                         as_of: float | str | None = None,
                         include_seed_skills: bool | None = None) -> list[dict[str, Any]]:
        """Skill routing through the GNN: task embedding vs skill nodes.

        Same trust discipline as rank(): low-trust/risky skills are
        discounted (never lifted on negative scores), seed skills stay
        isolated unless included, and as_of excludes future material."""
        retriever = self.retriever
        if include_seed_skills is None:
            include_seed_skills = getattr(self, "include_seed_skills", False)
        cutoff = _parse_as_of(as_of) if as_of is not None else None
        skill_idx = [i for i, d in enumerate(self.documents)
                     if (is_skill_doc(d) or is_seed_skill(d))
                     and (cutoff is None or (d.mtime and d.mtime > 0
                                             and d.mtime <= cutoff))]
        if not skill_idx or top_k <= 0:
            return []
        gnn = getattr(retriever, "gnn", None)
        gnn_doc_emb = getattr(retriever, "gnn_doc_emb", None)
        if gnn is not None and gnn_doc_emb is not None:
            q = gnn.encode_query(retriever._gnn_query_input(retriever._embed([query])))[0]
            scores = np.asarray(gnn_doc_emb[skill_idx] @ q, dtype=np.float64)
            basis = "gnn"
        else:  # cold-start fallback only
            scores = np.asarray(retriever.doc_emb[skill_idx] @ retriever._embed([query])[0],
                                dtype=np.float64)
            basis = "vector-fallback"
        trust_factor = self._trust_factor(include_seed_skills)[skill_idx]
        scores = _apply_trust(scores, trust_factor)
        if top_k < len(scores):
            part = np.argpartition(-scores, top_k - 1)[:top_k]
            order = part[np.argsort(-scores[part], kind="stable")]
        else:
            order = np.argsort(-scores, kind="stable")
        return [{"doc_id": self.documents[skill_idx[j]].doc_id,
                 "title": self.documents[skill_idx[j]].title,
                 "score": round(float(scores[j]), 4), "basis": basis,
                 "trust": round(doc_trust(self.documents[skill_idx[j]]), 4),
                 "risk": getattr(self.documents[skill_idx[j]], "risk", 0.0),
                 "seed_skill": is_seed_skill(self.documents[skill_idx[j]])}
                for j in order]

    # ---------------------------------------------------------------- learning
