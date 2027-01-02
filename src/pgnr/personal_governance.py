"""Governance audit and entity merging (split from personal.py)."""

from __future__ import annotations

import json
import logging
from typing import Any

from collections.abc import Callable
from pathlib import Path

import numpy as np

from .corpus import Document
from .ingest_feedback import cluster_entities
from .pipeline import GraphRetriever, SearchConfig, tokenise
from .trust import doc_trust, trust_for_source
from .personal_storage import _AFFINITY_CAP, _locked, _read_locked
from .personal_ingest import _source_fingerprint

logger = logging.getLogger(__name__)


class GovernanceMixin:
    """Mixin for PersonalBrain; see personal.py facade."""

    # Instance attributes / sibling-mixin methods (see personal.py).
    state: dict[str, Any]
    documents: list[Document]
    retriever: GraphRetriever
    sources: list[str]
    skeleton: bool
    state_dir: Path
    _retriever_fingerprint: str
    _doc_ids_hash: str
    dedupe_report: dict[str, Any]
    save: Callable[[], Path]
    _audit: Callable[..., None]
    _canonical_entity: Callable[[str], str]
    _save_retriever_cache: Callable[..., None]

    # ------------------------------------------------------- governance / QC
    @_read_locked
    def audit(self) -> dict[str, Any]:
        """Memory governance audit: duplicates, conflicts, stale beliefs.

        Learned the hard way in production agent memory: the problem is
        rarely forgetting, it is stale and contradictory beliefs occupying
        the top ranks.  This reports them; it never deletes silently.
        """
        facts = self.state["facts"]
        active = [f for f in facts if not f.get("superseded_by")]
        duplicates, conflicts = [], []
        for i, a in enumerate(active):
            for b in active[i + 1:]:
                words_a, words_b = set(tokenise(a["text"])), set(tokenise(b["text"]))
                overlap = len(words_a & words_b) / max(len(words_a | words_b), 1)
                if a["kind"] == b["kind"] and overlap > 0.8:
                    duplicates.append([a["text"], b["text"]])
                elif a["kind"] == b["kind"] and overlap > 0.45:
                    conflicts.append({"kind": a["kind"], "a": a["text"], "b": b["text"],
                                      "note": "similar topic, different wording — "
                                              "ask the person which is current"})
        stale = [f for f in facts if f["evidence"] == 1 and f["confidence"] < 0.6]
        strong_affinities = {k: round(v, 3) for k, v in
                             self.state["category_affinity"].items()
                             if abs(v) >= 0.75 * _AFFINITY_CAP}
        return {"facts": len(facts), "duplicates": duplicates,
                "possible_conflicts": conflicts, "low_confidence_facts": stale,
                "superseded_facts": [f for f in facts if f.get("superseded_by")],
                "low_trust_facts": [f for f in facts
                                    if f.get("trust", trust_for_source(
                                        f.get("source"))) < 0.5],
                "risk_flagged_facts": [f for f in facts if f.get("risk")],
                "risk_flagged_documents": [
                    {"doc_id": d.doc_id, "trust": doc_trust(d),
                     "risk_flags": list(getattr(d, "risk_flags", ()))}
                    for d in self.documents if getattr(d, "risk", 0.0)],
                "very_strong_affinities": strong_affinities,
                "feedback_events": len(self.state["feedback"]),
                "advice": "Resolve conflicts with the person; forget() stale "
                          "facts; strong affinities are normal after much "
                          "feedback but check they still match current goals."}

    # ------------------------------------------------------- entity merging
    def _entity_frequencies(self) -> dict[str, int]:
        if not self.retriever.entity_names:
            return {}
        df = np.asarray(self.retriever.doc_entity.sum(axis=0)).ravel()
        return {name: int(df[j]) for j, name in enumerate(self.retriever.entity_names)}

    @_locked
    def merge_entities(self, *, names: list[str] | None = None) -> dict[str, Any]:
        """Cluster entity aliases and store the merge map in state.

        Aliases (case/separator variants, zh-en table pairs, edit
        distance <= 1 at length >= 4 — see ``cluster_entities``) fold
        into one canonical entity: affinity learning and ranking then
        treat them as the same concept.  The map lives in
        ``state["entity_merges"]`` and every fold records a backup, so
        ``unmerge`` can undo it exactly.  Nothing is merged silently on
        ingest; this is an explicit, auditable operation.
        """
        if names is None:
            names = (list(self.retriever.entity_names)
                     + list(getattr(self.retriever, "person_names", [])))
        clusters = cluster_entities(names, self._entity_frequencies())
        merges = self.state.setdefault("entity_merges", {})
        backup = self.state.setdefault("entity_merge_backup", {})
        affinity = self.state["entity_affinity"]
        new: dict[str, str] = {}
        for canonical, members in clusters.items():
            for alias in members:
                if alias == canonical or alias in merges:
                    continue  # never overwrite an existing merge/backup
                folded = affinity.pop(alias, 0.0)
                backup[alias] = {"canonical": canonical,
                                 "alias_affinity": folded,
                                 "canonical_before": affinity.get(canonical, 0.0)}
                if folded:
                    affinity[canonical] = float(max(
                        -_AFFINITY_CAP,
                        min(_AFFINITY_CAP, affinity.get(canonical, 0.0) + folded)))
                merges[alias] = canonical
                new[alias] = canonical
        self._audit("merge_entities", f"{len(new)} aliases merged")
        self.save()
        if new:
            self._rebuild_retriever()
        return {"clusters": clusters, "new_merges": new,
                "active_merges": dict(merges)}

    @_locked
    def unmerge(self, target: str | None = None) -> dict[str, Any]:
        """Undo entity merges: one alias, one canonical, or all (None).

        Restores the alias's pre-merge affinity and subtracts exactly
        what was folded into the canonical entity.
        """
        merges = self.state.setdefault("entity_merges", {})
        backup = self.state.setdefault("entity_merge_backup", {})
        affinity = self.state["entity_affinity"]
        if target is None:
            aliases = list(merges)
        elif target in merges:
            aliases = [target]
        else:
            aliases = [a for a, c in merges.items() if c == target]
            if not aliases:
                raise ValueError(f"no entity merge for: {target}")
        removed: dict[str, str] = {}
        for alias in aliases:
            canonical = merges.pop(alias)
            removed[alias] = canonical
            saved = backup.pop(alias, {})
            folded = saved.get("alias_affinity", 0.0)
            if folded:
                affinity[alias] = float(max(-_AFFINITY_CAP,
                                            min(_AFFINITY_CAP, folded)))
                remaining = affinity.get(canonical, 0.0) - folded
                if abs(remaining) < 1e-9:
                    affinity.pop(canonical, None)
                else:
                    affinity[canonical] = float(max(
                        -_AFFINITY_CAP, min(_AFFINITY_CAP, remaining)))
        self._audit("unmerge_entities", f"{len(removed)} aliases unmerged")
        self.save()
        if removed:
            self._rebuild_retriever()
        return {"removed_merges": removed,
                "active_merges": dict(merges)}

    @_read_locked
    def graph_health(self) -> dict[str, Any]:
        """Graph quality report: isolation, ambiguity, near-duplicates.

        - ``isolated_document_rate``: documents with no doc-doc edge
          (fact/similar/temporal) — propagation can only reach them by
          text, never through the graph.
        - ``ambiguous_entity_count``: entities sitting in a multi-member
          alias cluster (case/zh-en/edit-distance variants) — the graph
          currently treats one concept as several nodes.  Run
          ``merge_entities()`` to fold them; ``active_merges`` shows how
          many already are folded.
        - ``near_duplicate_rate``: near-duplicates removed at ingest /
          input documents (from the dedupe report; ``None`` in skeleton
          mode, where dedupe is deferred to the full ingest).
        """
        nd = self.retriever.nd
        degree = np.zeros(nd, dtype=int)
        src, dst = self.retriever.edge_src, self.retriever.edge_dst
        if len(src):
            mask = (src < nd) & (dst < nd) & (src != dst)
            pairs = {(min(int(a), int(b)), max(int(a), int(b)))
                     for a, b in zip(src[mask], dst[mask])}
            for a, b in pairs:
                degree[a] += 1
                degree[b] += 1
        isolated = [self.documents[i].doc_id for i in range(nd) if degree[i] == 0]
        names = (list(self.retriever.entity_names)
                 + list(getattr(self.retriever, "person_names", [])))
        clusters = cluster_entities(names, self._entity_frequencies())
        ambiguous = sum(len(members) for members in clusters.values())
        report = self.dedupe_report or {}
        total_in = report.get("input", 0)
        if self.skeleton or not total_in:
            near_rate = duplicate_rate = None
        else:
            near_rate = round(report.get("near_duplicates_removed", 0) / total_in, 4)
            duplicate_rate = round(
                (report.get("exact_duplicates_removed", 0)
                 + report.get("near_duplicates_removed", 0)) / total_in, 4)
        return {
            "ingest_mode": "skeleton" if self.skeleton else "full",
            "documents": nd,
            "entities": len(names),
            "isolated_documents": len(isolated),
            "isolated_document_rate": round(len(isolated) / nd, 4) if nd else 0.0,
            "isolated_doc_ids_sample": isolated[:20],
            "ambiguous_entity_count": ambiguous,
            "ambiguous_clusters": len(clusters),
            "ambiguous_clusters_sample": dict(list(clusters.items())[:10]),
            "active_merges": len(self.state.get("entity_merges", {})),
            "near_duplicate_rate": near_rate,
            "duplicate_rate": duplicate_rate,
            "dedupe": report,
        }

    def _rebuild_retriever(self) -> None:
        """Rebuild the graph in memory (merges/forget changed it) and
        refresh the cache fingerprint so stale caches are not served."""
        merges = dict(self.state.get("entity_merges", {}) or {})
        self._retriever_fingerprint = (
            _source_fingerprint(self.sources)
            + ("|skeleton" if self.skeleton else "|full")
            + "|merges=" + json.dumps(merges, sort_keys=True))
        self.retriever = GraphRetriever(
            self.documents, SearchConfig(entity_merges=merges),
            cache_dir=self.state_dir / "cache")
        self._save_retriever_cache()
