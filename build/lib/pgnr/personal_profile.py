"""Profile, interview, consent and change tracking (split from personal.py)."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .corpus import Document
from .pipeline import GraphRetriever
from .intelligence import (export_graph_html, extract_decisions,
                           extract_explicit, extract_open_loops)
from .personal_storage import _locked, _now, _read_locked
from .personal_ingest import _iter_source_files, _normalise_sources

logger = logging.getLogger(__name__)


class ProfileMixin:
    """Mixin for PersonalBrain; see personal.py facade."""

    # Instance attributes / sibling-mixin methods (see personal.py).
    state: dict[str, Any]
    documents: list[Document]
    retriever: GraphRetriever
    sources: list[str]
    skeleton: bool
    dedupe_report: dict[str, Any]
    consent_warning: str | None
    save: Callable[[], Path]
    _audit: Callable[..., None]
    _canonical_entity: Callable[[str], str]
    remember: Callable[..., dict[str, Any]]

    # ----------------------------------------------------------------- profile
    @_read_locked
    def profile(self) -> dict[str, Any]:
        """What the brain currently believes about the person, and why."""
        stats = self.retriever.graph_stats
        label_counts = Counter(d.label for d in self.documents)
        entity_df = (np.asarray(self.retriever.doc_entity.sum(axis=0)).ravel()
                     if self.retriever.entity_names else np.array([]))
        top_entities = []
        if len(entity_df):
            order = np.argsort(-entity_df)[:15]
            top_entities = [{"entity": self.retriever.entity_names[j],
                             "documents": int(entity_df[j]),
                             "affinity": round(float(self.state["entity_affinity"].get(
                                 self._canonical_entity(
                                     self.retriever.entity_names[j]), 0.0)), 3)}
                            for j in order]
        inferred = []
        feedback_count = len(self.state["feedback"])
        for label, value in sorted(self.state["category_affinity"].items(),
                                   key=lambda kv: -kv[1]):
            if abs(value) >= 0.05:
                inferred.append({
                    "signal": f"{'drawn to' if value > 0 else 'avoiding'} {label} material",
                    "strength": round(float(value), 3), "basis": "inferred from feedback",
                    "feedback_events": feedback_count})
        facts_by_kind: dict[str, list[dict]] = {}
        for fact in self.state["facts"]:
            facts_by_kind.setdefault(fact["kind"], []).append(fact)
        maturity = self._maturity()
        return {
            "maturity": maturity,
            "ingest_mode": "skeleton" if self.skeleton else "full",
            "corpus": {"documents": stats["documents"], "graph_nodes": stats["nodes"],
                       "graph_edges": stats["edges"], "categories": dict(label_counts),
                       "sources": self.sources},
            "explicit_memory": facts_by_kind,
            "inferred_preferences": inferred,
            "top_concepts": top_entities,
            "recent_topics": [t for t, _ in Counter(self.state["topic_counts"]).most_common(12)],
            "interactions_learned_from": self.state["interactions"],
            "weight_deltas": {k: round(v, 3) for k, v in self.state["weight_deltas"].items()
                              if abs(v) > 0.01},
            "open_loops": extract_open_loops(self.documents),
            "recorded_decisions": extract_decisions(self.documents),
            "dedupe": self.dedupe_report,
            "consent": self.state.get("consent"),
        }

    def _maturity(self) -> dict[str, Any]:
        """Coverage score: how much material + feedback the brain has absorbed.

        This measures exposure, not understanding or consciousness.  It exists
        so users can see the brain filling up and know what would help next.
        """
        docs = self.retriever.nd
        links = int(self.retriever.graph_stats["fact_pairs_total"])  # type: ignore[arg-type]
        feedback = int(self.state["interactions"])
        facts = len(self.state["facts"])
        parts = {
            "corpus_breadth": min(35.0, 35.0 * math.log1p(docs) / math.log1p(1000)),
            "cross_references": min(20.0, 20.0 * math.log1p(links) / math.log1p(500)),
            "feedback": min(30.0, 30.0 * math.log1p(feedback) / math.log1p(200)),
            "explicit_memory": min(15.0, 15.0 * math.log1p(facts) / math.log1p(30)),
        }
        score = round(sum(parts.values()), 1)
        stage = ("just met" if score < 20 else "getting acquainted" if score < 45
                 else "knows your material" if score < 70 else "knows how you work")
        hints = []
        if parts["corpus_breadth"] < 20:
            hints.append("add more of the agent's notes/skills/memory as sources")
        if parts["cross_references"] < 10:
            hints.append("cross-reference notes by file name so the graph can travel")
        if parts["feedback"] < 15:
            hints.append("send used/rejected feedback after tasks — this is where personalisation comes from")
        if parts["explicit_memory"] < 8:
            hints.append("remember() a few preferences, goals and constraints explicitly")
        return {"score": score, "stage": stage,
                "parts": {k: round(v, 1) for k, v in parts.items()}, "next_steps": hints}

    INTERVIEW = [
        ("preference", "你希望我怎么回答？（简短/详细、证据先行/结论先行）"),
        ("goal", "你现在最重要的目标是什么？"),
        ("constraint", "有什么绝对不能做的事或硬约束？"),
        ("style", "你喜欢什么工作节奏？（快节奏推进/慢慢打磨）"),
        ("fact", "我应该先了解你的什么背景？"),
    ]

    @_read_locked
    def interview_questions(self) -> list[dict[str, Any]]:
        """Cold-start interview: five questions, day-one understanding."""
        answered = {f["kind"] for f in self.state["facts"]
                    if f.get("source") == "interview"}
        return [{"kind": kind, "question": q, "answered": kind in answered}
                for kind, q in self.INTERVIEW]

    @_locked
    def record_interview(self, answers: dict[str, str]) -> list[dict[str, Any]]:
        stored = []
        for kind, _ in self.INTERVIEW:
            text = (answers.get(kind) or "").strip()
            if text:
                stored.append(self.remember(text, kind=kind, confidence=0.95,
                                            source="interview"))
        self._audit("interview", f"{len(stored)} answers")
        self.save()
        return stored

    @_locked
    def learn_from_message(self, text: str) -> list[dict[str, Any]]:
        """Extract and store explicit preferences from a person's message.

        Conservative rule-based extraction (Chinese + English); every stored
        item is labelled source="extracted" so the person can audit or
        forget it.  Returns what was stored.
        """
        stored = []
        for item in extract_explicit(text):
            stored.append(self.remember(item["text"], kind=item["kind"],
                                        confidence=item["confidence"],
                                        source=item["source"]))
        return stored

    @_locked
    def record_consent(self, sources: list[str], *, note: str = "") -> dict[str, Any]:
        consent = {"ts": _now(),
                   "sources": [str(q) for q in _normalise_sources(sources)],
                   "note": note}
        self.state["consent"] = consent
        self._audit("consent", ", ".join(sources))
        self.save()
        return consent

    def _source_manifest(self) -> dict[str, dict[str, Any]]:
        """Stat-only manifest over exactly the files ingest would read
        (same walker/skip rules; no content reads, no .git/node_modules)."""
        manifest = {}
        for source in self.sources:
            for file in _iter_source_files(Path(source)):
                try:
                    st = file.stat()
                except OSError as exc:
                    logger.debug("manifest stat %s failed: %s", file, exc)
                    continue
                manifest[str(file)] = {"mtime_ns": st.st_mtime_ns,
                                       "size": st.st_size,
                                       "mtime": st.st_mtime}
        return manifest

    @_read_locked
    def check_changes(self) -> dict[str, Any]:
        """Incremental awareness: what changed in the sources since last time."""
        current = self._source_manifest()
        previous = self.state.get("manifest", {})
        added = sorted(set(current) - set(previous))
        deleted = sorted(set(previous) - set(current))
        def _changed(k: str) -> bool:
            cur, prev = current[k], previous[k]
            if "hash" in cur and "hash" in prev:
                return cur["hash"] != prev["hash"]
            return (cur.get("mtime_ns"), cur.get("size")) != \
                (prev.get("mtime_ns"), prev.get("size"))
        modified = sorted(k for k in set(current) & set(previous) if _changed(k))
        return {"added": added, "modified": modified, "deleted": deleted,
                "unchanged": len(set(current) & set(previous)) - len(modified),
                "advice": "Re-run onboard/train to absorb changes; learned "
                          "affinities are keyed by doc_id/category/entity and "
                          "survive rebuilds." if (added or modified or deleted)
                else "Sources unchanged since last onboarding."}

    @_locked
    def accept_changes(self) -> dict[str, Any]:
        changes = self.check_changes()
        self.state["manifest"] = self._source_manifest()
        self._audit("accept_changes", json.dumps(
            {k: len(changes[k]) for k in ("added", "modified", "deleted")}))
        self.save()
        return changes

    def export_graph(self, path: str | Path) -> Path:
        return export_graph_html(self, path)
