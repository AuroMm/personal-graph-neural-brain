"""Learning and explicit memory: learn/remember/forget (split from personal.py)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .corpus import Document, sanitise
from .pipeline import GraphRetriever, tokenise
from .trust import (
    annotate_trust, canonical_source, fact_conflict_reason,
    trust_for_source,
)
from .personal_storage import _AFFINITY_CAP, FACT_KINDS, _locked, _now, _read_locked

logger = logging.getLogger(__name__)


class LearningMixin:
    """Mixin for PersonalBrain; see personal.py facade."""

    # Instance attributes / sibling-mixin methods (see personal.py).
    state: dict[str, Any]
    documents: list[Document]
    retriever: GraphRetriever
    state_dir: Path
    _doc_index: dict[str, int]
    learning_rate: float
    decay: float
    _cache_suppressed: bool
    model: dict[str, Any]
    save: Callable[[], Path]
    _audit: Callable[..., None]
    _canonical_entity: Callable[[str], str]
    _doc_entities: Callable[[int], list[str]]
    _save_retriever_cache: Callable[..., None]
    _rebuild_retriever: Callable[[], None]

    @_locked
    def learn(self, query: str = "", *, used: list[str] | None = None,
              rejected: list[str] | None = None, outcome: str | None = None,
              note: str | None = None, trace_id: str | None = None,
              used_doc_ids: list[str] | None = None) -> dict[str, Any]:
        """Learn from one interaction: what helped, what did not.

        ``used`` / ``rejected`` are doc_ids from a previous ``rank`` call.
        Updates affinities (document, category, entities) and nudges feature
        weights toward whatever distinguished used from rejected documents.

        Implicit-feedback attribution: pass ``trace_id`` (from a previous
        ``context_pack``) plus ``used_doc_ids`` — the doc_ids the agent
        actually cited.  Cited documents get automatic positive feedback;
        shown-but-uncited documents are recorded on the trace but NOT
        penalised (not citing is weak evidence: the excerpt may have
        informed the answer without a citation).  ``query`` may be omitted
        with a trace; the traced task is used.  Doc_ids that were not in
        the traced pack are ignored and reported, never learned from.
        """
        used, rejected = list(used or []), list(rejected or [])
        if set(used) & set(rejected):
            raise ValueError("a document cannot be both used and rejected")
        trace = None
        ignored_used: list[str] = []
        shown: list[str] = []
        if trace_id is not None:
            trace = self.state.get("traces", {}).get(trace_id)
            if trace is None:
                raise ValueError(f"unknown trace_id: {trace_id} "
                                 "(expired or from another brain/state)")
            shown = list(trace.get("doc_ids", []))
            cited = list(used_doc_ids or [])
            ignored_used = list(dict.fromkeys(
                d for d in cited if d not in shown))
            prev_cited = set(trace.get("cited_doc_ids", []))
            # Idempotent trace feedback: only newly cited documents are
            # learned from; replaying the same report is refused instead
            # of rewarding the same documents again.
            new_cited = [d for d in cited if d in shown and d not in prev_cited]
            if trace.get("reported_at") and not new_cited and not used \
                    and not rejected:
                raise ValueError(
                    "trace already reported; no new cited documents to learn from")
            for doc_id in new_cited:
                if doc_id not in used:
                    used.append(doc_id)
            trace["cited_doc_ids"] = sorted(prev_cited | set(new_cited))
            trace["uncited_doc_ids"] = [d for d in shown
                                        if d not in trace["cited_doc_ids"]]
            trace["reported_at"] = _now()
            if not query:
                query = trace.get("task", "")
        ignored_used = list(dict.fromkeys(
            ignored_used + [d for d in used + rejected
                            if d not in self._doc_index]))
        lr = self.learning_rate
        if used or rejected:  # an empty call must not decay affinities
            for table in ("doc_affinity", "category_affinity", "entity_affinity"):
                for key in list(self.state[table]):
                    self.state[table][key] *= self.decay
                    if abs(self.state[table][key]) < 1e-4:
                        del self.state[table][key]
            # Merge backups decay with the affinities they folded, so a
            # later unmerge subtracts the decayed amount, not the original.
            for saved in self.state.get("entity_merge_backup", {}).values():
                if isinstance(saved, dict) and "alias_affinity" in saved:
                    saved["alias_affinity"] *= self.decay

        def bump(table: str, key: str, amount: float) -> None:
            value = self.state[table].get(key, 0.0) + amount
            self.state[table][key] = float(
                max(-_AFFINITY_CAP, min(_AFFINITY_CAP, value)))

        for doc_ids, sign in ((used, 1.0), (rejected, -1.0)):
            for doc_id in doc_ids:
                idx = self._doc_index.get(doc_id)
                if idx is None:
                    continue
                doc = self.documents[idx]
                bump("doc_affinity", doc_id, sign * lr)
                bump("category_affinity", doc.label, sign * lr * 0.5)
                entities = {self._canonical_entity(n)
                            for n in self._doc_entities(idx)}
                if entities:
                    per = sign * lr * 0.35 / math.sqrt(len(entities))
                    for name in entities:
                        bump("entity_affinity", name, per)

        if used or rejected:
            _, features = self.retriever.query_features(query, self.model)
            pos = [self._doc_index[d] for d in used if d in self._doc_index]
            neg = [self._doc_index[d] for d in rejected if d in self._doc_index]
            # Contrast group for positive-only feedback: documents shown
            # in the same pack but not cited.  Comparing against the
            # feature's global top-10 made every gradient <= 0 and
            # collapsed all weights under purely positive feedback.
            shown_neg = [self._doc_index[d] for d in shown
                         if d in self._doc_index and d not in used]
            base_weights = self.model.get("weights", {})
            for key, raw_values in features.items():
                values = np.asarray(raw_values, dtype=np.float64)
                if len(values) != len(self.documents):
                    continue
                std = float(np.std(values))
                norm = (values - float(np.mean(values))) / (std if std > 1e-8 else 1.0)
                if pos and neg:
                    gradient = float(np.mean(norm[pos]) - np.mean(norm[neg]))
                elif pos and shown_neg:
                    gradient = float(np.mean(norm[pos]) - np.mean(norm[shown_neg]))
                elif pos:
                    gradient = float(np.mean(norm[pos]))  # vs corpus mean
                elif neg:
                    gradient = float(-np.mean(norm[neg]))
                else:
                    continue
                gradient = max(-1.0, min(1.0, gradient))
                base = float(base_weights.get(key, 0.0))
                cap = 0.5 * max(abs(base), 0.2)
                delta = (self.state["weight_deltas"].get(key, 0.0) * 0.99
                         + 0.25 * lr * gradient)
                delta = float(max(-cap, min(cap, delta)))
                if base >= 0:
                    delta = max(delta, -base)  # weight can reach 0, never flip
                self.state["weight_deltas"][key] = delta

        for term in tokenise(query):
            self.state["topic_counts"][term] = self.state["topic_counts"].get(term, 0) + 1
        if len(self.state["topic_counts"]) > 2000:
            self.state["topic_counts"] = dict(
                Counter(self.state["topic_counts"]).most_common(2000))
        self.state["interactions"] += 1
        event = {"ts": _now(), "query": query, "used": used, "rejected": rejected,
                 "outcome": outcome, "note": note, "trace_id": trace_id,
                 "implicit": trace_id is not None}
        # Feedback trains the GNN itself (incremental fine-tune), not
        # just affinity counters.
        gnn_tune = None
        retriever = self.retriever
        gnn = getattr(retriever, "gnn", None)
        if query and (used or rejected) and gnn is not None:
            pos = [self._doc_index[d] for d in used if d in self._doc_index
                   and not getattr(self.documents[self._doc_index[d]], "risk", 0.0)]
            neg = [self._doc_index[d] for d in rejected if d in self._doc_index]
            if pos and not neg:
                neg = [self._doc_index[d] for d in shown
                       if d in self._doc_index and d not in used][:8]
            if pos or neg:
                gnn_tune = gnn.finetune_feedback(
                    retriever._gnn_query_input(retriever._embed([query]))[0], pos, neg)
                retriever.refresh_gnn_embeddings()
                self._save_retriever_cache()
        self._cache_suppressed = False  # new learning may cache again
        self._audit("feedback",
                    f"sha1={hashlib.sha1(query.encode()).hexdigest()[:10]} "
                    f"used={len(used)} rejected={len(rejected)}")
        self.state["feedback"].append(event)
        self.state["feedback"] = self.state["feedback"][-500:]
        self.save()
        result = {"interactions": self.state["interactions"],
                  "learned_from": {"used": used, "rejected": rejected},
                  "ignored_doc_ids": sorted(set(ignored_used)),
                  "gnn_finetune": gnn_tune}
        if trace_id is not None:
            if trace is None:  # invariant: set whenever trace_id given
                raise RuntimeError("trace_id without a loaded trace")
            result["trace_id"] = trace_id
            result["cited_doc_ids"] = trace["cited_doc_ids"]
            result["uncited_doc_ids"] = trace["uncited_doc_ids"]
            result["ignored_used_doc_ids"] = ignored_used
        return result

    @_locked
    def remember(self, text: str, *, kind: str = "fact", confidence: float = 0.9,
                 source: str = "explicit", valid_from: str | None = None,
                 learned_at: str | None = None,
                 supersedes: str | list[str] | None = None,
                 trust: float | None = None) -> dict[str, Any]:
        """Store an explicit fact about the person, with provenance.

        Explicit memory always outranks inference in the profile and context
        pack.  Repeating a fact strengthens it instead of duplicating it.

        Bi-temporal: ``valid_from`` is when the fact became true in the
        world, ``learned_at`` when the brain heard it (both default to
        now).  A new fact that conflicts with a current same-kind fact
        (shared subject + negation flip or numeric change, see
        ``trust.fact_conflict_reason``) marks the old one
        ``superseded_by`` the new id — unless the new fact is *less*
        trusted than the old, in which case it is recorded as
        ``conflicts_with`` and the old fact stays current: external
        material must not overwrite what the owner said.  ``supersedes``
        (fact id or text substring, or a list) forces supersession.
        The returned dict carries a transient ``superseded`` id list.
        """
        if kind not in FACT_KINDS:
            raise ValueError(f"kind must be one of {FACT_KINDS}")
        text = sanitise((text or "").strip())
        if not text:
            raise ValueError("fact text must not be empty")
        if not math.isfinite(float(confidence)):
            raise ValueError("confidence must be finite")
        confidence = max(0.0, min(1.0, float(confidence)))
        learned = learned_at or _now()
        scan = annotate_trust(text, source)
        if trust is None:
            fact_trust = scan["trust"]
        elif canonical_source(source) == "explicit":
            fact_trust = max(0.0, min(1.0, float(trust)))
        else:
            # A non-owner source cannot mint itself owner-level trust.
            fact_trust = min(max(0.0, min(1.0, float(trust))), scan["trust"])
        forced_raw = [supersedes] if isinstance(supersedes, str) \
            else list(supersedes or [])
        forced: list[str] = []
        for target in forced_raw:
            if not isinstance(target, str) or len(target.strip()) < 2:
                raise ValueError(
                    "supersedes entries must be fact ids or substrings "
                    "of at least 2 characters")
            target = target.strip()
            if not any(f["id"] == target for f in self.state["facts"]):
                matches = [f for f in self.state["facts"]
                           if target.lower() in f["text"].lower()]
                if len(matches) > 1:
                    raise ValueError(
                        f"supersedes substring {target!r} matches "
                        f"{len(matches)} facts; use a fact id")
            forced.append(target)
        fact_id = hashlib.sha1(f"{kind}:{text.lower()}".encode()).hexdigest()[:12]
        existing = next((f for f in self.state["facts"] if f["id"] == fact_id),
                        None)
        if existing is not None:
            existing["evidence"] += 1
            existing["confidence"] = min(
                1.0, max(existing["confidence"], confidence) + 0.02)
            existing["updated_at"] = _now()
            # Backfill bi-temporal/trust fields on pre-existing facts.
            existing.setdefault("learned_at", existing.get("created_at", learned))
            existing.setdefault("valid_from", existing["learned_at"])
            existing.setdefault("trust", trust_for_source(
                existing.get("source", "explicit")))
            existing.setdefault("risk", 0.0)
            existing.setdefault("risk_flags", [])
            if fact_trust > existing.get("trust", 0.0):
                # Owner re-asserting an externally-sourced fact upgrades
                # its provenance; it must not stay low-trust forever.
                existing["trust"] = fact_trust
                existing["source"] = source
                existing["risk"] = scan["risk"]
                existing["risk_flags"] = scan["risk_flags"]
            if valid_from:
                existing["valid_from"] = valid_from
            if existing.get("superseded_by"):
                # Re-asserting a superseded fact makes it current again;
                # the conflict scan below retires the challenger instead.
                existing["superseded_by"] = None
                existing.pop("superseded_at", None)
                existing.pop("supersede_reason", None)
            fact = existing
        else:
            fact = {"id": fact_id, "kind": kind, "text": text,
                    "confidence": float(confidence), "source": source,
                    "trust": fact_trust, "risk": scan["risk"],
                    "risk_flags": scan["risk_flags"],
                    "evidence": 1, "created_at": learned, "updated_at": learned,
                    "valid_from": valid_from or learned,
                    "learned_at": learned, "superseded_by": None}
            self.state["facts"].append(fact)
        superseded: list[str] = []
        for old in self.state["facts"]:
            if old["id"] == fact_id or old.get("superseded_by"):
                continue
            reason = None
            if any(old["id"] == target or target.lower() in old["text"].lower()
                   for target in forced):
                reason = "explicit supersedes"
            elif old["kind"] == kind:
                reason = fact_conflict_reason(text, old["text"])
            if not reason:
                continue
            old_trust = old.get("trust", trust_for_source(old.get("source")))
            if fact_trust < old_trust:
                # Explicit supersedes does not bypass the trust guard:
                # a low-trust source cannot retire an owner's fact.
                # Poisoning guard: a less-trusted challenger is annotated,
                # never allowed to retire a more-trusted fact.
                conflicts = fact.setdefault("conflicts_with", [])
                if old["id"] not in conflicts:
                    conflicts.append(old["id"])
                continue
            old["superseded_by"] = fact_id
            old["superseded_at"] = _now()
            old["supersede_reason"] = reason
            superseded.append(old["id"])
        self._audit("remember",
                    f"{kind}: sha1={hashlib.sha1(text.encode()).hexdigest()[:10]}"
                    + (f" superseded={len(superseded)}" if superseded else ""))
        self.save()
        return {**fact, "superseded": superseded}

    @_read_locked
    def verify_forget(self, target: str) -> dict[str, Any]:
        """Count residual references to *target* after a forget.

        Checks learned state (facts, affinities, topic counts, feedback
        events) and on-disk caches.  Source documents themselves are the
        person's own files and are reported separately — forgetting
        beliefs never deletes the corpus.
        """
        needle = target.lower()
        def matching(keys: Any) -> int:
            return sum(1 for k in keys if needle in str(k).lower())
        caches = {}
        for name in ("documents.pkl", "retriever.pkl"):
            path = self.state_dir / name
            caches[name] = path.stat().st_size if path.exists() else 0
        residual: dict[str, Any] = {
            "facts": sum(1 for f in self.state["facts"]
                         if f["id"] == target or needle in f["text"].lower()),
            "doc_affinity": matching(self.state["doc_affinity"]),
            "category_affinity": matching(self.state["category_affinity"]),
            "entity_affinity": matching(self.state["entity_affinity"]),
            "topic_counts": matching(self.state["topic_counts"]),
            "feedback_events": sum(
                1 for e in self.state["feedback"]
                if needle in json.dumps(e, ensure_ascii=False).lower()),
            "audit_log": sum(
                1 for e in self.state.get("audit_log", [])
                if needle in json.dumps(e, ensure_ascii=False).lower()),
            "traces": sum(
                1 for t in self.state.get("traces", {}).values()
                if needle in json.dumps(t, ensure_ascii=False).lower()),
            "entity_merges": sum(
                1 for k, v in self.state.get("entity_merges", {}).items()
                if needle in k.lower() or needle in str(v).lower()),
            "cache_bytes": caches,
        }
        residual["learned_residual_total"] = sum(
            int(v) for k, v in residual.items() if k != "cache_bytes")
        residual["corpus_documents_matching"] = sum(
            1 for d in self.documents
            if needle in d.doc_id.lower() or needle in d.title.lower())
        residual["note"] = ("learned_residual_total counts beliefs/affinities; "
                            "corpus documents are your own files, untouched")
        return residual

    def _remove_facts(self, removed_ids: set[str]) -> int:
        """Delete facts by id, restoring facts they had superseded and
        clearing dangling conflicts_with pointers.  Returns restored."""
        self.state["facts"] = [f for f in self.state["facts"]
                               if f["id"] not in removed_ids]
        restored = 0
        for fact in self.state["facts"]:
            if fact.get("superseded_by") in removed_ids:
                fact["superseded_by"] = None
                fact.pop("superseded_at", None)
                fact.pop("supersede_reason", None)
                restored += 1
            if fact.get("conflicts_with"):
                fact["conflicts_with"] = [c for c in fact["conflicts_with"]
                                          if c not in removed_ids]
        return restored

    @_locked
    def revoke_source(self, source: str, *, verify: bool = False) -> dict[str, Any]:
        """Delete every fact derived from *source*; report how many.

        The poisoning clean-up path: when a source turns out to be bad
        (a scraped page, a compromised feed), everything it taught the
        brain goes in one call.  Facts that source had superseded are
        restored to current.  Corpus documents are the owner's files and
        are not deleted — remove the source and re-onboard for those.
        """
        if not source or len(str(source).strip()) < 2:
            raise ValueError("revoke source too short: refusing to match everything")
        removed = [f for f in self.state["facts"] if f.get("source") == source]
        restored = self._remove_facts({f["id"] for f in removed})
        self._audit("revoke_source",
                    f"sha1={hashlib.sha1(str(source).encode()).hexdigest()[:10]}: "
                    f"removed={len(removed)} restored={restored}")
        self.save()
        result = {"source": source, "removed_facts": len(removed),
                  "forgot_facts": [f["text"] for f in removed],
                  "removed": [f["text"] for f in removed],
                  "restored_facts": restored, "reset_affinities": 0}
        if verify:
            result["verify"] = self.verify_forget(source)
        return result

    @_locked
    def forget(self, target: str = "", *, verify: bool = False,
               source: str | None = None) -> dict[str, Any]:
        """Forget a fact (by id or substring) or reset a topic's affinities.

        With ``source=`` instead revokes every fact from that source
        (see :meth:`revoke_source`); ``target`` may then be empty.

        Thorough by construction: facts (restoring anything they had
        superseded), affinities, topic counts, traces, feedback events,
        audit-log mentions (redacted), entity merges, learned weight
        deltas derived from removed feedback, on-disk caches, and the
        in-memory GNN fine-tuning (retriever rebuilt from documents) —
        so a later learn() cannot resurrect what was forgotten.
        Backups exported earlier are outside the state dir and are NOT
        touched; delete those separately.
        """
        if source is not None:
            return self.revoke_source(source, verify=verify)
        if not target or len(target.strip()) < 2:
            raise ValueError("forget target too short: refusing to match everything")
        needle = target.lower()
        removed = [f for f in self.state["facts"]
                   if f["id"] == target or needle in f["text"].lower()]
        restored = self._remove_facts({f["id"] for f in removed})
        reset = 0
        for table in ("doc_affinity", "category_affinity", "entity_affinity",
                      "topic_counts", "doc_exposure"):
            for key in list(self.state.get(table, {})):
                if needle in key.lower():
                    del self.state[table][key]
                    reset += 1
        traces = self.state.get("traces", {})
        for trace_id in list(traces):
            if needle in json.dumps(traces[trace_id],
                                    ensure_ascii=False).lower():
                del traces[trace_id]
                reset += 1
        before_feedback = len(self.state.get("feedback", []))
        self.state["feedback"] = [
            e for e in self.state.get("feedback", [])
            if needle not in json.dumps(e, ensure_ascii=False).lower()]
        removed_feedback = before_feedback - len(self.state["feedback"])
        if removed_feedback:
            # Weight deltas were learned from feedback incl. the removed
            # events; they cannot be un-mixed, so reset them.
            self.state["weight_deltas"] = {}
        for entry in self.state.get("audit_log", []):
            if needle in json.dumps(entry, ensure_ascii=False).lower():
                entry["detail"] = "[redacted]"
        merges = self.state.get("entity_merges", {})
        backup = self.state.get("entity_merge_backup", {})
        for alias in list(merges):
            if needle in alias.lower() or needle in str(merges[alias]).lower():
                del merges[alias]
                backup.pop(alias, None)
                reset += 1
        self._audit("forget",
                    f"sha1={hashlib.sha1(target.encode()).hexdigest()[:10]}")
        self.save()
        # Cached documents/retriever hold a full corpus copy and the
        # fine-tuned GNN; forgetting must not leave either behind.
        for cache_name in ("documents.pkl", "retriever.pkl"):
            try:
                (self.state_dir / cache_name).unlink()
            except FileNotFoundError:
                pass  # already gone: the desired end state
            except OSError as exc:
                logger.warning("forget: deleting cache %s failed: %s",
                               cache_name, exc)
        import shutil
        shutil.rmtree(self.state_dir / "cache", ignore_errors=True)
        self._cache_suppressed = True
        try:
            self._rebuild_retriever()  # cache write suppressed post-forget
        except Exception as exc:  # rebuild is best-effort post-forget
            logger.warning("forget: retriever rebuild failed (%s); "
                           "caches already deleted, next start rebuilds "
                           "clean", exc)
        result = {"forgot_facts": [f["text"] for f in removed],
                  "removed_facts": len(removed),
                  "restored_facts": restored,
                  "reset_affinities": reset,
                  "removed_feedback_events": removed_feedback}
        if verify:
            result["verify"] = self.verify_forget(target)
        return result
