"""The personal layer: an agent that gets to know its person over time.

PGNR's retrieval core answers "which documents are related?".  This layer
answers the human question behind it: "what does my agent know about me, how
did it learn it, and how does it get better every time we work together?"

The learning loop
-----------------
1. **Ingest everything the agent already knows** — notes, skills, memory
   files, project docs, exported conversations (Markdown / text / JSONL).
   All of it becomes one typed graph; nothing is thrown away because it came
   from a different folder.
2. **Before acting, ask the brain.**  ``context_pack(task)`` returns a
   compact, cited brief: who this person is (explicit facts and preferences),
   what they are working on, and the most relevant material with reasons.
3. **After acting, feed back.**  ``learn(query, used=[...], rejected=[...])``
   updates document / category / entity affinities and nudges the reranker
   feature weights with a perceptron-style online update.  Affinities decay,
   so old interests fade instead of fossilising.
4. **Explicit memory beats inference.**  ``remember("prefers short answers",
   kind="preference")`` stores a fact with provenance and confidence.
   Inferred affinities are always labelled inferred, with the feedback count
   behind them.  ``forget(...)`` removes facts and resets affinities —
   the person stays in control of what the agent believes about them.

Everything is local: state is one JSON file in a directory the user owns.
No network calls, no telemetry, no hosted embeddings.  See docs/PRIVACY.md.

This module is a thin facade: the implementation lives in focused
``personal_*`` modules and is re-exported here so the public API
(``PersonalBrain``, ``load_personal_sources``, ``FACT_KINDS`` …) is
unchanged for existing importers.

- ``personal_storage``   — atomic writes, read/write + file locks,
  signed caches, model validation
- ``personal_ingest``    — source scanning/parsing, dedupe, fingerprints
- ``personal_state``     — state persistence and the locked-state cycle
- ``personal_ranking``   — affinity/trust/MMR ranking and explanation
- ``personal_learning``  — learn / remember / forget
- ``personal_profile``   — profile, interview, consent, change tracking
- ``personal_governance``— audit and entity merging
- ``personal_context``   — reports, decision gate, context pack
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

from .corpus import Document
from .personal_context import ContextMixin
from .personal_governance import GovernanceMixin
from .personal_ingest import (_confidence, _dedupe, _dedupe_source_paths,
                              _estimate_tokens, _iter_source_files,
                              _load_documents_cached, _normalise_sources,
                              _package_hash, _read_source_file,
                              _skeleton_text, _source_fingerprint,
                              load_personal_sources)
from .personal_learning import LearningMixin
from .personal_profile import ProfileMixin
from .personal_ranking import RankingMixin
from .personal_state import StateMixin
from .personal_storage import (DEFAULT_MODEL, FACT_KINDS, ReadWriteLock,
                               _atomic_write_bytes, _cache_read, _cache_write,
                               _file_lock, _locked, _now, _read_locked,
                               _validate_model)
from .pipeline import GraphRetriever

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MODEL", "FACT_KINDS", "PersonalBrain", "ReadWriteLock",
    "load_personal_sources",
    # Private names re-exported for existing in-repo importers/tests.
    "_atomic_write_bytes", "_cache_read", "_cache_write", "_confidence",
    "_dedupe", "_dedupe_source_paths", "_estimate_tokens", "_file_lock",
    "_iter_source_files", "_load_documents_cached", "_locked",
    "_normalise_sources", "_now", "_package_hash", "_read_locked",
    "_read_source_file", "_skeleton_text", "_source_fingerprint",
    "_validate_model",
]


class PersonalBrain(StateMixin, RankingMixin, LearningMixin, ProfileMixin,
                    GovernanceMixin, ContextMixin):
    """A local, inspectable, forgetful-on-request model of one person.

    Parameters
    ----------
    sources: files/directories with everything the agent already knows.
    state_dir: where learned state lives (one JSON file).  Point it somewhere
        the user owns and can delete; deleting it resets the brain to
        "just met you" while keeping the corpus untouched.
    model: optional trained PGNR model dict; defaults are used until
        ``train()`` searches better weights on the person's own corpus.

    Threading: one instance may be shared across threads — reads
    (``rank``/``profile``/…) run concurrently under a shared read lock,
    writes (``learn``/``remember``/…) serialise under the write lock
    plus a cross-process file lock, reloading state first if another
    process changed it.
    """

    # Attributes set in __init__ (declared for type checkers/readers).
    include_seed_skills: bool
    sources: list[str]
    state_dir: Path
    learning_rate: float
    decay: float
    skeleton: bool
    state: dict[str, Any]
    documents: list[Document]
    dedupe_report: dict[str, Any]
    retriever: GraphRetriever
    model: dict[str, Any]
    consent_warning: str | None
    _doc_index: dict[str, int]

    def __init__(self, sources: list[str | Path], state_dir: str | Path = ".pgnr",
                 model: dict[str, Any] | None = None, *,
                 learning_rate: float = 0.15,
                 decay: float = 0.999, skeleton: bool | None = None,
                 include_seed_skills: bool = False) -> None:
        if (isinstance(learning_rate, bool)
                or not math.isfinite(float(learning_rate))
                or float(learning_rate) <= 0):
            raise ValueError("learning_rate must be a finite number > 0")
        if (isinstance(decay, bool) or not math.isfinite(float(decay))
                or not 0 < float(decay) <= 1):
            raise ValueError("decay must be a finite number in (0, 1]")
        if model is not None:
            _validate_model(model)  # fail fast, before heavy ingest
        # Seed skills are isolated by default: down-weighted in rank() so
        # bundled method material never propagates as personal fact.
        # include_seed_skills=True (here or per rank/context_pack call)
        # lets them compete at full weight.
        self.include_seed_skills = include_seed_skills
        self.sources = [str(q) for q in
                        _dedupe_source_paths(_normalise_sources(sources))]
        # Locks first: every state read-modify-write below, including
        # this constructor's, runs under them.
        self._rw_lock = ReadWriteLock()
        self._lock_local = threading.local()
        self._lock_depth = 0
        self._state_fingerprint = None
        self._state_mtime_ns = None
        self._cache_suppressed = False
        self._affinity_cache: dict[str, Any] | None = None
        self._label_cache: Any = None
        self._trust_cache: Any = None
        self._neighbours_cache: Any = None
        self.state: dict[str, Any] = {}
        self.consent_warning = None
        self.state_dir = Path(state_dir).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.state_dir, 0o700)
        except OSError as exc:
            logger.debug("chmod state dir %s failed: %s",
                         self.state_dir, exc)
        self.learning_rate = float(learning_rate)
        self.decay = float(decay)
        # Phase 1 (locked): load state and decide the ingest mode.
        # The constructor used to load -> mutate -> save unlocked, so a
        # concurrent process's learn() during startup was overwritten
        # by the constructor's save (lost update).
        with self._locked_state():
            self.state = self._load_state()  # fail fast on corrupt state
            # Layered ingest: skeleton=None follows the mode recorded
            # in state (a fast onboard stays skeleton for later brain
            # calls until a full onboard upgrades it); explicit
            # True/False forces the mode.
            prev_mode = self.state.get("ingest_mode")
            if skeleton is None:
                skeleton = prev_mode == "skeleton"
            self.skeleton = bool(skeleton)
            self.state["ingest_mode"] = "skeleton" if self.skeleton else "full"
        # Heavy ingest/graph build outside the lock: other processes
        # keep learning meanwhile; phase 2 reloads their changes.
        self.documents, self.dedupe_report = _load_documents_cached(
            self.sources, self.state_dir, skeleton=self.skeleton)
        self.retriever = self._load_retriever_cached()
        self.model = (model or self._load_saved_model()
                      or json.loads(json.dumps(DEFAULT_MODEL)))
        self._doc_index = {d.doc_id: i for i, d in enumerate(self.documents)}
        if len(self._doc_index) != len(self.documents):
            raise RuntimeError(
                f"duplicate doc_ids: {len(self.documents)} documents, "
                f"{len(self._doc_index)} unique ids")
        # Phase 2 (locked): _locked_state reloads state if another
        # process wrote during ingest, preserving our ingest_mode;
        # then consent/manifest are computed from the freshest state
        # and persisted in the same locked cycle.
        with self._locked_state():
            # Consent is enforced, not just recorded: sources outside
            # the consented list are flagged on the instance and in
            # health_check.
            consent = self.state.get("consent") or {}
            consented = {str(Path(q).expanduser().resolve())
                         for q in consent.get("sources", [])}
            self.consent_warning = None
            if consented:
                unconsented = [q for q in self.sources
                               if str(Path(q).resolve()) not in consented]
                if unconsented:
                    self.consent_warning = (
                        "sources not in recorded consent: "
                        + ", ".join(unconsented))
            # Entity merges may have changed while the graph was
            # building; rebuild rather than serve a stale merge map.
            merges = dict(self.state.get("entity_merges", {}) or {})
            built_merges = dict(
                getattr(self.retriever.config, "entity_merges", {}) or {})
            if merges != built_merges:
                self._rebuild_retriever()
            if prev_mode != self.state["ingest_mode"] \
                    or not self.state.get("manifest"):
                # Mode switches must persist even when a manifest
                # exists, and a fresh brain records its manifest so
                # check_changes right after onboarding does not report
                # everything as added.
                self.state["manifest"] = self._source_manifest()
                self.save()
