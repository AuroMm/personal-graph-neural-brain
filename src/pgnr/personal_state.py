"""State persistence, locking and retriever cache (split from personal.py)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import pickle
import threading
from pathlib import Path
from collections.abc import Callable, Iterator
from typing import Any

from .corpus import Document
from .pipeline import GraphRetriever, SearchConfig, write_run_outputs
from .personal_storage import (
    ReadWriteLock, _atomic_write_bytes, _cache_read,
    _cache_write, _file_lock, _locked,
    _now, _validate_model, state_fingerprint,
)
from .personal_ingest import _source_fingerprint

logger = logging.getLogger(__name__)


class StateMixin:
    """Mixin for PersonalBrain; see personal.py facade.

    Owns persistence and both locks.  Lock order is always: in-process
    ReadWriteLock first, cross-process file lock second (writers only).
    """

    # Instance attributes initialised by PersonalBrain.__init__.
    state: dict[str, Any]
    state_dir: Path
    sources: list[str]
    skeleton: bool
    documents: list[Document]
    retriever: GraphRetriever
    model: dict[str, Any]
    _rw_lock: ReadWriteLock
    _lock_local: threading.local
    _state_fingerprint: tuple[int, int, int] | None
    _state_mtime_ns: int | None
    _retriever_fingerprint: str
    _doc_ids_hash: str
    _cache_suppressed: bool

    @property
    def _lock_depth(self) -> int:
        """Write-lock nesting depth *of the calling thread*.

        Was a plain instance int: thread B saw thread A's depth > 0 and
        skipped locking entirely, then zeroed it under A.  Thread-local
        storage makes re-entrancy per-thread, as it must be.
        """
        local = self.__dict__.get("_lock_local")
        return int(getattr(local, "depth", 0)) if local is not None else 0

    @_lock_depth.setter
    def _lock_depth(self, value: int) -> None:
        local = self.__dict__.get("_lock_local")
        if local is None:
            local = threading.local()
            self.__dict__["_lock_local"] = local
        local.depth = int(value)

    def _sync_state_fingerprint(self) -> None:
        self._state_fingerprint = state_fingerprint(self._state_path)
        self._state_mtime_ns = (self._state_fingerprint[1]
                                if self._state_fingerprint else None)

    def _external_state_changed(self) -> bool:
        current = state_fingerprint(self._state_path)
        # A vanished file is not a reload trigger (never zero learned
        # state because someone deleted the file under us); a present
        # file whose (ino, mtime_ns, size) differs is — inode catches
        # same-tick overwrites that mtime alone missed.
        return current is not None and current != getattr(
            self, "_state_fingerprint", None)

    @property
    def _state_path(self) -> Path:
        return self.state_dir / "brain_state.json"

    def _load_retriever_cached(self) -> GraphRetriever:
        """GraphRetriever from disk cache when sources are unchanged.

        Building the graph (TF-IDF, SVD, propagation matrices) dominates
        startup; caching it makes daily context/feedback calls seconds
        instead of minutes.  Invalidates with the document cache.
        """
        cache = self.state_dir / "retriever.pkl"
        merges = dict(self.state.get("entity_merges", {}) or {})
        fingerprint = (_source_fingerprint(self.sources)
                       + ("|skeleton" if self.skeleton else "|full")
                       + "|merges=" + json.dumps(merges, sort_keys=True))
        self._retriever_fingerprint = fingerprint
        saved = _cache_read(self.state_dir, cache)
        doc_ids_hash = hashlib.sha1(
            "\n".join(d.doc_id for d in self.documents).encode()).hexdigest()
        self._doc_ids_hash = doc_ids_hash
        if saved and saved.get("fingerprint") == fingerprint \
                and saved.get("doc_ids_hash") == doc_ids_hash:
            retriever = saved["retriever"]
            # A cache predating the GNN core must be rebuilt, not served.
            if getattr(retriever, "gnn", None) is not None or \
                    not retriever.config.gnn_enabled:
                retriever.cache_stats = {"hits": len(self.documents), "misses": 0}
                return retriever
        retriever = GraphRetriever(
            self.documents, SearchConfig(entity_merges=merges),
            cache_dir=self.state_dir / "cache")
        self._save_retriever_cache(retriever)
        return retriever

    def _save_retriever_cache(self, retriever: GraphRetriever | None = None) -> None:
        if getattr(self, "_cache_suppressed", False):
            return  # post-forget: do not resurrect deleted caches
        try:
            _cache_write(self.state_dir, self.state_dir / "retriever.pkl",
                         {"fingerprint": self._retriever_fingerprint,
                          "doc_ids_hash": getattr(self, "_doc_ids_hash", None),
                          "retriever": retriever or self.retriever})
        except (OSError, TypeError, ValueError, AttributeError,
                pickle.PicklingError) as exc:
            logger.warning("retriever cache write failed (continuing "
                           "uncached): %s", exc)

    @staticmethod
    def _default_state() -> dict[str, Any]:
        return {
            "version": 1, "created_at": _now(), "interactions": 0,
            "facts": [], "feedback": [],
            "doc_affinity": {}, "category_affinity": {}, "entity_affinity": {},
            "weight_deltas": {}, "topic_counts": {},
            "audit_log": [], "consent": None, "manifest": {},
            # ingest/feedback layer: skeleton|full mode, context-pack
            # traces for implicit-feedback attribution, per-document
            # exposure counts, reversible entity alias merges.
            "ingest_mode": "full", "traces": {}, "doc_exposure": {},
            "entity_merges": {}, "entity_merge_backup": {},
        }

    def _load_state(self) -> dict[str, Any]:
        if self._state_path.exists():
            try:
                loaded = json.loads(self._state_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("state is not a JSON object")
                for key, kinds in (("facts", list), ("feedback", list),
                                   ("audit_log", list),
                                   ("doc_affinity", dict),
                                   ("category_affinity", dict),
                                   ("entity_affinity", dict),
                                   ("weight_deltas", dict),
                                   ("topic_counts", dict), ("traces", dict),
                                   ("doc_exposure", dict),
                                   ("entity_merges", dict),
                                   ("entity_merge_backup", dict),
                                   ("manifest", dict)):
                    if key in loaded and not isinstance(loaded[key], kinds):
                        raise ValueError(f"state field {key!r} has wrong type")
                self._sync_state_fingerprint()
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                # Never silently zero a person's learned state: preserve the
                # corrupt file for recovery and fail loudly.
                backup = self._state_path.with_suffix(".json.corrupt")
                try:
                    os.replace(self._state_path, backup)
                except OSError as move_exc:
                    logger.error("preserving corrupt state failed: %s",
                                 move_exc)
                    backup = self._state_path
                raise RuntimeError(
                    f"brain state corrupt ({exc}); preserved at {backup} — "
                    "restore it or delete it to start fresh") from exc
            state = self._default_state()
            state.update(loaded)  # deep-merge defaults: fill missing keys
            for key, default in self._default_state().items():
                if isinstance(default, dict) and isinstance(state.get(key), dict):
                    merged = dict(default); merged.update(state[key]); state[key] = merged
            # A single NaN/inf/non-numeric affinity or weight delta
            # (hand-edited state, older bug) would poison every score;
            # drop those entries, keep everything else.
            for table in ("doc_affinity", "category_affinity",
                          "entity_affinity", "weight_deltas"):
                values = state.get(table)
                if isinstance(values, dict):
                    clean = {k: float(v) for k, v in values.items()
                             if isinstance(v, (int, float))
                             and not isinstance(v, bool)
                             and math.isfinite(float(v))}
                    if len(clean) != len(values):
                        logger.warning(
                            "dropped %d non-finite/non-numeric entries "
                            "from state[%r]", len(values) - len(clean), table)
                    state[table] = clean
            return state
        self._state_fingerprint = None
        self._state_mtime_ns = None
        return self._default_state()

    def _audit(self, action: str, detail: str = "") -> None:
        self.state.setdefault("audit_log", []).append(
            {"ts": _now(), "action": action, "detail": detail[:200]})
        self.state["audit_log"] = self.state["audit_log"][-1000:]

    @contextlib.contextmanager
    def _locked_state(self) -> Iterator[None]:
        """Exclusive access to brain_state.json (write lock).

        Takes the in-process write lock, then the cross-process file
        lock.  On entry, if the file changed since this instance last
        saw it — (inode, mtime_ns, size), so same-tick overwrites are
        caught — state is reloaded so a concurrent writer's update is
        not lost.  Re-entrant for nested calls from the same thread
        (forget -> revoke_source etc.); other threads wait.
        """
        if self._lock_depth > 0:
            yield
            return
        with self._rw_lock.write():
            with _file_lock(self.state_dir / ".lock"):
                self._lock_depth = 1
                try:
                    if self._external_state_changed():
                        keep_mode = self.state.get("ingest_mode")
                        self.state = self._load_state()
                        if keep_mode:
                            self.state["ingest_mode"] = keep_mode
                    yield
                finally:
                    self._lock_depth = 0

    @contextlib.contextmanager
    def _read_state(self) -> Iterator[None]:
        """Shared read access: many readers, no writer mid-mutation.

        If another process changed the state file, reload it first
        under the write lock (briefly upgrading), then read.  The
        current writer may read freely (nested rank inside
        context_pack/learn).
        """
        if self._lock_depth > 0:
            yield
            return
        if self._external_state_changed():
            with self._locked_state():
                pass  # reload happens on entry
        with self._rw_lock.read():
            yield

    def save(self) -> Path:
        """Persist state atomically under the write lock.

        Called outside ``_locked_state`` it takes the lock itself (and
        therefore reloads first if another process wrote meanwhile, so
        a stale instance cannot clobber newer state); the JSON dump
        happens inside the lock so a concurrent writer cannot mutate
        the dict mid-serialisation.
        """
        if self._lock_depth == 0:
            with self._locked_state():
                return self.save()
        data = json.dumps(self.state, ensure_ascii=False).encode("utf-8")
        _atomic_write_bytes(self._state_path, data, 0o600)
        self._sync_state_fingerprint()
        return self._state_path

    def _load_saved_model(self) -> dict[str, Any] | None:
        path = self.state_dir / "model.json"
        if not path.exists():
            return None
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, RecursionError) as exc:
            logger.warning("saved model %s unreadable (%s); using "
                           "defaults", path, exc)
            return None
        try:
            return _validate_model(loaded)
        except ValueError as exc:
            logger.warning("saved model %s invalid (%s); using defaults",
                           path, exc)
            return None

    @_locked
    def train(self, rounds: int = 60, *,
              log: Callable[..., None] = print) -> dict[str, Any]:
        """Search retrieval weights on this person's own corpus and keep them."""
        previous = self.retriever.config.rounds
        try:
            self.retriever.config.rounds = rounds
            result = self.retriever.search(log=log)
        finally:
            self.retriever.config.rounds = previous
        write_run_outputs(result, self.state_dir)
        self.model = _validate_model(result["model"])
        self._audit("train", f"rounds={rounds}")
        self.save()
        self._save_retriever_cache()
        return self.model
