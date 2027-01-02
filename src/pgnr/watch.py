"""Watch mode: poll sources, absorb changes incrementally.

Standard library only — polling instead of OS file events keeps this
portable (no watchdog/inotify dependency) and deterministic to test.
Three layers:

1. ``snapshot_sources`` / ``diff_snapshots`` — stat-only fingerprints
   (path, mtime_ns, size; optional content hash) over exactly the
   files ingest would read, with the same skip policy (hidden dirs,
   sensitive names, symlink escapes refused).
2. ``SourceWatcher`` — debounced polling: a change fires only once
   the tree has been stable for ``debounce`` seconds, so an editor's
   save burst (or a half-written export) is absorbed once, whole.
3. ``IncrementalCorpus`` — the incremental absorb itself: unchanged
   files are never reparsed, changed files go through
   ``importers.import_path`` (so PDF/DOCX/exports watched alongside
   Markdown), deleted files drop their documents.
   ``absorb_into_brain`` is the brain-level convenience: rebuild a
   ``PersonalBrain`` on the same state dir (learned affinities, facts
   and traces survive; they are keyed by doc_id/category/entity) and
   accept the new manifest.

This module also hosts the answer watcher: ``auto_citation_feedback``
scans a finished answer for cited doc_ids (and an embedded trace_id)
and records implicit feedback automatically, instead of relying on
the agent to remember to call ``learn``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .corpus import Document, is_sensitive_path
from .importers import IMPORTABLE_SUFFIXES, import_path

logger = logging.getLogger(__name__)

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv",
              "site-packages", ".cache", "dist", "build", ".next",
              ".obsidian", ".trash"}
_HASH_MAX_BYTES = 64 * 2**20


@dataclass(frozen=True)
class FileSnapshot:
    path: str
    mtime_ns: int
    size: int
    digest: str = ""  # sha1 of contents, only when hash_content=True


def _iter_watched_files(source: Path,
                        suffixes: tuple[str, ...]) -> list[Path]:
    if source.is_file():
        if (source.suffix.lower() in suffixes
                and not is_sensitive_path(source)
                and not source.name.startswith(".")):
            try:
                real = source.resolve(strict=True)
            except OSError:
                return []
            return [] if is_sensitive_path(real) else [source]
        return []
    if not source.is_dir():
        return []
    root_real = source.resolve()
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(source):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_DIRS and not d.startswith(".")
            and not is_sensitive_path(d)
            and not (Path(dirpath) / d).is_symlink())
        for name in sorted(filenames):
            if name.startswith(".") or Path(name).suffix.lower() not in suffixes:
                continue
            path = Path(dirpath) / name
            if is_sensitive_path(path):
                continue
            try:
                real = path.resolve(strict=True)
            except OSError:
                continue
            if is_sensitive_path(real) or not real.is_relative_to(root_real):
                continue  # symlink escape / sensitive target
            found.append(path)
    return found


def snapshot_sources(sources: Sequence[str | Path], *,
                     suffixes: Sequence[str] = IMPORTABLE_SUFFIXES,
                     hash_content: bool = False) -> dict[str, FileSnapshot]:
    """Stat fingerprint of every watchable file under *sources*.

    ``hash_content=True`` also hashes contents (bounded), catching
    same-size edits whose mtime was restored — at the cost of reading
    every file each poll, so it is opt-in.
    """
    suffix_tuple = tuple(s.lower() for s in suffixes)
    snapshot: dict[str, FileSnapshot] = {}
    for source in sources:
        for path in _iter_watched_files(Path(source).expanduser(),
                                        suffix_tuple):
            try:
                st = path.stat()
            except OSError:
                continue  # vanished mid-scan
            digest = ""
            if hash_content and st.st_size <= _HASH_MAX_BYTES:
                try:
                    digest = hashlib.sha1(path.read_bytes()).hexdigest()
                except OSError:
                    continue
            snapshot[str(path)] = FileSnapshot(
                str(path), st.st_mtime_ns, st.st_size, digest)
    return snapshot


def diff_snapshots(old: dict[str, FileSnapshot],
                   new: dict[str, FileSnapshot]) -> dict[str, Any]:
    """Added / modified / deleted between two snapshots."""
    added = sorted(set(new) - set(old))
    deleted = sorted(set(old) - set(new))
    modified = []
    for key in sorted(set(old) & set(new)):
        before, after = old[key], new[key]
        if before.digest and after.digest:
            changed = before.digest != after.digest
        else:
            changed = (before.mtime_ns, before.size) != \
                (after.mtime_ns, after.size)
        if changed:
            modified.append(key)
    return {"added": added, "modified": modified, "deleted": deleted,
            "unchanged": len(set(old) & set(new)) - len(modified)}


def _has_changes(changes: dict[str, Any]) -> bool:
    return bool(changes["added"] or changes["modified"]
                or changes["deleted"])


class SourceWatcher:
    """Debounced polling watcher over consented sources.

    ``poll_once()`` is the deterministic core (inject ``clock`` in
    tests); ``run()`` loops it with ``sleep``; ``start()`` runs that
    loop on a daemon thread.  The callback receives the change dict
    ``{added, modified, deleted, unchanged}`` once per settled burst.
    The initial snapshot is the baseline — pre-existing files are not
    reported as added.
    """

    def __init__(self, sources: Sequence[str | Path], *,
                 on_change: Callable[[dict[str, Any]], Any] | None = None,
                 interval: float = 2.0, debounce: float = 0.5,
                 suffixes: Sequence[str] = IMPORTABLE_SUFFIXES,
                 hash_content: bool = False,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if interval <= 0:
            raise ValueError("interval must be > 0")
        if debounce < 0:
            raise ValueError("debounce must be >= 0")
        self.sources = [str(Path(s).expanduser()) for s in sources]
        self.on_change = on_change
        self.interval = float(interval)
        self.debounce = float(debounce)
        self.suffixes = tuple(suffixes)
        self.hash_content = hash_content
        self._clock = clock
        self._sleep = sleep
        self._baseline = self._snapshot()
        self._pending: tuple[dict[str, FileSnapshot], float] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.polls = 0
        self.fired = 0

    def _snapshot(self) -> dict[str, FileSnapshot]:
        return snapshot_sources(self.sources, suffixes=self.suffixes,
                                hash_content=self.hash_content)

    def poll_once(self) -> dict[str, Any] | None:
        """One poll; returns the change dict when a burst settles."""
        self.polls += 1
        current = self._snapshot()
        if current == self._baseline:
            self._pending = None
            return None
        now = self._clock()
        if self._pending is None or self._pending[0] != current:
            self._pending = (current, now)
        if now - self._pending[1] < self.debounce:
            return None  # still settling; absorb once, whole
        changes = diff_snapshots(self._baseline, current)
        self._baseline = current
        self._pending = None
        if not _has_changes(changes):
            return None
        self.fired += 1
        if self.on_change is not None:
            self.on_change(changes)
        return changes

    def run(self, *, max_polls: int | None = None) -> int:
        """Poll until stopped or *max_polls* reached; returns fires."""
        polls = 0
        while not self._stop.is_set():
            if max_polls is not None and polls >= max_polls:
                break
            self.poll_once()
            polls += 1
            if max_polls is not None and polls >= max_polls:
                break
            self._sleep(self.interval)
        return self.fired

    def start(self) -> threading.Thread:
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop.clear()
        self._thread = threading.Thread(target=self.run, daemon=True,
                                        name="pgnr-watch")
        self._thread.start()
        return self._thread

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


class IncrementalCorpus:
    """Documents kept current by reparsing only changed files.

    ``refresh()`` diffs the tree against the last snapshot: added and
    modified files are re-imported, deleted files drop their
    documents, unchanged files are not touched.  ``stats`` counts
    parses so callers (and tests) can prove the incrementality.
    """

    def __init__(self, sources: Sequence[str | Path], *,
                 source: str = "owner_file",
                 suffixes: Sequence[str] = IMPORTABLE_SUFFIXES,
                 hash_content: bool = False) -> None:
        self.sources = [str(Path(s).expanduser()) for s in sources]
        self.source = source
        self.suffixes = tuple(suffixes)
        self.hash_content = hash_content
        self._snapshot: dict[str, FileSnapshot] = {}
        self._by_file: dict[str, list[Document]] = {}
        self.stats = {"parses": 0, "refreshes": 0, "errors": 0}
        self.refresh()

    @property
    def documents(self) -> list[Document]:
        seen: set[str] = set()
        out: list[Document] = []
        for path in sorted(self._by_file):
            for doc in self._by_file[path]:
                if doc.doc_id not in seen:
                    seen.add(doc.doc_id)
                    out.append(doc)
        return out

    def refresh(self) -> dict[str, Any]:
        """Absorb whatever changed since the last refresh."""
        current = snapshot_sources(self.sources, suffixes=self.suffixes,
                                   hash_content=self.hash_content)
        changes = diff_snapshots(self._snapshot, current)
        for path in changes["deleted"]:
            self._by_file.pop(path, None)
        for path in changes["added"] + changes["modified"]:
            self.stats["parses"] += 1
            try:
                self._by_file[path] = import_path(path, source=self.source)
            except (ValueError, OSError) as exc:
                # A half-written or newly-corrupt file drops its old
                # documents rather than serving stale text as current.
                logger.warning("watch: cannot import %s: %s", path, exc)
                self.stats["errors"] += 1
                self._by_file[path] = []
        self._snapshot = current
        self.stats["refreshes"] += 1
        return {**changes, "documents": len(self.documents),
                "parses": self.stats["parses"]}


def absorb_into_brain(sources: Sequence[str | Path],
                      state_dir: str | Path) -> dict[str, Any]:
    """Rebuild the brain on *state_dir* after a change burst.

    Learned state (facts, affinities, traces, consent) lives in the
    state dir and survives; only documents/graph are rebuilt, and the
    manifest is accepted so ``check_changes`` is clean afterwards.
    Refuses when the sources fall outside recorded consent.
    """
    from .personal import PersonalBrain  # deferred: avoids import cycle

    brain = PersonalBrain(list(sources), state_dir)
    if brain.consent_warning:
        raise PermissionError(
            f"watch absorb refused: {brain.consent_warning}")
    changes = brain.accept_changes()
    return {"documents": len(brain.documents),
            "added": len(changes["added"]),
            "modified": len(changes["modified"]),
            "deleted": len(changes["deleted"]),
            "maturity": brain.profile()["maturity"]["score"]}


def watch_brain(sources: Sequence[str | Path], state_dir: str | Path, *,
                interval: float = 2.0, debounce: float = 0.5,
                max_polls: int | None = None,
                on_absorb: Callable[[dict[str, Any]], Any] | None = None,
                hash_content: bool = False) -> int:
    """Watch *sources*; on each settled burst, absorb into the brain.

    Blocking; ``max_polls`` bounds it (CLI ``--max-polls``, tests).
    Returns the number of absorbed bursts.
    """
    def _absorb(changes: dict[str, Any]) -> None:
        result = absorb_into_brain(sources, state_dir)
        result = {**result,
                  "changed_files": (len(changes["added"])
                                    + len(changes["modified"])
                                    + len(changes["deleted"]))}
        if on_absorb is not None:
            on_absorb(result)

    watcher = SourceWatcher(sources, on_change=_absorb, interval=interval,
                            debounce=debounce, hash_content=hash_content)
    return watcher.run(max_polls=max_polls)


# ------------------------------------------------- automatic citation feedback
_TRACE_RE = re.compile(r"\[trace:([0-9a-fA-F]{8,32})\]|trace_id[:=]\s*'?([0-9a-fA-F]{8,32})")


def extract_cited_doc_ids(answer: str,
                          known_doc_ids: Sequence[str]) -> list[str]:
    """Known doc_ids actually cited in *answer*, in citation order.

    Exact matches only, with boundaries so ``notes/a.md.bak`` does not
    count as citing ``notes/a.md`` while a sentence-final
    ``notes/a.md.`` still does.  Unknown ids in the answer are
    ignored — feedback is never learned from documents the brain did
    not show.
    """
    found: list[tuple[int, str]] = []
    for doc_id in dict.fromkeys(known_doc_ids):
        if not doc_id:
            continue
        pattern = re.compile(
            r"(?<![\w./-])" + re.escape(doc_id) + r"(?![\w/-]|\.(?=[\w]))")
        match = pattern.search(answer or "")
        if match:
            found.append((match.start(), doc_id))
    return [doc_id for _, doc_id in sorted(found)]


def find_trace_id(answer: str) -> str | None:
    """An embedded ``[trace:xxxxxxxx]`` / ``trace_id: xxxxxxxx``, if any."""
    match = _TRACE_RE.search(answer or "")
    if not match:
        return None
    return match.group(1) or match.group(2)


def auto_citation_feedback(brain: Any, answer: str, *,
                           trace_id: str | None = None,
                           query: str = "") -> dict[str, Any]:
    """Record implicit feedback from a finished answer, automatically.

    Doc_ids cited in *answer* become positive feedback: via the trace
    when one is given (or embedded in the answer), so shown-but-uncited
    documents are recorded without penalty; otherwise as a plain
    ``learn(used=[...])``.  No citations -> no learn call at all (an
    answer that cited nothing must not inflate interaction counts or
    decay affinities).  Replaying an already-reported trace is a
    reported no-op, not an error.
    """
    known = [doc.doc_id for doc in brain.documents]
    cited = extract_cited_doc_ids(answer, known)
    trace_id = trace_id or find_trace_id(answer)
    result: dict[str, Any] = {"cited_doc_ids": cited, "trace_id": trace_id,
                              "learned": False}
    if not cited:
        result["reason"] = "no known doc_ids cited in the answer"
        return result
    try:
        if trace_id:
            learned = brain.learn(trace_id=trace_id, used_doc_ids=cited)
        else:
            learned = brain.learn(query or "auto-citation", used=cited)
    except ValueError as exc:
        # e.g. trace already reported with no new citations.
        result["reason"] = str(exc)
        return result
    result["learned"] = True
    result["feedback"] = learned
    return result
