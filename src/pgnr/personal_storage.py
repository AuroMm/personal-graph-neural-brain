"""Storage layer for the personal brain: atomic writes, locks, signed
cache files and model validation (split out of ``personal.py``).

Concurrency model
-----------------
Two locks, always taken in this order (never the reverse):

1. an in-process :class:`ReadWriteLock` per ``PersonalBrain`` instance —
   many reader threads (``rank``/``profile``/…) or one writer thread
   (``learn``/``remember``/…), writer re-entrant, read→write upgrade
   supported;
2. a cross-process exclusive file lock (``fcntl.flock`` on POSIX,
   ``msvcrt.locking`` on Windows) held only by writers, so two processes
   sharing one state directory serialise their read-modify-write cycles
   and reload each other's changes instead of losing updates.

A lock that cannot be acquired raises; it never silently degrades to
"unlocked" (the old Windows path swallowed ``OSError`` and ran unlocked).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import functools
import hashlib
import logging
import math
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

DEFAULT_MODEL: dict[str, Any] = {
    "format": "pgnr-model/default",
    "spec": {"preset": 2, "ppr_alpha": 0.15, "topk": 70, "seed_src": "fusedx",
             "appnp_alpha": 0.5, "hops": 2},
    "weights": {"vector": 1.0, "chunk_max": 1.0, "bm25": 0.7, "entity": 0.4,
                "common_entity": 0.4, "same_cat": 0.0, "fused": 0.7,
                "qexp": 0.4, "rr20": 0.3, "ppr2": 1.0, "appnp2": 0.5,
                "gnn": 5.0, "gnn_expand": 1.5},
}

FACT_KINDS = ("fact", "preference", "goal", "style", "project", "person", "constraint")
_AFFINITY_CAP = 1.0                   # one cap everywhere (learn/merge/audit)

_F = TypeVar("_F", bound=Callable[..., Any])


def _now() -> str:
    """UTC ISO-8601 with offset: bi-temporal comparisons must not depend
    on which timezone the host happened to be in."""
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_write_bytes(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Write *data* to *path* atomically with restrictive permissions.

    The temp file is created 0600 in the same directory (no umask window,
    no fixed-name collision between concurrent writers), fsynced, then
    renamed over the target.  ``os.replace`` also guarantees the inode
    changes on every write, which the external-change detector relies on.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent),
                               prefix=f".{path.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        try:
            os.chmod(path, mode)
        except OSError as exc:
            logger.debug("chmod %s to %o failed: %s", path, mode, exc)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError as exc:
            logger.debug("removing temp file %s failed: %s", tmp, exc)
        raise


class ReadWriteLock:
    """Thread read/write lock: shared reads, exclusive re-entrant write.

    Semantics:

    - ``read()`` may be held by many threads at once and is re-entrant
      per thread; the current writer may also take reads.
    - ``write()`` is exclusive and re-entrant for the owning thread.
    - A thread holding only reads may *upgrade* to write: its read count
      is dropped while it waits (so it cannot deadlock against itself)
      and restored when the write is released.  If several readers try
      to upgrade at once they serialise; each waits for the others'
      reads to drain, which they do because waiting upgraders have
      already dropped their own counts.
    - Writers are preferred over *new* readers (a queued writer blocks
      fresh readers) so a steady stream of readers cannot starve a
      writer; threads already holding reads may re-enter freely.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers: dict[int, int] = {}
        self._writer: int | None = None
        self._writer_depth = 0
        self._writers_waiting = 0
        self._upgraded_reads: dict[int, int] = {}

    # -- introspection (tests / diagnostics) ------------------------------
    @property
    def writer_thread(self) -> int | None:
        with self._cond:
            return self._writer

    def held_by_current_thread(self) -> bool:
        """True when the calling thread holds the write lock."""
        with self._cond:
            return self._writer == threading.get_ident()

    # -- read side ---------------------------------------------------------
    def acquire_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            while (self._writer is not None and self._writer != tid) or (
                    self._writers_waiting > 0 and tid not in self._readers
                    and self._writer != tid):
                self._cond.wait()
            self._readers[tid] = self._readers.get(tid, 0) + 1

    def release_read(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            count = self._readers.get(tid, 0)
            if count <= 0:
                raise RuntimeError("release_read without holding a read lock")
            if count == 1:
                del self._readers[tid]
                self._cond.notify_all()
            else:
                self._readers[tid] = count - 1

    @contextlib.contextmanager
    def read(self) -> Iterator[None]:
        self.acquire_read()
        try:
            yield
        finally:
            self.release_read()

    # -- write side --------------------------------------------------------
    def acquire_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer == tid:
                self._writer_depth += 1
                return
            # Upgrade path: drop our own reads while waiting so the
            # "no readers" condition can become true; restored on release.
            dropped = self._readers.pop(tid, 0)
            if dropped:
                self._upgraded_reads[tid] = dropped
                self._cond.notify_all()
            self._writers_waiting += 1
            try:
                while self._writer is not None or self._readers:
                    self._cond.wait()
            finally:
                self._writers_waiting -= 1
            self._writer = tid
            self._writer_depth = 1

    def release_write(self) -> None:
        tid = threading.get_ident()
        with self._cond:
            if self._writer != tid or self._writer_depth <= 0:
                raise RuntimeError("release_write without holding the write lock")
            self._writer_depth -= 1
            if self._writer_depth:
                return
            self._writer = None
            restored = self._upgraded_reads.pop(tid, 0)
            if restored:
                self._readers[tid] = self._readers.get(tid, 0) + restored
            self._cond.notify_all()

    @contextlib.contextmanager
    def write(self) -> Iterator[None]:
        self.acquire_write()
        try:
            yield
        finally:
            self.release_write()


def _windows_lock(fh: Any, msvcrt_module: Any, *, timeout: float = 30.0,
                  poll: float = 0.05) -> None:
    """Acquire a Windows byte-range lock or raise — never silently skip.

    ``LK_LOCK`` retries internally ~10s then raises; we use ``LK_NBLCK``
    with our own deadline so contention surfaces as a clear
    ``TimeoutError`` instead of the old behaviour (swallow ``OSError``
    and run unlocked, corrupting state under concurrent writers).
    """
    deadline = time.monotonic() + timeout
    while True:
        fh.seek(0)
        try:
            msvcrt_module.locking(fh.fileno(), msvcrt_module.LK_NBLCK, 1)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"could not acquire Windows file lock within {timeout:.0f}s"
                ) from None
            time.sleep(poll)


def _windows_unlock(fh: Any, msvcrt_module: Any) -> None:
    fh.seek(0)
    msvcrt_module.locking(fh.fileno(), msvcrt_module.LK_UNLCK, 1)


@contextlib.contextmanager
def _file_lock(lock_path: Path, *, timeout: float = 30.0) -> Iterator[None]:
    """Cross-process exclusive lock (fcntl / msvcrt).

    Raises ``TimeoutError``/``OSError`` when the lock cannot be taken and
    ``RuntimeError`` on a platform with neither API — running unlocked
    silently is how concurrent writers lose each other's updates.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    unlock: Callable[[], None] | None = None
    try:
        try:
            import fcntl
        except ImportError:
            fcntl = None  # type: ignore[assignment]
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            unlock = lambda: fcntl.flock(fh.fileno(), fcntl.LOCK_UN)  # noqa: E731
        else:
            try:
                import msvcrt
            except ImportError as exc:
                raise RuntimeError(
                    "no file-locking API available (neither fcntl nor "
                    "msvcrt); refusing to run unlocked") from exc
            _windows_lock(fh, msvcrt, timeout=timeout)
            unlock = lambda: _windows_unlock(fh, msvcrt)  # noqa: E731
        yield
    finally:
        if unlock is not None:
            try:
                unlock()
            except OSError as exc:
                logger.warning("releasing file lock %s failed: %s",
                               lock_path, exc)
        fh.close()


def _locked(fn: _F) -> _F:
    """Run a state-mutating method under the write lock (thread RW lock +
    cross-process file lock), reloading state first if another process
    changed it on disk."""
    @functools.wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._locked_state():
            return fn(self, *args, **kwargs)
    return wrapper  # type: ignore[return-value]


def _read_locked(fn: _F) -> _F:
    """Run a pure-read method under the shared read lock, so it never
    observes a half-applied writer mutation from another thread."""
    @functools.wraps(fn)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._read_state():
            return fn(self, *args, **kwargs)
    return wrapper  # type: ignore[return-value]


def _validate_model(model: Any) -> dict[str, Any]:
    """Validate a model dict's structure and numeric sanity.

    A corrupt ``model.json`` (missing/non-dict ``weights``, NaN/inf or
    non-numeric weight values) used to explode inside ``rank()`` or
    silently poison every score with NaN.  Raises ``ValueError`` with a
    precise reason; callers decide whether that is fatal (explicit
    ``model=`` argument) or a fallback-to-default (saved model file).
    """
    if not isinstance(model, dict):
        raise ValueError(f"model must be a dict, got {type(model).__name__}")
    weights = model.get("weights")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("model must have a non-empty 'weights' dict")
    for key, value in weights.items():
        if not isinstance(key, str):
            raise ValueError(f"model weight key must be str, got {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"model weight {key!r} is not a number: {value!r}")
        if not math.isfinite(float(value)):
            raise ValueError(f"model weight {key!r} is not finite: {value!r}")
    spec = model.get("spec")
    if spec is not None and not isinstance(spec, dict):
        raise ValueError("model 'spec' must be a dict when present")
    return model


# --------------------------------------------------------------------------
# Signed on-disk caches (documents / retriever).
#
# NOTE (owner decision, review-4): the pickle cache format itself stays —
# no slimming / de-pickling in this round.  What is fixed here is the
# silent-invalidation bug: a key that could not be persisted must never
# be used to sign a cache (it would never verify on the next run).
# --------------------------------------------------------------------------

_CACHE_MAGIC = b"PGNR-CACHE-v2\n"


def _cache_key(state_dir: Path) -> bytes:
    """HMAC key for cache signing, created 0600 with O_EXCL.

    Note the honest scope: key and cache share a directory, so the
    signature stops cross-user / accidental tampering, not a same-user
    attacker who can already read the key.

    Raises ``OSError`` when no persisted key can be obtained; callers
    skip the cache instead of signing with a throwaway random key.
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    key_file = state_dir / ".cache-key"
    try:
        return key_file.read_bytes()
    except OSError:
        pass
    key = os.urandom(32)
    try:
        fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # Another process won the race: use its key, not ours.  If it
        # cannot be read yet, fail loudly so the cache is skipped this
        # run rather than signed with an unpersisted key.
        return key_file.read_bytes()
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    return key


def _cache_write(state_dir: Path, cache: Path, payload: dict[str, Any]) -> None:
    """Pickle cache with HMAC signature; unsigned caches are never read."""
    import hmac as _hmac
    import pickle
    body = pickle.dumps(payload)
    sig = _hmac.new(_cache_key(state_dir), body, hashlib.sha256).digest()
    _atomic_write_bytes(cache, _CACHE_MAGIC + sig + body, 0o600)


def _cache_read(state_dir: Path, cache: Path) -> dict[str, Any] | None:
    import hmac as _hmac
    import pickle
    try:
        raw = cache.read_bytes()
    except OSError as exc:
        logger.debug("cache %s unreadable, rebuilding: %s", cache, exc)
        return None
    if not raw.startswith(_CACHE_MAGIC) or len(raw) < len(_CACHE_MAGIC) + 32:
        logger.debug("cache %s unsigned/legacy, rebuilding", cache)
        return None  # legacy/unsigned cache: rebuild, never unpickle
    sig = raw[len(_CACHE_MAGIC):len(_CACHE_MAGIC) + 32]
    body = raw[len(_CACHE_MAGIC) + 32:]
    try:
        key = _cache_key(state_dir)
    except OSError as exc:
        logger.warning("cache key unavailable, ignoring cache %s: %s",
                       cache, exc)
        return None
    expect = _hmac.new(key, body, hashlib.sha256).digest()
    if not _hmac.compare_digest(sig, expect):
        logger.debug("cache %s signature mismatch, rebuilding", cache)
        return None
    try:
        loaded = pickle.loads(body)
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError,
            IndexError, TypeError, ValueError) as exc:
        logger.warning("cache %s failed to unpickle, rebuilding: %s",
                       cache, exc)
        return None
    if not isinstance(loaded, dict):
        logger.warning("cache %s payload is not a dict, rebuilding", cache)
        return None
    return loaded


def state_fingerprint(path: Path) -> tuple[int, int, int] | None:
    """(inode, mtime_ns, size) of the state file, or None when absent.

    mtime alone misses an overwrite inside one clock tick; the atomic
    writer replaces the file, so the inode changes on every save and
    the triple catches same-tick, same-size replacements too.
    """
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


__all__ = [
    "DEFAULT_MODEL", "FACT_KINDS", "ReadWriteLock", "_AFFINITY_CAP",
    "_atomic_write_bytes", "_cache_read", "_cache_write", "_file_lock",
    "_locked", "_now", "_read_locked", "_validate_model",
    "_windows_lock", "_windows_unlock", "state_fingerprint",
]
