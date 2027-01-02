"""Ingest: source scanning, parsing, dedupe, fingerprints (split from personal.py)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .corpus import Document, is_sensitive_path, sanitise
from .pipeline import SearchConfig, tokenise
from .trust import SEED_SKILL_LABEL, annotate_trust, doc_trust, source_kind_for_path
from .personal_storage import _cache_read, _cache_write

logger = logging.getLogger(__name__)

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv",
              "site-packages", ".cache", "dist", "build", ".next"}
_MAX_FILE_BYTES = 20 * 2**20          # never slurp a huge export whole
_SOURCE_SUFFIXES = (".md", ".txt", ".jsonl", ".json")  # ingest whitelist
_MAX_LINE_CHARS = 65_536              # per-line cap for .jsonl streams
_MAX_TEXT_CHARS = 24_000              # caller keeps 20k; stop collecting past this
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.M)
_WS_RE = re.compile(r"\s+")


def _normalise_sources(sources: str | Path | Sequence[str | Path] | None) -> list[Path]:
    """Accept one path or a list of paths; reject anything else loudly.

    A bare string used to be iterated character by character, producing
    nonsense sources instead of an error."""
    if sources is None:
        raise TypeError("sources must be a path or a list of paths, not None")
    if isinstance(sources, (str, Path)):
        sources = [sources]
    out: list[Path] = []
    for item in sources:
        if not isinstance(item, (str, Path)):
            raise TypeError(
                f"sources entries must be str/Path, got {type(item).__name__}")
        out.append(Path(item).expanduser())
    return out


def _dedupe_source_paths(paths: list[Path]) -> list[Path]:
    """Resolve, drop exact duplicates and sources nested inside another
    source (nested copies produced duplicate doc_ids / index skew)."""
    resolved: list[Path] = []
    for path in paths:
        try:
            real = path.resolve()
        except OSError as exc:
            logger.debug("resolve %s failed, using absolute path: %s", path, exc)
            real = path.absolute()
        if real not in resolved:
            resolved.append(real)
    kept: list[Path] = []
    for path in sorted(resolved, key=lambda q: len(q.parts)):
        if any(path != parent and parent.is_dir()
               and path.is_relative_to(parent) for parent in kept):
            continue
        kept.append(path)
    # Preserve caller order among the survivors.
    order = {str(q): i for i, q in enumerate(resolved)}
    return sorted(kept, key=lambda q: order[str(q)])


def _iter_source_files(source: Path) -> Iterator[Path]:
    """Yield ingestible files under *source* with one shared skip policy.

    Hidden files/dirs, VCS/dependency dirs and sensitive names are
    skipped; symlinks escaping the source root (or pointing at a
    sensitive target) are refused — a link named ``notes.md`` must not
    smuggle ``~/.ssh/id_rsa`` into the corpus."""
    suffixes = _SOURCE_SUFFIXES
    if source.is_file():
        # Same whitelist as the directory walk: a single-file source
        # named e.g. notes.pdf / key.pem must never be ingested (it
        # used to fall through _read_source_file and crash).
        if (source.suffix.lower() not in suffixes
                or is_sensitive_path(source)
                or source.name.startswith(".")):
            return
        try:
            real = source.resolve(strict=True)
        except OSError as exc:
            logger.debug("source file %s vanished mid-scan: %s", source, exc)
            return
        if is_sensitive_path(real):
            return
        yield source
        return
    if not source.is_dir():
        return
    root_real = source.resolve()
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
            except OSError as exc:
                logger.debug("source file %s vanished mid-scan: %s", path, exc)
                continue
            if is_sensitive_path(real) or not real.is_relative_to(root_real):
                continue  # symlink escape / sensitive target
            yield path


def _estimate_tokens(text: str) -> float:
    """Bilingual token estimate: CJK ~1.3 tokens/char, other ~1/4."""
    cjk = len(_CJK_RE.findall(text or ""))
    return cjk * 1.3 + (len(text or "") - cjk) / 4.0


def _confidence(top: float, runner: float) -> float:
    """Margin confidence in [0, 1]; a negative runner-up must not push
    it above 1 or zero it out."""
    if top <= 0:
        return 0.0
    return top / (top + max(runner, 0.0))


def _skeleton_text(title: str, label: str, headings: tuple[str, ...], head: str) -> str:
    """Skeleton document text: title + category + headings + entities only.

    Entities are extracted cheaply from the file head (capitalised phrases,
    @mentions, `backtick` terms, #tags) — no full-text read, no chunking of
    the body.  A later full ``onboard`` replaces skeleton text with the
    real documents; learned affinities/facts survive because they are
    keyed by doc_id/category/entity, not by text.
    """
    entities = set(re.findall(r"@([A-Za-z][A-Za-z0-9_\-]{1,30})", head))
    entities |= set(re.findall(r"`([A-Za-z][A-Za-z0-9_\-]{2,40})`", head))
    entities |= set(re.findall(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)+)\b", head))
    entities |= set(re.findall(r"#([\w\-]{2,40})", head))
    # Chinese entities: book-title / quoted phrases (skeleton mode used
    # to extract almost nothing from purely Chinese notes).
    entities |= set(re.findall(r"《([^》]{2,30})》", head))
    entities |= set(re.findall(r"[「“]([^」”]{2,30})[」”]", head))
    parts = [title, label, *headings, " ".join(sorted(entities))]
    return "\n".join(p for p in parts if p).strip()


def load_personal_sources(sources: Sequence[str | Path], *,
                          skeleton: bool = False) -> list[Document]:
    """Load everything an agent knows: .md / .txt / .jsonl / .json sources.

    Each source path becomes a namespace in the document id, and the first
    folder below it (or the source name) becomes the category label, so
    ``notes/finance/...``, ``skills/...`` and ``memory/...`` stay distinct
    but searchable together.

    ``skeleton=True`` is the layered-ingest fast path: only a 16 KiB head
    of each file is read and the document text is title/category/headings/
    entities (see ``_skeleton_text``) — seconds to a usable graph, full
    text and weight search deferred to a later full onboard.
    """
    documents: list[Document] = []
    seen_doc_ids: set[str] = set()
    for source in _dedupe_source_paths(_normalise_sources(sources)):
        if not source.exists():
            continue  # source vanished: skip it, other sources still load
        files = list(_iter_source_files(source))
        for path in files:
            if skeleton:
                try:
                    with path.open(encoding="utf-8", errors="ignore") as fh:
                        raw = fh.read(16_384)  # head only: title/headings/entities
                except OSError as exc:
                    logger.debug("skeleton read %s failed: %s", path, exc)
                    continue
                text = sanitise(raw)
            else:
                text = _read_source_file(path)
                if not text or len(text.strip()) < 20:
                    continue
                text = sanitise(text)[:20_000]
            headings = tuple(h.strip() for h in _HEADING_RE.findall(text))
            title = headings[0] if headings else path.stem.replace("-", " ").replace("_", " ")
            # Short hash of the source path namespaces doc_ids, so two
            # sources both named e.g. "notes" cannot collide.
            ns = hashlib.sha1(str(source.resolve()).encode()).hexdigest()[:8]
            if source.is_dir():
                rel = path.relative_to(source).as_posix()
                parts = rel.split("/")
                label = parts[0] if len(parts) > 1 else source.name
                doc_id = f"{ns}/{source.name}/{rel}"
            else:
                label = source.parent.name or "root"
                doc_id = f"{ns}/{path.name}"
            # Trust tier by provenance + ingestion injection-risk scan.
            # Seed skills get an isolated namespace/label: method material,
            # never facts about the person (see trust.is_seed_skill).
            # Classify by path *inside* the source only: ancestors above
            # the source root (e.g. a parent folder named "skills") must
            # not relabel a single-file source.
            rel_parts = path.relative_to(source).parts if source.is_dir() \
                else (path.name,)
            doc_source = source_kind_for_path(
                [source.name, *rel_parts] if source.is_dir() else list(rel_parts),
                source.name if source.is_dir() else "")
            if doc_source == "seed_skill":
                label = SEED_SKILL_LABEL
                doc_id = f"{SEED_SKILL_LABEL}/{doc_id}"
            scan = annotate_trust(text, doc_source)
            if skeleton:
                text = _skeleton_text(title, label, headings, text)
                if len(text) < 20:  # keep tiny/untitled files in the graph
                    text = f"{text} {path.stem} {label}".strip()
            if doc_id in seen_doc_ids:
                continue  # duplicate/nested source copy: ids stay unique
            seen_doc_ids.add(doc_id)
            try:
                mtime = path.stat().st_mtime
            except OSError as exc:
                logger.debug("stat %s failed: %s", path, exc)
                mtime = 0.0
            documents.append(Document(
                doc_id, label, title, headings, text,
                mtime=mtime,
                trust=scan["trust"], source=doc_source, risk=scan["risk"],
                risk_flags=tuple(scan["risk_flags"])))
    if not documents:
        raise ValueError("no readable documents in the given sources")
    return documents


def _read_source_file(path: Path) -> str:
    """Read one ingestible source file, bounded in every branch.

    Unknown suffixes return "" (never crash, never read): the suffix
    whitelist is enforced by ``_iter_source_files`` and re-checked here
    so a direct call with e.g. ``key.pem`` cannot leak its contents.
    Only a bounded head is ever indexed (the caller keeps 20k chars),
    so every branch stops collecting once it has enough text.
    """
    suffix = path.suffix.lower()
    if suffix not in _SOURCE_SUFFIXES:
        logger.debug("refusing non-whitelisted source suffix: %s", path)
        return ""
    try:
        size = path.stat().st_size
    except OSError as exc:
        logger.debug("source %s vanished mid-scan: %s", path, exc)
        return ""  # file vanished or unreadable mid-scan: skip, never crash
    if suffix in (".md", ".txt"):
        # Only the head is ever indexed (20k chars); do not slurp a
        # multi-hundred-MB file to keep its first page.
        try:
            with path.open(encoding="utf-8", errors="ignore") as fh:
                return fh.read(64_000)
        except OSError as exc:
            logger.debug("reading %s failed: %s", path, exc)
            return ""
    if suffix == ".jsonl":  # exported conversations: {"role": ..., "content": ...}
        lines: list[str] = []
        total = 0
        try:
            fh = path.open(encoding="utf-8", errors="ignore")
        except OSError as exc:
            logger.debug("opening %s failed: %s", path, exc)
            return ""
        with fh:
            while total < _MAX_TEXT_CHARS:
                # Bounded readline: one 500MB single-line record must
                # not OOM the ingest.  An over-long line is truncated
                # to the cap and its remainder discarded, so the next
                # record still parses cleanly.
                line = fh.readline(_MAX_LINE_CHARS + 1)
                if not line:
                    break
                truncated = False
                if len(line) > _MAX_LINE_CHARS and not line.endswith("\n"):
                    logger.debug("truncating over-long jsonl line in %s", path)
                    line = line[:_MAX_LINE_CHARS]
                    truncated = True
                    while True:
                        chunk = fh.readline(_MAX_LINE_CHARS + 1)
                        if not chunk or chunk.endswith("\n"):
                            break
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except (json.JSONDecodeError, RecursionError):
                    if truncated and line.startswith(("{", "[")):
                        # A truncated JSON record is an unparseable
                        # fragment; indexing it would fill the whole
                        # text budget with a broken prefix and starve
                        # every following record.  Skip it.
                        continue
                    text = line
                else:
                    if isinstance(item, dict):
                        role = item.get("role", "")
                        content = item.get("content") or item.get("text") or ""
                        if isinstance(content, list):
                            content = " ".join(
                                str(c.get("text", c)) if isinstance(c, dict)
                                else str(c) for c in content)
                        text = (f"{role}: {content}" if role and content
                                else str(content))
                    else:
                        text = str(item)
                if text:
                    lines.append(text[:_MAX_TEXT_CHARS])
                    total += len(lines[-1]) + 2
        return "\n\n".join(lines)[:_MAX_TEXT_CHARS]
    # suffix == ".json"
    if size > _MAX_FILE_BYTES:
        # Too large to parse whole safely; index a bounded head
        # rather than OOM on a giant export.
        try:
            with path.open(encoding="utf-8", errors="ignore") as fh:
                return fh.read(64_000)
        except OSError as exc:
            logger.debug("reading %s failed: %s", path, exc)
            return ""
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        logger.debug("reading %s failed: %s", path, exc)
        return ""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        # Not JSON, or nested too deeply to parse safely: index the
        # bounded raw head instead of crashing / blowing the stack.
        logger.debug("json parse %s failed (%s); using raw head", path, exc)
        return raw[:64_000]
    if isinstance(data, list):
        parts: list[str] = []
        total = 0
        for item in data:
            if isinstance(item, dict):
                part = str(item.get("content") or item.get("text")
                           or json.dumps(item, ensure_ascii=False))
            else:
                part = str(item)
            parts.append(part[:_MAX_TEXT_CHARS])
            total += len(parts[-1]) + 2
            if total >= _MAX_TEXT_CHARS:  # early stop: caller keeps 20k
                break
        return "\n\n".join(parts)[:_MAX_TEXT_CHARS]
    if isinstance(data, dict):
        if isinstance(data.get("mapping"), dict):
            # ChatGPT export node tree: keep message text, drop the
            # UUID/metadata shell that used to fill the whole budget.
            texts: list[str] = []
            total = 0
            for node in data["mapping"].values():
                message = (node or {}).get("message") or {}
                content = message.get("content") or {}
                for part in content.get("parts") or []:
                    if isinstance(part, str) and part.strip():
                        texts.append(part[:_MAX_TEXT_CHARS])
                        total += len(texts[-1]) + 2
                        if total >= _MAX_TEXT_CHARS:
                            break
                if total >= _MAX_TEXT_CHARS:
                    break
            if texts:
                return "\n\n".join(texts)[:_MAX_TEXT_CHARS]
        return str(data.get("content") or data.get("text")
                   or json.dumps(data, ensure_ascii=False,
                                 indent=1))[:_MAX_TEXT_CHARS]
    return str(data)[:_MAX_TEXT_CHARS]


def _dedupe(documents: list[Document]) -> tuple[list[Document], dict[str, Any]]:
    """Drop exact and near-duplicate documents, keeping the newest copy.

    Duplicate memory is a classic agent failure: the same note in three
    folders outvotes everything else.  Near-duplicates are detected by
    token-shingle Jaccard similarity.
    """
    by_hash: dict[str, Document] = {}
    exact = 0
    # Newest (and most trusted) copy wins exact duplicates: iterate in
    # ascending priority so the best copy is the one left standing.
    for doc in sorted(documents, key=lambda d: (doc_trust(d), d.mtime)):
        digest = hashlib.sha1(_WS_RE.sub(" ", doc.text.lower()).encode()).hexdigest()
        if digest in by_hash:
            exact += 1
        by_hash[digest] = doc
    kept: list[Document] = []
    shingle_sizes: list[int] = []
    shingle_index: dict[str, list[int]] = {}
    near = 0
    # Near-duplicates: newest/most-trusted first, so the kept copy is
    # the fresh owner copy, never a stale external one.
    for doc in sorted(by_hash.values(),
                      key=lambda d: (-doc_trust(d), -d.mtime)):
        tokens = tokenise(doc.text)
        if len(tokens) < 4:
            # Too short to shingle: never merge distinct tiny/empty docs.
            kept.append(doc)
            shingle_sizes.append(0)
            continue
        shingle = {" ".join(tokens[i:i + 4]) for i in range(len(tokens) - 3)}
        # Only documents sharing a shingle can be near-duplicates; count
        # shared shingles through an inverted index instead of comparing
        # against every kept document (O(n^2) on large corpora).
        shared: dict[int, int] = {}
        for s in shingle:
            for idx in shingle_index.get(s, ()):
                shared[idx] = shared.get(idx, 0) + 1
        duplicate = any(
            count / (len(shingle) + shingle_sizes[idx] - count) > 0.85
            for idx, count in shared.items() if len(shingle) + shingle_sizes[idx] > count)
        if duplicate:
            near += 1
        else:
            idx = len(kept)
            kept.append(doc)
            shingle_sizes.append(len(shingle))
            for s in shingle:
                shingle_index.setdefault(s, []).append(idx)
    return kept, {"input": len(documents), "kept": len(kept),
                  "exact_duplicates_removed": exact,
                  "near_duplicates_removed": near}


_PACKAGE_HASH: str | None = None


def _package_hash() -> str:
    global _PACKAGE_HASH
    if _PACKAGE_HASH is None:
        h = hashlib.sha1()
        from . import __version__
        h.update(f"pgnr/{__version__}\n".encode())
        pkg = Path(__file__).parent
        # rglob: subpackage modules count too; runtime versions count
        # because cached matrices are numpy/scipy-version sensitive.
        import sys
        h.update(f"py{sys.version_info[0]}.{sys.version_info[1]}"
                 f"/np{np.__version__}\n".encode())
        for module in sorted(pkg.rglob("*.py")):
            try:
                h.update(str(module.relative_to(pkg)).encode())
                h.update(hashlib.sha1(module.read_bytes()).digest())
            except OSError as exc:
                logger.debug("package hash: cannot read %s: %s", module, exc)
                continue
        import dataclasses
        h.update(json.dumps(dataclasses.asdict(SearchConfig()),
                            sort_keys=True, default=str).encode())
        _PACKAGE_HASH = h.hexdigest()
    return _PACKAGE_HASH


def _source_fingerprint(sources: Sequence[str]) -> str:
    """Recursive stat fingerprint: (path, mtime_ns, size) for every
    ingestible file.  Editing a deep file invalidates the cache;
    contents are never read here."""
    h = hashlib.sha1(_package_hash().encode())
    for source in _dedupe_source_paths(_normalise_sources(sources)):
        h.update(f"source|{source}\n".encode())
        if not source.exists():
            h.update(b"missing\n")
            continue
        for path in _iter_source_files(source):
            try:
                st = path.stat()
            except OSError as exc:
                logger.debug("fingerprint stat %s failed: %s", path, exc)
                continue
            h.update(f"{path}|{st.st_mtime_ns}|{st.st_size}\n".encode())
    return h.hexdigest()


def _load_documents_cached(sources: Sequence[str], state_dir: Path, *,
                           skeleton: bool = False
                           ) -> tuple[list[Document], dict[str, Any]]:
    """Load + dedupe documents, cached on disk by source fingerprint.

    Re-reading and re-deduping thousands of files on every CLI call made
    the brain too slow to use daily; the cache invalidates itself when
    any source file changes.  The ingest mode is part of the fingerprint,
    so a skeleton cache is never served as full text (or vice versa) —
    a later full onboard really does replace the skeleton.
    """
    cache = state_dir / "documents.pkl"
    fingerprint = _source_fingerprint(sources) + ("|skeleton" if skeleton else "|full")
    saved = _cache_read(state_dir, cache)
    if saved and saved.get("fingerprint") == fingerprint:
        return saved["documents"], saved["dedupe_report"]
    loaded = load_personal_sources(sources, skeleton=skeleton)
    if skeleton:
        # No dedupe on skeleton text: distinct documents sharing a title
        # would collapse into one.  Near-duplicate detection runs on the
        # later full ingest, where the real text exists.
        documents = loaded
        report = {"input": len(loaded), "kept": len(loaded),
                  "exact_duplicates_removed": 0, "near_duplicates_removed": 0,
                  "skeleton": True}
    else:
        documents, report = _dedupe(loaded)
    try:
        _cache_write(state_dir, cache,
                     {"fingerprint": fingerprint, "documents": documents,
                      "dedupe_report": report})
    except OSError as exc:
        logger.warning("document cache write failed (continuing "
                       "uncached): %s", exc)
    return documents, report
