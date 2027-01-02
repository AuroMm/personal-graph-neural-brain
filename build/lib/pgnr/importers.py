"""Importers: PDF / DOCX / ChatGPT / Claude / Obsidian -> ``Document``.

Every importer returns the same ``corpus.Document`` objects the rest of
PGNR already consumes, so imported material joins the graph with the
same sanitisation, trust annotation and doc_id conventions as native
Markdown sources.  ``write_imported_markdown`` mirrors imported
documents to plain ``.md`` files, which is how they enter a
``PersonalBrain`` (its ingest whitelist stays md/txt/json/jsonl; the
mirror is inspectable and deletable by the owner).

Standard library only.  PDF text extraction is best-effort: an
installed ``pypdf`` / ``PyPDF2`` / ``fitz`` (PyMuPDF) is used when
present, otherwise a stdlib stream parser handles the common cases
(FlateDecode content streams, ``Tj``/``TJ``/``'``/``"`` text operators,
literal and hex strings).  CID-font PDFs without a ToUnicode map may
yield no text from the stdlib path; that raises with a hint instead of
silently importing gibberish.  DOCX is parsed with ``zipfile`` +
``xml.etree`` (no python-docx needed).

Safety, same policy as native ingest: sensitive-looking paths are
refused, file/zip/XML sizes are capped, zip entries are read by name
(never extracted to disk, so no path traversal), and XML documents
carrying entity declarations are refused.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import zipfile
import zlib
from pathlib import Path
from typing import Any, Iterable, Sequence
from xml.etree import ElementTree as ET

from .corpus import Document, is_sensitive_path, sanitise
from .trust import annotate_trust

logger = logging.getLogger(__name__)

_MAX_FILE_BYTES = 64 * 2**20        # refuse to slurp anything bigger
_MAX_ZIP_ENTRIES = 10_000
_MAX_ZIP_MEMBER_BYTES = 32 * 2**20  # per-member uncompressed cap
_MAX_TEXT_CHARS = 20_000            # same indexing cap as native ingest
_HEADING_RE = re.compile(r"^#{1,3}\s+(.+)$", re.M)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv",
              ".obsidian", ".trash", ".smart-env"}

IMPORTABLE_SUFFIXES = (".pdf", ".docx", ".md", ".txt", ".json", ".jsonl",
                       ".zip")


def _slug(text: str, *, fallback: str = "document") -> str:
    slug = _SLUG_RE.sub("-", (text or "").lower()).strip("-")[:60].strip("-")
    return slug or fallback


def _make_document(*, namespace: str, title: str, text: str, label: str,
                   source: str, mtime: float = 0.0,
                   max_chars: int = _MAX_TEXT_CHARS,
                   unique_key: str = "") -> Document | None:
    """One sanitised, trust-annotated Document (None if effectively empty)."""
    text = sanitise(text or "").strip()[:max_chars]
    if len(text) < 10:
        return None
    title = re.sub(r"\s+", " ", title or "").strip()[:160] or "Untitled"
    if not text.startswith("#"):
        text = f"# {title}\n\n{text}"[:max_chars]
    headings = tuple(h.strip() for h in _HEADING_RE.findall(text))
    digest = hashlib.sha1(
        (unique_key or text).encode("utf-8", "ignore")).hexdigest()[:8]
    doc_id = f"{namespace}/{_slug(title)}-{digest}.md"
    scan = annotate_trust(text, source)
    return Document(doc_id, label, title, headings, text, mtime=mtime,
                    trust=scan["trust"], source=source, risk=scan["risk"],
                    risk_flags=tuple(scan["risk_flags"]))


def _check_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if is_sensitive_path(path):
        raise ValueError(f"refusing sensitive-looking path: {path}")
    if not path.exists():
        raise FileNotFoundError(f"import path not found: {path}")
    if path.is_file() and path.stat().st_size > _MAX_FILE_BYTES:
        raise ValueError(
            f"file too large to import (> {_MAX_FILE_BYTES} bytes): {path}")
    return path


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


# --------------------------------------------------------------------- DOCX
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_CP = "{http://schemas.openxmlformats.org/package/2006/metadata/core-properties}"
_DC = "{http://purl.org/dc/elements/1.1/}"


def _zip_member(zf: zipfile.ZipFile, name: str) -> bytes | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.file_size > _MAX_ZIP_MEMBER_BYTES:
        raise ValueError(f"zip member too large: {name}")
    return zf.read(name)


def _parse_xml(data: bytes, *, what: str) -> ET.Element:
    # ElementTree does not resolve external entities, but internal
    # entity expansion (billion laughs) is refused outright.
    head = data[:4096].upper()
    if b"<!ENTITY" in head or b"<!DOCTYPE" in head and b"[" in head:
        raise ValueError(f"{what}: XML entity declarations are refused")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError(f"{what}: unparseable XML ({exc})") from exc


def _docx_paragraph_text(p: ET.Element) -> str:
    parts: list[str] = []
    for node in p.iter():
        if node.tag == f"{_W}t":
            parts.append(node.text or "")
        elif node.tag == f"{_W}tab":
            parts.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _docx_heading_level(p: ET.Element) -> int:
    style = p.find(f"./{_W}pPr/{_W}pStyle")
    if style is None:
        return 0
    value = (style.get(f"{_W}val") or "").lower().replace(" ", "")
    match = re.fullmatch(r"heading([1-6])", value)
    if match:
        return min(int(match.group(1)), 3)
    return 1 if value == "title" else 0


def import_docx(path: str | Path, *, label: str = "docx",
                source: str = "owner_file") -> list[Document]:
    """DOCX via stdlib zip+XML: headings, paragraphs and tables."""
    path = _check_path(Path(path))
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"not a valid .docx (zip) file: {path}") from exc
    with zf:
        if len(zf.namelist()) > _MAX_ZIP_ENTRIES:
            raise ValueError(f"docx has too many zip entries: {path}")
        raw = _zip_member(zf, "word/document.xml")
        if raw is None:
            raise ValueError(f"docx without word/document.xml: {path}")
        root = _parse_xml(raw, what=str(path))
        title = ""
        core = _zip_member(zf, "docProps/core.xml")
        if core:
            try:
                core_root = _parse_xml(core, what=f"{path} core.xml")
                node = core_root.find(f"{_DC}title")
                title = (node.text or "").strip() if node is not None else ""
            except ValueError:
                title = ""  # metadata is a nicety, never fatal
    body = root.find(f"{_W}body")
    if body is None:
        raise ValueError(f"docx without a document body: {path}")
    lines: list[str] = []
    for child in body:
        if child.tag == f"{_W}p":
            text = _docx_paragraph_text(child)
            if not text:
                continue
            level = _docx_heading_level(child)
            lines.append(f"{'#' * level} {text}" if level else text)
            if level == 1 and not title:
                title = text
        elif child.tag == f"{_W}tbl":
            for row in child.findall(f"{_W}tr"):
                cells = [" ".join(_docx_paragraph_text(p)
                                  for p in cell.findall(f"{_W}p")).strip()
                         for cell in row.findall(f"{_W}tc")]
                if any(cells):
                    lines.append(" | ".join(cells))
    title = title or path.stem.replace("-", " ").replace("_", " ")
    doc = _make_document(namespace="docx", title=title,
                         text="\n\n".join(lines), label=label, source=source,
                         mtime=_mtime(path), unique_key=str(path.resolve()))
    return [doc] if doc else []


# ---------------------------------------------------------------------- PDF
def _pdf_unescape(raw: bytes) -> bytes:
    out = bytearray()
    i = 0
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8,
               ord("f"): 12, ord("("): 40, ord(")"): 41, ord("\\"): 92}
    while i < len(raw):
        byte = raw[i]
        if byte == 0x5C and i + 1 < len(raw):  # backslash
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
            elif 0x30 <= nxt <= 0x37:  # up to 3 octal digits
                j = i + 1
                value = 0
                while j < len(raw) and j < i + 4 and 0x30 <= raw[j] <= 0x37:
                    value = value * 8 + (raw[j] - 0x30)
                    j += 1
                out.append(value & 0xFF)
                i = j
            elif nxt in (10, 13):  # line continuation
                i += 2
                if nxt == 13 and i < len(raw) and raw[i] == 10:
                    i += 1
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(byte)
            i += 1
    return bytes(out)


def _pdf_decode_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", "ignore")
    if len(raw) >= 4 and raw[0] == 0 and raw[2] == 0 and raw[1] != 0:
        # UTF-16BE without BOM (common for hex strings).
        return raw.decode("utf-16-be", "ignore")
    return raw.decode("latin-1", "ignore")


def _pdf_literal_at(data: bytes, start: int) -> tuple[str, int]:
    """Parse a ``(literal)`` string at *start*; return (text, next_index)."""
    depth, i, buf = 1, start + 1, bytearray()
    while i < len(data) and depth:
        byte = data[i]
        if byte == 0x5C and i + 1 < len(data):
            buf += data[i:i + 2]
            i += 2
            continue
        if byte == 0x28:
            depth += 1
        elif byte == 0x29:
            depth -= 1
            if depth == 0:
                i += 1
                break
        buf.append(byte)
        i += 1
    return _pdf_decode_bytes(_pdf_unescape(bytes(buf))), i


def _pdf_content_text(content: bytes) -> str:
    """Text-showing operators from one (decompressed) content stream."""
    pieces: list[str] = []
    i, n = 0, len(content)
    pending: list[str] = []  # strings seen since the last operator
    while i < n:
        byte = content[i]
        if byte == 0x28:  # (literal)
            text, i = _pdf_literal_at(content, i)
            pending.append(text)
            continue
        if byte == 0x3C and i + 1 < n and content[i + 1] != 0x3C:  # <hex>
            end = content.find(b">", i)
            if end == -1:
                break
            hexs = re.sub(rb"\s+", b"", content[i + 1:end])
            if len(hexs) % 2:
                hexs += b"0"
            try:
                pending.append(_pdf_decode_bytes(bytes.fromhex(
                    hexs.decode("ascii", "ignore"))))
            except ValueError:
                pass
            i = end + 1
            continue
        match = re.match(rb"(Tj|TJ|'|\"|Td|TD|T\*|ET)\b", content[i:i + 4])
        if match:
            op = match.group(1).decode()
            if op in ("Tj", "TJ", "'", '"'):
                if op in ("'", '"'):
                    pieces.append("\n")
                pieces.append("".join(pending))
                pieces.append(" ")
            elif op in ("Td", "TD", "T*", "ET"):
                pieces.append("\n")
            pending = []
            i += len(match.group(1))
            continue
        i += 1
    text = "".join(pieces)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def _pdf_text_stdlib(data: bytes) -> str:
    pages: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        raw = match.group(1)
        try:
            content = zlib.decompress(raw)
        except zlib.error:
            content = raw  # uncompressed stream
        if b"Tj" not in content and b"TJ" not in content:
            continue  # font/image/metadata stream, not page content
        text = _pdf_content_text(content)
        if text:
            pages.append(text)
    return "\n\n".join(pages).strip()


def _pdf_text_optional(path: Path) -> str | None:
    """pypdf / PyPDF2 / PyMuPDF when installed; None when unavailable."""
    for module_name in ("pypdf", "PyPDF2"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        reader = module.PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "")
                           for page in reader.pages).strip()
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return None
    with fitz.open(str(path)) as doc:
        return "\n\n".join(page.get_text() for page in doc).strip()


def _pdf_title(data: bytes) -> str:
    match = re.search(rb"/Title\s*\(", data)
    if match:
        text, _ = _pdf_literal_at(data, match.end() - 1)
        return text.strip()
    match = re.search(rb"/Title\s*<([0-9A-Fa-f\s]+)>", data)
    if match:
        hexs = re.sub(rb"\s+", b"", match.group(1))
        if len(hexs) % 2:
            hexs += b"0"
        try:
            return _pdf_decode_bytes(bytes.fromhex(hexs.decode())).strip()
        except ValueError:
            return ""
    return ""


def import_pdf(path: str | Path, *, label: str = "pdf",
               source: str = "owner_file") -> list[Document]:
    """PDF text: optional library if installed, else stdlib best-effort."""
    path = _check_path(Path(path))
    data = path.read_bytes()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"not a PDF file: {path}")
    text = None
    try:
        text = _pdf_text_optional(path)
    except Exception as exc:  # a broken optional parser must not kill import
        logger.debug("optional PDF parser failed for %s: %s", path, exc)
    if not text:
        text = _pdf_text_stdlib(data)
    if len(text.strip()) < 10:
        raise ValueError(
            f"no extractable text in {path} (scanned image or CID-font "
            "PDF?); install pypdf for fuller extraction, or OCR it first")
    title = _pdf_title(data) or path.stem.replace("-", " ").replace("_", " ")
    doc = _make_document(namespace="pdf", title=title, text=text,
                         label=label, source=source, mtime=_mtime(path),
                         unique_key=str(path.resolve()))
    return [doc] if doc else []


# ------------------------------------------------------- conversation exports
def _parts_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        parts = content.get("parts")
        if isinstance(parts, list):
            return "\n".join(_parts_text(p) for p in parts if _parts_text(p))
        return str(content.get("text") or "")
    if isinstance(content, list):
        return "\n".join(t for t in (_parts_text(c) for c in content) if t)
    return ""


def _conversation_document(*, namespace: str, label: str, title: str,
                           turns: list[tuple[str, str]], source: str,
                           unique_key: str) -> Document | None:
    body = "\n\n".join(f"{role}: {text.strip()}"
                       for role, text in turns if text and text.strip())
    return _make_document(namespace=namespace, title=title or "Conversation",
                          text=body, label=label, source=source,
                          unique_key=unique_key)


def _chatgpt_documents(data: Any, *, source: str) -> list[Document]:
    conversations = data if isinstance(data, list) else [data]
    docs: list[Document] = []
    for conv in conversations:
        if not isinstance(conv, dict) or not isinstance(
                conv.get("mapping"), dict):
            continue
        messages = []
        for node in conv["mapping"].values():
            message = (node or {}).get("message") or {}
            role = ((message.get("author") or {}).get("role") or "").lower()
            if role in ("system", "tool", ""):
                continue
            text = _parts_text(message.get("content")).strip()
            if text:
                messages.append((message.get("create_time") or 0,
                                 "user" if role == "user" else "assistant",
                                 text))
        messages.sort(key=lambda item: item[0])
        doc = _conversation_document(
            namespace="chatgpt", label="chatgpt",
            title=str(conv.get("title") or "ChatGPT conversation"),
            turns=[(role, text) for _, role, text in messages],
            source=source,
            unique_key=f"chatgpt:{conv.get('id') or conv.get('title')}")
        if doc:
            docs.append(doc)
    return docs


def _claude_documents(data: Any, *, source: str) -> list[Document]:
    if isinstance(data, dict):
        conversations = data.get("conversations") or [data]
    else:
        conversations = data
    docs: list[Document] = []
    for conv in conversations if isinstance(conversations, list) else []:
        if not isinstance(conv, dict):
            continue
        raw_messages = conv.get("chat_messages") or conv.get("messages") or []
        if not isinstance(raw_messages, list) or not raw_messages:
            continue
        turns: list[tuple[str, str]] = []
        for message in raw_messages:
            if not isinstance(message, dict):
                continue
            sender = str(message.get("sender") or message.get("role")
                         or "").lower()
            role = "user" if sender in ("human", "user") else "assistant"
            text = (message.get("text") or _parts_text(message.get("content"))
                    or "").strip()
            if text:
                turns.append((role, text))
        doc = _conversation_document(
            namespace="claude", label="claude",
            title=str(conv.get("name") or conv.get("title")
                      or "Claude conversation"),
            turns=turns, source=source,
            unique_key=f"claude:{conv.get('uuid') or conv.get('name')}")
        if doc:
            docs.append(doc)
    return docs


def detect_conversation_format(data: Any) -> str | None:
    """``"chatgpt"`` / ``"claude"`` / None for a parsed JSON export."""
    items = data if isinstance(data, list) else [data]
    if isinstance(data, dict) and isinstance(data.get("conversations"), list):
        items = data["conversations"]
    for item in items:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("mapping"), dict):
            return "chatgpt"
        if isinstance(item.get("chat_messages"), list):
            return "claude"
    return None


def _load_json_export(path: Path) -> Any:
    """Parsed JSON from a .json file or an export .zip (conversations.json)."""
    if path.suffix.lower() == ".zip":
        try:
            zf = zipfile.ZipFile(path)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"not a valid zip export: {path}") from exc
        with zf:
            names = zf.namelist()
            if len(names) > _MAX_ZIP_ENTRIES:
                raise ValueError(f"export zip has too many entries: {path}")
            candidates = [n for n in names
                          if Path(n).name == "conversations.json"]
            candidates += [n for n in names if n.lower().endswith(".json")
                           and n not in candidates]
            for name in candidates:
                raw = _zip_member(zf, name)
                if raw is None:
                    continue
                try:
                    data = json.loads(raw.decode("utf-8", "ignore"))
                except (json.JSONDecodeError, RecursionError):
                    continue
                if detect_conversation_format(data):
                    return data
        raise ValueError(f"no ChatGPT/Claude conversations.json in {path}")
    raw = path.read_text(encoding="utf-8", errors="ignore")
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"not valid JSON: {path} ({exc})") from exc


def import_conversation_export(path: str | Path, *,
                               source: str = "owner_file") -> list[Document]:
    """ChatGPT or Claude export (.json or .zip), auto-detected.

    One Document per conversation, turns labelled user/assistant,
    system/tool turns dropped.  Raises if the shape is neither.
    """
    path = _check_path(Path(path))
    data = _load_json_export(path)
    fmt = detect_conversation_format(data)
    if fmt == "chatgpt":
        return _chatgpt_documents(data, source=source)
    if fmt == "claude":
        return _claude_documents(data, source=source)
    raise ValueError(
        f"unrecognised conversation export (not ChatGPT/Claude shape): {path}")


def import_chatgpt_export(path: str | Path, *,
                          source: str = "owner_file") -> list[Document]:
    path = _check_path(Path(path))
    docs = _chatgpt_documents(_load_json_export(path), source=source)
    if not docs:
        raise ValueError(f"no ChatGPT conversations found in {path}")
    return docs


def import_claude_export(path: str | Path, *,
                         source: str = "owner_file") -> list[Document]:
    path = _check_path(Path(path))
    docs = _claude_documents(_load_json_export(path), source=source)
    if not docs:
        raise ValueError(f"no Claude conversations found in {path}")
    return docs


# ------------------------------------------------------------------ Obsidian
def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Minimal YAML frontmatter: ``key: value`` and ``- item`` lists."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    meta: dict[str, Any] = {}
    current: str | None = None
    for line in text[3:end].splitlines():
        item = re.match(r"^\s*-\s+(.+)$", line)
        if item and current:
            meta.setdefault(current, [])
            if isinstance(meta[current], list):
                meta[current].append(item.group(1).strip().strip("\"'"))
            continue
        pair = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if pair:
            current = pair.group(1).lower()
            value = pair.group(2).strip()
            if value.startswith("[") and value.endswith("]"):
                meta[current] = [v.strip().strip("\"'")
                                 for v in value[1:-1].split(",") if v.strip()]
            elif value:
                meta[current] = value.strip("\"'")
            else:
                meta[current] = []
    body = text[end + 4:].lstrip("\n")
    return meta, body


def _obsidian_document(path: Path, vault: Path, *,
                       source: str) -> Document | None:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    meta, body = _parse_frontmatter(raw)
    if len(body.strip()) < 10:
        return None
    headings = tuple(h.strip() for h in _HEADING_RE.findall(body))
    title = str(meta.get("title") or (headings[0] if headings else "")
                or path.stem.replace("-", " ").replace("_", " "))
    tags = meta.get("tags") or meta.get("tag") or []
    if isinstance(tags, str):
        tags = [tags]
    # Keep [[wikilinks]] verbatim: readable, and the graph can travel
    # along them by target name.  Tags become a searchable footer line.
    text = body.strip()
    if tags:
        text += "\n\nTags: " + " ".join(f"#{t}" for t in tags)
    rel = path.relative_to(vault)
    label = rel.parts[0] if len(rel.parts) > 1 else "obsidian"
    doc = _make_document(namespace="obsidian", title=title, text=text,
                         label=label, source=source, mtime=_mtime(path),
                         unique_key=str(path.resolve()))
    return doc


def import_obsidian_vault(path: str | Path, *,
                          source: str = "owner_file") -> list[Document]:
    """An Obsidian vault (or single note): frontmatter, tags, wikilinks.

    ``.obsidian/`` config, trash and sensitive-named notes are skipped;
    symlinks escaping the vault are refused, as in native ingest.
    """
    path = _check_path(Path(path))
    if path.is_file():
        doc = _obsidian_document(path, path.parent, source=source)
        return [doc] if doc else []
    if not path.is_dir():
        raise ValueError(f"obsidian vault is not a directory: {path}")
    root_real = path.resolve()
    docs: list[Document] = []
    for candidate in sorted(path.rglob("*.md")):
        parts = candidate.relative_to(path).parts
        if any(part in _SKIP_DIRS or part.startswith(".") for part in parts):
            continue
        if is_sensitive_path(candidate):
            continue
        try:
            real = candidate.resolve(strict=True)
        except OSError:
            continue
        if not real.is_relative_to(root_real) or is_sensitive_path(real):
            continue
        doc = _obsidian_document(candidate, path, source=source)
        if doc:
            docs.append(doc)
    return docs


# --------------------------------------------------------------- unified entry
def _import_text_file(path: Path, *, source: str) -> list[Document]:
    raw = path.read_text(encoding="utf-8", errors="ignore")[:64_000]
    headings = tuple(h.strip() for h in _HEADING_RE.findall(raw))
    title = headings[0] if headings else path.stem.replace("-", " ") \
        .replace("_", " ")
    label = path.parent.name or "root"
    doc = _make_document(namespace="import", title=title, text=raw,
                         label=label, source=source, mtime=_mtime(path),
                         unique_key=str(path.resolve()))
    return [doc] if doc else []


def import_path(path: str | Path, *, source: str = "owner_file",
                obsidian: bool = False) -> list[Document]:
    """Import one file or directory, dispatching on shape.

    Directories: an Obsidian vault when ``obsidian=True`` or a
    ``.obsidian/`` folder is present; otherwise every importable file
    under it (unsupported/sensitive files skipped, per-file failures
    logged and skipped so one bad file cannot sink a batch).
    Single files dispatch by suffix; ``.json``/``.zip`` must be a
    ChatGPT/Claude export.
    """
    path = _check_path(Path(path))
    if path.is_dir():
        if obsidian or (path / ".obsidian").is_dir():
            return import_obsidian_vault(path, source=source)
        docs: list[Document] = []
        for candidate in sorted(path.rglob("*")):
            if not candidate.is_file():
                continue
            parts = candidate.relative_to(path).parts
            if any(part in _SKIP_DIRS or part.startswith(".")
                   for part in parts):
                continue
            if candidate.suffix.lower() not in IMPORTABLE_SUFFIXES:
                continue
            if is_sensitive_path(candidate):
                continue
            try:
                docs.extend(import_path(candidate, source=source))
            except (ValueError, OSError) as exc:
                logger.warning("skipping %s: %s", candidate, exc)
        return _dedupe_doc_ids(docs)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return import_pdf(path, source=source)
    if suffix == ".docx":
        return import_docx(path, source=source)
    if suffix in (".json", ".zip"):
        return import_conversation_export(path, source=source)
    if suffix == ".md" and obsidian:
        return import_obsidian_vault(path, source=source)
    if suffix in (".md", ".txt"):
        return _import_text_file(path, source=source)
    raise ValueError(
        f"unsupported import type {suffix or '(none)'}: {path} "
        f"(supported: {', '.join(IMPORTABLE_SUFFIXES)})")


def _dedupe_doc_ids(documents: Iterable[Document]) -> list[Document]:
    seen: set[str] = set()
    out: list[Document] = []
    for doc in documents:
        if doc.doc_id in seen:
            continue
        seen.add(doc.doc_id)
        out.append(doc)
    return out


def import_paths(paths: Sequence[str | Path], *,
                 source: str = "owner_file",
                 obsidian: bool = False) -> list[Document]:
    """Import several paths into one deduplicated document list."""
    docs: list[Document] = []
    for path in paths:
        docs.extend(import_path(path, source=source, obsidian=obsidian))
    return _dedupe_doc_ids(docs)


def write_imported_markdown(documents: Sequence[Document],
                            dest: str | Path) -> list[Path]:
    """Mirror imported documents as ``.md`` files under *dest*.

    This is the bridge into ``PersonalBrain``: point a brain source at
    *dest* and the imported material is ingested (and consent-checked)
    like any other owner file.  File names derive from the doc_id, so
    re-importing overwrites the same mirror file instead of piling up
    copies.  A provenance header records the original doc_id/label.
    """
    dest = Path(dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for doc in documents:
        rel = Path(doc.doc_id)
        target = dest / rel
        # doc_ids are generated above, but never trust one blindly.
        if not target.resolve().is_relative_to(dest.resolve()):
            target = dest / f"{_slug(doc.title)}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        header = (f"<!-- pgnr-import doc_id={doc.doc_id} "
                  f"label={doc.label} source={doc.source} -->\n")
        target.write_text(header + doc.text.rstrip() + "\n",
                          encoding="utf-8")
        written.append(target)
    return written
