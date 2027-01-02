"""Corpus loading and privacy-oriented text sanitisation.

The open-source package never ships a private corpus.  Users point it at a
directory of Markdown files that they own and are allowed to process.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .trust import SEED_SKILL_LABEL, annotate_trust, source_kind_for_path

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._\-]{10,}"),
    re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}"),  # JWT
    re.compile(r"(?i)(api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*\S+"),
    re.compile(r"(?:密码|口令|密钥)\s*[:：=]\s*\S+"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
]

# Secret-looking names are excluded by name at every layer (discovery AND
# ingestion) and never opened.  Any path segment may trigger it, so a
# ``secrets/`` directory protects everything under it.
SENSITIVE_NAME = re.compile(
    r"(\.env|secret|credential|password|passwd|api[_-]?key|token|"
    r"\.pem$|\.key$|id_rsa|id_ed25519|\.p12$|wallet|seed[_-]?phrase)",
    re.I)


def is_sensitive_path(path: str | Path) -> bool:
    """True if any segment of *path* looks secret-bearing."""
    return any(SENSITIVE_NAME.search(part) for part in Path(path).parts)

_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "site-packages"}


@dataclass(frozen=True)
class Document:
    """One Markdown document in a personal knowledge base."""

    doc_id: str          # path relative to the corpus root, POSIX style
    label: str           # first path component, or "root"
    title: str
    headings: tuple[str, ...]
    text: str
    mtime: float = 0.0
    # Trust tier of the source (see trust.TRUST_LEVELS) discounted by the
    # ingestion injection-risk scan; ``risk_flags`` names what tripped it.
    trust: float = 0.8
    source: str = "owner_file"
    risk: float = 0.0
    risk_flags: tuple[str, ...] = ()

    @property
    def query_text(self) -> str:
        """Title + early headings: the self-query used for evaluation."""
        return " ".join([self.title, *self.headings[1:5]]).strip()

    @property
    def stem(self) -> str:
        return Path(self.doc_id).stem.lower()


def sanitise(text: str) -> str:
    """Redact credential-looking strings before indexing.

    This is defence in depth, not a substitute for reviewing a corpus before
    publishing it.  See docs/PRIVACY.md.
    """
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def load_markdown_corpus(root: str | Path, *, max_chars: int = 20_000) -> list[Document]:
    """Load every ``.md`` file under *root* as a :class:`Document`.

    The label is the first directory below the root, which makes a folder
    layout such as ``finance/``, ``ai/``, ``security/`` act as categories.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root}")

    documents: list[Document] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS
                             and not d.startswith(".") and not is_sensitive_path(d))
        for filename in sorted(filenames):
            if not filename.lower().endswith(".md") or is_sensitive_path(filename):
                continue
            path = Path(dirpath) / filename
            try:
                raw = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue  # file vanished or unreadable mid-scan: skip, never crash
            if len(raw.strip()) < 20:
                continue
            text = sanitise(raw)[:max_chars]
            headings = tuple(h.strip() for h in re.findall(r"^#{1,3}\s+(.+)$", text, re.M))
            title = headings[0] if headings else path.stem.replace("-", " ").replace("_", " ")
            rel = path.relative_to(root).as_posix()
            parts = rel.split("/")
            label = parts[0] if len(parts) > 1 else "root"
            source = source_kind_for_path([root.name, *parts], root.name)
            if source == "seed_skill":
                # Isolated namespace: seed skills teach method, they are
                # not facts about the person (see trust.is_seed_skill).
                label = SEED_SKILL_LABEL
                rel = f"{SEED_SKILL_LABEL}/{rel}"
            scan = annotate_trust(text, source)
            documents.append(Document(
                rel, label, title, headings, text,
                trust=scan["trust"], source=source, risk=scan["risk"],
                risk_flags=tuple(scan["risk_flags"])))

    if len(documents) < 4:
        raise ValueError(f"corpus too small: {len(documents)} documents (need at least 4)")
    return documents


def chunk_document(text: str, *, target_chars: int = 260, max_chars: int = 900) -> list[str]:
    """Split a document into paragraph chunks for chunk-level retrieval."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 15]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(buf) + len(para) < target_chars:
            buf = f"{buf}\n{para}" if buf else para
        else:
            if buf:
                chunks.append(buf)
            buf = para[:max_chars]
    if buf:
        chunks.append(buf)
    return chunks or [text[:max_chars]]
