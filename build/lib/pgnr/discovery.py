"""Auto-discovery and onboarding: the agent finds its person's material.

This is the heart of the skill.  When an agent installs PGNR it should not
wait for the person to hand it file paths.  It should:

1. **Discover** — scan the places agents actually keep things (their own
   workspace, memory files, skill folders, notes, exported conversations)
   and inventory what exists: how many documents, how big, what kind.
2. **Ask** — show the person the inventory and get consent.  Discovery reads
   directory listings and file sizes only; nothing is ingested, indexed or
   sent anywhere before consent.  Secret-looking files (.env, keys,
   credentials) are excluded by name and never opened.
3. **Ingest + train** — everything consented goes into the graph, retrieval
   weights are searched on the person's own corpus, and a smoke query
   verifies the brain can actually answer.
4. **Report** — maturity score, what was learned, what would help next.

``discover()`` is read-only.  ``onboard()`` is the only function that builds
state, and it takes an explicit source list — the CLI requires ``--yes`` or
an interactive confirmation before calling it.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .corpus import SENSITIVE_NAME as _SENSITIVE, is_sensitive_path
from .ingest_feedback import estimate_ingest, mcp_config_snippet
from .personal import (PersonalBrain, _atomic_write_bytes, _dedupe_source_paths,
                       _file_lock, _normalise_sources)

_DOC_SUFFIXES = {".md", ".txt", ".jsonl", ".json"}
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv",
              "site-packages", ".cache", "dist", "build", ".next"}
# Well-known agent layouts.  (relative path, kind, label)
_KNOWN_LAYOUTS: list[tuple[str, str, str]] = [
    # OpenClaw-style workspaces
    (".openclaw/workspace", "workspace", "OpenClaw workspace (memory + skills + notes)"),
    # Claude Code
    (".claude/projects", "conversations", "Claude Code project memory"),
    ("CLAUDE.md", "memory", "Claude project instructions"),
    (".claude/CLAUDE.md", "memory", "Claude user instructions"),
    # Codex / generic AGENTS.md
    ("AGENTS.md", "memory", "Agent instructions (AGENTS.md)"),
    (".codex", "workspace", "Codex home"),
    # Cursor rules
    (".cursor/rules", "skills", "Cursor rules"),
    # Generic personal knowledge layouts
    ("MEMORY.md", "memory", "Long-term memory file"),
    ("memory", "memory", "Memory folder"),
    ("skills", "skills", "Skills folder"),
    ("notes", "notes", "Notes"),
    ("knowledge", "notes", "Knowledge base"),
    ("docs", "notes", "Documents"),
    ("journal", "notes", "Journal"),
    ("conversations.json", "conversations", "Chat export (conversations.json)"),
    ("chatgpt-export", "conversations", "ChatGPT export"),
]


@dataclass
class Candidate:
    path: str
    kind: str            # memory | skills | notes | conversations | workspace
    label: str
    documents: int = 0
    bytes: int = 0
    sensitive_excluded: int = 0
    confidence: str = "known-layout"   # known-layout | scanned
    breakdown: dict = field(default_factory=dict)
    deep: dict | None = None

    def to_dict(self) -> dict:
        return {**self.__dict__, "megabytes": round(self.bytes / 1e6, 2)}


def _inventory(path: Path) -> tuple[int, int, int, dict]:
    """Count documents/bytes under *path* without reading file contents."""
    docs = size = sensitive = 0
    breakdown: dict[str, int] = {}
    if path.is_file():
        if is_sensitive_path(path) or path.name.startswith("."):
            return 0, 0, 1, breakdown
        try:
            real = path.resolve(strict=True)
        except OSError:
            return 0, 0, 0, breakdown
        if is_sensitive_path(real):
            return 0, 0, 1, breakdown
        ok = path.suffix.lower() in _DOC_SUFFIXES
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        return (1, size, 0, breakdown) if ok else (0, 0, 0, breakdown)
    root_real = path.resolve()
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS
                       and not d.startswith(".") and not is_sensitive_path(d)
                       and not (Path(dirpath) / d).is_symlink()]
        for name in filenames:
            if is_sensitive_path(Path(dirpath) / name):
                sensitive += 1
                continue
            if name.startswith("."):
                continue
            try:
                real = (Path(dirpath) / name).resolve(strict=True)
            except OSError:
                continue
            if is_sensitive_path(real) or not real.is_relative_to(root_real):
                sensitive += 1
                continue
            if Path(name).suffix.lower() in _DOC_SUFFIXES:
                docs += 1
                rel = (Path(dirpath) / name).relative_to(path)
                top = rel.parts[0] if len(rel.parts) > 1 else "(root files)"
                breakdown[top] = breakdown.get(top, 0) + 1
                try:
                    size += (Path(dirpath) / name).stat().st_size
                except OSError:
                    pass
    return docs, size, sensitive, breakdown


def discover(roots: list[str | Path] | None = None, *, max_depth: int = 3,
             deep: bool = False) -> dict:
    """Inventory candidate sources under *roots* (default: cwd + home).

    Read-only: directory listings and file sizes.  Returns candidates sorted
    by kind then size, with totals, so the agent can show the person exactly
    what it found and ask before ingesting anything.
    """
    explicit_roots = roots is not None
    if roots is None:
        roots = [Path.cwd(), Path.home()]
    roots = _normalise_sources(roots)
    seen: set[str] = set()
    candidates: list[Candidate] = []

    def consider(path: Path, kind: str, label: str, confidence: str) -> None:
        if not path.exists():
            return
        resolved = str(path.expanduser().resolve())
        # A parent candidate already covers its children; skip duplicates
        # and anything already inside an accepted candidate.
        if resolved in seen or any(resolved.startswith(s + os.sep) for s in seen):
            return
        docs, size, sensitive, breakdown = _inventory(Path(resolved))
        if docs == 0:
            return
        # A newly found parent replaces already-accepted children (e.g.
        # cwd was ~/.openclaw/workspace/memory, then home reveals the
        # whole workspace): never discard the parent and lose the rest.
        children = [s for s in seen if s.startswith(resolved + os.sep)]
        if children:
            candidates[:] = [c for c in candidates if c.path not in children]
            seen.difference_update(children)
        seen.add(resolved)
        candidates.append(Candidate(resolved, kind, label, docs, size, sensitive, confidence, breakdown))

    _ROOT_KINDS = {"memory": "memory", "skills": "skills", "custom-skills": "skills",
                   "notes": "notes", "knowledge": "notes", "docs": "notes",
                   "journal": "notes"}
    for root in roots:
        root = Path(root).expanduser()
        if not root.exists():
            continue
        # The root itself may BE the material folder (e.g. --root ~/knowledge
        # or --root ~/custom-skills): recognise it by name, or when no known
        # layout inside it matched and it directly holds documents.
        before = len(candidates)
        for rel, kind, label in _KNOWN_LAYOUTS:
            consider(root / rel, kind, label, "known-layout")
        # Root-itself fallback only for explicit --root: default roots
        # (cwd + home) must never turn the whole home directory into a
        # candidate just because no known layout matched.
        if explicit_roots and root.is_dir() and (root.name in _ROOT_KINDS or len(candidates) == before):
            kind = _ROOT_KINDS.get(root.name, "notes")
            consider(root, kind, f"{root.name} (root folder)", "scanned")
        # Obsidian vaults anywhere shallow under the root.
        if root.is_dir():
            for dirpath, dirnames, _ in os.walk(root):
                depth = len(Path(dirpath).relative_to(root).parts)
                if depth > max_depth:
                    dirnames[:] = []
                    continue
                dirnames[:] = [d for d in dirnames
                               if d not in _SKIP_DIRS and not d.startswith(".")]
                if (Path(dirpath) / ".obsidian").is_dir():
                    consider(Path(dirpath), "notes", "Obsidian vault", "scanned")
                    dirnames[:] = []

    if deep:
        # Opt-in deeper look: read headings/first lines only, to classify
        # topics and freshness before the person decides.  Still local,
        # still nothing ingested.
        for candidate in candidates:
            candidate.deep = _deep_scan(Path(candidate.path))
    order = {"memory": 0, "skills": 1, "notes": 2, "conversations": 3, "workspace": 4}
    candidates.sort(key=lambda c: (order.get(c.kind, 9), -c.documents))
    total_docs = sum(c.documents for c in candidates)
    total_bytes = sum(c.bytes for c in candidates)
    return {
        "candidates": [c.to_dict() for c in candidates],
        "total_documents": total_docs,
        "total_megabytes": round(total_bytes / 1e6, 2),
        "sensitive_files_excluded": sum(c.sensitive_excluded for c in candidates),
        "recommendation": _recommend(candidates),
        # Pre-ingest cost estimate (formula inside each estimate), shown
        # BEFORE consent so the person can choose full vs skeleton first.
        "ingest_estimate": estimate_ingest(total_docs, total_bytes),
        "skeleton_estimate": estimate_ingest(total_docs, total_bytes, fast=True),
        "estimated_train_seconds": estimate_ingest(
            total_docs, total_bytes)["train_seconds"],
        "note": "Discovery is read-only. Nothing is ingested until the person "
                "consents to specific sources. Secret-looking files are "
                "excluded by name and never opened.",
    }


def bundled_seed_skills() -> Path | None:
    """Starter skills shipped with the package, so a fresh install can train.

    Without seed material, a new agent has nothing to learn from until the
    person feeds it.  The seed skills are distilled, original write-ups of
    the methods this project was built with; the person's own material
    outranks them through explicit memory and feedback.
    """
    candidates = [Path(__file__).resolve().parent / "seed-skills",
                  Path(__file__).resolve().parents[2] / "seed-skills"]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def onboard(sources: list[str | Path], state_dir: str | Path = ".pgnr", *,
            train_rounds: int = 60, include_seed: bool = True, log=print,
            fast: bool = False) -> dict:
    """Ingest consented sources, build the graph, train, and verify.

    Training here means: build the heterogeneous graph over everything,
    search retrieval weights on the person's own corpus (held-out protocol),
    and keep the winning configuration in the state directory.  If the corpus
    has too few cross-references for held-out evaluation, onboarding still
    completes with default weights and says so — the brain works from day
    one and improves through feedback either way.

    Layered ingest: ``fast=True`` builds a skeleton graph only (title /
    category / headings / entities from each file's head; full-text
    chunking and weight search skipped) so the brain is usable in
    seconds, labelled ``mode="skeleton"`` in state, config and report.
    A later full ``onboard`` on the same state dir upgrades it in place —
    facts, affinities and traces survive, only the document text and
    graph are rebuilt.  Either way a cost estimate (file count/size ->
    seconds + memory, formula included) is computed and logged BEFORE
    anything is ingested.
    """
    started = time.time()
    sources = _dedupe_source_paths(_normalise_sources(sources))
    seed = bundled_seed_skills() if include_seed else None
    if seed is not None and seed.resolve() not in [q.resolve() for q in sources]:
        sources.append(seed)
        log(f"including bundled seed skills (part of the consented source "
            f"list below): {seed}")
    # Pre-ingest estimate from inventory only (no file contents read).
    est_docs = est_bytes = 0
    for source in sources:
        docs, size, _sensitive, _breakdown = _inventory(Path(source).expanduser())
        est_docs += docs
        est_bytes += size
    estimate = estimate_ingest(est_docs, est_bytes, fast=fast,
                               train_rounds=train_rounds)
    log(f"ingest estimate ({estimate['mode']}): ~{estimate['total_seconds']}s, "
        f"~{estimate['memory_mb']} MB for {est_docs} documents "
        f"({estimate['megabytes']} MB) [{estimate['formula']}]")
    # Consent is recorded BEFORE anything is ingested, and the recorded
    # list includes the bundled seed skills — no silent additions.
    consent_sources = [str(Path(s).expanduser().resolve()) for s in sources]
    state_path = Path(state_dir).expanduser()
    state_path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(state_path, 0o700)
    except OSError:
        pass
    state_file = state_path / "brain_state.json"
    with _file_lock(state_path / ".lock"):
        existing = {}
        if state_file.exists():
            try:
                existing = json.loads(state_file.read_text(encoding="utf-8"))
                if not isinstance(existing, dict):
                    raise ValueError("state is not a JSON object")
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                backup = state_file.with_suffix(".json.corrupt")
                os.replace(state_file, backup)
                raise RuntimeError(
                    f"brain state corrupt ({exc}); preserved at {backup}") from exc
        existing["consent"] = {
            "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "sources": consent_sources, "note": "onboard"}
        _atomic_write_bytes(
            state_file,
            json.dumps(existing, ensure_ascii=False).encode("utf-8"), 0o600)
    brain = PersonalBrain(sources, state_dir, skeleton=fast)
    stats = brain.retriever.graph_stats
    mode = "skeleton" if fast else "full"
    log(f"ingested {stats['documents']} documents ({mode} mode) -> graph with "
        f"{stats['nodes']} nodes, {stats['edges']} edges, "
        f"{stats['fact_pairs_total']} cross-references")
    trained = None
    if fast:
        log("skeleton mode: full-text chunking and weight search skipped; "
            "run a full onboard later to upgrade (learned state survives)")
    elif stats["fact_pairs_total"] >= 10 and train_rounds > 0:
        model = brain.train(rounds=train_rounds, log=log)
        trained = {"test": model["test"], "protocol": model["protocol"],
                   "rounds": model["rounds_run"]}
    else:
        log("too few cross-references for held-out weight search; "
            "using default weights (feedback learning still active)")
    # Smoke query: prove the brain can answer before declaring success.
    profile = brain.profile()
    probe = (profile["recent_topics"] or
             [c["entity"] for c in profile["top_concepts"][:3]] or ["notes"])
    smoke_query = " ".join(probe[:3])
    smoke_hits = brain.rank(smoke_query, top_k=3)
    config = {
        "sources": brain.sources, "state_dir": str(Path(state_dir).expanduser()),
        "onboarded_at": _dt.datetime.now(_dt.timezone.utc).isoformat(
            timespec="seconds"),
        "mode": mode, "ingest_estimate": estimate,
        "graph_stats": stats, "trained": trained,
        "maturity": profile["maturity"],
    }
    config_path = Path(state_dir).expanduser() / "config.json"
    _atomic_write_bytes(
        config_path,
        json.dumps(config, ensure_ascii=False, indent=1).encode("utf-8"), 0o600)
    # Manifest reflects the just-onboarded sources, so check_changes
    # right after onboard does not report phantom changes.
    brain.state["manifest"] = brain._source_manifest()
    brain.save()
    return {**config, "smoke_query": smoke_query, "smoke_hits": smoke_hits,
            "elapsed_s": round(time.time() - started, 1),
            "config_path": str(config_path)}


def install_skill(target_dir: str | Path, *, sources: list[str] | None = None,
                  state_dir: str = ".pgnr") -> dict:
    """Install SKILL.md + MCP config into an agent's skill directory."""
    target = Path(target_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    skill_src = Path(__file__).resolve().parents[2] / "SKILL.md"
    if not skill_src.exists():  # pip-installed: packaged copy
        skill_src = Path(__file__).resolve().parent / "SKILL.md"
    if not skill_src.exists():
        raise FileNotFoundError(f"bundled SKILL.md not found at {skill_src}")
    skill_text = skill_src.read_text(encoding="utf-8")
    if not skill_text.strip():
        raise FileNotFoundError(f"bundled SKILL.md is empty: {skill_src}")
    (target / "SKILL.md").write_text(skill_text, encoding="utf-8")
    mcp_config = mcp_config_snippet(sources, state_dir)
    (target / "mcp.json").write_text(json.dumps(mcp_config, indent=2), encoding="utf-8")
    files = ["SKILL.md", "mcp.json"]
    seed = bundled_seed_skills()
    if seed is not None:
        import shutil
        shutil.copytree(seed, target / "seed-skills", dirs_exist_ok=True)
        files.append("seed-skills/")
    return {"installed_to": str(target), "files": files,
            "next_step": "Restart the agent; on first activation it runs "
                         "`pgnr discover`, shows you the inventory, and asks "
                         "for consent before ingesting anything."}


def _deep_scan(path: Path, *, sample: int = 40) -> dict:
    """Headings, freshness and language mix from a bounded sample."""
    import re as _re
    from collections import Counter as _Counter
    if path.is_file():
        files = [path]
    else:
        files = []
        root_real = path.resolve()
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS
                           and not d.startswith(".")
                           and not (Path(dirpath) / d).is_symlink()]
            for name in sorted(filenames):
                candidate = Path(dirpath) / name
                if (name.startswith(".")
                        or candidate.suffix.lower() not in _DOC_SUFFIXES
                        or is_sensitive_path(candidate)):
                    continue
                try:
                    real = candidate.resolve(strict=True)
                except OSError:
                    continue
                if is_sensitive_path(real) or not real.is_relative_to(root_real):
                    continue
                files.append(candidate)
                if len(files) >= sample:
                    break
            if len(files) >= sample:
                break
    headings: _Counter = _Counter()
    newest = 0.0
    cjk = latin = 0
    for file in files:
        try:
            newest = max(newest, file.stat().st_mtime)
            with file.open(encoding="utf-8", errors="ignore") as fh:
                head = fh.read(2000)
        except OSError:
            continue
        for h in _re.findall(r"^#{1,3}\s+(.+)$", head, _re.M):
            headings[h.strip()[:60]] += 1
        cjk += len(_re.findall(r"[\u4e00-\u9fff]", head))
        latin += len(_re.findall(r"[A-Za-z]", head))
    return {"sampled_files": len(files),
            "top_headings": [h for h, _ in headings.most_common(8)],
            "newest_mtime": newest,
            "language_mix": {"cjk_chars": cjk, "latin_chars": latin}}


def _recommend(candidates: list[Candidate]) -> str:
    if not candidates:
        return "No candidate sources found; ask the person where their notes, skills or memory live."
    kinds = {c.kind for c in candidates}
    missing = [k for k in ("memory", "skills", "notes") if k not in kinds]
    base = "Ingest all candidates: memory, skills and notes together make the graph travel."
    if missing:
        base += f" Missing kinds ({', '.join(missing)}) can be added later; affinities survive rebuilds."
    return base
