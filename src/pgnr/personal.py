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
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

from .corpus import Document, is_sensitive_path, sanitise
from .ingest_feedback import cluster_entities
from .intelligence import (export_graph_html, extract_decisions,
                           extract_explicit, extract_open_loops)
from .pipeline import GraphRetriever, SearchConfig, tokenise, write_run_outputs
from .trust import (SEED_SKILL_LABEL, annotate_trust, doc_trust,
                    fact_conflict_reason, is_seed_skill, is_skill_doc,
                    source_kind_for_path, trust_for_source)

DEFAULT_MODEL = {
    "format": "pgnr-model/default",
    "spec": {"preset": 2, "ppr_alpha": 0.15, "topk": 70, "seed_src": "fusedx",
             "appnp_alpha": 0.5, "hops": 2},
    "weights": {"vector": 1.0, "chunk_max": 1.0, "bm25": 0.7, "entity": 0.4,
                "common_entity": 0.4, "same_cat": 0.0, "fused": 0.7,
                "qexp": 0.4, "rr20": 0.3, "ppr2": 1.0, "appnp2": 0.5,
                "gnn": 5.0, "gnn_expand": 1.5},
}

FACT_KINDS = ("fact", "preference", "goal", "style", "project", "person", "constraint")
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "site-packages"}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _skeleton_text(title: str, label: str, headings: tuple, head: str) -> str:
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
    parts = [title, label, *headings, " ".join(sorted(entities))]
    return "\n".join(p for p in parts if p).strip()


def load_personal_sources(sources: list[str | Path], *,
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
    for source in sources:
        source = Path(source).expanduser()
        if not source.exists():
            continue  # source vanished: skip it, other sources still load
        files: list[Path] = []
        if source.is_file():
            # Even an explicitly named secret-looking file is never opened.
            files = [] if is_sensitive_path(source) else [source]
        else:
            for dirpath, dirnames, filenames in os.walk(source):
                dirnames[:] = sorted(d for d in dirnames
                                     if d not in _SKIP_DIRS and not d.startswith(".")
                                     and not is_sensitive_path(d))
                files.extend(Path(dirpath) / f for f in sorted(filenames)
                             if Path(f).suffix.lower() in (".md", ".txt", ".jsonl", ".json")
                             and not is_sensitive_path(Path(dirpath) / f))
        for path in files:
            if skeleton:
                try:
                    with path.open(encoding="utf-8", errors="ignore") as fh:
                        raw = fh.read(16_384)  # head only: title/headings/entities
                except OSError:
                    continue
                text = sanitise(raw)
            else:
                text = _read_source_file(path)
                if not text or len(text.strip()) < 20:
                    continue
                text = sanitise(text)[:20_000]
            headings = tuple(h.strip() for h in re.findall(r"^#{1,3}\s+(.+)$", text, re.M))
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
            rel_parts = path.relative_to(source).parts if source.is_dir() \
                else path.parts
            doc_source = source_kind_for_path(
                [source.name, *rel_parts], source.name)
            if doc_source == "seed_skill":
                label = SEED_SKILL_LABEL
                doc_id = f"{SEED_SKILL_LABEL}/{doc_id}"
            scan = annotate_trust(text, doc_source)
            if skeleton:
                text = _skeleton_text(title, label, headings, text)
                if len(text) < 20:  # keep tiny/untitled files in the graph
                    text = f"{text} {path.stem} {label}".strip()
            documents.append(Document(
                doc_id, label, title, headings, text,
                mtime=(path.stat().st_mtime if path.exists() else 0.0),
                trust=scan["trust"], source=doc_source, risk=scan["risk"],
                risk_flags=tuple(scan["risk_flags"])))
    if not documents:
        raise ValueError("no readable documents in the given sources")
    return documents


def _read_source_file(path: Path) -> str:
    suffix = path.suffix.lower()
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""  # file vanished or unreadable mid-scan: skip, never crash
    if suffix in (".md", ".txt"):
        return raw
    if suffix == ".jsonl":  # exported conversations: {"role": ..., "content": ...}
        lines = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                lines.append(line)
                continue
            if isinstance(item, dict):
                role = item.get("role", "")
                content = item.get("content") or item.get("text") or ""
                if isinstance(content, list):
                    content = " ".join(str(c.get("text", c)) if isinstance(c, dict) else str(c)
                                       for c in content)
                if content:
                    lines.append(f"{role}: {content}" if role else str(content))
            else:
                lines.append(str(item))
        return "\n\n".join(lines)
    if suffix == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        if isinstance(data, list):
            parts = []
            for item in data:
                if isinstance(item, dict):
                    parts.append(str(item.get("content") or item.get("text") or json.dumps(item, ensure_ascii=False)))
                else:
                    parts.append(str(item))
            return "\n\n".join(parts)
        if isinstance(data, dict):
            return str(data.get("content") or data.get("text") or json.dumps(data, ensure_ascii=False, indent=1))
        return str(data)
    return raw


def _dedupe(documents: list[Document]) -> tuple[list[Document], dict]:
    """Drop exact and near-duplicate documents, keeping the newest copy.

    Duplicate memory is a classic agent failure: the same note in three
    folders outvotes everything else.  Near-duplicates are detected by
    token-shingle Jaccard similarity.
    """
    by_hash: dict[str, Document] = {}
    exact = 0
    for doc in sorted(documents, key=lambda d: d.mtime):
        digest = hashlib.sha1(re.sub(r"\s+", " ", doc.text.lower()).encode()).hexdigest()
        if digest in by_hash:
            exact += 1
        by_hash[digest] = doc
    kept: list[Document] = []
    shingle_sizes: list[int] = []
    shingle_index: dict[str, list[int]] = {}
    near = 0
    for doc in by_hash.values():
        tokens = tokenise(doc.text)
        shingle = {" ".join(tokens[i:i + 4]) for i in range(max(len(tokens) - 3, 1))}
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


def _source_fingerprint(sources: list[str]) -> str:
    """Cheap fingerprint: source roots + immediate children stats.

    Walking tens of thousands of files on every call defeats the cache.
    Deep changes are caught by ``check_changes`` / re-onboarding; the
    shallow fingerprint catches added/removed top-level material and
    edits to root-level files (MEMORY.md, skills, notes folders).
    """
    h = hashlib.sha1()
    from . import __version__  # code/tokeniser changes must bust the cache
    h.update(f"pgnr/{__version__}\n".encode())
    # Hash the package source + SearchConfig defaults: any code or
    # config change invalidates cached documents/retriever (a stale
    # cache missing the GNN layer must never be served).
    import dataclasses
    pkg = Path(__file__).parent
    for module in sorted(pkg.glob("*.py")):
        try:
            h.update(module.name.encode())
            h.update(hashlib.sha1(module.read_bytes()).digest())
        except OSError:
            continue
    h.update(repr(dataclasses.asdict(SearchConfig())).encode())
    for source in sources:
        root = Path(source).expanduser()
        try:
            st = root.stat()
            h.update(f"{root}|{st.st_mtime}|{st.st_size}\n".encode())
        except OSError:
            continue
        if root.is_dir():
            try:
                for child in sorted(root.iterdir()):
                    try:
                        st = child.stat()
                        h.update(f"{child}|{st.st_mtime}|{st.st_size}\n".encode())
                    except OSError:
                        continue
            except OSError:
                pass
    return h.hexdigest()


_CACHE_MAGIC = b"PGNR-CACHE-v2\n"


def _cache_key(state_dir: Path) -> bytes:
    key_file = state_dir / ".cache-key"
    try:
        return key_file.read_bytes()
    except OSError:
        key = os.urandom(32)
        try:
            key_file.write_bytes(key)
            os.chmod(key_file, 0o600)
        except OSError:
            pass
        return key


def _cache_write(state_dir: Path, cache: Path, payload: dict) -> None:
    """Pickle cache with HMAC signature; unsigned caches are never read."""
    import hmac as _hmac
    import pickle
    body = pickle.dumps(payload)
    sig = _hmac.new(_cache_key(state_dir), body, hashlib.sha256).digest()
    cache.write_bytes(_CACHE_MAGIC + sig + body)
    try:
        os.chmod(cache, 0o600)
    except OSError:
        pass


def _cache_read(state_dir: Path, cache: Path) -> dict | None:
    import hmac as _hmac
    import pickle
    try:
        raw = cache.read_bytes()
    except OSError:
        return None
    if not raw.startswith(_CACHE_MAGIC) or len(raw) < len(_CACHE_MAGIC) + 32:
        return None  # legacy/unsigned cache: rebuild, never unpickle
    sig, body = raw[len(_CACHE_MAGIC):len(_CACHE_MAGIC) + 32], raw[len(_CACHE_MAGIC) + 32:]
    expect = _hmac.new(_cache_key(state_dir), body, hashlib.sha256).digest()
    if not _hmac.compare_digest(sig, expect):
        return None
    try:
        return pickle.loads(body)
    except Exception:
        return None


def _load_documents_cached(sources: list[str], state_dir: Path, *,
                           skeleton: bool = False):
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
    except OSError:
        pass
    return documents, report


class PersonalBrain:
    """A local, inspectable, forgetful-on-request model of one person.

    Parameters
    ----------
    sources: files/directories with everything the agent already knows.
    state_dir: where learned state lives (one JSON file).  Point it somewhere
        the user owns and can delete; deleting it resets the brain to
        "just met you" while keeping the corpus untouched.
    model: optional trained PGNR model dict; defaults are used until
        ``train()`` searches better weights on the person's own corpus.
    """

    def __init__(self, sources: list[str | Path], state_dir: str | Path = ".pgnr",
                 model: dict | None = None, *, learning_rate: float = 0.15,
                 decay: float = 0.999, skeleton: bool | None = None,
                 include_seed_skills: bool = False):
        # Seed skills are isolated by default: down-weighted in rank() so
        # bundled method material never propagates as personal fact.
        # include_seed_skills=True (here or per rank/context_pack call)
        # lets them compete at full weight.
        self.include_seed_skills = include_seed_skills
        self.sources = [str(Path(s).expanduser()) for s in sources]
        self.state_dir = Path(state_dir).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.state_dir, 0o700)
        except OSError:
            pass
        self.learning_rate = learning_rate
        self.decay = decay
        self.state = self._load_state()  # fail fast on corrupt state
        # Layered ingest: skeleton=None follows the mode recorded in state
        # (a fast onboard stays skeleton for later brain calls until a
        # full onboard upgrades it); explicit True/False forces the mode.
        if skeleton is None:
            skeleton = self.state.get("ingest_mode") == "skeleton"
        self.skeleton = bool(skeleton)
        self.state["ingest_mode"] = "skeleton" if self.skeleton else "full"
        self.documents, self.dedupe_report = _load_documents_cached(
            self.sources, self.state_dir, skeleton=self.skeleton)
        self.retriever = self._load_retriever_cached()
        self.model = model or self._load_saved_model() or json.loads(json.dumps(DEFAULT_MODEL))
        self._doc_index = {d.doc_id: i for i, d in enumerate(self.documents)}
        if "manifest" not in self.state:
            self.state["manifest"] = self._source_manifest()
            self.save()

    # ------------------------------------------------------------ persistence
    @property
    def _state_path(self) -> Path:
        return self.state_dir / "brain_state.json"

    def _load_retriever_cached(self):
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
        if saved and saved.get("fingerprint") == fingerprint:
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

    def _save_retriever_cache(self, retriever=None) -> None:
        try:
            _cache_write(self.state_dir, self.state_dir / "retriever.pkl",
                         {"fingerprint": self._retriever_fingerprint,
                          "retriever": retriever or self.retriever})
        except Exception:
            pass

    @staticmethod
    def _default_state() -> dict:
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

    def _load_state(self) -> dict:
        if self._state_path.exists():
            try:
                loaded = json.loads(self._state_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise ValueError("state is not a JSON object")
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                # Never silently zero a person's learned state: preserve the
                # corrupt file for recovery and fail loudly.
                backup = self._state_path.with_suffix(".json.corrupt")
                try:
                    os.replace(self._state_path, backup)
                except OSError:
                    backup = self._state_path
                raise RuntimeError(
                    f"brain state corrupt ({exc}); preserved at {backup} — "
                    "restore it or delete it to start fresh") from exc
            state = self._default_state()
            state.update(loaded)  # deep-merge defaults: fill missing keys
            for key, default in self._default_state().items():
                if isinstance(default, dict) and isinstance(state.get(key), dict):
                    merged = dict(default); merged.update(state[key]); state[key] = merged
            return state
        return self._default_state()

    def _audit(self, action: str, detail: str = "") -> None:
        self.state.setdefault("audit_log", []).append(
            {"ts": _now(), "action": action, "detail": detail[:200]})
        self.state["audit_log"] = self.state["audit_log"][-1000:]

    def save(self) -> Path:
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self._state_path)
        return self._state_path

    def _load_saved_model(self) -> dict | None:
        path = self.state_dir / "model.json"
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def train(self, rounds: int = 60, *, log=print) -> dict:
        """Search retrieval weights on this person's own corpus and keep them."""
        result = self.retriever.search(log=log) if rounds == self.retriever.config.rounds else None
        if result is None:
            self.retriever.config.rounds = rounds
            result = self.retriever.search(log=log)
        write_run_outputs(result, self.state_dir)
        self.model = result["model"]
        return self.model

    # ---------------------------------------------------------------- ranking
    def _affinity_boost(self) -> np.ndarray:
        boost = np.zeros(self.retriever.nd, dtype=np.float64)
        for doc_id, value in self.state["doc_affinity"].items():
            if doc_id in self._doc_index:
                boost[self._doc_index[doc_id]] += value
        cat = self.state["category_affinity"]
        if cat:
            boost += np.array([cat.get(d.label, 0.0) for d in self.documents]) * 0.6
        ent = self.state["entity_affinity"]
        if ent and self.retriever.entity_names:
            # Alias-merged entities share the canonical entity's affinity.
            vector = np.array([ent.get(self._canonical_entity(name), 0.0)
                               for name in self.retriever.entity_names])
            if np.any(vector):
                counts = np.asarray(self.retriever.doc_entity.sum(axis=1)).ravel()
                counts[counts == 0] = 1
                boost += np.asarray(self.retriever.doc_entity @ vector).ravel() / np.sqrt(counts) * 0.8
        return boost

    def _canonical_entity(self, name: str) -> str:
        return self.state.get("entity_merges", {}).get(name, name)

    def rank(self, query: str, *, top_k: int = 8,
             diversity: float = 0.15, explore: bool = False,
             include_seed_skills: bool | None = None,
             as_of: float | str | None = None) -> list[dict]:
        """Rank with learned personalisation applied, and explain each hit.

        ``explore=True`` reserves the last slot for one low-exposure
        document (never/rarely shown in a context pack, low affinity —
        typically new material) labelled ``exploration=True``, so feedback
        can discover value the current ranking would never surface.
        Default is OFF: ranking stays deterministic and purely
        relevance+affinity ordered unless the caller opts in, which keeps
        evaluation and smoke queries reproducible; agents that want the
        discovery loop turn it on explicitly.
        """
        scores, features = self.retriever.query_features(query, self.model)
        # Bi-temporal as_of: only documents known by then may rank.
        if as_of is not None:
            cutoff = as_of
            if isinstance(cutoff, str):
                import datetime as _dt
                cutoff = _dt.datetime.fromisoformat(cutoff).timestamp()
            future = np.array([(d.mtime or 0) > cutoff
                               for d in self.documents])
            scores = np.where(future, -1e18, scores)
            features = {k: np.where(future, 0.0, v)
                        for k, v in features.items()}
        weights = dict(self.model["weights"])
        for key, delta in self.state["weight_deltas"].items():
            weights[key] = weights.get(key, 0.0) + delta
        adjusted = sum(weights.get(k, 0.0) * features[k] for k in features)
        boost = self._affinity_boost()
        # Scale affinities to the score range: one feedback step (0.15)
        # should move a document by ~10% of the top score, not ~1%.
        # Capped at 35% of top so feedback cannot drown relevance.
        top = float(np.max(adjusted)) if len(adjusted) else 0.0
        if top > 0:
            boost = np.clip(boost * (0.10 * top / self.learning_rate),
                            -0.35 * top, 0.35 * top)
        final = adjusted + boost
        # Trust-weighted propagation: low-trust material (external imports,
        # injection-flagged notes) still ranks, but its positive score is
        # discounted by source trust so it cannot out-propagate the owner's
        # own material on text match alone.  Seed skills are isolated the
        # same way (extra x0.25) unless explicitly included.
        if include_seed_skills is None:
            include_seed_skills = getattr(self, "include_seed_skills", False)
        trust_factor = np.array([
            (0.35 + 0.65 * doc_trust(doc))
            * (0.25 if is_seed_skill(doc) and not include_seed_skills else 1.0)
            for doc in self.documents], dtype=np.float64)
        if len(trust_factor) == len(final):
            final = final * trust_factor  # negative scores scale too
        query_terms = set(tokenise(query))
        # Maximal-marginal-relevance reordering: a context brief full of
        # near-identical documents wastes the agent's attention.
        order: list[int] = []
        pool = list(np.argsort(-final)[:max(top_k * 4, top_k)])
        while pool and len(order) < top_k:
            best_idx, best_value = None, -1e18
            for idx in pool:
                redundancy = 0.0
                if order:
                    redundancy = float(np.max(
                        self.retriever.doc_emb[order] @ self.retriever.doc_emb[idx]))
                exposure = self.state.get("doc_exposure", {}).get(
                    self.documents[idx].doc_id, 0)
                value = (final[idx]
                         - diversity * max(0.0, redundancy) * abs(final[idx])
                         - 0.02 * abs(final[idx]) * min(exposure, 10) / 10)
                if value > best_value:
                    best_idx, best_value = idx, value
            order.append(int(best_idx))
            pool.remove(best_idx)
        exploration_idx: int | None = None
        if explore and top_k >= 2 and len(order) >= 2 and self.retriever.nd > top_k - 1:
            keep = order[:top_k - 1]
            chosen = set(keep)
            exposure = self.state.get("doc_exposure", {})
            affinity = self.state.get("doc_affinity", {})

            def low_exposure(i: int) -> bool:
                doc_id = self.documents[i].doc_id
                return (exposure.get(doc_id, 0) == 0
                        and affinity.get(doc_id, 0.0) <= 0.05)

            ranked = [int(i) for i in np.argsort(-final) if int(i) not in chosen]
            top_final = float(final[order[0]]) if order else 0.0
            # Prefer a genuinely new face: outside the normal top-k,
            # low-exposure, and still plausibly relevant (>=20% of top).
            candidate = next(
                (i for i in ranked if i not in order and low_exposure(i)
                 and (top_final <= 0 or final[i] >= 0.2 * top_final)), None)
            if candidate is None:  # else any low-exposure remainder
                candidate = next((i for i in ranked if low_exposure(i)), None)
            if candidate is None and ranked:  # else least-exposed remainder
                candidate = min(ranked[:max(top_k * 4, top_k)],
                                key=lambda i: (exposure.get(
                                    self.documents[i].doc_id, 0),
                                    affinity.get(self.documents[i].doc_id, 0.0),
                                    -final[i]))
            if candidate is not None:
                exploration_idx = int(candidate)
                order = keep + [exploration_idx]
        results = []
        for idx in order:
            doc = self.documents[int(idx)]
            contributions = sorted(
                ((k, float(weights.get(k, 0.0) * features[k][idx])) for k in features),
                key=lambda kv: -kv[1])[:3]
            reasons = [f"{k} signal" for k, v in contributions if v > 0]
            if boost[idx] > 0.02:
                reasons.append("you found similar material useful before")
            elif boost[idx] < -0.02:
                reasons.append("down-weighted from your past feedback")
            shared = [name for name in self._doc_entities(int(idx)) if name in query_terms][:4]
            if shared:
                reasons.append("shared concepts: " + ", ".join(shared))
            is_exploration = exploration_idx is not None and int(idx) == exploration_idx
            if is_exploration:
                reasons.append("exploration slot: low-exposure document, "
                               "shown so feedback can judge new material")
            trust = doc_trust(doc)
            if is_seed_skill(doc):
                reasons.append("seed skill (isolated namespace, not a "
                               "personal fact)")
            elif trust < 0.5:
                reasons.append(f"low-trust source (trust {trust:.2f}), "
                               "down-weighted")
            if getattr(doc, "risk", 0.0):
                reasons.append("injection-pattern risk flags: "
                               + ", ".join(getattr(doc, "risk_flags", ())))
            results.append({
                "doc_id": doc.doc_id, "title": doc.title, "label": doc.label,
                "score": round(float(final[idx]), 4),
                "base_score": round(float(scores[idx]), 4),
                "personal_boost": round(float(boost[idx]), 4),
                "exploration": is_exploration,
                "trust": round(trust, 4),
                "source": getattr(doc, "source", "owner_file"),
                "risk": getattr(doc, "risk", 0.0),
                "risk_flags": list(getattr(doc, "risk_flags", ())),
                "seed_skill": is_seed_skill(doc),
                "why": reasons,
                "path": self._explain_path(query, int(idx), shared, features),
            })
        return results

    def _explain_path(self, query: str, idx: int, shared_entities: list[str],
                      features: dict) -> dict:
        """Best-effort explanation of how the graph reached this document.

        Honest scope: this reconstructs a plausible route (direct text
        match, shared entity, or doc-doc edges from the strongest text
        hits) — it is an audit aid, not a causal trace of propagation.
        ``hops`` is None when no route within 3 doc-doc edges was found.
        """
        from .pipeline import RELATION_ORDER
        doc = self.documents[idx]
        via: list[str] = []
        hops: int | None = None
        if shared_entities:
            via.append("shared entity: " + ", ".join(shared_entities))
            hops = 1
        if features.get("bm25") is not None and features["bm25"][idx] > 0.5:
            via.append("direct text match (BM25)")
            hops = 0
        if hops is None:
            # BFS over doc-doc edges (fact/similar/temporal) from the
            # top-3 BM25 documents, at most 3 edges.
            retriever = self.retriever
            neighbours = getattr(self, "_doc_neighbours", None)
            if neighbours is None:
                neighbours = {}
                for a, b, t in zip(retriever.edge_src, retriever.edge_dst,
                                   retriever.edge_type):
                    if a < retriever.nd and b < retriever.nd:
                        neighbours.setdefault(int(a), []).append(
                            (int(b), RELATION_ORDER[int(t)]))
                self._doc_neighbours = neighbours
            bm25 = features.get("bm25")
            seeds = (list(np.argsort(-bm25)[:3]) if bm25 is not None else [])
            frontier = {int(s): [self.documents[int(s)].doc_id] for s in seeds}
            seen = set(frontier)
            for depth in range(1, 4):
                nxt: dict[int, list[str]] = {}
                for node, route in frontier.items():
                    for nb, rel in neighbours.get(node, []):
                        if nb == idx:
                            via.append(f"{rel} edge from {route[-1]}")
                            hops = depth
                            frontier = {}
                            break
                        if nb not in seen:
                            seen.add(nb)
                            nxt[nb] = route + [self.documents[nb].doc_id]
                    if hops is not None:
                        break
                if hops is not None:
                    break
                frontier = nxt
                if not frontier:
                    break
        if hops is None:
            via.append("no short graph route found; ranked by text/vector "
                       "similarity or personal affinity")
        return {"hops": hops, "via": via, "entities": shared_entities,
                "category": doc.label,
                "note": "reconstructed route for audit, not a causal trace"}

    def _doc_entities(self, idx: int) -> list[str]:
        if not self.retriever.entity_names:
            return []
        row = self.retriever.doc_entity.getrow(idx)
        return [self.retriever.entity_names[j] for j in row.indices]

    def recommend_skills(self, query: str, *, top_k: int = 3) -> list[dict]:
        """Skill routing through the GNN: task embedding vs skill nodes."""
        retriever = self.retriever
        skill_idx = [i for i, d in enumerate(self.documents)
                     if is_skill_doc(d) or is_seed_skill(d)]
        if not skill_idx:
            return []
        if getattr(retriever, "gnn", None) is not None:
            q = retriever.gnn.encode_query(retriever._gnn_query_input(retriever._embed([query])))[0]
            scores = retriever.gnn_doc_emb[skill_idx] @ q
            basis = "gnn"
        else:  # cold-start fallback only
            scores = retriever.doc_emb[skill_idx] @ retriever._embed([query])[0]
            basis = "vector-fallback"
        order = np.argsort(-scores)[:top_k]
        return [{"doc_id": self.documents[skill_idx[j]].doc_id,
                 "title": self.documents[skill_idx[j]].title,
                 "score": round(float(scores[j]), 4), "basis": basis}
                for j in order]

    # ---------------------------------------------------------------- learning
    def learn(self, query: str = "", *, used: list[str] | None = None,
              rejected: list[str] | None = None, outcome: str | None = None,
              note: str | None = None, trace_id: str | None = None,
              used_doc_ids: list[str] | None = None) -> dict:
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
        trace = None
        ignored_used: list[str] = []
        if trace_id is not None:
            trace = self.state.get("traces", {}).get(trace_id)
            if trace is None:
                raise ValueError(f"unknown trace_id: {trace_id} "
                                 "(expired or from another brain/state)")
            shown = list(trace.get("doc_ids", []))
            cited = list(used_doc_ids or [])
            ignored_used = [d for d in cited if d not in shown]
            for doc_id in cited:
                if doc_id in shown and doc_id not in used:
                    used.append(doc_id)
            trace["cited_doc_ids"] = sorted(
                set(trace.get("cited_doc_ids", [])) | set(used) & set(shown))
            trace["uncited_doc_ids"] = [d for d in shown
                                        if d not in trace["cited_doc_ids"]]
            trace["reported_at"] = _now()
            if not query:
                query = trace.get("task", "")
        lr = self.learning_rate
        for table in ("doc_affinity", "category_affinity", "entity_affinity"):
            for key in list(self.state[table]):
                self.state[table][key] *= self.decay
                if abs(self.state[table][key]) < 1e-4:
                    del self.state[table][key]

        def bump(table: str, key: str, amount: float) -> None:
            value = self.state[table].get(key, 0.0) + amount
            self.state[table][key] = float(max(-1.0, min(1.0, value)))  # decay cap: anti-cocoon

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
            for key, values in features.items():
                gradient = 0.0
                if pos and neg:
                    gradient = float(np.mean(values[pos]) - np.mean(values[neg]))
                elif pos:
                    top = np.argsort(-values)[:10]
                    gradient = float(np.mean(values[pos]) - np.mean(values[top]))
                elif neg:
                    gradient = float(-np.mean(values[neg]))
                delta = self.state["weight_deltas"].get(key, 0.0) + 3.0 * lr * gradient
                self.state["weight_deltas"][key] = float(max(-1.0, min(1.0, delta)))

        for term in tokenise(query):
            self.state["topic_counts"][term] = self.state["topic_counts"].get(term, 0) + 1
        self.state["interactions"] += 1
        event = {"ts": _now(), "query": query, "used": used, "rejected": rejected,
                 "outcome": outcome, "note": note, "trace_id": trace_id,
                 "implicit": trace_id is not None}
        # Feedback trains the GNN itself (incremental fine-tune), not
        # just affinity counters.
        gnn_tune = None
        retriever = self.retriever
        if (query and (used or rejected)
                and getattr(retriever, "gnn", None) is not None):
            pos = [self._doc_index[d] for d in used if d in self._doc_index]
            neg = [self._doc_index[d] for d in rejected if d in self._doc_index]
            if pos or neg:
                gnn_tune = retriever.gnn.finetune_feedback(
                    retriever._gnn_query_input(retriever._embed([query]))[0], pos, neg)
                retriever.refresh_gnn_embeddings()
                self._save_retriever_cache()
        self._audit("feedback", f"{query} used={used} rejected={rejected}")
        self.state["feedback"].append(event)
        self.state["feedback"] = self.state["feedback"][-500:]
        self.save()
        result = {"interactions": self.state["interactions"],
                  "learned_from": {"used": used, "rejected": rejected},
                  "gnn_finetune": gnn_tune}
        if trace_id is not None:
            result["trace_id"] = trace_id
            result["cited_doc_ids"] = trace["cited_doc_ids"]
            result["uncited_doc_ids"] = trace["uncited_doc_ids"]
            result["ignored_used_doc_ids"] = ignored_used
        return result

    def remember(self, text: str, *, kind: str = "fact", confidence: float = 0.9,
                 source: str = "explicit", valid_from: str | None = None,
                 learned_at: str | None = None,
                 supersedes: str | list[str] | None = None,
                 trust: float | None = None) -> dict:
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
        text = sanitise(text.strip())
        learned = learned_at or _now()
        scan = annotate_trust(text, source)
        fact_trust = scan["trust"] if trust is None else float(trust)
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
        forced = [supersedes] if isinstance(supersedes, str) else list(supersedes or [])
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
            if reason != "explicit supersedes" and fact_trust < old_trust:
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
        self._audit("remember", f"{kind}: {text}"
                    + (f" superseded={superseded}" if superseded else ""))
        self.save()
        return {**fact, "superseded": superseded}

    def verify_forget(self, target: str) -> dict:
        """Count residual references to *target* after a forget.

        Checks learned state (facts, affinities, topic counts, feedback
        events) and on-disk caches.  Source documents themselves are the
        person's own files and are reported separately — forgetting
        beliefs never deletes the corpus.
        """
        needle = target.lower()
        def matching(keys) -> int:
            return sum(1 for k in keys if needle in str(k).lower())
        caches = {}
        for name in ("documents.pkl", "retriever.pkl"):
            path = self.state_dir / name
            caches[name] = path.stat().st_size if path.exists() else 0
        residual = {
            "facts": sum(1 for f in self.state["facts"]
                         if f["id"] == target or needle in f["text"].lower()),
            "doc_affinity": matching(self.state["doc_affinity"]),
            "category_affinity": matching(self.state["category_affinity"]),
            "entity_affinity": matching(self.state["entity_affinity"]),
            "topic_counts": matching(self.state["topic_counts"]),
            "feedback_events": sum(
                1 for e in self.state["feedback"]
                if needle in json.dumps(e, ensure_ascii=False).lower()),
            "cache_bytes": caches,
        }
        residual["learned_residual_total"] = sum(
            v for k, v in residual.items() if k != "cache_bytes")
        residual["corpus_documents_matching"] = sum(
            1 for d in self.documents
            if needle in d.doc_id.lower() or needle in d.title.lower())
        residual["note"] = ("learned_residual_total counts beliefs/affinities; "
                            "corpus documents are your own files, untouched")
        return residual

    def revoke_source(self, source: str) -> dict:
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
        removed_ids = {f["id"] for f in removed}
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
        self._audit("revoke_source",
                    f"{source}: removed={len(removed)} restored={restored}")
        self.save()
        return {"source": source, "removed_facts": len(removed),
                "removed": [f["text"] for f in removed],
                "restored_facts": restored}

    def forget(self, target: str = "", *, verify: bool = False,
               source: str | None = None) -> dict:
        """Forget a fact (by id or substring) or reset a topic's affinities.

        With ``source=`` instead revokes every fact from that source
        (see :meth:`revoke_source`); ``target`` may then be empty.
        """
        if source is not None:
            return self.revoke_source(source)
        if not target or len(target.strip()) < 2:
            raise ValueError("forget target too short: refusing to match everything")
        removed = []
        kept = []
        for fact in self.state["facts"]:
            if fact["id"] == target or target.lower() in fact["text"].lower():
                removed.append(fact["text"])
            else:
                kept.append(fact)
        self.state["facts"] = kept
        self._audit("forget", target)
        reset = 0
        for table in ("doc_affinity", "category_affinity", "entity_affinity",
                      "topic_counts", "doc_exposure"):
            for key in list(self.state.get(table, {})):
                if target.lower() in key.lower():
                    del self.state[table][key]
                    reset += 1
        # Traces mentioning the target go too, so implicit feedback can
        # never resurrect a forgotten affinity.
        traces = self.state.get("traces", {})
        for trace_id in list(traces):
            trace = traces[trace_id]
            if (target.lower() in trace.get("task", "").lower()
                    or any(target.lower() in d.lower()
                           for d in trace.get("doc_ids", []))):
                del traces[trace_id]
                reset += 1
        self.save()
        # Cached documents/retriever hold a full corpus copy; forgetting
        # must not leave it behind on disk.
        for cache_name in ("documents.pkl", "retriever.pkl"):
            try:
                (self.state_dir / cache_name).unlink()
            except OSError:
                pass
        result = {"forgot_facts": removed, "reset_affinities": reset}
        if verify:
            result["verify"] = self.verify_forget(target)
        return result

    # ----------------------------------------------------------------- profile
    def profile(self) -> dict:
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
                                 self.retriever.entity_names[j], 0.0)), 3)}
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

    def _maturity(self) -> dict:
        """Coverage score: how much material + feedback the brain has absorbed.

        This measures exposure, not understanding or consciousness.  It exists
        so users can see the brain filling up and know what would help next.
        """
        docs = self.retriever.nd
        links = self.retriever.graph_stats["fact_pairs_total"]
        feedback = self.state["interactions"]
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

    def interview_questions(self) -> list[dict]:
        """Cold-start interview: five questions, day-one understanding."""
        answered = {f["kind"] for f in self.state["facts"]
                    if f.get("source") == "interview"}
        return [{"kind": kind, "question": q, "answered": kind in answered}
                for kind, q in self.INTERVIEW]

    def record_interview(self, answers: dict) -> list[dict]:
        stored = []
        for kind, _ in self.INTERVIEW:
            text = (answers.get(kind) or "").strip()
            if text:
                stored.append(self.remember(text, kind=kind, confidence=0.95,
                                            source="interview"))
        self._audit("interview", f"{len(stored)} answers")
        self.save()
        return stored

    def learn_from_message(self, text: str) -> list[dict]:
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

    def record_consent(self, sources: list[str], *, note: str = "") -> dict:
        consent = {"ts": _now(), "sources": sources, "note": note}
        self.state["consent"] = consent
        self._audit("consent", ", ".join(sources))
        self.save()
        return consent

    def _source_manifest(self) -> dict:
        manifest = {}
        for source in self.sources:
            path = Path(source)
            files = [path] if path.is_file() else [
                p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in (".md", ".txt", ".jsonl", ".json")
                and "__pycache__" not in p.parts and not is_sensitive_path(p)]
            for file in files:
                try:
                    digest = hashlib.sha1(file.read_bytes()).hexdigest()[:16]
                    manifest[str(file)] = {"hash": digest,
                                           "mtime": file.stat().st_mtime}
                except OSError:
                    continue
        return manifest

    def check_changes(self) -> dict:
        """Incremental awareness: what changed in the sources since last time."""
        current = self._source_manifest()
        previous = self.state.get("manifest", {})
        added = sorted(set(current) - set(previous))
        deleted = sorted(set(previous) - set(current))
        modified = sorted(k for k in set(current) & set(previous)
                          if current[k]["hash"] != previous[k]["hash"])
        return {"added": added, "modified": modified, "deleted": deleted,
                "unchanged": len(set(current) & set(previous)) - len(modified),
                "advice": "Re-run onboard/train to absorb changes; learned "
                          "affinities are keyed by doc_id/category/entity and "
                          "survive rebuilds." if (added or modified or deleted)
                else "Sources unchanged since last onboarding."}

    def accept_changes(self) -> dict:
        changes = self.check_changes()
        self.state["manifest"] = self._source_manifest()
        self._audit("accept_changes", json.dumps(
            {k: len(changes[k]) for k in ("added", "modified", "deleted")}))
        self.save()
        return changes

    def export_graph(self, path: str | Path) -> Path:
        return export_graph_html(self, path)

    # ------------------------------------------------------- governance / QC
    def audit(self) -> dict:
        """Memory governance audit: duplicates, conflicts, stale beliefs.

        Learned the hard way in production agent memory: the problem is
        rarely forgetting, it is stale and contradictory beliefs occupying
        the top ranks.  This reports them; it never deletes silently.
        """
        facts = self.state["facts"]
        duplicates, conflicts = [], []
        for i, a in enumerate(facts):
            for b in facts[i + 1:]:
                words_a, words_b = set(tokenise(a["text"])), set(tokenise(b["text"]))
                overlap = len(words_a & words_b) / max(len(words_a | words_b), 1)
                if a["kind"] == b["kind"] and overlap > 0.8:
                    duplicates.append([a["text"], b["text"]])
                elif a["kind"] == b["kind"] and overlap > 0.45:
                    conflicts.append({"kind": a["kind"], "a": a["text"], "b": b["text"],
                                      "note": "similar topic, different wording — "
                                              "ask the person which is current"})
        stale = [f for f in facts if f["evidence"] == 1 and f["confidence"] < 0.6]
        strong_affinities = {k: round(v, 3) for k, v in
                             self.state["category_affinity"].items() if abs(v) > 1.2}
        return {"facts": len(facts), "duplicates": duplicates,
                "possible_conflicts": conflicts, "low_confidence_facts": stale,
                "superseded_facts": [f for f in facts if f.get("superseded_by")],
                "low_trust_facts": [f for f in facts
                                    if f.get("trust", trust_for_source(
                                        f.get("source"))) < 0.5],
                "risk_flagged_facts": [f for f in facts if f.get("risk")],
                "risk_flagged_documents": [
                    {"doc_id": d.doc_id, "trust": doc_trust(d),
                     "risk_flags": list(getattr(d, "risk_flags", ()))}
                    for d in self.documents if getattr(d, "risk", 0.0)],
                "very_strong_affinities": strong_affinities,
                "feedback_events": len(self.state["feedback"]),
                "advice": "Resolve conflicts with the person; forget() stale "
                          "facts; strong affinities are normal after much "
                          "feedback but check they still match current goals."}

    # ------------------------------------------------------- entity merging
    def _entity_frequencies(self) -> dict:
        if not self.retriever.entity_names:
            return {}
        df = np.asarray(self.retriever.doc_entity.sum(axis=0)).ravel()
        return {name: int(df[j]) for j, name in enumerate(self.retriever.entity_names)}

    def merge_entities(self, *, names: list[str] | None = None) -> dict:
        """Cluster entity aliases and store the merge map in state.

        Aliases (case/separator variants, zh-en table pairs, edit
        distance <= 1 at length >= 4 — see ``cluster_entities``) fold
        into one canonical entity: affinity learning and ranking then
        treat them as the same concept.  The map lives in
        ``state["entity_merges"]`` and every fold records a backup, so
        ``unmerge`` can undo it exactly.  Nothing is merged silently on
        ingest; this is an explicit, auditable operation.
        """
        if names is None:
            names = (list(self.retriever.entity_names)
                     + list(getattr(self.retriever, "person_names", [])))
        clusters = cluster_entities(names, self._entity_frequencies())
        merges = self.state.setdefault("entity_merges", {})
        backup = self.state.setdefault("entity_merge_backup", {})
        affinity = self.state["entity_affinity"]
        new: dict[str, str] = {}
        for canonical, members in clusters.items():
            for alias in members:
                if alias == canonical or merges.get(alias) == canonical:
                    continue
                folded = affinity.pop(alias, 0.0)
                backup[alias] = {"canonical": canonical,
                                 "alias_affinity": folded}
                if folded:
                    affinity[canonical] = float(max(
                        -2.0, min(2.0, affinity.get(canonical, 0.0) + folded)))
                merges[alias] = canonical
                new[alias] = canonical
        self._audit("merge_entities", f"{len(new)} aliases merged")
        self.save()
        return {"clusters": clusters, "new_merges": new,
                "active_merges": dict(merges)}

    def unmerge(self, target: str | None = None) -> dict:
        """Undo entity merges: one alias, one canonical, or all (None).

        Restores the alias's pre-merge affinity and subtracts exactly
        what was folded into the canonical entity.
        """
        merges = self.state.setdefault("entity_merges", {})
        backup = self.state.setdefault("entity_merge_backup", {})
        affinity = self.state["entity_affinity"]
        if target is None:
            aliases = list(merges)
        elif target in merges:
            aliases = [target]
        else:
            aliases = [a for a, c in merges.items() if c == target]
            if not aliases:
                raise ValueError(f"no entity merge for: {target}")
        removed: dict[str, str] = {}
        for alias in aliases:
            canonical = merges.pop(alias)
            removed[alias] = canonical
            saved = backup.pop(alias, {})
            folded = saved.get("alias_affinity", 0.0)
            if folded:
                affinity[alias] = float(folded)
                remaining = affinity.get(canonical, 0.0) - folded
                if abs(remaining) < 1e-9:
                    affinity.pop(canonical, None)
                else:
                    affinity[canonical] = float(max(-2.0, min(2.0, remaining)))
        self._audit("unmerge_entities", f"{len(removed)} aliases unmerged")
        self.save()
        return {"removed_merges": removed,
                "active_merges": dict(merges)}

    def graph_health(self) -> dict:
        """Graph quality report: isolation, ambiguity, near-duplicates.

        - ``isolated_document_rate``: documents with no doc-doc edge
          (fact/similar/temporal) — propagation can only reach them by
          text, never through the graph.
        - ``ambiguous_entity_count``: entities sitting in a multi-member
          alias cluster (case/zh-en/edit-distance variants) — the graph
          currently treats one concept as several nodes.  Run
          ``merge_entities()`` to fold them; ``active_merges`` shows how
          many already are folded.
        - ``near_duplicate_rate``: near-duplicates removed at ingest /
          input documents (from the dedupe report; ``None`` in skeleton
          mode, where dedupe is deferred to the full ingest).
        """
        nd = self.retriever.nd
        degree = np.zeros(nd, dtype=int)
        src, dst = self.retriever.edge_src, self.retriever.edge_dst
        if len(src):
            mask = (src < nd) & (dst < nd) & (src != dst)
            pairs = {(min(int(a), int(b)), max(int(a), int(b)))
                     for a, b in zip(src[mask], dst[mask])}
            for a, b in pairs:
                degree[a] += 1
                degree[b] += 1
        isolated = [self.documents[i].doc_id for i in range(nd) if degree[i] == 0]
        names = (list(self.retriever.entity_names)
                 + list(getattr(self.retriever, "person_names", [])))
        clusters = cluster_entities(names, self._entity_frequencies())
        ambiguous = sum(len(members) for members in clusters.values())
        report = self.dedupe_report or {}
        total_in = report.get("input", 0)
        if self.skeleton or not total_in:
            near_rate = duplicate_rate = None
        else:
            near_rate = round(report.get("near_duplicates_removed", 0) / total_in, 4)
            duplicate_rate = round(
                (report.get("exact_duplicates_removed", 0)
                 + report.get("near_duplicates_removed", 0)) / total_in, 4)
        return {
            "ingest_mode": "skeleton" if self.skeleton else "full",
            "documents": nd,
            "entities": len(names),
            "isolated_documents": len(isolated),
            "isolated_document_rate": round(len(isolated) / nd, 4) if nd else 0.0,
            "isolated_doc_ids_sample": isolated[:20],
            "ambiguous_entity_count": ambiguous,
            "ambiguous_clusters": len(clusters),
            "ambiguous_clusters_sample": dict(list(clusters.items())[:10]),
            "active_merges": len(self.state.get("entity_merges", {})),
            "near_duplicate_rate": near_rate,
            "duplicate_rate": duplicate_rate,
            "dedupe": report,
        }

    def export_backup(self, path: str | Path | None = None) -> Path:
        """Export learned state as a dated backup outside the state dir."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = Path(path).expanduser() if path else \
            self.state_dir.parent / f"pgnr-backup-{stamp}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(
            {"exported_at": _now(), "sources": self.sources, "state": self.state},
            ensure_ascii=False, indent=1), encoding="utf-8")
        return target

    def health_check(self) -> dict:
        """Self-check gate: sources, graph, state, smoke query, privacy."""
        checks = []
        for source in self.sources:
            checks.append({"check": f"source exists: {source}",
                           "ok": Path(source).exists()})
        stats = self.retriever.graph_stats
        checks.append({"check": "graph built", "ok": stats["nodes"] > stats["documents"],
                       "detail": stats})
        checks.append({"check": "state writable",
                       "ok": os.access(self.state_dir, os.W_OK)})
        try:
            hits = self.rank("what is this person working on", top_k=3)
            checks.append({"check": "smoke query answers", "ok": len(hits) > 0,
                           "detail": [h["doc_id"] for h in hits]})
        except Exception as exc:
            checks.append({"check": "smoke query answers", "ok": False, "detail": str(exc)})
        sensitive_in_corpus = [d.doc_id for d in self.documents
                               if re.search(r"(\.env|secret|credential|password)",
                                            d.doc_id, re.I)]
        checks.append({"check": "no secret-looking files ingested",
                       "ok": not sensitive_in_corpus, "detail": sensitive_in_corpus})
        return {"ok": all(c["ok"] for c in checks), "checks": checks,
                "maturity": self.profile()["maturity"]}

    # ---------------------------------------------------------------- reports
    def scan(self) -> dict:
        """Brain Scan 认知体检： dict + shareable markdown (see reports.py)."""
        from . import reports
        return reports.scan(self)

    def growth(self, *, days: int = 30) -> dict:
        """Growth log 成长日志： period diff, honest baseline (reports.py)."""
        from . import reports
        return reports.growth(self, days=days)

    def owner_model(self) -> dict:
        """Owner model 主人模型页： 项目/偏好/禁忌/口吻 (reports.py)."""
        from . import reports
        return reports.owner_model(self)

    def doctor_e2e(self, *, keep: bool = False) -> dict:
        """End-to-end loop proof on isolated temporary state (reports.py)."""
        from . import reports
        return reports.doctor_e2e(self, keep=keep)

    def decide(self, task: str) -> dict:
        """Three-state gate: Recall / Clarify / Abstain."""
        hits = self.rank(task, top_k=5)
        if not hits or hits[0]["score"] <= 0:
            return {"state": "Abstain", "reason": "no relevant material",
                    "hits": hits}
        top = hits[0]["score"]
        runner = hits[1]["score"] if len(hits) > 1 else 0.0
        confidence = top / (top + runner) if top + runner > 0 else 0.0
        conflicts = [f for f in self.state.get("facts", [])
                     if f.get("superseded_by")]
        if confidence < 0.55:
            return {"state": "Clarify",
                    "reason": f"top hits too close (confidence {confidence:.2f})",
                    "confidence": round(confidence, 4), "hits": hits}
        return {"state": "Recall", "confidence": round(confidence, 4),
                "superseded_facts": len(conflicts), "hits": hits}

    def radar(self) -> dict:
        """Brain Radar 认知巡检: contradictions, sourceless cycles, pollution."""
        facts = self.state.get("facts", [])
        contradictions = [{"fact": f.get("text"), "superseded_by": f.get("superseded_by")}
                          for f in facts if f.get("superseded_by")]
        # Sourceless cycles: doc reference cycles with no owner-file doc.
        retriever = self.retriever
        adj: dict[int, set] = {}
        for a, b in retriever.fact_pairs:
            adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
        cycles = []
        for a, nbrs in adj.items():
            for b in nbrs:
                common = nbrs & adj.get(b, set())
                for c in common:
                    if a < b < c:
                        docs = [self.documents[i] for i in (a, b, c)]
                        if all(getattr(d, "source", "") != "owner_file"
                               for d in docs):
                            cycles.append([d.doc_id for d in docs])
        pollution = [{"doc_id": d.doc_id, "trust": round(doc_trust(d), 3),
                      "risk_flags": list(getattr(d, "risk_flags", ()))}
                     for d in self.documents
                     if doc_trust(d) < 0.5 or getattr(d, "risk", 0)]
        return {"contradictions": contradictions,
                "sourceless_cycles": cycles[:20],
                "pollution_sources": pollution[:50],
                "counts": {"contradictions": len(contradictions),
                           "sourceless_cycles": len(cycles),
                           "pollution_sources": len(pollution)}}

    def demo(self, task: str = "what should I focus on next") -> dict:
        """One-command with/without-brain comparison."""
        with_brain = self.rank(task, top_k=5)
        weights = {k: (0.0 if k.startswith("gnn") else v)
                   for k, v in self.model["weights"].items()}
        scores, _ = self.retriever.query_features(
            task, {**self.model, "weights": weights})
        without = [{"doc_id": self.documents[int(j)].doc_id,
                    "title": self.documents[int(j)].title}
                   for j in np.argsort(-scores)[:5]]
        return {"task": task,
                "with_brain_gnn": [{"doc_id": h["doc_id"], "title": h["title"],
                                    "score": h["score"]} for h in with_brain],
                "without_gnn": without,
                "decision": self.decide(task)["state"]}

    # ------------------------------------------------------------- context pack
    def context_pack(self, task: str, *, top_k: int = 6,
                     token_budget: int = 1800, max_tokens: int | None = None,
                     min_score: float | None = None,
                     min_confidence: float | None = None,
                     explore: bool = False,
                     include_seed_skills: bool | None = None,
                     max_skill_hits: int = 2) -> str:
        """A cited brief an agent reads before acting on *task*.

        Extractive only: excerpts are the person's own words with doc_ids, so
        the agent can cite them and the person can audit every claim.

        Gating: if the best hit scores below ``min_score``, or the
        margin-based confidence (top / (top + runner-up)) is below
        ``min_confidence``, an empty pack is returned explaining why —
        better no context than confident-looking irrelevant context.
        ``max_tokens`` is an alias that overrides ``token_budget``.

        Every slice carries the pack's ``trace_id`` (short uuid); the
        trace_id -> doc_ids mapping is stored in state so the agent can
        later report ``learn(trace_id=..., used_doc_ids=[cited...])``
        for implicit-feedback attribution.  Shown documents count as
        exposed (``doc_exposure``), which feeds the exploration slot.
        ``explore=True`` reserves one slot for a low-exposure document
        (see ``rank``; default off for deterministic packs).
        """
        if max_tokens is not None:
            token_budget = max_tokens
        profile = self.profile()
        # Fetch a wider pool, then cap skill-class hits (seed or own
        # skills) at max_skill_hits: method material must not crowd out
        # facts about the person in a brief.
        pool = self.rank(task, top_k=max(top_k * 3, top_k + 4),
                         explore=explore or top_k >= 10,  # 10% explore slot
                         include_seed_skills=include_seed_skills)
        hits, skill_hits = [], 0
        for hit in pool:
            if len(hits) >= top_k:
                break
            doc = self.documents[self._doc_index[hit["doc_id"]]]
            if is_skill_doc(doc):
                if skill_hits >= max_skill_hits:
                    continue
                skill_hits += 1
            hits.append(hit)
        top_score = hits[0]["score"] if hits else 0.0
        runner_up = hits[1]["score"] if len(hits) > 1 else 0.0
        confidence = (top_score / (top_score + runner_up)
                      if top_score + runner_up > 0 else 0.0)
        gate = None
        if not hits:
            gate = "no material matched the task"
        elif min_score is not None and top_score < min_score:
            gate = (f"best hit score {top_score} is below min_score "
                    f"{min_score}")
        elif min_confidence is not None and confidence < min_confidence:
            gate = (f"retrieval confidence {confidence:.2f} is below "
                    f"min_confidence {min_confidence}")
        if gate:
            return (f"# Context brief for: {task}\n\n"
                    f"(empty pack — {gate}; confidence={confidence:.2f}, "
                    f"top_score={top_score}. No material is included "
                    f"rather than risk misleading context. Lower the "
                    f"threshold or rephrase the task.)\n")
        # Implicit-feedback trace: one short uuid per pack, printed on
        # every slice; mapping trace_id -> shown doc_ids stored in state
        # (bounded to the last 200 packs).
        trace_id = uuid.uuid4().hex[:8]
        traces = self.state.setdefault("traces", {})
        traces[trace_id] = {"ts": _now(), "task": task,
                            "doc_ids": [h["doc_id"] for h in hits],
                            "cited_doc_ids": [], "uncited_doc_ids": []}
        for old in list(traces)[:-200]:
            del traces[old]
        exposure = self.state.setdefault("doc_exposure", {})
        for hit in hits:
            exposure[hit["doc_id"]] = exposure.get(hit["doc_id"], 0) + 1
        self.save()
        lines = [f"# Context brief for: {task}", "",
                 f"Brain maturity: {profile['maturity']['score']}/100 "
                 f"({profile['maturity']['stage']}); "
                 f"{profile['interactions_learned_from']} interactions learned from.",
                 f"trace_id: {trace_id} (report cited doc_ids via "
                 f"learn(trace_id='{trace_id}', used_doc_ids=[...]))"]
        if self.skeleton:
            lines.append("Ingest mode: skeleton (title/category/entity graph "
                         "only; run a full onboard for full-text excerpts).")
        lines.append("")
        explicit = profile["explicit_memory"]
        if explicit:
            lines.append("## What this person has told you explicitly")
            by_id = {f["id"]: f for facts in explicit.values() for f in facts}
            for kind in ("constraint", "preference", "style", "goal", "project", "fact", "person"):
                # Current facts first, superseded ones after, both shown:
                # the agent sees the conflict and which side is newer.
                ordered = sorted(explicit.get(kind, []),
                                 key=lambda f: bool(f.get("superseded_by")))
                for fact in ordered:
                    learned = fact.get("learned_at", fact.get("created_at", "?"))
                    valid = fact.get("valid_from", learned)
                    trust = fact.get("trust", trust_for_source(fact.get("source")))
                    note = (f"confidence {fact['confidence']:.2f}, "
                            f"source {fact['source']}, trust {trust:.2f}, "
                            f"valid_from {valid}, learned_at {learned}")
                    if fact.get("superseded_by"):
                        newer = by_id.get(fact["superseded_by"], {})
                        note += (f"; SUPERSEDED (outdated) by newer fact "
                                 f"\"{newer.get('text', fact['superseded_by'])}\" "
                                 f"learned_at {newer.get('learned_at', '?')} — "
                                 f"the newer fact wins, do not rely on this one")
                    elif fact.get("conflicts_with"):
                        note += ("; CONFLICTS with a higher-trust fact "
                                 "(kept current) — treat this one as unverified")
                    if fact.get("risk"):
                        note += ("; risk flags: "
                                 + ", ".join(fact.get("risk_flags", [])))
                    lines.append(f"- [{kind}] {fact['text']} ({note})")
            lines.append("")
        if profile["inferred_preferences"]:
            lines.append("## Inferred from feedback (treat as soft signals, not facts)")
            for item in profile["inferred_preferences"]:
                lines.append(f"- {item['signal']} (strength {item['strength']}, "
                             f"{item['feedback_events']} feedback events)")
            lines.append("")
        lines.append("## Most relevant material")
        budget_chars = token_budget * 4
        used_chars = sum(len(line) for line in lines)
        query_terms = set(tokenise(task))
        for hit in hits:
            doc = self.documents[self._doc_index[hit["doc_id"]]]
            excerpt = self._excerpt(doc, query_terms)
            path = hit.get("path", {})
            hops = path.get("hops")
            block = [f"### {doc.title}  [{doc.doc_id}] [trace:{trace_id}]"
                     + (" [exploration]" if hit.get("exploration") else ""),
                     f"Why: {'; '.join(hit['why']) or 'text/graph relevance'} "
                     f"(score {hit['score']}, personal boost {hit['personal_boost']})",
                     f"Path: hops={hops if hops is not None else 'unknown'}; "
                     f"{'; '.join(path.get('via', []))} "
                     f"[category: {path.get('category', doc.label)}]",
                     f"Trust: {hit.get('trust', doc_trust(doc)):.2f} "
                     f"(source {hit.get('source', getattr(doc, 'source', 'owner_file'))}"
                     + (", seed skill — method, not personal fact"
                        if hit.get("seed_skill") else "")
                     + (f", risk flags: {', '.join(hit['risk_flags'])}"
                        if hit.get("risk_flags") else "") + ")",
                     excerpt, ""]
            block_chars = sum(len(b) for b in block)
            if used_chars + block_chars > budget_chars and used_chars > 800:
                lines.append(f"### {doc.title}  [{doc.doc_id}] [trace:{trace_id}] "
                             "(excerpt omitted: budget)")
                continue
            lines.extend(block)
            used_chars += block_chars
        lines += ["## How to use this brief",
                  "- Prefer explicit memory over inferred signals when they conflict.",
                  "- Cite doc_ids for claims drawn from the material above.",
                  "- After the task, report which doc_ids helped (used) and which "
                  "misled (rejected) so the brain keeps learning this person.",
                  f"- Or report citations implicitly: learn(trace_id='{trace_id}', "
                  "used_doc_ids=[doc_ids you cited]) — cited material gets "
                  "positive feedback automatically.", ""]
        return "\n".join(lines)

    @staticmethod
    def _excerpt(doc: Document, query_terms: set[str], *, max_chars: int = 700) -> str:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc.text)
                      if len(p.strip()) >= 40 and not p.strip().startswith("#")]
        if not paragraphs:
            return doc.text[:max_chars].strip()
        scored = sorted(paragraphs,
                        key=lambda p: -len(query_terms & set(tokenise(p))))
        return scored[0][:max_chars].strip()
