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
from collections import Counter
from pathlib import Path

import numpy as np

from .corpus import Document, is_sensitive_path, sanitise
from .intelligence import (export_graph_html, extract_decisions,
                           extract_explicit, extract_open_loops)
from .pipeline import GraphRetriever, SearchConfig, tokenise, write_run_outputs

DEFAULT_MODEL = {
    "format": "pgnr-model/default",
    "spec": {"preset": 2, "ppr_alpha": 0.15, "topk": 70, "seed_src": "fusedx",
             "appnp_alpha": 0.5, "hops": 2},
    "weights": {"vector": 1.0, "chunk_max": 1.0, "bm25": 0.7, "entity": 0.4,
                "common_entity": 0.4, "same_cat": 0.0, "fused": 0.7,
                "qexp": 0.4, "rr20": 0.3, "ppr2": 2.5, "appnp2": 0.8},
}

FACT_KINDS = ("fact", "preference", "goal", "style", "project", "person", "constraint")
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "site-packages"}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_personal_sources(sources: list[str | Path]) -> list[Document]:
    """Load everything an agent knows: .md / .txt / .jsonl / .json sources.

    Each source path becomes a namespace in the document id, and the first
    folder below it (or the source name) becomes the category label, so
    ``notes/finance/...``, ``skills/...`` and ``memory/...`` stay distinct
    but searchable together.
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
            documents.append(Document(doc_id, label, title, headings, text,
                                      mtime=(path.stat().st_mtime if path.exists() else 0.0)))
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


def _load_documents_cached(sources: list[str], state_dir: Path):
    """Load + dedupe documents, cached on disk by source fingerprint.

    Re-reading and re-deduping thousands of files on every CLI call made
    the brain too slow to use daily; the cache invalidates itself when
    any source file changes.
    """
    import pickle
    cache = state_dir / "documents.pkl"
    fingerprint = _source_fingerprint(sources)
    if cache.exists():
        try:
            saved = pickle.loads(cache.read_bytes())
            if saved.get("fingerprint") == fingerprint:
                return saved["documents"], saved["dedupe_report"]
        except Exception:
            pass
    documents, report = _dedupe(load_personal_sources(sources))
    try:
        cache.write_bytes(pickle.dumps(
            {"fingerprint": fingerprint, "documents": documents,
             "dedupe_report": report}))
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
                 decay: float = 0.999):
        self.sources = [str(Path(s).expanduser()) for s in sources]
        self.state_dir = Path(state_dir).expanduser()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.learning_rate = learning_rate
        self.decay = decay
        self.state = self._load_state()  # fail fast on corrupt state
        self.documents, self.dedupe_report = _load_documents_cached(
            self.sources, self.state_dir)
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
        import pickle
        cache = self.state_dir / "retriever.pkl"
        fingerprint = _source_fingerprint(self.sources)
        if cache.exists():
            try:
                saved = pickle.loads(cache.read_bytes())
                if saved.get("fingerprint") == fingerprint:
                    retriever = saved["retriever"]
                    retriever.cache_stats = {"hits": len(self.documents), "misses": 0}
                    return retriever
            except Exception:
                pass
        retriever = GraphRetriever(self.documents, SearchConfig(),
                                   cache_dir=self.state_dir / "cache")
        try:
            cache.write_bytes(pickle.dumps(
                {"fingerprint": fingerprint, "retriever": retriever}))
        except Exception:
            pass
        return retriever

    @staticmethod
    def _default_state() -> dict:
        return {
            "version": 1, "created_at": _now(), "interactions": 0,
            "facts": [], "feedback": [],
            "doc_affinity": {}, "category_affinity": {}, "entity_affinity": {},
            "weight_deltas": {}, "topic_counts": {},
            "audit_log": [], "consent": None, "manifest": {},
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
            vector = np.array([ent.get(name, 0.0) for name in self.retriever.entity_names])
            if np.any(vector):
                counts = np.asarray(self.retriever.doc_entity.sum(axis=1)).ravel()
                counts[counts == 0] = 1
                boost += np.asarray(self.retriever.doc_entity @ vector).ravel() / np.sqrt(counts) * 0.8
        return boost

    def rank(self, query: str, *, top_k: int = 8,
             diversity: float = 0.15) -> list[dict]:
        """Rank with learned personalisation applied, and explain each hit."""
        scores, features = self.retriever.query_features(query, self.model)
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
                value = final[idx] - diversity * max(0.0, redundancy) * abs(final[idx])
                if value > best_value:
                    best_idx, best_value = idx, value
            order.append(int(best_idx))
            pool.remove(best_idx)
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
            results.append({
                "doc_id": doc.doc_id, "title": doc.title, "label": doc.label,
                "score": round(float(final[idx]), 4),
                "base_score": round(float(scores[idx]), 4),
                "personal_boost": round(float(boost[idx]), 4),
                "why": reasons,
            })
        return results

    def _doc_entities(self, idx: int) -> list[str]:
        if not self.retriever.entity_names:
            return []
        row = self.retriever.doc_entity.getrow(idx)
        return [self.retriever.entity_names[j] for j in row.indices]

    # ---------------------------------------------------------------- learning
    def learn(self, query: str, *, used: list[str] | None = None,
              rejected: list[str] | None = None, outcome: str | None = None,
              note: str | None = None) -> dict:
        """Learn from one interaction: what helped, what did not.

        ``used`` / ``rejected`` are doc_ids from a previous ``rank`` call.
        Updates affinities (document, category, entities) and nudges feature
        weights toward whatever distinguished used from rejected documents.
        """
        used, rejected = used or [], rejected or []
        lr = self.learning_rate
        for table in ("doc_affinity", "category_affinity", "entity_affinity"):
            for key in list(self.state[table]):
                self.state[table][key] *= self.decay
                if abs(self.state[table][key]) < 1e-4:
                    del self.state[table][key]

        def bump(table: str, key: str, amount: float) -> None:
            value = self.state[table].get(key, 0.0) + amount
            self.state[table][key] = float(max(-2.0, min(2.0, value)))

        for doc_ids, sign in ((used, 1.0), (rejected, -1.0)):
            for doc_id in doc_ids:
                idx = self._doc_index.get(doc_id)
                if idx is None:
                    continue
                doc = self.documents[idx]
                bump("doc_affinity", doc_id, sign * lr)
                bump("category_affinity", doc.label, sign * lr * 0.5)
                entities = self._doc_entities(idx)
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
                 "outcome": outcome, "note": note}
        self._audit("feedback", f"{query} used={used} rejected={rejected}")
        self.state["feedback"].append(event)
        self.state["feedback"] = self.state["feedback"][-500:]
        self.save()
        return {"interactions": self.state["interactions"],
                "learned_from": {"used": used, "rejected": rejected}}

    def remember(self, text: str, *, kind: str = "fact", confidence: float = 0.9,
                 source: str = "explicit") -> dict:
        """Store an explicit fact about the person, with provenance.

        Explicit memory always outranks inference in the profile and context
        pack.  Repeating a fact strengthens it instead of duplicating it.
        """
        if kind not in FACT_KINDS:
            raise ValueError(f"kind must be one of {FACT_KINDS}")
        text = sanitise(text.strip())
        fact_id = hashlib.sha1(f"{kind}:{text.lower()}".encode()).hexdigest()[:12]
        for fact in self.state["facts"]:
            if fact["id"] == fact_id:
                fact["evidence"] += 1
                fact["confidence"] = min(1.0, max(fact["confidence"], confidence) + 0.02)
                fact["updated_at"] = _now()
                self.save()
                return fact
        fact = {"id": fact_id, "kind": kind, "text": text,
                "confidence": float(confidence), "source": source,
                "evidence": 1, "created_at": _now(), "updated_at": _now()}
        self.state["facts"].append(fact)
        self._audit("remember", f"{kind}: {text}")
        self.save()
        return fact

    def forget(self, target: str) -> dict:
        """Forget a fact (by id or substring) or reset a topic's affinities."""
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
        for table in ("doc_affinity", "category_affinity", "entity_affinity", "topic_counts"):
            for key in list(self.state[table]):
                if target.lower() in key.lower():
                    del self.state[table][key]
                    reset += 1
        self.save()
        # Cached documents/retriever hold a full corpus copy; forgetting
        # must not leave it behind on disk.
        for cache_name in ("documents.pkl", "retriever.pkl"):
            try:
                (self.state_dir / cache_name).unlink()
            except OSError:
                pass
        return {"forgot_facts": removed, "reset_affinities": reset}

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
                "very_strong_affinities": strong_affinities,
                "feedback_events": len(self.state["feedback"]),
                "advice": "Resolve conflicts with the person; forget() stale "
                          "facts; strong affinities are normal after much "
                          "feedback but check they still match current goals."}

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

    # ------------------------------------------------------------- context pack
    def context_pack(self, task: str, *, top_k: int = 6,
                     token_budget: int = 1800) -> str:
        """A cited brief an agent reads before acting on *task*.

        Extractive only: excerpts are the person's own words with doc_ids, so
        the agent can cite them and the person can audit every claim.
        """
        profile = self.profile()
        hits = self.rank(task, top_k=top_k)
        lines = [f"# Context brief for: {task}", "",
                 f"Brain maturity: {profile['maturity']['score']}/100 "
                 f"({profile['maturity']['stage']}); "
                 f"{profile['interactions_learned_from']} interactions learned from.", ""]
        explicit = profile["explicit_memory"]
        if explicit:
            lines.append("## What this person has told you explicitly")
            for kind in ("constraint", "preference", "style", "goal", "project", "fact", "person"):
                for fact in explicit.get(kind, []):
                    lines.append(f"- [{kind}] {fact['text']} "
                                 f"(confidence {fact['confidence']:.2f}, source {fact['source']})")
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
            block = [f"### {doc.title}  [{doc.doc_id}]",
                     f"Why: {'; '.join(hit['why']) or 'text/graph relevance'} "
                     f"(score {hit['score']}, personal boost {hit['personal_boost']})",
                     excerpt, ""]
            block_chars = sum(len(b) for b in block)
            if used_chars + block_chars > budget_chars and used_chars > 800:
                lines.append(f"### {doc.title}  [{doc.doc_id}] (excerpt omitted: budget)")
                continue
            lines.extend(block)
            used_chars += block_chars
        lines += ["## How to use this brief",
                  "- Prefer explicit memory over inferred signals when they conflict.",
                  "- Cite doc_ids for claims drawn from the material above.",
                  "- After the task, report which doc_ids helped (used) and which "
                  "misled (rejected) so the brain keeps learning this person.", ""]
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
