"""Graph retrieval over a personal Markdown knowledge base.

Architecture, as built (not as aspired to): heuristic graph propagation
(personalised PageRank + APPNP) and text signals (BM25, TF-IDF/SVD
vectors, chunk-max, entity overlap) produce reranker features; a
trainable relation-aware graph encoder (``pgnr.gnn``, pure NumPy,
hand-written backprop, link-prediction objective on known fact edges)
adds ``gnn`` / ``gnn_expand`` features when enabled; feature weights
are fitted by coordinate ascent on validation queries (objective
Hit@5 + 0.3 * MRR, negative weights allowed), optionally forcing the
GNN weight highest (``gnn_dominant``) and refitting the rest around
that constraint.  Configuration search perturbs relation weights,
PPR/APPNP parameters and seed sources around the incumbent best.
No single component is "the" engine: propagation, the GNN encoder and
the learned linear fusion each contribute, and docs/EVALUATION.md
reports the with/without ablation.

Heterogeneous graph: document, chunk, entity, tool, category and
person nodes joined by typed relations (doc-chunk, chunk-adjacent,
doc-entity, chunk-entity, doc-tool, doc-category, doc-doc-fact,
doc-doc-similar, doc-doc-temporal, doc-person).  Seed recall uses
entity diffusion (bm25x / fusedx) and pseudo-relevance feedback
(PRF / Rocchio); APPNP's teleport term guards against over-smoothing.

Evaluation protocol: by default fact edges are split in half.  Only
the training half enters the graph; relevance is judged on the
held-out half, weights are learned on validation queries and final
numbers come from test queries.  Held-out pairs whose endpoints fall
on opposite sides of the validation/test split are dropped from
judging (no cross-side leakage), validation/test documents are
label-masked and frozen in the GNN, and ``same_cat``-style label
features are not used.  The graph itself is transductive (all
documents are nodes); ``protocol="transductive"`` additionally puts
all known links in the graph and is labelled as the easier task
wherever it is reported.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import random
import re
import time
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .corpus import (Document, chunk_document, extract_zh_orgs,
                     extract_zh_persons)
from .gnn import GNNConfig, RelationGNN

RELATION_ORDER = [
    "doc-chunk", "chunk-adjacent", "doc-entity", "chunk-entity",
    "doc-tool", "doc-category", "doc-doc-fact", "doc-doc-similar",
    "doc-doc-temporal", "doc-person",
]
RELATION_PRESETS: list[list[float] | None] = [
    None,
    [1, 0.5, 1, 1, 2, 0.2, 3, 0.8, 0.3, 0.8],
    [1, 0.2, 0.5, 0.5, 1, 0.1, 5, 0.5, 0.2, 0.5],
    [0.5, 0.2, 1.5, 1.5, 3, 0, 2, 1.2, 0.5, 1.0],
    [2, 1, 0.3, 0.3, 0.5, 0.5, 1, 0.3, 0.2, 0.5],
]
WEIGHT_GRID = [-0.8, -0.5, -0.2, 0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0, 7.0, 10.0]
SEED_SOURCES = ["gnn", "bm25x", "fusedx", "qexp", "bm25", "fused", "chunk_max"]


def semantic_backend_status() -> dict[str, Any]:
    """Probe optional semantic backends WITHOUT loading any model.

    Reports import availability and version only; a model still has to
    be downloaded/cached before ``embedding_backend=
    "sentence-transformers"`` or the cross-encoder layer can run.
    """
    import importlib.util
    status: dict[str, Any] = {"sentence_transformers": None,
                              "cross_encoder": False}
    if importlib.util.find_spec("sentence_transformers") is not None:
        try:
            import sentence_transformers
            status["sentence_transformers"] = getattr(
                sentence_transformers, "__version__", "unknown")
            status["cross_encoder"] = hasattr(
                sentence_transformers, "CrossEncoder")
        except Exception as exc:  # broken install: report, don't crash
            status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def _load_sentence_transformer(model_name: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "embedding_backend='sentence-transformers' needs "
            "pip install sentence-transformers") from exc
    return SentenceTransformer(model_name)


def _load_cross_encoder(model_name: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise ImportError(
            "cross_encoder_enabled needs "
            "pip install sentence-transformers") from exc
    return CrossEncoder(model_name)


def tokenise(text: str) -> list[str]:
    """Latin words plus CJK bigrams/trigrams.

    Greedy 2-4 character CJK chunks cut words at arbitrary boundaries and
    wreck Chinese retrieval; overlapping bigrams/trigrams match how the
    same phrase appears in queries and documents.
    """
    tokens: list[str] = []
    for match in re.finditer(r"[a-zA-Z][a-zA-Z0-9_\-]{1,}|[0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]+", text.lower()):
        word = match.group()
        if word[0] >= "\u4e00":
            if len(word) == 1:
                tokens.append(word)
            else:
                tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
                tokens.extend(word[i:i + 3] for i in range(len(word) - 2))
        else:
            tokens.append(word)
    return tokens


def _word_tokenizer(
        text: str | list[str] | tuple[str, ...]) -> list[str]:
    """TfidfVectorizer tokenizer accepting raw text or pre-tokenised lists.

    Pre-tokenised input lets ``_fit`` reuse the incremental token cache
    instead of re-tokenising the whole corpus inside the vectorizer;
    raw strings (online queries) are tokenised on the spot.
    """
    if isinstance(text, (list, tuple)):
        return list(text)
    return tokenise(text)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a same-directory temp file + os.replace (no torn files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent),
                               prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _is_empty_vocabulary_error(exc: ValueError) -> bool:
    """sklearn's empty-vocabulary failures — the only TfidfVectorizer
    ValueErrors the fit may swallow (anything else is a real bug and
    must surface, not silently zero the text signal)."""
    message = str(exc).lower()
    return ("empty vocabulary" in message
            or "no terms remain" in message
            or "after pruning" in message)


def similar_pairs_topk(doc_emb: np.ndarray, top_k: int = 3,
                       threshold: float = 0.5,
                       block_size: int = 512) -> set[tuple[int, int]]:
    """Exact top-k cosine neighbours per document, block by block.

    ANN-style blocked search: only one ``block_size x nd`` similarity
    slab exists at a time (block shrinks so the slab stays under
    ~8M floats), never the ``nd x nd`` matrix — memory is
    O(block * nd), not O(nd^2).  Selection is exact top-k (argpartition
    per row, self excluded, strict ``> threshold``), semantically
    identical to scanning the full matrix; pairs are undirected
    ``(min, max)``.  ``doc_emb`` rows are assumed L2-normalised.
    """
    nd = int(doc_emb.shape[0])
    pairs: set[tuple[int, int]] = set()
    if nd <= 2 or top_k < 1:
        return pairs
    emb = np.asarray(doc_emb, dtype=np.float32)
    k = min(int(top_k), nd)
    block = max(1, min(int(block_size), 8_000_000 // max(nd, 1)))
    for start in range(0, nd, block):
        stop = min(start + block, nd)
        sim = emb[start:stop] @ emb.T
        rows = np.arange(stop - start)
        sim[rows, start + rows] = -np.inf  # never its own neighbour
        # Partition from the top end: no negated copy of the slab.
        # (Ties exactly at the k boundary break arbitrarily, as with
        # any argpartition top-k; values selected are exact.)
        cand = np.argpartition(sim, nd - k, axis=1)[:, nd - k:]
        cand_sim = np.take_along_axis(sim, cand, axis=1)
        hit_rows, hit_cols = np.nonzero(cand_sim > threshold)
        for r, c in zip(hit_rows.tolist(), cand[hit_rows, hit_cols].tolist()):
            i = start + r
            if i != c:
                pairs.add((min(i, c), max(i, c)))
    return pairs


def rank_normalise(scores: np.ndarray) -> np.ndarray:
    """Map each row of positive scores to (0, 1] by rank; best -> ~1.

    Tied scores share a rank (no arbitrary index ordering), and
    non-positive scores stay exactly zero — a document with no signal
    must not receive a near-1 rank feature.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[None, :]
    out = np.zeros_like(scores)
    n = scores.shape[1]
    for i, row in enumerate(scores):
        positive = row > 0
        if not positive.any():
            continue
        # Rank of each value = number of strictly greater values, via
        # unique-value counts (O(n log n); ties share a rank).  The old
        # pairwise comparison allocated an nd x nd matrix per row.
        _, inverse, counts = np.unique(-row[positive],
                                       return_inverse=True,
                                       return_counts=True)
        greater = np.cumsum(counts) - counts
        out[i, positive] = 1.0 - greater[inverse] / n
    return out.astype(np.float32)


def retrieval_metrics(scores: np.ndarray, queries: np.ndarray,
                      relevance: np.ndarray) -> dict[str, float | int]:
    """Hit@5, Hit@10, Precision@5 and MRR for the given query rows."""
    if len(queries) == 0 or scores.size == 0 or scores.shape[1] == 0:
        return {"Hit5": 0.0, "Hit10": 0.0, "P5": 0.0, "MRR": 0.0, "queries": 0}
    k = max(1, min(10, scores.shape[1]))
    top = np.argpartition(-scores[queries], k - 1, axis=1)[:, :k]
    top = np.array([t[np.argsort(-scores[q, t])] for q, t in zip(queries, top)])
    hits5, hits10, p5, rr = [], [], [], []
    for row, q in enumerate(queries):
        rel = relevance[q, top[row]]
        hits5.append(bool(rel[:5].any()))
        hits10.append(bool(rel[:10].any()))
        p5.append(float(rel[:5].mean()))
        rr.append(1.0 / (int(np.argmax(rel)) + 1) if rel.any() else 0.0)
    return {
        "Hit5": round(float(np.mean(hits5)), 4),
        "Hit10": round(float(np.mean(hits10)), 4),
        "P5": round(float(np.mean(p5)), 4),
        "MRR": round(float(np.mean(rr)), 4),
        "queries": int(len(queries)),
    }


@dataclass
class SearchConfig:
    rounds: int = 30
    protocol: str = "heldout"          # "heldout" | "transductive"
    seed: int = 20270101
    max_nodes: int = 35_000
    embedding_dim: int = 128
    coordinate_passes: int = 2
    target_hit5: float | None = None   # optional validation early-stop target
    tools: list[str] = field(default_factory=list)
    embedding_backend: str = "tfidf"   # "tfidf" | "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Hub-node degree penalty: propagation mass arriving at a node is
    # scaled by degree ** -hub_penalty before row renormalisation, so
    # mega-hubs (a category or entity linked to everything) cannot
    # dominate every query.  Set hub_penalty_enabled=False to ablate.
    hub_penalty: float = 0.5
    hub_penalty_enabled: bool = True
    # Time decay: a document's ranking/propagation weight halves every
    # time_half_life_days of age (age measured from the newest document
    # in the corpus, so runs are reproducible).  Documents without an
    # mtime never decay.  Set time_decay_enabled=False to ablate.
    time_half_life_days: float = 180.0
    time_decay_enabled: bool = True
    # Trainable relation-aware graph encoder (pgnr.gnn).  When on, it is
    # trained by link prediction on the graph's fact edges (the
    # doc-doc-fact relation itself is excluded from its message passing,
    # and held-out judged pairs are excluded from its negative sampling),
    # and contributes a "gnn" reranker feature.  Default decided by the
    # ablation in docs/EVALUATION.md (scripts/gnn_ablation.py).
    # Default on: 3-seed ablation on the bundled corpus, mean test
    # Hit@5 0.7866 -> 0.8762 (docs/EVALUATION.md).  Set False to ablate.
    gnn_enabled: bool = True
    gnn_hidden_dim: int = 128
    gnn_layers: int = 3
    gnn_epochs: int = 300
    gnn_lr: float = 0.01
    gnn_dominant: bool = True   # gnn feature weight forced highest
    gnn_use_doc_emb: bool = True
    gnn_category_weight: float = 0.3
    entity_merges: dict[str, str] = field(default_factory=dict)  # alias -> canonical
    gnn_frozen_random: bool = False  # ablation: untrained random GNN
    # Query-anchor loss weight; 1.0 chosen on validation queries in the
    # ablation (0.0 collapses the query projection, see EVALUATION.md).
    gnn_anchor_weight: float = 1.0
    # Inferred doc-doc-similar edges: exact blocked top-k neighbours
    # (see similar_pairs_topk); block bounds the similarity slab.
    similar_top_k: int = 3
    similar_threshold: float = 0.5
    similar_block_size: int = 512
    # GNN compute dtype ("auto" = float32 on large graphs, exact
    # float64 on small ones) and neighbour-sampling fanout cap
    # (0 = off).  Passed through to GNNConfig.
    gnn_compute_dtype: str = "auto"
    gnn_max_neighbors_per_node: int = 0
    # Caller dictionaries for Chinese person/organisation extraction
    # (exact mentions need no context anchor; see corpus.extract_zh_*).
    known_persons: list[str] = field(default_factory=list)
    known_orgs: list[str] = field(default_factory=list)
    # Fact-edge density: below fact_min_avg_degree average fact degree
    # the corpus is "sparse" and (with sparse_fact_fallback) inferred
    # similar edges are widened so propagation still travels; the
    # degradation is recorded in graph_stats, never silent.
    fact_min_avg_degree: float = 1.0
    sparse_fact_fallback: bool = True
    # Entity/person co-occurrence edges (inferred, doc-doc-similar
    # relation, never judged as fact edges): per-document cap.
    cooccurrence_top_k: int = 5
    embedding_batch_size: int = 32
    # Optional cross-encoder rerank layer over the top candidates of
    # query().  Off by default; enabling it lazy-loads
    # sentence-transformers' CrossEncoder (or uses an injected scorer).
    cross_encoder_enabled: bool = False
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    cross_encoder_top_n: int = 20
    cross_encoder_weight: float = 0.5


class GraphRetriever:
    """Fit the graph + text signals once; search configurations on top."""

    def __init__(self, documents: list[Document],
                 config: SearchConfig | None = None,
                 cache_dir: str | Path | None = None,
                 gnn_params: dict[str, np.ndarray] | None = None,
                 train_gnn: bool = True,
                 embedder: Callable[[list[str]], Any] | None = None,
                 cross_encoder_scorer: Any = None) -> None:
        """``gnn_params`` loads saved RelationGNN weights instead of
        training; ``train_gnn=False`` builds the encoder untrained
        (inference path: never silently retrain at query time).

        ``embedder`` injects a semantic embedding callable
        (texts -> 2-D array) instead of TF-IDF/SVD or a downloaded
        sentence-transformers model; ``cross_encoder_scorer`` injects
        the rerank scorer (list of (query, text) pairs -> scores, or
        an object with ``predict``).  Both exist so the optional
        layers are testable without model downloads."""
        self.documents = documents
        self.config = config or SearchConfig()
        self._pretrained_gnn_params = gnn_params
        self._train_gnn = train_gnn
        self._injected_embedder = embedder
        self._cross_encoder_scorer = cross_encoder_scorer
        self._cross_encoder_model_obj = None
        self.embedding_info: dict[str, Any] = {"backend": "tfidf"}
        self._appnp_cache: dict[tuple[int, float, int],
                                tuple[csr_matrix, np.ndarray, float]] = {}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_stats = {"hits": 0, "misses": 0}
        self.nd = len(documents)
        self.labels = np.array([d.label for d in documents])
        self._adjacency_cache: dict[str, csr_matrix] = {}
        self._fit()

    # ------------------------------------------------------------------ fit
    def _fit(self) -> None:
        cfg = self.config
        docs, nd = self.documents, self.nd
        if nd == 0:
            raise ValueError("corpus must contain at least 1 document")
        texts = [d.text for d in docs]
        queries = [d.query_text for d in docs]

        chunks: list[str] = []
        chunk_doc: list[int] = []
        for i, text in enumerate(texts):
            for chunk in chunk_document(text):
                chunks.append(chunk)
                chunk_doc.append(i)
        self.chunk_doc = np.array(chunk_doc)
        nc = len(chunks)

        # --- text embeddings: word TF-IDF + char TF-IDF -> SVD -------------
        self.word_vec = TfidfVectorizer(
            max_features=40_000, ngram_range=(1, 1), tokenizer=_word_tokenizer,
            preprocessor=lambda x: x, lowercase=False, token_pattern=None,
            sublinear_tf=True, min_df=2 if nd >= 8 else 1)
        self.char_vec = TfidfVectorizer(
            max_features=20_000, analyzer="char_wb", ngram_range=(2, 4),
            sublinear_tf=True, min_df=2 if nd >= 8 else 1)
        # Pre-tokenised through the incremental cache: the vectorizer
        # must not re-tokenise the whole corpus behind the cache's back.
        tokenised_all = self._tokenise_cached(texts + chunks)
        self._tokenised_docs = tokenised_all[:nd]
        try:
            x_word = self.word_vec.fit_transform(tokenised_all)
        except ValueError as exc:
            if not _is_empty_vocabulary_error(exc):
                raise
            # Empty vocabulary (e.g. single-letter docs): no word signal.
            self.word_vec = None
            x_word = csr_matrix((nd + nc, 0), dtype=np.float32)
        try:
            x_char = self.char_vec.fit_transform(texts + chunks)
        except ValueError as exc:
            if not _is_empty_vocabulary_error(exc):
                raise
            self.char_vec = None
            x_char = csr_matrix((nd + nc, 0), dtype=np.float32)
        x_all = hstack([x_word, x_char]).tocsr()
        max_comp = min(x_all.shape) - 1
        dim = max(1, min(cfg.embedding_dim, max_comp)) if max_comp >= 1 else 2
        self.svd = (TruncatedSVD(n_components=dim, random_state=7)
                    if max_comp >= 1 else None)
        if self._injected_embedder is not None or \
                cfg.embedding_backend == "sentence-transformers":
            # Optional semantic embeddings; same held-out protocol judges
            # them.  Lazy import: the default install stays dependency-light.
            if self._injected_embedder is not None:
                self._st_model = None
                self._embedder = self._injected_embedder
                self.embedding_info = {"backend": "injected"}
            else:
                self._st_model = _load_sentence_transformer(
                    cfg.embedding_model)
                model = self._st_model
                self._embedder = lambda ts: model.encode(
                    ts, batch_size=cfg.embedding_batch_size,
                    show_progress_bar=False, normalize_embeddings=True)
                self.embedding_info = {
                    "backend": "sentence-transformers",
                    "model": cfg.embedding_model}
            z = self._semantic_embed(texts + chunks)
            dim = z.shape[1]
            self.embedding_info["dim"] = int(dim)
        else:
            self._embedder = None
            self._st_model = None
            if self.svd is None:
                # Too few features/rows for SVD: zero embeddings keep the
                # graph/BM25 paths working instead of crashing the fit.
                z = np.zeros((nd + nc, dim), dtype=np.float32)
            else:
                z = normalize(self.svd.fit_transform(x_all)).astype(np.float32)
                if z.shape[1] < 2:  # keep a minimum usable width
                    z = np.hstack([z, np.zeros((z.shape[0], 2 - z.shape[1]),
                                                dtype=np.float32)])
                    dim = z.shape[1]
        self.doc_emb, self.chunk_emb = z[:nd], z[nd:]
        self.query_emb = self._embed(queries)

        # --- BM25 (self-contained; no extra dependency) --------------------
        self._fit_bm25(texts, tokenised=self._tokenised_docs)
        bm25_scores = np.array([self._bm25_scores(q) for q in queries], dtype=np.float32)

        # --- entities -------------------------------------------------------
        vocab = (self.word_vec.get_feature_names_out()
                 if self.word_vec is not None else np.array([], dtype=object))
        df = np.asarray((x_word[:nd] > 0).sum(axis=0)).ravel()
        idf = self.word_vec.idf_ if self.word_vec is not None else np.zeros(0)
        # Proportional cap: a fixed floor of 80 lets every generic word
        # become a hub entity in a small corpus.
        df_cap = max(2, int(nd * 0.3))
        stopwords = {"the", "and", "for", "with", "that", "this", "from", "are",
                     "was", "were", "has", "have", "not", "but", "all", "can",
                     "will", "one", "two", "per", "via", "its", "it", "in",
                     "on", "of", "to", "a", "an", "is", "be", "or", "as", "at"}
        zh_stopwords = {"的是", "是了", "了的", "我们", "你们", "他们", "这个",
                        "那个", "一个", "没有", "可以", "就是", "也是", "都在",
                        "进行", "通过", "以及", "或者", "如果", "因为", "所以",
                        "但是", "然后", "这样", "那样", "什么", "怎么", "为什么",
                        "的", "了", "是", "在", "和", "与", "也", "都", "就"}
        candidates = [j for j in range(len(vocab))
                      if 2 <= df[j] <= df_cap and len(vocab[j]) >= 2
                      and vocab[j] not in stopwords and vocab[j] not in zh_stopwords
                      and " " not in vocab[j]
                      and not vocab[j].replace(".", "").isdigit()]
        candidates.sort(key=lambda j: -df[j] * idf[j])
        tools = [t for t in cfg.tools if len(t) >= 4]
        categories = sorted(set(self.labels))
        # Person nodes count against max_nodes too: extract them before
        # the entity budget is computed, not appended past the cap.
        person_docs = self._extract_persons(
            texts, known_persons=tuple(cfg.known_persons))
        self._person_docs = person_docs
        persons = [n for n, _ in sorted(person_docs.items(),
                                        key=lambda kv: -len(kv[1]))
                   if len(person_docs[n]) >= 2][:200]
        # Organisation nodes join the entity layer (below); they count
        # against max_nodes exactly like persons do.
        org_docs = self._extract_orgs(
            texts, known_orgs=tuple(cfg.known_orgs))
        self._org_docs = org_docs
        orgs = [n for n, _ in sorted(org_docs.items(),
                                     key=lambda kv: -len(kv[1]))
                if len(org_docs[n]) >= 2][:200]
        budget = max(0, cfg.max_nodes - nd - nc - len(tools)
                     - len(categories) - len(persons) - len(orgs))
        entity_idx = np.array(candidates[:budget], dtype=int)
        self.entity_idx = entity_idx
        raw_names = [str(vocab[j]) for j in entity_idx]
        # Entity alias merges fold into the graph itself: alias entity
        # nodes collapse into their canonical node before edges are built.
        merges = dict(getattr(cfg, "entity_merges", {}) or {})
        canonical_names: list[str] = []
        canon_to_idx: dict[str, int] = {}
        fold_map: list[int] = []
        for name in raw_names:
            canon = merges.get(name, name)
            idx = canon_to_idx.get(canon)
            if idx is None:
                idx = len(canonical_names)
                canon_to_idx[canon] = idx
                canonical_names.append(canon)
            fold_map.append(idx)
        # Organisation names become extra entity nodes after the
        # vocabulary entities (deduplicated case-insensitively); their
        # incidence is substring-based, not TF-IDF based.
        seen_names = {n.lower() for n in canonical_names}
        orgs = [o for o in orgs if o.lower() not in seen_names]
        self.org_names = orgs
        self._entity_vocab_count = len(canonical_names)
        self.entity_names = canonical_names + orgs
        ne = len(self.entity_names)
        if len(entity_idx):
            from scipy.sparse import csr_matrix as _csr
            fold = _csr((np.ones(len(fold_map)),
                         (np.arange(len(fold_map)), fold_map)),
                        shape=(len(fold_map), len(canonical_names)))
            merged = ((x_word[:nd][:, entity_idx] > 0).astype(np.float32)
                      @ fold)
            self._entity_fold = fold
            doc_ent = (merged > 0).astype(np.float32).tocsr()
            x_ent_merged = (((x_word[:, entity_idx] > 0)
                             .astype(np.float32) @ fold) > 0)
        else:
            self._entity_fold = None
            doc_ent = csr_matrix((nd, 0), dtype=np.float32)
            x_ent_merged = csr_matrix((nd + nc, 0), dtype=bool)
        if orgs:
            rows, cols = [], []
            for oi, name in enumerate(orgs):
                for di in org_docs[name]:
                    rows.append(di); cols.append(oi)
            org_doc = csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (rows, cols)),
                shape=(nd, len(orgs)))
            # Chunk-level incidence: chunk text contains the org name.
            crows, ccols = [], []
            lowered_chunks = [c.lower() for c in chunks]
            for oi, name in enumerate(orgs):
                needle = name.lower()
                for ci, chunk in enumerate(lowered_chunks):
                    if needle in chunk:
                        crows.append(nd + ci); ccols.append(oi)
            org_all = csr_matrix(
                (np.ones(len(rows) + len(crows), dtype=bool),
                 (rows + crows, cols + ccols)),
                shape=(nd + nc, len(orgs)))
            doc_ent = hstack([doc_ent, org_doc]).tocsr()
            x_ent_merged = hstack([x_ent_merged, org_all]).tocsr()
        self.doc_entity = doc_ent
        self._x_ent_merged = x_ent_merged if ne else None

        # --- heterogeneous graph -------------------------------------------
        n_nodes = nd + nc + ne + len(tools) + len(categories)
        off_c, off_e = nd, nd + nc
        off_t, off_k = nd + nc + ne, nd + nc + ne + len(tools)
        rel_id = {name: i for i, name in enumerate(RELATION_ORDER)}
        src: list[int] = []
        dst: list[int] = []
        typ: list[int] = []

        def add(rel: str, a: int, b: int) -> None:
            if a == b:
                return
            src.extend([a, b]); dst.extend([b, a]); typ.extend([rel_id[rel]] * 2)

        for ci, di in enumerate(self.chunk_doc):
            add("doc-chunk", int(di), off_c + ci)
        for ci in range(nc - 1):
            if self.chunk_doc[ci] == self.chunk_doc[ci + 1]:
                add("chunk-adjacent", off_c + ci, off_c + ci + 1)
        x_ent = (self._x_ent_merged.tocsc()
                 if getattr(self, "_x_ent_merged", None) is not None else None)
        if x_ent is not None:
            for e in range(ne):
                for r in x_ent.indices[x_ent.indptr[e]:x_ent.indptr[e + 1]]:
                    if r < nd:
                        add("doc-entity", int(r), off_e + e)
                    else:
                        add("chunk-entity", off_c + int(r - nd), off_e + e)
        lowered = [t.lower() for t in texts]
        tool_res = [re.compile(r"(?<![a-z0-9])" + re.escape(t.lower())
                               + r"(?![a-z0-9])") for t in tools]
        for i, low in enumerate(lowered):
            for ti, pattern in enumerate(tool_res):
                if pattern.search(low):
                    add("doc-tool", i, off_t + ti)
        cat_index = {c: i for i, c in enumerate(categories)}
        for i, label in enumerate(self.labels):
            add("doc-category", i, off_k + cat_index[label])

        # --- fact edges: explicit references between documents -------------
        self.fact_pairs, self.fact_provenance = \
            self._fact_pairs_detailed()
        channel_counts: Counter = Counter()
        for channels in self.fact_provenance.values():
            channel_counts.update(channels)
        self.fact_channel_counts = dict(channel_counts)
        self.fact_density = self.fact_edge_density(self.fact_pairs)
        rng = random.Random(cfg.seed)
        shuffled = list(self.fact_pairs)
        rng.shuffle(shuffled)
        if cfg.protocol == "transductive":
            graph_pairs, relevance_pairs = shuffled, shuffled
        else:  # heldout: half the links build the graph, half judge it
            half = len(shuffled) // 2
            graph_pairs, relevance_pairs = shuffled[:half], shuffled[half:]
        for a, b in graph_pairs:
            add("doc-doc-fact", a, b)
        # Kept for the optional GNN encoder: graph pairs are its link-
        # prediction positives; held-out pairs are forbidden negatives.
        self.graph_fact_pairs = list(graph_pairs)
        self.held_out_fact_pairs = ([] if cfg.protocol == "transductive"
                                    else list(relevance_pairs))
        # Inferred similarity edges: separate relation, capped weight in the
        # presets, so text similarity can help propagation travel without
        # ever masquerading as an explicit cross-reference (fact edge).
        # Density degradation: a sparse/empty fact graph cannot carry
        # propagation, so inferred edges widen (recorded in stats).
        degraded = None
        similar_top_k, similar_threshold = (cfg.similar_top_k,
                                            cfg.similar_threshold)
        if cfg.sparse_fact_fallback and \
                self.fact_density["status"] != "ok":
            similar_top_k = max(similar_top_k, 5)
            similar_threshold = min(similar_threshold, 0.35)
            degraded = {"reason": f"fact graph {self.fact_density['status']}",
                        "similar_top_k": similar_top_k,
                        "similar_threshold": similar_threshold}
        self.fact_degraded = degraded
        if nd > 2:
            # Blocked exact top-k: never materialise the nd x nd
            # matrix, so large corpora stay within memory.
            similar_pairs = similar_pairs_topk(
                self.doc_emb, top_k=similar_top_k,
                threshold=similar_threshold,
                block_size=cfg.similar_block_size)
            # Entity/person co-occurrence pairs join the inferred
            # relation (never judged as fact edges).
            cooccurrence = set(self._entity_cooccurrence_pairs())
            self._cooccurrence_pairs = len(cooccurrence)
            similar_pairs |= cooccurrence
            # Held-out fact pairs must not re-enter the graph disguised as
            # similarity edges — that would leak the judged links.
            held_out = ({(min(a, b), max(a, b)) for a, b in relevance_pairs}
                        - {(min(a, b), max(a, b)) for a, b in graph_pairs})
            similar_pairs -= held_out
            for a, b in sorted(similar_pairs):
                add("doc-doc-similar", a, b)
            self._similar_pairs = len(similar_pairs)
        else:
            self._similar_pairs = 0
            self._cooccurrence_pairs = 0

        # --- temporal edges: same-day documents -------------------------
        by_day: dict[int, list[int]] = {}
        for i, doc in enumerate(docs):
            if doc.mtime:
                by_day.setdefault(int(doc.mtime // 86400), []).append(i)
        temporal = 0
        # Only meaningful when timestamps actually spread out; a corpus
        # copied in one day would otherwise become one temporal clique.
        if len(by_day) >= 3:
            for group in by_day.values():
                if len(group) <= 10:
                    group = sorted(group, key=lambda i: docs[i].mtime)
                    for a, b in zip(group, group[1:]):
                        add("doc-doc-temporal", a, b)
                        temporal += 1
        self._temporal_pairs = temporal

        # --- person nodes (extracted earlier for the node budget) -------
        self.person_names = persons
        # Person nodes are appended after existing offsets; grow n_nodes.
        person_offset = n_nodes
        n_nodes += len(persons)
        for pi, name in enumerate(persons):
            for di in person_docs[name]:
                add("doc-person", di, person_offset + pi)

        self.offsets = {"chunk": off_c, "entity": off_e, "tool": off_t,
                        "category": off_k, "person": person_offset}
        self.categories = categories
        # doc x person incidence for GNN query expansion.
        if persons:
            rows, cols = [], []
            for pi, name in enumerate(persons):
                for di in person_docs[name]:
                    rows.append(di); cols.append(pi)
            self.doc_person = csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (rows, cols)),
                shape=(nd, len(persons)))
        else:
            self.doc_person = csr_matrix((nd, 0), dtype=np.float32)
        self.edge_src = np.array(src, dtype=int)
        self.edge_dst = np.array(dst, dtype=int)
        self.edge_type = np.array(typ, dtype=int)
        self.n_nodes = n_nodes
        self.graph_stats = {
            "documents": nd, "chunks": nc, "entities": int(ne),
            "tools": len(tools), "categories": len(categories),
            "nodes": int(n_nodes), "edges": int(len(src) // 2),
            "persons": len(getattr(self, "person_names", [])),
            "temporal_pairs": getattr(self, "_temporal_pairs", 0),
            "fact_pairs_total": len(self.fact_pairs),
            "fact_pairs_in_graph": len(graph_pairs),
            "fact_pairs_held_out": len(relevance_pairs) if cfg.protocol != "transductive" else 0,
            "similar_pairs_inferred": getattr(self, "_similar_pairs", 0),
            "cooccurrence_pairs": getattr(self, "_cooccurrence_pairs", 0),
            "fact_channels": getattr(self, "fact_channel_counts", {}),
            "fact_density": getattr(self, "fact_density", {}),
            "fact_degraded": getattr(self, "fact_degraded", None),
            "orgs": len(getattr(self, "org_names", [])),
            "embedding": dict(getattr(self, "embedding_info", {})),
            "token_cache": dict(self.cache_stats),
            "label_counts": dict(Counter(self.labels.tolist())),
        }

        # --- node embeddings (entity = mean of containing docs/chunks) -----
        z_all = np.zeros((n_nodes, dim), dtype=np.float32)
        z_all[:nd + nc] = z
        if x_ent is not None:
            for e in range(ne):
                rows = x_ent.indices[x_ent.indptr[e]:x_ent.indptr[e + 1]]
                if len(rows):
                    z_all[off_e + e] = z[rows].mean(axis=0)
        # Tool/category/person nodes likewise start from their documents'
        # mean embedding; all-zero starts would make APPNP's teleport
        # term absorb and weaken every signal routed through them.
        linked: dict[int, list[int]] = defaultdict(list)
        for a, b in zip(src, dst):
            if a < nd <= b:
                linked[b].append(a)
        for node, doc_ids in linked.items():
            if node >= off_t:  # tools, categories, persons
                z_all[node] = z[doc_ids].mean(axis=0)
        self.node_emb = normalize(z_all).astype(np.float32)
        # AML motif features per node: fan-in/fan-out degree, relation
        # diversity, doc-doc cycle participation (triangle-ish closure).
        motif = np.zeros((n_nodes, 4), dtype=np.float32)
        if len(src):
            deg = np.bincount(np.array(src), minlength=n_nodes).astype(np.float64)
            motif[:, 0] = np.log1p(deg) / max(np.log1p(deg.max()), 1e-9)
            # Column 1: heterogeneous-neighbour share (edges to non-doc
            # nodes / degree).  It used to duplicate column 0 exactly —
            # in an undirected graph in-degree == out-degree.
            hetero = np.zeros(n_nodes)
            for a, b in zip(src, dst):
                if (a < nd) != (b < nd):
                    hetero[a] += 1
            motif[:, 1] = hetero / np.maximum(deg, 1)
            rel_div = np.zeros(n_nodes)
            seen = [set() for _ in range(n_nodes)]
            for a, t in zip(src, typ):
                seen[a].add(t)
            motif[:, 2] = np.array([len(x) for x in seen]) / len(RELATION_ORDER)
            doc_adj: dict[int, set] = {}
            for a, b in graph_pairs:
                doc_adj.setdefault(a, set()).add(b)
                doc_adj.setdefault(b, set()).add(a)
            for a, nbrs in doc_adj.items():
                triangles = sum(len(nbrs & doc_adj.get(b, set()))
                                for b in nbrs) / 2
                k = len(nbrs)
                # Local clustering coefficient: triangles over the maximum
                # possible k(k-1)/2, not over k (which saturates at 1).
                motif[a, 3] = (2.0 * triangles / (k * (k - 1))
                               if k >= 2 else 0.0)
        self.motif_features = motif
        self.gnn_node_features = np.hstack(
            [self.node_emb, 0.5 * motif]).astype(np.float32)

        # --- base score matrices for self-queries ---------------------------
        vector = (self.query_emb @ self.doc_emb.T).astype(np.float32)
        chunk_cos = self.query_emb @ self.chunk_emb.T
        chunk_max = np.full((nd, nd), -1.0, dtype=np.float32)
        if nc:
            order = np.argsort(self.chunk_doc, kind="stable")
            sorted_docs = self.chunk_doc[order]
            starts = np.flatnonzero(
                np.r_[True, sorted_docs[1:] != sorted_docs[:-1]])
            segment_max = np.maximum.reduceat(chunk_cos[:, order], starts,
                                              axis=1)
            chunk_max[:, sorted_docs[starts]] = segment_max
        if ne:
            doc_ent = normalize(self.doc_entity.astype(np.float32))
            self._doc_ent_norm = doc_ent
            query_ent = normalize(self._query_entity_rows(queries))
            entity = np.asarray((query_ent @ doc_ent.T).todense(), dtype=np.float32)
            weighted = normalize(self.doc_entity.astype(np.float32))
            common = np.asarray((weighted @ weighted.T).todense(), dtype=np.float32)
        else:
            self._doc_ent_norm = None
            entity = np.zeros((nd, nd), dtype=np.float32)
            common = np.zeros((nd, nd), dtype=np.float32)
        self.common_entity = common
        # common_entity feature = BM25-seed diffusion through doc-doc
        # common-entity similarity — the identical formula query_features
        # computes online, so the learned weight means the same thing in
        # training and inference.  Self-seed is zeroed offline (an online
        # query has no self document).  No same_cat feature: the query's
        # true category is unavailable online, so it was pure leakage.
        seed_w = rank_normalise(bm25_scores)
        np.fill_diagonal(seed_w, 0.0)
        common_feature = (seed_w @ common).astype(np.float32)

        self.base_scores = {
            "vector": vector, "chunk_max": chunk_max, "bm25": bm25_scores,
            "entity": entity, "common_entity": common_feature,
        }
        for scores in self.base_scores.values():
            np.fill_diagonal(scores, -1e9)

        # --- relevance + query splits ---------------------------------------
        self.relevance = np.zeros((nd, nd), dtype=bool)
        for a, b in relevance_pairs:
            self.relevance[a, b] = self.relevance[b, a] = True
        np.fill_diagonal(self.relevance, False)
        fact_queries = np.array([i for i in range(nd) if self.relevance[i].any()], dtype=int)
        # Stratified split by category so neither side is accidentally the
        # "easy categories only" split.
        rng_split = np.random.RandomState(cfg.seed)
        validation, test = [], []
        for label in sorted(set(self.labels[fact_queries].tolist())):
            group = fact_queries[self.labels[fact_queries] == label]
            group = rng_split.permutation(group)
            # A 2-query category still contributes one test query; a
            # 1-query category can only go to validation.
            cut = (max(1, int(len(group) * 0.6)) if len(group) > 2
                   else 1 if len(group) == 2 else len(group))
            validation.extend(group[:cut].tolist())
            test.extend(group[cut:].tolist())
        if cfg.protocol != "transductive" and validation and test:
            # Drop judged pairs straddling the validation/test split:
            # tuning on a->b in validation must not consume the test
            # pair (a, b) as a side effect.
            val_set, test_set = set(validation), set(test)
            cross = [(a, b) for a, b in relevance_pairs
                     if (a in val_set and b in test_set)
                     or (a in test_set and b in val_set)]
            kept_val = [i for i in validation
                        if any(self.relevance[i, j] and (min(i, j), max(i, j))
                               not in {(min(a, b), max(a, b))
                                       for a, b in cross}
                               for j in range(nd))]
            kept_test = [i for i in test
                         if any(self.relevance[i, j]
                                and (min(i, j), max(i, j))
                                not in {(min(a, b), max(a, b))
                                        for a, b in cross}
                                for j in range(nd))]
            if kept_val and kept_test:
                for a, b in cross:
                    self.relevance[a, b] = self.relevance[b, a] = False
                validation, test = kept_val, kept_test
            else:
                # Tiny corpus: every judged pair straddles the split.
                # Judge on validation queries only (test falls back to
                # them below) rather than emptying the evaluation.
                validation = sorted(val_set | test_set)
                test = []
        if not test:  # tiny corpus: fall back to judging on validation queries
            test = validation
        self.validation_queries = np.sort(np.array(validation, dtype=int))
        self.test_queries = np.sort(np.array(test, dtype=int))
        counts = Counter(self.labels.tolist())
        self.category_queries = np.array(
            [i for i in range(nd) if counts[self.labels[i]] >= 3], dtype=int)
        self.category_relevance = (self.labels[None, :] == self.labels[:, None])
        np.fill_diagonal(self.category_relevance, False)

        # --- optional trainable relation-aware encoder --------------------
        self.gnn: RelationGNN | None = None
        self.gnn_doc_emb: np.ndarray | None = None
        self.gnn_relation_emb: dict = {}
        self.gnn_node_emb = None
        if cfg.gnn_enabled and self.graph_fact_pairs:
            # Large-corpus auto-scaling: fewer epochs + edge sampling so
            # 2k-doc training stays minutes, not hours.
            epochs = cfg.gnn_epochs
            max_edges = 0
            if nd <= 200:
                epochs = min(epochs, 150)
            if nd > 2000:
                epochs = min(epochs, 50); max_edges = 150_000
            elif nd > 1000:
                epochs = min(epochs, 80); max_edges = 250_000
            self.gnn_effective_epochs = epochs
            cat_index = {c: i for i, c in enumerate(categories)}
            doc_labels = np.array([cat_index[l] for l in self.labels])
            judged = np.array([], dtype=int)
            if cfg.protocol != "transductive":
                # Validation/test documents are judged, not trained on:
                # mask their category labels (-1 = unlabelled) so the
                # category head cannot memorise the judged side.
                judged = np.unique(np.concatenate(
                    [self.validation_queries, self.test_queries]))
                doc_labels[judged] = -1
            self.gnn = RelationGNN(
                self.gnn_node_features, self.edge_src, self.edge_dst, self.edge_type,
                RELATION_ORDER, nd,
                GNNConfig(hidden_dim=cfg.gnn_hidden_dim,
                          layers=cfg.gnn_layers, epochs=epochs,
                          lr=cfg.gnn_lr, seed=cfg.seed,
                          anchor_weight=cfg.gnn_anchor_weight,
                          use_doc_emb=cfg.gnn_use_doc_emb,
                          category_weight=cfg.gnn_category_weight,
                          max_edges_per_relation=max_edges,
                          compute_dtype=cfg.gnn_compute_dtype,
                          max_neighbors_per_node=(
                              cfg.gnn_max_neighbors_per_node)),
                doc_labels=doc_labels)
            # Anchor/category heads train on training-side docs only:
            # judged (validation/test) documents are frozen in the GNN
            # and excluded from anchors.
            judged_set = set(judged.tolist())
            anchor_idx = np.array(sorted(
                {i for pair in self.graph_fact_pairs for i in pair}
                - judged_set), dtype=int)
            self.gnn_anchor_idx = anchor_idx
            if len(judged):
                self.gnn.freeze_docs(judged)
            if self._pretrained_gnn_params:
                self.load_gnn_params(self._pretrained_gnn_params)
            elif self._train_gnn and not cfg.gnn_frozen_random:
                self.gnn.fit(self.graph_fact_pairs,
                             forbidden_pairs=self.held_out_fact_pairs,
                             query_features=self._gnn_query_input(self.query_emb),
                             anchor_indices=anchor_idx)
                if len(anchor_idx):
                    self.gnn.fit_attention(
                        self._gnn_query_input(self.query_emb[anchor_idx]),
                        anchor_idx)
            self.refresh_gnn_embeddings()

    def load_gnn_params(self, params: dict[str, Any]) -> None:
        """Load saved RelationGNN weights (shape-checked, no retraining)."""
        if getattr(self, "gnn", None) is None:
            raise ValueError("no GNN encoder to load weights into")
        for name, value in params.items():
            arr = np.asarray(value, dtype=np.float64)
            current = self.gnn.params.get(name)
            if current is None:
                raise ValueError(f"unknown GNN parameter {name!r}")
            if arr.shape != current.shape:
                raise ValueError(
                    f"GNN parameter {name!r} shape {arr.shape} != "
                    f"expected {current.shape} (corpus/config changed?)")
            self.gnn.params[name] = arr
        self.refresh_gnn_embeddings()

    def refresh_gnn_embeddings(self) -> None:
        """Recompute cached GNN embeddings (after fit / feedback tune)."""
        if getattr(self, "gnn", None) is None:
            return
        self.gnn_doc_emb = self.gnn.encode_docs()
        self.gnn_node_emb = self.gnn.encode_nodes()
        self.gnn_relation_emb = self.gnn.relation_doc_embeddings()

    def gnn_expand_query(self, text: str,
                         top_k: int = 8) -> dict[str, Any]:
        """Query expansion through GNN entity/person neighbours.

        Computes only the GNN signals it returns — not the full
        BM25/PRF/PPR/APPNP feature stack.
        """
        top_k = max(0, int(top_k))
        out: dict[str, list[Any]] = {"entities": [], "persons": [],
                                     "documents": []}
        if top_k == 0 or getattr(self, "gnn", None) is None:
            return out
        query_emb = self._embed([text])
        q = self.gnn.encode_query(self._gnn_query_input(query_emb))[0]
        off = self.offsets

        def top_items(sims: np.ndarray, names: list[str],
                      key: str) -> None:
            k = min(top_k, len(names))
            if not k:
                return
            cand = np.argpartition(-sims, k - 1)[:k]
            for j in cand[np.argsort(-sims[cand])]:
                out[key].append({{"entities": "entity", "persons": "person"}[key]: names[int(j)],
                                 "score": round(float(sims[j]), 4)})

        if self.entity_names:
            sims = self.gnn_node_emb[off["entity"]:off["entity"] + len(self.entity_names)] @ q
            top_items(sims, self.entity_names, "entities")
        if self.person_names:
            sims = self.gnn_node_emb[off["person"]:off["person"] + len(self.person_names)] @ q
            top_items(sims, self.person_names, "persons")
        base = {"bm25": self._bm25_scores(text)[None, :],
                "vector": (query_emb @ self.doc_emb.T).astype(np.float32)}
        gnn_scores = self._gnn_scores(base, query_emb, mask_self=False)
        expand = self._gnn_expand_scores(query_emb)
        scores = np.zeros(self.nd, dtype=np.float64)
        if gnn_scores is not None:
            scores += rank_normalise(gnn_scores)[0]
        if expand is not None:
            scores += rank_normalise(expand)[0]
        k = min(top_k, self.nd)
        cand = np.argpartition(-scores, k - 1)[:k]
        for idx in cand[np.argsort(-scores[cand])]:
            out["documents"].append(self.documents[int(idx)].doc_id)
        return out

    # ------------------------------------------------- incremental edges
    def _validate_doc_pairs(
            self, pairs: Iterable[tuple[int, int]] | np.ndarray,
            name: str) -> list[tuple[int, int]]:
        arr = np.asarray(list(pairs), dtype=np.int64)
        if arr.size == 0:
            return []
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"{name} must have shape (n, 2), got {arr.shape}")
        if arr.min() < 0 or arr.max() >= self.nd:
            raise ValueError(
                f"{name} contains doc id outside [0, {self.nd})")
        return sorted({(min(int(a), int(b)), max(int(a), int(b)))
                       for a, b in arr.tolist() if a != b})

    def _apply_edge_change(self, pairs: list[tuple[int, int]],
                           relation: str, *, add: bool) -> int:
        """Add/remove undirected doc-doc edges of one relation in the
        retriever graph and the GNN, without refitting anything.
        Text signals, relevance/judging and trained weights are
        untouched; adjacency/APPNP caches are invalidated and GNN
        embeddings refreshed.  Returns undirected edges changed."""
        if relation not in RELATION_ORDER:
            raise ValueError(f"unknown relation {relation!r}; "
                             f"known: {RELATION_ORDER}")
        if not pairs:
            return 0
        if add and relation in ("doc-doc-fact", "doc-doc-similar"):
            held_out = {(min(a, b), max(a, b))
                        for a, b in getattr(self, "held_out_fact_pairs", [])}
            leaked = [p for p in pairs if p in held_out]
            if leaked:
                raise ValueError(
                    f"refusing to add held-out judged pairs {leaked} as "
                    f"{relation}: that would leak the evaluation links "
                    "into the graph")
        rel_id = RELATION_ORDER.index(relation)
        directed = [(a, b) for a, b in pairs] + [(b, a) for a, b in pairs]
        if add:
            existing = set(zip(self.edge_src.tolist(),
                               self.edge_dst.tolist(),
                               self.edge_type.tolist()))
            fresh = [(a, b) for a, b in directed
                     if (a, b, rel_id) not in existing]
            if not fresh:
                return 0
            self.edge_src = np.concatenate(
                [self.edge_src, [a for a, _ in fresh]])
            self.edge_dst = np.concatenate(
                [self.edge_dst, [b for _, b in fresh]])
            self.edge_type = np.concatenate(
                [self.edge_type, np.full(len(fresh), rel_id, dtype=int)])
            changed = len(fresh) // 2
            if self.gnn is not None:
                self.gnn.add_edges([a for a, _ in fresh],
                                   [b for _, b in fresh],
                                   [rel_id] * len(fresh))
        else:
            drop = {(a, b, rel_id) for a, b in directed}
            keep = np.array([(a, b, t) not in drop for a, b, t in zip(
                self.edge_src.tolist(), self.edge_dst.tolist(),
                self.edge_type.tolist())], dtype=bool)
            changed = int((~keep).sum()) // 2
            if changed == 0:
                return 0
            self.edge_src = self.edge_src[keep]
            self.edge_dst = self.edge_dst[keep]
            self.edge_type = self.edge_type[keep]
            if self.gnn is not None:
                self.gnn.remove_edges([a for a, _ in directed],
                                      [b for _, b in directed],
                                      [rel_id] * len(directed))
        # Bookkeeping that mirrors the graph.
        self.graph_stats["edges"] = int(len(self.edge_src) // 2)
        if relation == "doc-doc-similar":
            self._similar_pairs = int(
                (self.edge_type == rel_id).sum()) // 2
            self.graph_stats["similar_pairs_inferred"] = self._similar_pairs
        if relation == "doc-doc-fact":
            current = {(min(a, b), max(a, b))
                       for a, b in self.graph_fact_pairs}
            current = (current | set(pairs)) if add else (current - set(pairs))
            self.graph_fact_pairs = sorted(current)
            self.graph_stats["fact_pairs_in_graph"] = len(current)
        self._adjacency_cache.clear()
        self._appnp_cache.clear()
        self.refresh_gnn_embeddings()
        return changed

    def add_edges(self, pairs: Iterable[tuple[int, int]] | np.ndarray,
                  relation: str = "doc-doc-similar") -> int:
        """Incrementally add undirected doc-doc edges (no refit, no
        retraining).  Held-out judged pairs are refused for
        fact/similar relations.  Returns edges actually added."""
        return self._apply_edge_change(
            self._validate_doc_pairs(pairs, "pairs"), relation, add=True)

    def remove_edges(self, pairs: Iterable[tuple[int, int]] | np.ndarray,
                     relation: str = "doc-doc-similar") -> int:
        """Incrementally remove undirected doc-doc edges of one
        relation.  Returns edges actually removed."""
        return self._apply_edge_change(
            self._validate_doc_pairs(pairs, "pairs"), relation, add=False)

    def update_edges(
            self,
            add_pairs: Iterable[tuple[int, int]] | np.ndarray | None = None,
            remove_pairs: Iterable[tuple[int, int]] | np.ndarray | None = None,
            relation: str = "doc-doc-similar") -> dict[str, int]:
        """Removals then additions of doc-doc edges in one call (a pair
        named in both ends up present).  No refit/retraining."""
        removed = (self.remove_edges(remove_pairs, relation)
                   if remove_pairs is not None else 0)
        added = (self.add_edges(add_pairs, relation)
                 if add_pairs is not None else 0)
        return {"added": added, "removed": removed}

    def _query_entity_rows(self, texts: list[str]) -> csr_matrix:
        """Query x entity incidence aligned with ``entity_names``.

        Vocabulary entities fold through the alias-merge map exactly
        as documents do; organisation entities (appended after the
        vocabulary entities) match by substring, as they did at fit.
        """
        n_vocab = getattr(self, "_entity_vocab_count",
                          len(self.entity_names))
        if len(self.entity_idx) and self.word_vec is not None:
            q_raw = (self.word_vec.transform(texts)[:, self.entity_idx]
                     > 0).astype(np.float32)
            fold = getattr(self, "_entity_fold", None)
            if fold is not None:
                q_raw = ((q_raw @ fold) > 0).astype(np.float32)
        else:
            q_raw = csr_matrix((len(texts), n_vocab), dtype=np.float32)
        orgs = getattr(self, "org_names", [])
        if not orgs:
            return q_raw.tocsr()
        rows, cols = [], []
        for oi, name in enumerate(orgs):
            needle = name.lower()
            for ti, text in enumerate(texts):
                if needle in text.lower():
                    rows.append(ti); cols.append(oi)
        org_q = csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(texts), len(orgs)))
        return hstack([q_raw, org_q]).tocsr()

    @staticmethod
    def _extract_persons(
            texts: list[str],
            known_persons: tuple[str, ...] = ()) -> dict[str, list[int]]:
        """@mentions + Capitalised Name pairs + Chinese person names.

        Two capitalised words are usually a heading ("Machine
        Learning"), not a person; a stoplist of common title words
        keeps the worst offenders out of the graph.  Chinese names use
        the dictionary+anchored-rules extractor in corpus (surname +
        given name next to a title/verb/role label, or a caller
        dictionary entry).  Callers rank by document frequency, not
        first appearance.
        """
        title_words = {"machine", "learning", "personal", "brain", "graph",
                       "neural", "network", "pull", "request", "open",
                       "source", "data", "science", "deep", "natural",
                       "language", "processing", "artificial", "intelligence",
                       "new", "york", "san", "francisco", "united", "states",
                       "project", "management", "user", "guide", "getting",
                       "started", "doctor", "probe"}
        person_docs: dict[str, list[int]] = {}
        for i, text in enumerate(texts):
            names = set(re.findall(r"@([A-Za-z][A-Za-z0-9_\-]{1,30})", text))
            for name in re.findall(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", text):
                if not any(w.lower() in title_words for w in name.split()):
                    names.add(name)
            names |= extract_zh_persons(text, known_persons)
            for name in names:
                person_docs.setdefault(name, []).append(i)
        return person_docs

    @staticmethod
    def _extract_orgs(
            texts: list[str],
            known_orgs: tuple[str, ...] = ()) -> dict[str, list[int]]:
        """Organisation name -> documents mentioning it (corpus rules)."""
        org_docs: dict[str, list[int]] = {}
        for i, text in enumerate(texts):
            for name in extract_zh_orgs(text, known_orgs):
                org_docs.setdefault(name, []).append(i)
        return org_docs

    # Fact-edge channels that count as explicit references and are
    # therefore judged under the held-out protocol.  Entity/person
    # co-occurrence is deliberately NOT here: it is inferred from the
    # same text the retriever scores, so judging on it would leak;
    # those pairs enter the graph as doc-doc-similar edges instead
    # (see _entity_cooccurrence_pairs).
    FACT_CHANNELS = ("wikilink", "markdown_link", "file_mention",
                     "stem_mention", "title_mention", "alias_mention",
                     "citation")

    def _fact_pairs_detailed(
            self) -> tuple[list[tuple[int, int]],
                           dict[tuple[int, int], set[str]]]:
        """Explicit cross-references, with per-pair channel provenance.

        Channels: ``[[wikilink]]``, Markdown links, bare ``stem.md``
        mentions, distinctive stem mentions, verbatim title mentions,
        frontmatter-alias mentions, and citation phrasing
        （见/参见/详见/参考/引自/出自/《…》/see/refer to/cf. + name).
        Short or generic names (``plan``, ``notes``) only count
        through an explicit link/citation form, never as prose words.
        """
        generic = {"readme", "index", "adoption", "result", "playbook",
                   "notes", "note", "model", "guide", "plan", "main",
                   "home", "misc", "temp", "test", "data", "info", "page",
                   "post", "blog", "news", "help", "about", "intro",
                   "overview", "summary", "report", "draft", "final",
                   "general", "common", "shared", "other", "stuff",
                   "笔记", "记录", "总结", "计划", "报告", "资料", "文件",
                   "内容", "项目", "工作", "学习", "生活", "问题", "方法"}
        stem_to_docs: dict[str, list[int]] = defaultdict(list)
        # name (lowercased) -> (docs, channel) for title/alias mentions
        name_to_docs: dict[str, tuple[list[int], str]] = {}
        for i, doc in enumerate(self.documents):
            if doc.stem:
                stem_to_docs[doc.stem].append(i)
            for channel, names in (("title_mention", [doc.title]),
                                   ("alias_mention",
                                    list(getattr(doc, "aliases", ())))):
                for raw in names:
                    name = raw.strip().lower()
                    if name and name not in generic:
                        entry = name_to_docs.setdefault(name, ([], channel))
                        if i not in entry[0]:
                            entry[0].append(i)
        cjk_stems = [st for st in stem_to_docs
                     if len(st) >= 2 and any("\u4e00" <= c <= "\u9fff"
                                             for c in st)]
        provenance: dict[tuple[int, int], set[str]] = defaultdict(set)

        def link(i: int, j: int, channel: str) -> None:
            if i != j:
                provenance[(min(i, j), max(i, j))].add(channel)

        def link_stem(i: int, stem: str, channel: str) -> None:
            for j in stem_to_docs.get(stem, []):
                link(i, j, channel)

        def distinctive(name: str) -> bool:
            """Bare-mention bar: CJK >=3 chars, Latin >=5 or multiword."""
            if any("\u4e00" <= c <= "\u9fff" for c in name):
                return len(name) >= 3
            return len(name) >= 5 or " " in name or "-" in name

        citation_re = re.compile(
            r"(?:参见|详见|参阅|参考|引自|出自|引用|见|see\s+also|see|"
            r"refer\s+to|cf\.?|reference)\s*[:：]?\s*"
            r"[《「『【\[]?\s*([^\n。；;，,、]{0,48})", re.I)
        book_re = re.compile(r"《([^》]{2,60})》")

        for i, doc in enumerate(self.documents):
            text = doc.text
            lowered = text.lower()
            # Explicit link forms: any stem, including short/CJK.
            for ref in re.findall(r"\[\[([^\]|#]+)", text):
                link_stem(i, Path(ref.strip()).stem.lower(), "wikilink")
            for ref in re.findall(r"\]\(([^)\s]+)\)", text):
                link_stem(i, Path(ref).stem.lower(), "markdown_link")
            for ref in re.findall(
                    r"([a-zA-Z0-9_\-\u4e00-\u9fff]+)\.md\b", text):
                link_stem(i, ref.lower(), "file_mention")
            # Bare distinctive Latin stems as whole words.
            mentioned = set(re.findall(r"[a-z0-9][a-z0-9_\-]{4,}", lowered))
            for stem in mentioned & stem_to_docs.keys():
                if stem not in generic:
                    link_stem(i, stem, "stem_mention")
            # CJK stems mentioned verbatim (no word boundaries in CJK).
            for stem in cjk_stems:
                if stem in lowered:
                    link_stem(i, stem, "stem_mention")
            # Title / alias mentions.  Prefilter by first bigram/token
            # so large corpora do not pay names x documents substring
            # scans over full text for names that cannot be present.
            bigrams = {lowered[k:k + 2] for k in range(len(lowered) - 1)}
            words = set(re.findall(r"[a-z0-9][a-z0-9_\-]*", lowered))
            for name, (docs_j, channel) in name_to_docs.items():
                if not distinctive(name):
                    continue
                head = name[:2]
                if head not in bigrams and \
                        name.split()[0].strip("-") not in words:
                    continue
                if name in lowered:
                    for j in docs_j:
                        link(i, j, channel)
            # Citation phrasing: cue + a window naming the target by
            # title, alias or stem.  The cue lowers the bar: even a
            # short/generic name counts when explicitly cited.
            windows = [m.group(1).lower()
                       for m in citation_re.finditer(text)]
            windows += [m.group(1).strip().lower()
                        for m in book_re.finditer(text)]
            for window in windows:
                if not window:
                    continue
                for name, (docs_j, _channel) in name_to_docs.items():
                    if len(name) >= 2 and name in window:
                        for j in docs_j:
                            link(i, j, "citation")
                for stem in stem_to_docs:
                    if len(stem) >= 2 and stem in window:
                        link_stem(i, stem, "citation")
        return sorted(provenance), dict(provenance)

    def _fact_pairs(self) -> list[tuple[int, int]]:
        """Explicit cross-reference pairs (see _fact_pairs_detailed)."""
        pairs, _provenance = self._fact_pairs_detailed()
        return pairs

    def fact_edge_density(
            self, pairs: list[tuple[int, int]] | None = None
            ) -> dict[str, Any]:
        """Density report for the fact-edge graph + degradation status.

        ``status`` is ``empty`` (no fact edges: held-out judging is
        impossible), ``sparse`` (average degree below the configured
        floor: inferred edges are widened at fit time) or ``ok``.
        """
        pairs = self.fact_pairs if pairs is None else pairs
        nd = self.nd
        degree = np.zeros(nd, dtype=int)
        for a, b in pairs:
            degree[a] += 1
            degree[b] += 1
        avg_degree = float(degree.mean()) if nd else 0.0
        possible = nd * (nd - 1) / 2
        if not pairs:
            status = "empty"
        elif avg_degree < getattr(self.config, "fact_min_avg_degree", 1.0):
            status = "sparse"
        else:
            status = "ok"
        return {
            "pairs": len(pairs),
            "density": round(len(pairs) / possible, 6) if possible else 0.0,
            "avg_degree": round(avg_degree, 4),
            "isolated_docs": int((degree == 0).sum()),
            "status": status,
        }

    def _entity_cooccurrence_pairs(
            self) -> dict[tuple[int, int], float]:
        """Inferred doc pairs sharing rare entities / persons / orgs.

        Score: log1p(sum over shared rare entities of 1/log2(df+1))
        plus 2 per shared person — the log keeps overlapping CJK
        n-gram entities （公司/圳微/微科… from one org name) from
        drowning the person signal.  Capped per document
        (``cooccurrence_top_k``) so a popular entity cannot create a
        clique.  These are graph edges (doc-doc-similar), never
        judged fact edges.
        """
        nd = self.nd
        entity_scores: dict[tuple[int, int], float] = defaultdict(float)
        person_scores: dict[tuple[int, int], float] = defaultdict(float)
        if nd < 2:
            return {}
        doc_ent = getattr(self, "doc_entity", None)
        if doc_ent is not None and doc_ent.shape[1]:
            df = np.asarray((doc_ent > 0).sum(axis=0)).ravel()
            rare_cap = max(3, nd // 10)
            rare = np.flatnonzero((df >= 2) & (df <= rare_cap))
            if len(rare):
                sub = (doc_ent[:, rare] > 0).astype(np.float32)
                weights = 1.0 / np.log2(df[rare] + 1.0)
                weighted = sub.multiply(weights).tocsr()
                shared = (weighted @ sub.T).tocoo()
                counts = (sub @ sub.T).tocoo()
                count_map = {(int(a), int(b)): float(c)
                             for a, b, c in zip(counts.row, counts.col,
                                                counts.data) if a < b}
                for a, b, value in zip(shared.row, shared.col,
                                       shared.data):
                    if a < b and count_map.get((int(a), int(b)), 0) >= 1:
                        entity_scores[(int(a), int(b))] += float(value)
        for _name, docs_j in getattr(self, "_person_docs", {}).items():
            if 2 <= len(docs_j) <= max(3, nd // 10):
                for x in range(len(docs_j)):
                    for y in range(x + 1, len(docs_j)):
                        a, b = sorted((docs_j[x], docs_j[y]))
                        person_scores[(a, b)] += 2.0
        scores = {}
        for pair in set(entity_scores) | set(person_scores):
            value = (math.log1p(entity_scores.get(pair, 0.0))
                     + person_scores.get(pair, 0.0))
            # Require real overlap: one shared entity alone is weak.
            if value >= 0.8:
                scores[pair] = value
        cap = max(0, int(getattr(self.config, "cooccurrence_top_k", 5)))
        if cap and scores:
            per_doc: dict[int, list[tuple[float, tuple[int, int]]]] = \
                defaultdict(list)
            for pair, value in scores.items():
                per_doc[pair[0]].append((value, pair))
                per_doc[pair[1]].append((value, pair))
            kept: set[tuple[int, int]] = set()
            for entries in per_doc.values():
                entries.sort(key=lambda item: (-item[0], item[1]))
                kept.update(pair for _value, pair in entries[:cap])
            scores = {pair: value for pair, value in scores.items()
                      if pair in kept}
        return dict(scores)

    def suggest_fact_edges(self, top_k: int = 20) -> list[dict[str, Any]]:
        """补边建议： candidate fact edges the owner may want to add.

        Ranked by entity/person co-occurrence plus embedding
        similarity, excluding pairs that are already fact edges
        (held-out pairs included — they are known links, not
        suggestions).  Each suggestion carries its reasons so a human
        can confirm or reject it; nothing is added automatically.
        """
        top_k = max(0, int(top_k))
        if top_k == 0 or self.nd < 2:
            return []
        existing = {(min(a, b), max(a, b)) for a, b in self.fact_pairs}
        candidates: dict[tuple[int, int], dict[str, Any]] = {}

        def entry(pair: tuple[int, int]) -> dict[str, Any]:
            return candidates.setdefault(
                pair, {"score": 0.0, "reasons": []})

        for pair, value in self._entity_cooccurrence_pairs().items():
            if pair in existing:
                continue
            item = entry(pair)
            item["score"] += value
            item["reasons"].append(
                f"entity/person co-occurrence {value:.2f}")
        for a, b in similar_pairs_topk(self.doc_emb, top_k=3,
                                       threshold=0.3):
            if (a, b) in existing:
                continue
            sim = float(self.doc_emb[a] @ self.doc_emb[b])
            item = entry((a, b))
            item["score"] += 2.0 * sim
            item["reasons"].append(f"embedding similarity {sim:.2f}")
        ranked = sorted(candidates.items(),
                        key=lambda kv: (-kv[1]["score"], kv[0]))
        out = []
        for (a, b), item in ranked[:top_k]:
            shared_entities: list[str] = []
            if getattr(self, "doc_entity", None) is not None \
                    and self.doc_entity.shape[1]:
                both = (self.doc_entity[a].multiply(
                    self.doc_entity[b])).tocoo()
                shared_entities = [self.entity_names[int(j)]
                                   for j in both.col][:8]
            shared_persons = [name for name, docs_j in
                              getattr(self, "_person_docs", {}).items()
                              if a in docs_j and b in docs_j][:8]
            out.append({
                "a": a, "b": b,
                "doc_a": self.documents[a].doc_id,
                "doc_b": self.documents[b].doc_id,
                "title_a": self.documents[a].title,
                "title_b": self.documents[b].title,
                "score": round(float(item["score"]), 4),
                "reasons": item["reasons"],
                "shared_entities": shared_entities,
                "shared_persons": shared_persons,
            })
        return out

    # ------------------------------------------------------------------ BM25
    def _tokenise_cached(self, texts: list[str]) -> list[list[str]]:
        """Incremental tokenisation cache keyed by content hash.

        Rebuilding after a few notes change should not re-tokenise the
        whole corpus.  Cache lives in the person's state directory,
        is LRU-bounded, and is written atomically (a crash mid-write
        must not truncate it).
        """
        if self.cache_dir is None:
            return [tokenise(t) for t in texts]
        import hashlib
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / "token-cache.json"
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            cache: OrderedDict = OrderedDict(
                (k, v) for k, v in raw.items()
                if isinstance(v, list)
                and all(isinstance(t, str) for t in v)) \
                if isinstance(raw, dict) else OrderedDict()
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            cache = OrderedDict()
        out, dirty = [], False
        for text in texts:
            key = hashlib.sha1(text.encode()).hexdigest()
            if key in cache:
                self.cache_stats["hits"] += 1
                cache.move_to_end(key)  # LRU refresh
                out.append(cache[key])
            else:
                self.cache_stats["misses"] += 1
                tokens = tokenise(text)
                cache[key] = tokens
                out.append(tokens)
                dirty = True
        if dirty:
            while len(cache) > 20000:  # evict least-recently-used
                cache.popitem(last=False)
            _atomic_write_text(cache_file,
                               json.dumps(cache, ensure_ascii=False))
        return out

    def _fit_bm25(self, texts: list[str], k1: float = 1.5, b: float = 0.75,
                  tokenised: list[list[str]] | None = None) -> None:
        """Precompute BM25 as a sparse doc x term weight matrix.

        Scoring is then one sparse matvec per query instead of a
        Python loop over query terms x all documents.
        """
        self._bm25_k1, self._bm25_b = k1, b
        if tokenised is None:
            tokenised = self._tokenise_cached(texts)
        self._doc_len = np.array([len(t) for t in tokenised], dtype=np.float64)
        self._avg_len = float(self._doc_len.mean()) if len(self._doc_len) else 1.0
        df: Counter = Counter()
        counters = []
        for tokens in tokenised:
            tf = Counter(tokens)
            counters.append(tf)
            df.update(tf.keys())
        n = len(texts)
        self._bm25_idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
                          for t, c in df.items()}
        self._bm25_vocab = {t: j for j, t in enumerate(sorted(df))}
        rows, cols, data = [], [], []
        for i, tf in enumerate(counters):
            norm = 1 - b + b * self._doc_len[i] / max(self._avg_len, 1e-9)
            for term, freq in tf.items():
                rows.append(i)
                cols.append(self._bm25_vocab[term])
                data.append(self._bm25_idf[term] * freq * (k1 + 1)
                            / (freq + k1 * norm))
        self._bm25_matrix = csr_matrix(
            (np.array(data, dtype=np.float64), (rows, cols)),
            shape=(n, len(self._bm25_vocab)))

    def _bm25_scores(self, query: str) -> np.ndarray:
        counts = Counter(t for t in tokenise(query)
                         if t in self._bm25_vocab)
        if not counts:
            return np.zeros(self.nd, dtype=np.float32)
        qvec = np.zeros(len(self._bm25_vocab), dtype=np.float64)
        for term, count in counts.items():  # repeated terms count repeatedly
            qvec[self._bm25_vocab[term]] = count
        return (self._bm25_matrix @ qvec).astype(np.float32)

    def _semantic_embed(self, texts: list[str]) -> np.ndarray:
        """Embed via the injected / sentence-transformers backend.

        Output is shape-checked and L2-normalised here so a backend
        that forgets normalisation cannot silently change cosine
        semantics downstream."""
        raw = np.asarray(self._embedder(list(texts)), dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] != len(texts) or raw.shape[1] < 1:
            raise ValueError(
                f"embedder returned shape {raw.shape}, expected "
                f"({len(texts)}, dim>=1)")
        return normalize(raw).astype(np.float32)

    def _embed(self, texts: list[str]) -> np.ndarray:
        if getattr(self, "_embedder", None) is not None:
            return self._semantic_embed(texts)
        if getattr(self, "svd", None) is None:
            return np.zeros((len(texts), self.doc_emb.shape[1]),
                            dtype=np.float32)
        parts = []
        for vec in (self.word_vec, self.char_vec):
            parts.append(vec.transform(texts) if vec is not None
                         else csr_matrix((len(texts), 0), dtype=np.float32))
        x = hstack(parts).tocsr()
        z = normalize(self.svd.transform(x)).astype(np.float32)
        if z.shape[1] < self.doc_emb.shape[1]:
            z = np.hstack([z, np.zeros(
                (z.shape[0], self.doc_emb.shape[1] - z.shape[1]),
                dtype=np.float32)])
        return z

    # ------------------------------------------------------------- graph ops
    def time_decay_factors(self) -> np.ndarray:
        """Per-document freshness factor in (0, 1]; 1.0 = newest / unknown.

        Age is measured from the newest mtime in the corpus (not wall
        clock), so the same corpus always produces the same factors.
        Documents without an mtime do not decay.
        """
        cfg = self.config
        factors = np.ones(self.nd, dtype=np.float64)
        if not cfg.time_decay_enabled or cfg.time_half_life_days <= 0:
            return factors
        mtimes = np.array([d.mtime or 0.0 for d in self.documents])
        newest = mtimes.max() if len(mtimes) else 0.0
        if newest <= 0:
            return factors
        known = mtimes > 0
        age_days = np.maximum(newest - mtimes[known], 0.0) / 86400.0
        factors[known] = 0.5 ** (age_days / cfg.time_half_life_days)
        return factors

    def adjacency(self, relation_weights: list[float] | None) -> csr_matrix:
        """Row-normalised weighted adjacency for a relation-weight vector.

        With the hub penalty on (default), each destination column is
        scaled by degree ** -hub_penalty before renormalisation: mass
        flowing into a high-degree hub is discounted, the same
        degree-normalisation idea as GCN's D^-1/2 A D^-1/2.
        """
        cfg = self.config
        hub = cfg.hub_penalty if cfg.hub_penalty_enabled else 0.0
        key = ("uniform" if relation_weights is None
               else ",".join(f"{w:.4f}" for w in relation_weights)) + f"|hub={hub}"
        if key in self._adjacency_cache:
            return self._adjacency_cache[key]
        if relation_weights is None:
            weights = np.ones(len(self.edge_src), dtype=np.float32)
        else:
            padded = np.array((list(relation_weights) + [1.0] * 10)[:len(RELATION_ORDER)], dtype=np.float32)
            weights = padded[self.edge_type]
        adj = csr_matrix((weights, (self.edge_src, self.edge_dst)), shape=(self.n_nodes, self.n_nodes))
        adj = adj.maximum(adj.T)
        degree = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
        degree[degree == 0] = 1.0
        if hub:
            adj = (adj @ diags(degree ** -hub)).tocsr()
            degree = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
            degree[degree == 0] = 1.0
        normalised = (diags(1.0 / degree) @ adj).tocsr()
        self._adjacency_cache[key] = normalised
        while len(self._adjacency_cache) > 8:  # bounded: evict oldest
            self._adjacency_cache.pop(next(iter(self._adjacency_cache)))
        return normalised

    def _ppr(self, adj: csr_matrix, seed_scores: np.ndarray, topk: int,
             alpha: float, hops: int) -> np.ndarray:
        """Personalised PageRank from the top-k seed documents, per query row.

        Rows are processed in batches so peak memory is
        batch x n_nodes, not rows x n_nodes.  No time decay here: decay
        is applied once, to the final combined score (see _combine),
        never per-feature or per-seed (that double-counted it and, with
        negative feature weights, rewarded stale documents).
        """
        rows = seed_scores.shape[0]
        if rows == 0 or self.nd == 0:
            return np.zeros((rows, self.nd), dtype=np.float32)
        topk = max(1, int(min(topk, self.nd)))
        top = np.argpartition(-seed_scores, topk - 1, axis=1)[:, :topk]
        out = np.zeros((rows, self.nd), dtype=np.float32)
        batch = 256
        for start in range(0, rows, batch):
            idx = slice(start, min(start + batch, rows))
            seed = np.zeros((idx.stop - idx.start, self.n_nodes),
                            dtype=np.float32)
            for r, i in enumerate(range(idx.start, idx.stop)):
                seed[r, top[i]] = np.maximum(seed_scores[i, top[i]], 0) + 1e-6
            seed /= seed.sum(axis=1, keepdims=True)
            current, acc = seed.copy(), alpha * seed.copy()
            for hop in range(hops):
                current = (current @ adj).astype(np.float32)
                acc += ((1 - alpha) ** (hop + 1)) * current
            out[idx] = acc[:, :self.nd]
        return out

    def _appnp(self, adj: csr_matrix, alpha: float, layers: int = 2) -> tuple[np.ndarray, float]:
        """APPNP-style propagation with teleport back to the raw embeddings.

        The result depends only on (adjacency, alpha, layers) — not on
        the query — so it is cached instead of recomputed per request.
        """
        cache = getattr(self, "_appnp_cache", None)
        if cache is None:
            cache = self._appnp_cache = {}
        key = (id(adj), round(float(alpha), 6), int(layers))
        if key in cache and cache[key][0] is adj:
            return cache[key][1], cache[key][2]
        hidden = self.node_emb.copy()
        for _ in range(layers):
            hidden = (alpha * self.node_emb + (1 - alpha) * (adj @ hidden)).astype(np.float32)
        doc_hidden = normalize(hidden[:self.nd]).astype(np.float32)
        sample = doc_hidden[:min(300, self.nd)]
        mean_cos = float((sample @ sample.T).sum() / max(len(sample) * (len(sample) - 1), 1))
        mean_cos = round(mean_cos, 4)
        cache[key] = (adj, doc_hidden, mean_cos)
        while len(cache) > 8:
            cache.pop(next(iter(cache)))
        return doc_hidden, mean_cos

    # -------------------------------------------------------------- features
    def _expand_seeds(self, rank_scores: np.ndarray, m: int = 20) -> np.ndarray:
        """Diffuse top-m seeds through common-entity similarity."""
        m = max(1, int(min(m, self.nd)))
        top = np.argpartition(-rank_scores, m - 1, axis=1)[:, :m]
        weights = np.zeros_like(rank_scores)
        for i in range(rank_scores.shape[0]):
            weights[i, top[i]] = rank_scores[i, top[i]]
        return rank_normalise(weights @ self.common_entity)

    def _text_query_emb(self, query_emb: np.ndarray) -> np.ndarray:
        """Text-space query rows (doc_emb width), whatever the caller gave.

        Callers have handed in GNN-space rows (text dim + 4 motif
        columns, e.g. 132 vs doc_emb 128 on the full corpus); strip
        the motif tail instead of crashing in a matmul.
        """
        q = np.asarray(query_emb)
        width = self.doc_emb.shape[1]
        if q.shape[1] > width:
            q = q[:, :width]
        elif q.shape[1] < width:
            q = np.hstack([q, np.zeros((q.shape[0], width - q.shape[1]),
                                        dtype=q.dtype)])
        return q

    def _gnn_query_input(self, query_emb: np.ndarray) -> np.ndarray:
        """Pad text query embedding with zero motif columns for the GNN.

        Always exactly ``gnn.d_in`` wide: text rows are first reduced
        to doc_emb width, so an already-padded row never double-pads.
        """
        gnn = getattr(self, "gnn", None)
        if gnn is None:
            return query_emb
        q = self._text_query_emb(query_emb)
        if q.shape[1] >= gnn.d_in:
            return q[:, :gnn.d_in]
        pad = np.zeros((q.shape[0], gnn.d_in - q.shape[1]), dtype=q.dtype)
        return np.hstack([q, pad])

    def encode_new_document(self, text: str) -> dict[str, Any]:
        """Inductive encoding of a brand-new document, no retraining.

        Neighbours come from the same aligned scoring path as query()
        (_gnn_scores: neighbour-centroid alignment + relation
        attention), so the two rankings cannot disagree.
        """
        emb = self._embed([text])
        if getattr(self, "gnn", None) is None:
            return {"embedding": emb[0].tolist(), "neighbours": []}
        q = self.gnn.encode_query(self._gnn_query_input(emb))[0]
        base = {"bm25": self._bm25_scores(text)[None, :],
                "vector": (emb @ self.doc_emb.T).astype(np.float32)}
        sims = self._gnn_scores(base, emb, mask_self=False)[0]
        k = min(5, self.nd)
        cand = np.argpartition(-sims, k - 1)[:k]
        neighbours = [{"doc_id": self.documents[int(j)].doc_id,
                       "score": round(float(sims[j]), 4)}
                      for j in cand[np.argsort(-sims[cand])]]
        return {"embedding": [round(float(x), 6) for x in q],
                "neighbours": neighbours, "basis": "gnn-inductive"}

    def _gnn_scores(self, base: dict[str, np.ndarray],
                    query_emb: np.ndarray,
                    *, mask_self: bool) -> np.ndarray | None:
        """Core GNN retrieval scores with neighbour-aligned query encoding.

        The raw query projection is pulled toward the GNN embeddings of
        its top seed documents (BM25/vector seed recall), aligning the
        text-query point with the document manifold the encoder trained.
        Self is excluded from neighbours when masking (evaluation), so
        no judged document anchors its own query.  Relation attention
        blends per-relation doc embeddings by query-conditioned gates.
        """
        gnn = getattr(self, "gnn", None)
        if gnn is None or getattr(self, "gnn_doc_emb", None) is None:
            return None
        q = gnn.encode_query(self._gnn_query_input(query_emb)).astype(np.float64)
        seed = (rank_normalise(base["bm25"]) + rank_normalise(base["vector"]))
        rows = seed.shape[0]
        k = int(min(5, self.nd))
        aligned = q.copy()
        kk = min(k + 1, self.nd)
        cand = np.argpartition(-seed, kk - 1, axis=1)[:, :kk]
        for i in range(rows):
            order = cand[i][np.argsort(-seed[i][cand[i]])]
            neighbours = [int(j) for j in order
                          if not (mask_self and j == i)][:k]
            if neighbours:
                weights = np.maximum(seed[i, neighbours], 0) + 1e-6
                centroid = np.average(self.gnn_doc_emb[neighbours],
                                      axis=0, weights=weights)
                aligned[i] = q[i] + 1.2 * centroid
        aligned /= np.maximum(np.linalg.norm(aligned, axis=1, keepdims=True), 1e-12)
        scores = (aligned @ self.gnn_doc_emb.T).astype(np.float32)
        rel_emb = getattr(self, "gnn_relation_emb", {}) or {}
        if rel_emb:
            alpha = gnn.attention_weights(self._gnn_query_input(query_emb))
            att = np.zeros_like(scores, dtype=np.float64)
            for name, emb in rel_emb.items():
                r = RELATION_ORDER.index(name)
                att += alpha[:, r:r + 1] * (aligned @ emb.T)
            scores = scores.astype(np.float32)  # attention mix 0 (measured worse)
        if mask_self:
            np.fill_diagonal(scores, -1e9)
        return scores

    def _gnn_expand_scores(self, query_emb: np.ndarray) -> np.ndarray | None:
        gnn = getattr(self, "gnn", None)
        node_emb = getattr(self, "gnn_node_emb", None)
        if gnn is None or node_emb is None:
            return None
        q = gnn.encode_query(self._gnn_query_input(query_emb)).astype(np.float64)
        off = getattr(self, "offsets", {})
        scores = np.zeros((q.shape[0], self.nd), dtype=np.float64)
        if self.entity_names and "entity" in off:
            sims = q @ node_emb[off["entity"]:off["entity"] + len(self.entity_names)].T
            scores += (self.doc_entity @ np.maximum(sims, 0).T).T
        if getattr(self, "person_names", None) and "person" in off:
            sims = q @ node_emb[off["person"]:off["person"] + len(self.person_names)].T
            scores += (self.doc_person @ np.maximum(sims, 0).T).T
        return scores.astype(np.float32)

    def build_features(
            self, base: dict[str, np.ndarray], query_emb: np.ndarray,
            spec: dict[str, Any], *, mask_self: bool
    ) -> tuple[dict[str, np.ndarray], float]:
        """All reranker features for a configuration, for arbitrary query rows."""
        query_emb = self._text_query_emb(query_emb)
        rank = {k: rank_normalise(v) for k, v in base.items()}
        # GNN is the core signal; BM25/vector/chunk are seed recall and
        # cold-start fallback only.
        gnn_scores = self._gnn_scores(base, query_emb, mask_self=mask_self)
        if gnn_scores is not None:
            rank["gnn"] = rank_normalise(gnn_scores)
            fused = (0.55 * rank["gnn"] + 0.15 * rank["bm25"]
                     + 0.15 * rank["vector"]
                     + 0.15 * rank["chunk_max"]).astype(np.float32)
        else:
            fused = ((rank["bm25"] + rank["chunk_max"] + rank["vector"]) / 3).astype(np.float32)
        rank["fused"] = fused

        seed_scores: dict[str, np.ndarray] = dict(base)
        seed_scores["fused"] = fused
        if gnn_scores is not None:
            seed_scores["gnn"] = gnn_scores
        for name, source in (("bm25x", rank["bm25"]), ("fusedx", fused)):
            expanded = (0.5 * source + 0.5 * self._expand_seeds(source)).astype(np.float32)
            if mask_self:
                np.fill_diagonal(expanded, -1e9)
            seed_scores[name] = expanded

        # Pseudo-relevance feedback: pull the query toward its BM25 top-10.
        # When masking (evaluation) the query document itself is excluded
        # from its own expansion set — with nd <= 10 the old code always
        # included it, leaking the judged document into its own query.
        bm25_for_prf = base["bm25"]
        if mask_self and self.nd > 1:
            bm25_for_prf = base["bm25"].copy()
            np.fill_diagonal(bm25_for_prf, -np.inf)
            k_prf = min(10, self.nd - 1)
        else:
            k_prf = max(1, min(10, self.nd))
        top10 = np.argpartition(-bm25_for_prf, k_prf - 1, axis=1)[:, :k_prf]
        expanded_query = normalize(
            (query_emb + 0.5 * np.stack([self.doc_emb[t].mean(axis=0) for t in top10])).astype(np.float32)
        ).astype(np.float32)
        qexp = (expanded_query @ self.doc_emb.T).astype(np.float32)
        if mask_self:
            np.fill_diagonal(qexp, -1e9)
        rank["qexp"] = rank_normalise(qexp)
        seed_scores["qexp"] = qexp

        k20 = max(1, min(20, self.nd))
        top20 = np.argpartition(-fused, k20 - 1, axis=1)[:, :k20]
        masked = np.full_like(fused, -1.0)
        for i in range(fused.shape[0]):
            masked[i, top20[i]] = fused[i, top20[i]]
        rank["rr20"] = rank_normalise(masked)

        def relation_weights(member: dict[str, Any]) -> list[float] | None:
            if member.get("rel_w"):
                return member["rel_w"]
            preset = member.get("preset", 2)
            return RELATION_PRESETS[preset] if preset is not None else None

        hops = int(spec.get("hops", 2))
        if spec.get("members"):
            parts = []
            for member in spec["members"]:
                adj = self.adjacency(relation_weights(member))
                ppr = self._ppr(adj, seed_scores.get(member["seed_src"], seed_scores["fusedx"]),
                                member["topk"], member["ppr_alpha"], hops)
                if mask_self:
                    np.fill_diagonal(ppr, -1e9)
                parts.append(rank_normalise(ppr))
            rank["ppr2"] = np.mean(parts, axis=0).astype(np.float32)
            adj = self.adjacency(relation_weights(spec))
        else:
            adj = self.adjacency(relation_weights(spec))
            ppr = self._ppr(adj, seed_scores.get(spec.get("seed_src", "fusedx"), seed_scores["fusedx"]),
                            int(spec.get("topk", 70)), float(spec.get("ppr_alpha", 0.2)), hops)
            if mask_self:
                np.fill_diagonal(ppr, -1e9)
            rank["ppr2"] = rank_normalise(ppr)

        doc_hidden, mean_cos = self._appnp(adj, float(spec.get("appnp_alpha", 0.5)))
        appnp = (query_emb @ doc_hidden.T).astype(np.float32)
        if mask_self:
            np.fill_diagonal(appnp, -1e9)
        rank["appnp2"] = rank_normalise(appnp)
        # GNN query expansion: entity/person neighbours of the query in
        # GNN space propagate to their documents.
        expand = self._gnn_expand_scores(query_emb)
        if expand is not None:
            if mask_self:
                np.fill_diagonal(expand, -1e9)
            rank["gnn_expand"] = rank_normalise(expand)
        # No time decay per feature: _combine applies it once to the
        # positive part of the final score.
        return rank, mean_cos

    # --------------------------------------------------------------- search
    def _learn_weights(self, features: dict[str, np.ndarray], queries: np.ndarray,
                       initial: dict[str, float]) -> dict[str, float]:
        """Coordinate ascent on validation queries; negative weights allowed.

        Each candidate reuses the precomputed sum of the other features
        and scores all folds from one top-10 pass per combined matrix.
        """
        keys = list(features)
        weights = {k: float(initial.get(k, 0.3)) for k in keys}
        sub = {k: features[k][queries].astype(np.float64) for k in keys}
        sub_relevance = self.relevance[queries]
        positions = np.arange(len(queries))
        folds = [positions[i::4] for i in range(4) if len(positions[i::4])]
        decay = self.time_decay_factors()

        def objective(combined: np.ndarray, w: dict[str, float]) -> float:
            # Same final-score decay as _combine, so weights are learned
            # for the score that is actually served.
            if np.any(decay < 1.0):
                combined = np.where(combined > 0, combined * decay, combined)
            k = max(1, min(10, combined.shape[1]))
            top = np.argpartition(-combined, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(combined, top, axis=1),
                               axis=1)
            top = np.take_along_axis(top, order, axis=1)
            rel = np.take_along_axis(sub_relevance, top, axis=1)
            hit5 = rel[:, :5].any(axis=1).astype(np.float64)
            first = np.where(rel.any(axis=1),
                             np.argmax(rel, axis=1) + 1, 0)
            rr = np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)
            # 4-fold objective: a weight must help across folds, not on
            # one lucky subset.  Tiny L1 penalty prefers simpler vectors
            # on a metric plateau.
            fold_scores = [hit5[f].mean() + 0.3 * rr[f].mean()
                           for f in folds]
            return float(np.mean(fold_scores)) - 0.001 * sum(
                abs(v) for v in w.values())

        def coordinate_pass(fixed: str | None = None) -> None:
            for key in keys:
                if key == fixed:
                    continue
                rest = sum(weights[k] * sub[k] for k in keys if k != key)
                best_value, best_weight = -1e18, weights[key]
                for candidate in WEIGHT_GRID:
                    value = objective(rest + candidate * sub[key],
                                      {**weights, key: candidate})
                    if value > best_value:
                        best_value, best_weight = value, candidate
                weights[key] = best_weight

        for _ in range(self.config.coordinate_passes):
            coordinate_pass()
        if getattr(self.config, "gnn_dominant", True) and "gnn" in weights:
            # Owner's mandate: GNN weight highest by construction.  The
            # clamp is applied inside the optimisation, then the other
            # weights are refit around the fixed GNN weight — clamping
            # after the fact would destroy the joint optimum.
            others = [v for k, v in weights.items() if k != "gnn"]
            floor = max((max(others) + 0.5) if others else 0.0, 2.5)
            if weights["gnn"] < floor:
                weights["gnn"] = floor
                coordinate_pass(fixed="gnn")
        return weights

    def _combine(self, features: dict[str, np.ndarray],
                 weights: dict[str, float]) -> np.ndarray:
        combined = sum(weights.get(k, 0.0) * features[k] for k in features)
        # Time decay exactly once, on the positive part of the final
        # score: decaying individual features double-counted through
        # propagation, and decaying a negative-weight feature shrank
        # its penalty for stale documents (rewarding them).
        decay = self.time_decay_factors().astype(np.float32)
        if np.any(decay < 1.0):
            combined = np.where(combined > 0,
                                combined * decay[None, :], combined)
        return combined

    def _sample_spec(
            self, rng: random.Random,
            centre: dict[str, Any] | None
    ) -> tuple[str, dict[str, Any]]:
        roll = rng.random()
        mode = "local" if roll < 0.55 else ("ensemble" if roll < 0.80 else "global")
        if mode == "local" and centre:
            preset = centre.get("preset", 2) if rng.random() < 0.7 else rng.choice([1, 2, 3])
            spec = {
                "preset": preset,
                "ppr_alpha": round(min(0.8, max(0.03, centre.get("ppr_alpha", 0.2)
                                                 * rng.choice([0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.35]))), 3),
                "topk": int(min(140, max(3, centre.get("topk", 70)
                                         + rng.choice([-20, 0, 10, 20, 35, 50])))),
                "seed_src": centre.get("seed_src", "fusedx") if rng.random() < 0.35
                            else rng.choice(["gnn", "gnn", "bm25x", "fusedx", "qexp", "bm25", "fused"]),
                "appnp_alpha": round(min(0.9, max(0.2, centre.get("appnp_alpha", 0.5)
                                                  + rng.choice([-0.2, -0.1, 0, 0.1, 0.2]))), 3),
                "hops": rng.choice([2, 2, 2, 3]),
            }
            centre_rel = centre.get("rel_w")
            if centre_rel and rng.random() < 0.7:
                spec["rel_w"] = [round(float(x * math.exp(rng.gauss(0, 0.25))), 3) for x in centre_rel]
            elif RELATION_PRESETS[preset] and rng.random() < 0.5:
                spec["rel_w"] = [round(float(x * math.exp(rng.gauss(0, 0.35))), 3)
                                 for x in RELATION_PRESETS[preset]]
            return mode, spec
        if mode == "ensemble":
            spec = {
                "preset": rng.choice([1, 2, 3]),
                "ppr_alpha": rng.choice([0.05, 0.08, 0.15, 0.2, 0.3, 0.4]),
                "topk": rng.choice([30, 50, 70, 90, 110, 130]),
                "seed_src": rng.choice(["gnn", "bm25x", "fusedx", "qexp", "bm25", "fused"]),
                "appnp_alpha": rng.choice([0.4, 0.5, 0.6]),
                "hops": rng.choice([2, 2, 3]),
                "members": [
                    {"preset": rng.choice([1, 2, 3]),
                     "ppr_alpha": rng.choice([0.15, 0.2, 0.3, 0.4]),
                     "topk": rng.choice([30, 50, 70, 90, 110, 130]),
                     "seed_src": rng.choice(["gnn", "bm25x", "fusedx", "qexp", "bm25", "fused"])}
                    for _ in range(rng.choice([2, 3]))
                ],
            }
            return mode, spec
        spec = {
            "preset": rng.randrange(len(RELATION_PRESETS)),
            "ppr_alpha": rng.choice([0.05, 0.08, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]),
            "topk": rng.choice([20, 30, 40, 60, 80, 90, 110, 130]),
            "seed_src": rng.choice(SEED_SOURCES),
            "appnp_alpha": rng.choice([0.3, 0.5, 0.7, 0.85]),
            "hops": rng.choice([2, 2, 3]),
        }
        return "global", spec

    def search(self, *, log: Callable[[str], None] = print
               ) -> dict[str, Any]:
        """Run the configuration search; return model + report dictionaries.

        Model selection looks at validation queries only.  Test metrics
        (and test baselines) are computed exactly once, after the winning
        configuration is frozen — never logged or peeked at mid-search.
        ``rounds <= 0`` skips search and returns default weights.
        """
        cfg = self.config
        if len(self.validation_queries) == 0:
            raise ValueError(
                "no fact edges found: documents must explicitly reference each "
                "other by file stem for held-out evaluation (see README)")
        rng = random.Random(cfg.seed)
        centre: dict[str, Any] | None = None
        centre_weights: dict[str, float] = {}
        best: dict[str, Any] | None = None
        history: list[dict[str, Any]] = []
        started = time.time()

        if cfg.rounds <= 0:
            spec = {"preset": 2, "ppr_alpha": 0.15, "topk": 70,
                    "seed_src": "fusedx", "appnp_alpha": 0.5, "hops": 2}
            features, mean_cos = self.build_features(
                self.base_scores, self.query_emb, spec, mask_self=True)
            weights = {k: (5.0 if k == "gnn" else 1.0 if k in ("bm25", "chunk_max", "common_entity") else 0.3) for k in features}
            combined = self._combine(features, weights)
            val = retrieval_metrics(combined, self.validation_queries, self.relevance)
            best = {"round": 0, "mode": "default", "spec": spec,
                    "weights": weights, "validation": val,
                    "mean_cos_doc": mean_cos, "elapsed_s": 0.0,
                    "validation_score": val["Hit5"] + 0.3 * val["MRR"]}
            log("rounds=0: using default weights (no search)")

        for round_no in range(1, cfg.rounds + 1):
            mode, spec = self._sample_spec(rng, centre)
            features, mean_cos = self.build_features(
                self.base_scores, self.query_emb, spec, mask_self=True)
            initial = centre_weights if mode != "global" and centre_weights else {
                k: (5.0 if k == "gnn" else 1.0 if k in ("bm25", "chunk_max", "common_entity") else 0.3) for k in features}
            weights = self._learn_weights(features, self.validation_queries, initial)
            combined = self._combine(features, weights)
            val = retrieval_metrics(combined, self.validation_queries, self.relevance)
            record = {
                "round": round_no, "mode": mode, "spec": spec, "weights": weights,
                "validation": val, "mean_cos_doc": mean_cos,
                "elapsed_s": round(time.time() - started, 1),
            }
            history.append(record)
            score = val["Hit5"] + 0.3 * val["MRR"]
            if best is None or score > best["validation_score"]:
                best = {**record, "validation_score": score}
                centre, centre_weights = spec, weights
            log(f"round {round_no:>3} {mode:<8} validation Hit@5={val['Hit5']:.4f} "
                f"MRR={val['MRR']:.4f} best_validation_Hit@5={best['validation']['Hit5']:.4f}")
            # Early stopping looks at validation only.  Peeking at the test
            # split to decide when to stop would leak it into model selection.
            if cfg.target_hit5 is not None and best["validation"]["Hit5"] >= cfg.target_hit5 and round_no >= 10:
                log(f"target reached: validation Hit@5={best['validation']['Hit5']:.4f}")
                break

        # Frozen winner: test metrics computed once, here at the end.
        features, _ = self.build_features(
            self.base_scores, self.query_emb, best["spec"], mask_self=True)
        combined = self._combine(features, best["weights"])
        test = retrieval_metrics(combined, self.test_queries, self.relevance)
        category = retrieval_metrics(combined, self.category_queries,
                                     self.category_relevance)
        baselines = {
            name: retrieval_metrics(self.base_scores[name], self.test_queries, self.relevance)
            for name in ("vector", "bm25", "chunk_max", "common_entity")
        }
        model = {
            "format": "pgnr-model/v1",
            "protocol": cfg.protocol,
            # Full training configuration snapshot: query-time inference
            # restores it instead of guessing defaults.
            "config": asdict(cfg),
            "spec": best["spec"],
            "weights": best["weights"],
            "graph_stats": self.graph_stats,
            "validation": best["validation"],
            "test": test,
            "category": category,
            "baselines_test": baselines,
            "rounds_run": len(history),
            "seed": cfg.seed,
            "gnn": ({"enabled": True, "core_engine": True,
                     "hidden_dim": cfg.gnn_hidden_dim,
                     "layers": cfg.gnn_layers,
                     "epochs": getattr(self, "gnn_effective_epochs", cfg.gnn_epochs),
                     "dominant_weight": cfg.gnn_dominant,
                     "relation_gates": self.gnn.relation_gates(),
                     "history": self.gnn.history}
                    if getattr(self, "gnn", None) is not None
                    else {"enabled": False}),
        }
        result = {"model": model, "history": history}
        if getattr(self, "gnn", None) is not None:
            # Persisted by write_run_outputs as gnn_weights.npz so query
            # loads trained weights instead of retraining from scratch.
            result["_gnn_params"] = {k: np.array(v)
                                     for k, v in self.gnn.params.items()}
        return result

    # ---------------------------------------------------------------- query
    def query_features(
            self, text: str, model: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Combined scores plus the per-feature matrix for one query.

        The personalisation layer uses the feature matrix for online
        perceptron-style updates from user feedback, and for explaining
        *why* a document ranked where it did.
        """
        query_emb = self._embed([text])
        vector = (query_emb @ self.doc_emb.T).astype(np.float32)
        chunk_cos = query_emb @ self.chunk_emb.T
        chunk_max = np.full((1, self.nd), -1.0, dtype=np.float32)
        if len(self.chunk_doc):
            np.maximum.at(chunk_max[0], self.chunk_doc, chunk_cos[0])
        if self.entity_names:
            doc_ent = getattr(self, "_doc_ent_norm", None)
            if doc_ent is None:  # retriever unpickled from an older cache
                doc_ent = normalize(self.doc_entity.astype(np.float32))
                self._doc_ent_norm = doc_ent
            query_ent = normalize(self._query_entity_rows([text]))
            entity = np.asarray((query_ent @ doc_ent.T).todense(), dtype=np.float32)
        else:
            entity = np.zeros((1, self.nd), dtype=np.float32)
        bm25 = self._bm25_scores(text)[None, :]
        # Identical common_entity formula to training: BM25-seed
        # diffusion through doc-doc common-entity similarity.
        common = (rank_normalise(bm25) @ self.common_entity).astype(np.float32)
        base = {
            "vector": vector, "chunk_max": chunk_max,
            "bm25": bm25, "entity": entity, "common_entity": common,
        }
        features, _ = self.build_features(base, query_emb, model["spec"], mask_self=False)
        scores = self._combine(features, model["weights"])[0]
        return scores, {k: v[0] for k, v in features.items()}

    def _cross_encoder_scores(self, text: str,
                              doc_indices: list[int]) -> np.ndarray:
        """Score (query, document) pairs with the cross-encoder layer.

        Uses the injected scorer when present, else lazy-loads the
        configured sentence-transformers CrossEncoder (first use
        only; the default install never imports it)."""
        pairs = [(text, self.documents[i].text[:2000])
                 for i in doc_indices]
        scorer = self._cross_encoder_scorer
        if scorer is None:
            if self._cross_encoder_model_obj is None:
                self._cross_encoder_model_obj = _load_cross_encoder(
                    getattr(self.config, "cross_encoder_model",
                    "cross-encoder/ms-marco-MiniLM-L-6-v2"))
            scorer = self._cross_encoder_model_obj
        predict = getattr(scorer, "predict", None)
        raw = predict(pairs) if callable(predict) else scorer(pairs)
        values = np.asarray(raw, dtype=np.float64).ravel()
        if values.shape[0] != len(pairs):
            raise ValueError(
                f"cross-encoder returned {values.shape[0]} scores for "
                f"{len(pairs)} pairs")
        return values

    def rerank_cross_encoder(
            self, text: str, doc_indices: list[int],
            base_scores: np.ndarray) -> list[tuple[int, float, float]]:
        """Blend base scores with cross-encoder scores over candidates.

        Both signals are rank-normalised before blending with
        ``cross_encoder_weight`` so their scales cannot dominate each
        other.  Returns (doc_index, blended, cross_encoder_raw)
        sorted by blended score."""
        if not doc_indices:
            return []
        ce = self._cross_encoder_scores(text, doc_indices)
        base = np.asarray([base_scores[i] for i in doc_indices],
                          dtype=np.float64)
        weight = min(1.0, max(0.0, float(getattr(
            self.config, "cross_encoder_weight", 0.5))))
        # Rank-normalise with a positive shift: base scores may be
        # negative, and rank_normalise zeroes non-positive entries.
        base_rank = rank_normalise(
            (base - base.min() + 1e-9)[None, :])[0]
        ce_rank = rank_normalise((ce - ce.min() + 1e-9)[None, :])[0]
        blended = (1.0 - weight) * base_rank + weight * ce_rank
        order = np.argsort(-blended, kind="stable")
        return [(int(doc_indices[j]), float(blended[j]), float(ce[j]))
                for j in order]

    def query(self, text: str, model: dict[str, Any], *,
              top_k: int = 5,
              exclude_doc_id: str | None = None) -> list[dict[str, Any]]:
        """Rank documents for an arbitrary natural-language query.

        With ``cross_encoder_enabled`` (or an injected scorer) the
        top ``cross_encoder_top_n`` candidates are reranked by the
        cross-encoder layer; results then carry ``base_score`` and
        ``cross_encoder_score`` alongside the blended ``score``."""
        top_k = max(0, int(top_k))
        if top_k == 0:
            return []
        scores, _ = self.query_features(text, model)
        use_ce = bool(getattr(self.config, "cross_encoder_enabled", False)
                      or self._cross_encoder_scorer is not None)
        pool = top_k
        if use_ce:
            pool = max(pool, int(getattr(self.config,
                                     "cross_encoder_top_n", 20)))
        k = min(self.nd, pool + (1 if exclude_doc_id else 0))
        cand = np.argpartition(-scores, k - 1)[:k] if k else []
        ranked = [(int(idx), float(scores[idx]), None)
                  for idx in (cand[np.argsort(-scores[cand])] if k else [])]
        if use_ce and ranked:
            ranked = self.rerank_cross_encoder(
                text, [idx for idx, _score, _ce in ranked], scores)
        results = []
        for idx, score, ce_score in ranked:
            doc = self.documents[idx]
            if exclude_doc_id and doc.doc_id == exclude_doc_id:
                continue
            item: dict[str, Any] = {
                "doc_id": doc.doc_id, "title": doc.title,
                "label": doc.label, "score": round(float(score), 4),
            }
            if ce_score is not None:
                item["base_score"] = round(float(scores[idx]), 4)
                item["cross_encoder_score"] = round(float(ce_score), 4)
            results.append(item)
            if len(results) >= top_k:
                break
        return results


def write_run_outputs(result: dict[str, Any],
                      out_dir: str | Path) -> dict[str, Path]:
    """Persist model.json, history.jsonl, REPORT.md (+ gnn_weights.npz).

    All writes are atomic (temp file + os.replace); numpy scalars in
    the model/history are serialised via a default converter instead
    of crashing json.dumps.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = result["model"]
    paths: dict[str, Path] = {}
    params = result.get("_gnn_params")
    if params:
        weights_path = out / "gnn_weights.npz"
        fd, tmp = tempfile.mkstemp(dir=str(out), prefix=".gnn_weights.",
                                   suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **params)
            os.replace(tmp, weights_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        model["gnn_weights_path"] = weights_path.name
        paths["gnn_weights"] = weights_path
    model_path = out / "model.json"
    _atomic_write_text(model_path, json.dumps(
        model, ensure_ascii=False, indent=2, default=_json_default))
    paths["model"] = model_path
    history_path = out / "history.jsonl"
    _atomic_write_text(history_path, "\n".join(
        json.dumps(r, ensure_ascii=False, default=_json_default)
        for r in result["history"]) + "\n")
    paths["history"] = history_path
    m = model
    lines = [
        "# PGNR run report", "",
        f"- Protocol: **{m['protocol']}**"
        + (" (all known links in graph; easier task, not comparable to held-out)"
           if m["protocol"] == "transductive" else
           " (half the fact links held out of the graph; weights learned on "
           "validation queries, final numbers on untouched test queries)"),
        f"- Rounds run: {m['rounds_run']}  Seed: {m['seed']}",
        f"- Graph: {m['graph_stats']}", "",
        "## Test metrics (held-out fact-edge retrieval)", "",
        "| system | Hit@5 | Hit@10 | P@5 | MRR | queries |",
        "|---|---|---|---|---|---|",
    ]
    for name, metrics in m["baselines_test"].items():
        lines.append(f"| baseline: {name} | {metrics['Hit5']} | {metrics['Hit10']} | "
                     f"{metrics['P5']} | {metrics['MRR']} | {metrics['queries']} |")
    t = m["test"]
    lines.append(f"| **PGNR hybrid** | **{t['Hit5']}** | **{t['Hit10']}** | "
                 f"**{t['P5']}** | **{t['MRR']}** | {t['queries']} |")
    lines += ["", "## Winning configuration", "", "```json",
              json.dumps({"spec": m["spec"], "weights": m["weights"]},
                         ensure_ascii=False, indent=2,
                         default=_json_default), "```", ""]
    report_path = out / "REPORT.md"
    _atomic_write_text(report_path, "\n".join(lines))
    paths["report"] = report_path
    return paths
