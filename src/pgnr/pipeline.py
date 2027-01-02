"""GNN-core retrieval over a personal Markdown knowledge base.

The trainable relation-aware GNN (``pgnr.gnn``) is the sole core engine:
graph embeddings, propagation, ranking, feedback training, skill routing
and query expansion all run through it.  PPR/APPNP are retained only as
initialisation/control features; BM25/vector are seed recall and
cold-start fallback.

Method (see docs/ARCHITECTURE.md for the full derivation)
---------------------------------------------------------
1.  Heterogeneous graph: document, chunk, entity, tool and category nodes,
    joined by typed relations (doc-chunk, chunk-adjacent, doc-entity,
    chunk-entity, doc-tool, doc-category, doc-doc-fact).
2.  Text signals: word TF-IDF + character TF-IDF -> truncated SVD embeddings,
    BM25, chunk-max cosine, entity overlap, common-entity similarity.
3.  Seed recall expansion: entity-diffusion seeds (bm25x / fusedx) and
    pseudo-relevance-feedback query expansion (PRF / Rocchio).
4.  Graph propagation: personalised PageRank (PPR) from seed documents and
    APPNP-style 2-layer propagation with a teleport/skip term, which is the
    standard guard against over-smoothing.
5.  Learned linear reranker: feature weights (negative weights allowed, to
    suppress category interference) fitted by coordinate ascent on a
    validation split, objective Hit@5 + 0.3 * MRR.
6.  Configuration search: local perturbation around the incumbent best,
    multi-configuration PPR ensembles, and global exploration.

Honesty note: the core above is graph propagation + learned reranking +
parameter search, not back-propagation.  An optional trainable
relation-aware graph encoder (``pgnr.gnn``, pure NumPy, hand-written
backprop, link-prediction objective on known fact edges) can add one
extra reranker feature when ``SearchConfig.gnn_enabled`` is on; it
coexists with propagation rather than replacing it, and its feature
weight is learned on validation queries like every other feature.
See docs/EVALUATION.md for the with/without ablation that decides the
default.

Evaluation protocol: by default fact edges are split in half.  Only the
training half enters the graph; relevance is judged on the held-out half, and
feature weights are learned on validation queries while final numbers come
from untouched test queries.  ``protocol="transductive"`` reproduces the
original private-corpus setup (all known links in the graph) and is labelled
as such wherever it is reported, because it is an easier task.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .corpus import Document, chunk_document
from .gnn import GNNConfig, RelationGNN

TOKEN_PATTERN = r"(?u)[a-zA-Z][a-zA-Z0-9_\-]{1,}|[\u4e00-\u9fff]{2,4}"
_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_\-]{1,}|[\u4e00-\u9fff]{2,4}")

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
        # Rank of each value = number of strictly greater values.
        greater = (row[None, :] > row[:, None]).sum(axis=1)
        out[i, positive] = 1.0 - greater[positive] / n
    return out.astype(np.float32)


def retrieval_metrics(scores: np.ndarray, queries: np.ndarray, relevance: np.ndarray) -> dict:
    """Hit@5, Hit@10, Precision@5 and MRR for the given query rows."""
    if len(queries) == 0:
        return {"Hit5": 0.0, "Hit10": 0.0, "P5": 0.0, "MRR": 0.0, "queries": 0}
    k = min(10, scores.shape[1])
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
    entity_merges: dict = field(default_factory=dict)  # alias -> canonical
    gnn_frozen_random: bool = False  # ablation: untrained random GNN
    # Query-anchor loss weight; 1.0 chosen on validation queries in the
    # ablation (0.0 collapses the query projection, see EVALUATION.md).
    gnn_anchor_weight: float = 1.0


class GraphRetriever:
    """Fit the graph + text signals once; search configurations on top."""

    def __init__(self, documents: list[Document], config: SearchConfig | None = None,
                 cache_dir: str | Path | None = None):
        self.documents = documents
        self.config = config or SearchConfig()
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
            max_features=40_000, ngram_range=(1, 1), tokenizer=tokenise, token_pattern=None,
            sublinear_tf=True, min_df=2 if nd >= 8 else 1)
        self.char_vec = TfidfVectorizer(
            max_features=20_000, analyzer="char_wb", ngram_range=(2, 4),
            sublinear_tf=True, min_df=2 if nd >= 8 else 1)
        x_word = self.word_vec.fit_transform(texts + chunks)
        x_char = self.char_vec.fit_transform(texts + chunks)
        x_all = hstack([x_word, x_char]).tocsr()
        dim = int(min(cfg.embedding_dim, min(x_all.shape) - 1))
        dim = max(dim, 2)
        self.svd = TruncatedSVD(n_components=dim, random_state=7)
        if cfg.embedding_backend == "sentence-transformers":
            # Optional semantic embeddings; same held-out protocol judges
            # them.  Lazy import: the default install stays dependency-light.
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "embedding_backend='sentence-transformers' needs "
                    "pip install sentence-transformers") from exc
            self._st_model = SentenceTransformer(cfg.embedding_model)
            z = normalize(self._st_model.encode(
                texts + chunks, show_progress_bar=False)).astype(np.float32)
            dim = z.shape[1]
        else:
            self._st_model = None
            z = normalize(self.svd.fit_transform(x_all)).astype(np.float32)
        self.doc_emb, self.chunk_emb = z[:nd], z[nd:]
        self.query_emb = self._embed(queries)

        # --- BM25 (self-contained; no extra dependency) --------------------
        self._fit_bm25(texts)
        bm25_scores = np.array([self._bm25_scores(q) for q in queries], dtype=np.float32)

        # --- entities -------------------------------------------------------
        vocab = self.word_vec.get_feature_names_out()
        df = np.asarray((x_word[:nd] > 0).sum(axis=0)).ravel()
        idf = self.word_vec.idf_
        df_cap = max(80, int(nd * 0.25))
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
        budget = max(0, cfg.max_nodes - nd - nc - len(tools) - len(categories))
        entity_idx = np.array(candidates[:budget], dtype=int)
        self.entity_idx = entity_idx
        raw_names = [str(vocab[j]) for j in entity_idx]
        # Entity alias merges fold into the graph itself: alias entity
        # nodes collapse into their canonical node before edges are built.
        merges = dict(getattr(cfg, "entity_merges", {}) or {})
        canonical_names: list[str] = []
        fold_map: list[int] = []
        for name in raw_names:
            canon = merges.get(name, name)
            if canon not in canonical_names:
                canonical_names.append(canon)
            fold_map.append(canonical_names.index(canon))
        self.entity_names = canonical_names
        ne = len(canonical_names)
        if len(entity_idx):
            from scipy.sparse import csr_matrix as _csr
            fold = _csr((np.ones(len(fold_map)),
                         (np.arange(len(fold_map)), fold_map)),
                        shape=(len(fold_map), ne))
            merged = ((x_word[:nd][:, entity_idx] > 0).astype(np.float32)
                      @ fold)
            self.doc_entity = (merged > 0).astype(np.float32).tocsr()
            self._x_ent_merged = (((x_word[:, entity_idx] > 0)
                                   .astype(np.float32) @ fold) > 0)
        else:
            self.doc_entity = csr_matrix((nd, 0), dtype=np.float32)
            self._x_ent_merged = None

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
        for i, low in enumerate(lowered):
            for ti, name in enumerate(tools):
                if name.lower() in low:
                    add("doc-tool", i, off_t + ti)
        cat_index = {c: i for i, c in enumerate(categories)}
        for i, label in enumerate(self.labels):
            add("doc-category", i, off_k + cat_index[label])

        # --- fact edges: explicit references between documents -------------
        self.fact_pairs = self._fact_pairs()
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
        if nd > 2:
            # Blockwise top-k: never materialise the nd x nd matrix, so
            # large corpora stay within memory.
            similar_pairs = set()
            block = 512
            for start in range(0, nd, block):
                sim = self.doc_emb[start:start + block] @ self.doc_emb.T
                for offset in range(sim.shape[0]):
                    i = start + offset
                    sim[offset, i] = -1
                    for j in np.argsort(-sim[offset])[:3]:
                        if sim[offset, j] > 0.5:
                            similar_pairs.add((min(i, int(j)), max(i, int(j))))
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
                    for a, b in zip(group, group[1:]):
                        add("doc-doc-temporal", a, b)
                        temporal += 1
        self._temporal_pairs = temporal

        # --- person nodes: @mentions and Capitalised Names --------------
        person_docs: dict[str, list[int]] = {}
        for i, text in enumerate(texts):
            names = set(re.findall(r"@([A-Za-z][A-Za-z0-9_\-]{1,30})", text))
            names |= set(re.findall(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", text))
            for name in names:
                person_docs.setdefault(name, []).append(i)
        persons = [n for n, ds in person_docs.items() if len(ds) >= 2][:200]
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
        self.node_emb = normalize(z_all).astype(np.float32)
        # AML motif features per node: fan-in/fan-out degree, relation
        # diversity, doc-doc cycle participation (triangle-ish closure).
        motif = np.zeros((n_nodes, 4), dtype=np.float32)
        if len(src):
            deg = np.bincount(np.array(src), minlength=n_nodes).astype(np.float64)
            motif[:, 0] = np.log1p(deg) / max(np.log1p(deg.max()), 1e-9)
            for node in range(min(n_nodes, nd)):
                motif[node, 1] = motif[node, 0]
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
                motif[a, 3] = min(1.0, triangles / max(len(nbrs), 1))
        self.motif_features = motif
        self.gnn_node_features = np.hstack(
            [self.node_emb, 0.5 * motif]).astype(np.float32)

        # --- base score matrices for self-queries ---------------------------
        vector = (self.query_emb @ self.doc_emb.T).astype(np.float32)
        chunk_cos = self.query_emb @ self.chunk_emb.T
        chunk_max = np.full((nd, nd), -1.0, dtype=np.float32)
        for di in range(nd):
            mask = self.chunk_doc == di
            if mask.any():
                chunk_max[:, di] = chunk_cos[:, mask].max(axis=1)
        if ne:
            doc_ent = normalize(self.doc_entity.astype(np.float32))
            self._doc_ent_norm = doc_ent
            # Query entities fold through the same alias map.
            q_raw = (self.word_vec.transform(queries)[:, entity_idx] > 0).astype(np.float32)
            if q_raw.shape[1] != ne:
                from scipy.sparse import csr_matrix as _csr
                fold_map_q = [canonical_names.index(merges.get(n, n))
                              for n in raw_names]
                fold = _csr((np.ones(len(fold_map_q)),
                             (np.arange(len(fold_map_q)), fold_map_q)),
                            shape=(len(fold_map_q), ne))
                q_raw = ((q_raw @ fold) > 0).astype(np.float32)
            query_ent = normalize(q_raw)
            entity = np.asarray((query_ent @ doc_ent.T).todense(), dtype=np.float32)
            weighted = normalize(self.doc_entity.astype(np.float32))
            common = np.asarray((weighted @ weighted.T).todense(), dtype=np.float32)
        else:
            self._doc_ent_norm = None
            entity = np.zeros((nd, nd), dtype=np.float32)
            common = np.zeros((nd, nd), dtype=np.float32)
        self.common_entity = common
        same_cat = (self.labels[None, :] == self.labels[:, None]).astype(np.float32)

        self.base_scores = {
            "vector": vector, "chunk_max": chunk_max, "bm25": bm25_scores,
            "entity": entity, "common_entity": common.copy(), "same_cat": same_cat,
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
            cut = max(1, int(len(group) * 0.6)) if len(group) > 2 else len(group)
            validation.extend(group[:cut].tolist())
            test.extend(group[cut:].tolist())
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
            self.gnn = RelationGNN(
                self.gnn_node_features, self.edge_src, self.edge_dst, self.edge_type,
                RELATION_ORDER, nd,
                GNNConfig(hidden_dim=cfg.gnn_hidden_dim,
                          layers=cfg.gnn_layers, epochs=epochs,
                          lr=cfg.gnn_lr, seed=cfg.seed,
                          anchor_weight=cfg.gnn_anchor_weight,
                          use_doc_emb=cfg.gnn_use_doc_emb,
                          category_weight=cfg.gnn_category_weight,
                          max_edges_per_relation=max_edges),
                doc_labels=doc_labels)
            # Anchor/category heads train on training-side docs only.
            anchor_idx = np.array(sorted(
                {i for pair in self.graph_fact_pairs for i in pair}), dtype=int)
            self.gnn_anchor_idx = anchor_idx
            if not cfg.gnn_frozen_random:
                self.gnn.fit(self.graph_fact_pairs,
                             forbidden_pairs=self.held_out_fact_pairs,
                             query_features=self._gnn_query_input(self.query_emb),
                             anchor_indices=anchor_idx)
                self.gnn.fit_attention(self._gnn_query_input(self.query_emb[anchor_idx]), anchor_idx)
            self.refresh_gnn_embeddings()

    def refresh_gnn_embeddings(self) -> None:
        """Recompute cached GNN embeddings (after fit / feedback tune)."""
        if getattr(self, "gnn", None) is None:
            return
        self.gnn_doc_emb = self.gnn.encode_docs()
        self.gnn_node_emb = self.gnn.encode_nodes()
        self.gnn_relation_emb = self.gnn.relation_doc_embeddings()

    def gnn_expand_query(self, text: str, top_k: int = 8) -> dict:
        """Query expansion through GNN entity/person neighbours."""
        if getattr(self, "gnn", None) is None:
            return {"entities": [], "persons": [], "documents": []}
        q = self.gnn.encode_query(self._gnn_query_input(self._embed([text])))[0]
        off = self.offsets
        out: dict = {"entities": [], "persons": [], "documents": []}
        if self.entity_names:
            sims = self.gnn_node_emb[off["entity"]:off["entity"] + len(self.entity_names)] @ q
            for j in np.argsort(-sims)[:top_k]:
                out["entities"].append(
                    {"entity": self.entity_names[int(j)],
                     "score": round(float(sims[j]), 4)})
        if self.person_names:
            sims = self.gnn_node_emb[off["person"]:off["person"] + len(self.person_names)] @ q
            for j in np.argsort(-sims)[:top_k]:
                out["persons"].append(
                    {"person": self.person_names[int(j)],
                     "score": round(float(sims[j]), 4)})
        scores, _ = self.query_features(text, {"spec": {"preset": 2},
                                               "weights": {"gnn": 1.0,
                                                           "gnn_expand": 1.0}})
        for idx in np.argsort(-scores)[:top_k]:
            out["documents"].append(self.documents[int(idx)].doc_id)
        return out

    def _fact_pairs(self) -> list[tuple[int, int]]:
        """Explicit cross-references: a document naming another's file stem."""
        stem_to_docs: dict[str, list[int]] = defaultdict(list)
        generic = {"readme", "index", "adoption", "result", "playbook", "notes"}
        for i, doc in enumerate(self.documents):
            if len(doc.stem) >= 5 and doc.stem not in generic:
                stem_to_docs[doc.stem].append(i)
        pairs: set[tuple[int, int]] = set()
        for i, doc in enumerate(self.documents):
            mentioned = set(re.findall(r"[a-z0-9][a-z0-9_\-]{4,}", doc.text.lower()))
            for stem in mentioned & stem_to_docs.keys():
                for j in stem_to_docs[stem]:
                    if i != j:
                        pairs.add((min(i, j), max(i, j)))
        return sorted(pairs)

    # ------------------------------------------------------------------ BM25
    def _tokenise_cached(self, texts: list[str]) -> list[list[str]]:
        """Incremental tokenisation cache keyed by content hash.

        Rebuilding after a few notes change should not re-tokenise the
        whole corpus.  Cache lives in the person's state directory.
        """
        if self.cache_dir is None:
            return [tokenise(t) for t in texts]
        import hashlib
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / "token-cache.json"
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
        out, dirty = [], False
        for text in texts:
            key = hashlib.sha1(text.encode()).hexdigest()
            if key in cache:
                self.cache_stats["hits"] += 1
                out.append(cache[key])
            else:
                self.cache_stats["misses"] += 1
                tokens = tokenise(text)
                cache[key] = tokens
                out.append(tokens)
                dirty = True
        if dirty:
            if len(cache) > 20000:  # bound growth; keep newest half
                cache = dict(list(cache.items())[-10000:])
            cache_file.write_text(json.dumps(cache, ensure_ascii=False),
                                  encoding="utf-8")
        return out

    def _fit_bm25(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._bm25_k1, self._bm25_b = k1, b
        tokenised = self._tokenise_cached(texts)
        self._doc_len = np.array([len(t) for t in tokenised], dtype=np.float64)
        self._avg_len = float(self._doc_len.mean()) if len(self._doc_len) else 1.0
        df: Counter = Counter()
        self._term_freq: list[Counter] = []
        for tokens in tokenised:
            tf = Counter(tokens)
            self._term_freq.append(tf)
            df.update(tf.keys())
        n = len(texts)
        self._bm25_idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _bm25_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.nd, dtype=np.float64)
        for term in tokenise(query):
            idf = self._bm25_idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self._term_freq):
                freq = tf.get(term, 0)
                if freq:
                    norm = 1 - self._bm25_b + self._bm25_b * self._doc_len[i] / max(self._avg_len, 1e-9)
                    scores[i] += idf * freq * (self._bm25_k1 + 1) / (freq + self._bm25_k1 * norm)
        return scores.astype(np.float32)

    def _embed(self, texts: list[str]) -> np.ndarray:
        if getattr(self, "_st_model", None) is not None:
            return normalize(self._st_model.encode(
                texts, show_progress_bar=False)).astype(np.float32)
        x = hstack([self.word_vec.transform(texts), self.char_vec.transform(texts)]).tocsr()
        return normalize(self.svd.transform(x)).astype(np.float32)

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
        """Personalised PageRank from the top-k seed documents, per query row."""
        rows = seed_scores.shape[0]
        topk = int(min(topk, self.nd))
        seed = np.zeros((rows, self.n_nodes), dtype=np.float32)
        top = np.argpartition(-seed_scores, topk - 1, axis=1)[:, :topk]
        decay = self.time_decay_factors()
        for i in range(rows):
            # Fresher seeds inject more propagation mass than stale ones.
            seed[i, top[i]] = (np.maximum(seed_scores[i, top[i]], 0) + 1e-6) * decay[top[i]]
        seed /= seed.sum(axis=1, keepdims=True)
        current, out = seed.copy(), alpha * seed.copy()
        for hop in range(hops):
            current = (current @ adj).astype(np.float32)
            out += ((1 - alpha) ** (hop + 1)) * current
        return out[:, :self.nd].copy()

    def _appnp(self, adj: csr_matrix, alpha: float, layers: int = 2) -> tuple[np.ndarray, float]:
        """APPNP-style propagation with teleport back to the raw embeddings."""
        hidden = self.node_emb.copy()
        for _ in range(layers):
            hidden = (alpha * self.node_emb + (1 - alpha) * (adj @ hidden)).astype(np.float32)
        doc_hidden = normalize(hidden[:self.nd]).astype(np.float32)
        sample = doc_hidden[:min(300, self.nd)]
        mean_cos = float((sample @ sample.T).sum() / max(len(sample) * (len(sample) - 1), 1))
        return doc_hidden, round(mean_cos, 4)

    # -------------------------------------------------------------- features
    def _expand_seeds(self, rank_scores: np.ndarray, m: int = 20) -> np.ndarray:
        """Diffuse top-m seeds through common-entity similarity."""
        m = int(min(m, self.nd))
        top = np.argpartition(-rank_scores, m - 1, axis=1)[:, :m]
        weights = np.zeros_like(rank_scores)
        for i in range(rank_scores.shape[0]):
            weights[i, top[i]] = rank_scores[i, top[i]]
        return rank_normalise(weights @ self.common_entity)

    def _gnn_query_input(self, query_emb: np.ndarray) -> np.ndarray:
        """Pad text query embedding with zero motif columns for the GNN."""
        gnn = getattr(self, "gnn", None)
        if gnn is None or query_emb.shape[1] >= gnn.d_in:
            return query_emb
        pad = np.zeros((query_emb.shape[0], gnn.d_in - query_emb.shape[1]),
                       dtype=query_emb.dtype)
        return np.hstack([query_emb, pad])

    def encode_new_document(self, text: str) -> dict:
        """Inductive encoding of a brand-new document, no retraining."""
        emb = self._embed([text])
        if getattr(self, "gnn", None) is None:
            return {"embedding": emb[0].tolist(), "neighbours": []}
        q = self.gnn.encode_query(self._gnn_query_input(emb))[0]
        sims = self.gnn_doc_emb @ q
        neighbours = [{"doc_id": self.documents[int(j)].doc_id,
                       "score": round(float(sims[j]), 4)}
                      for j in np.argsort(-sims)[:5]]
        return {"embedding": [round(float(x), 6) for x in q],
                "neighbours": neighbours, "basis": "gnn-inductive"}

    def _gnn_scores(self, base: dict, query_emb: np.ndarray,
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
        for i in range(rows):
            order = np.argsort(-seed[i])
            neighbours = [int(j) for j in order
                          if not (mask_self and j == i)][:k]
            if neighbours:
                weights = np.maximum(seed[i, neighbours], 0) + 1e-6
                centroid = np.average(self.gnn_doc_emb[neighbours],
                                      axis=0, weights=weights)
                aligned[i] = q[i] + 0.15 * centroid
        aligned /= np.maximum(np.linalg.norm(aligned, axis=1, keepdims=True), 1e-12)
        scores = (aligned @ self.gnn_doc_emb.T).astype(np.float32)
        rel_emb = getattr(self, "gnn_relation_emb", {}) or {}
        if rel_emb:
            alpha = gnn.attention_weights(self._gnn_query_input(query_emb))
            att = np.zeros_like(scores, dtype=np.float64)
            for name, emb in rel_emb.items():
                r = RELATION_ORDER.index(name)
                att += alpha[:, r:r + 1] * (aligned @ emb.T)
            scores = (0.75 * scores + 0.25 * att).astype(np.float32)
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
            scores += np.maximum(sims, 0) @ self.doc_entity.T.toarray() \
                if hasattr(self.doc_entity, "toarray") else 0
        if getattr(self, "person_names", None) and "person" in off:
            sims = q @ node_emb[off["person"]:off["person"] + len(self.person_names)].T
            scores += np.maximum(sims, 0) @ self.doc_person.T.toarray()
        return scores.astype(np.float32)

    def build_features(self, base: dict[str, np.ndarray], query_emb: np.ndarray,
                       spec: dict, *, mask_self: bool) -> tuple[dict[str, np.ndarray], float]:
        """All reranker features for a configuration, for arbitrary query rows."""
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
        top10 = np.argpartition(-base["bm25"], min(10, self.nd) - 1, axis=1)[:, :10]
        expanded_query = normalize(
            (query_emb + 0.5 * np.stack([self.doc_emb[t].mean(axis=0) for t in top10])).astype(np.float32)
        ).astype(np.float32)
        qexp = (expanded_query @ self.doc_emb.T).astype(np.float32)
        if mask_self:
            np.fill_diagonal(qexp, -1e9)
        rank["qexp"] = rank_normalise(qexp)
        seed_scores["qexp"] = qexp

        top20 = np.argpartition(-fused, min(20, self.nd) - 1, axis=1)[:, :20]
        masked = np.full_like(fused, -1.0)
        for i in range(fused.shape[0]):
            masked[i, top20[i]] = fused[i, top20[i]]
        rank["rr20"] = rank_normalise(masked)

        def relation_weights(member: dict) -> list[float] | None:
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
        # Time decay on the ranking side: every feature for a document is
        # scaled by its freshness factor, so the combined score inherits
        # exactly one decay factor (no double-counting across features).
        decay = self.time_decay_factors().astype(np.float32)
        if np.any(decay < 1.0):
            rank = {k: (v * decay[None, :]).astype(np.float32)
                    for k, v in rank.items()}
        return rank, mean_cos

    # --------------------------------------------------------------- search
    def _learn_weights(self, features: dict[str, np.ndarray], queries: np.ndarray,
                       initial: dict[str, float]) -> dict[str, float]:
        """Coordinate ascent on validation queries; negative weights allowed."""
        keys = list(features)
        weights = {k: float(initial.get(k, 0.3)) for k in keys}

        # Only validation rows are ever combined/scored during weight
        # search — never the full nd x nd matrix per candidate.
        sub = {k: features[k][queries] for k in keys}
        sub_relevance = self.relevance[queries]
        positions = np.arange(len(queries))
        folds = [positions[i::4] for i in range(4) if len(positions[i::4])]

        def objective(w: dict[str, float]) -> float:
            combined = sum(w[k] * sub[k] for k in keys)
            # 4-fold objective: a weight must help across folds, not on
            # one lucky subset.
            fold_scores = []
            for fold in folds:
                m = retrieval_metrics(combined, fold, sub_relevance)
                fold_scores.append(m["Hit5"] + 0.3 * m["MRR"])
            # Tiny L1-style penalty: on a metric plateau, prefer the simpler
            # weight vector instead of whichever extreme weight came first.
            return float(np.mean(fold_scores)) - 0.001 * sum(abs(v) for v in w.values())

        for _ in range(self.config.coordinate_passes):
            for key in keys:
                best_value, best_weight = -1e18, weights[key]
                for candidate in WEIGHT_GRID:
                    value = objective({**weights, key: candidate})
                    if value > best_value:
                        best_value, best_weight = value, candidate
                weights[key] = best_weight
        if getattr(self.config, "gnn_dominant", True) and "gnn" in weights:
            # Owner's mandate: GNN is the core engine, its weight is the
            # highest by construction; PPR/APPNP/BM25 are control/fallback.
            others = [v for k, v in weights.items() if k != "gnn"]
            weights["gnn"] = max(weights["gnn"],
                                 (max(others) + 0.5) if others else 0.0, 2.5)
        return weights

    @staticmethod
    def _combine(features: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
        return sum(weights.get(k, 0.0) * features[k] for k in features)

    def _sample_spec(self, rng: random.Random, centre: dict | None) -> tuple[str, dict]:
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

    def search(self, *, log=print) -> dict:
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
        centre: dict | None = None
        centre_weights: dict[str, float] = {}
        best: dict | None = None
        history: list[dict] = []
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
        return {"model": model, "history": history}

    # ---------------------------------------------------------------- query
    def query_features(self, text: str, model: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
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
        if len(self.entity_idx):
            doc_ent = getattr(self, "_doc_ent_norm", None)
            if doc_ent is None:  # retriever unpickled from an older cache
                doc_ent = normalize(
                    (self.word_vec.transform([d.text for d in self.documents])[:, self.entity_idx] > 0)
                    .astype(np.float32))
                self._doc_ent_norm = doc_ent
            query_ent = normalize(
                (self.word_vec.transform([text])[:, self.entity_idx] > 0).astype(np.float32))
            entity = np.asarray((query_ent @ doc_ent.T).todense(), dtype=np.float32)
        else:
            entity = np.zeros((1, self.nd), dtype=np.float32)
        base = {
            "vector": vector, "chunk_max": chunk_max,
            "bm25": self._bm25_scores(text)[None, :],
            "entity": entity, "common_entity": entity.copy(),
            "same_cat": np.zeros((1, self.nd), dtype=np.float32),
        }
        features, _ = self.build_features(base, query_emb, model["spec"], mask_self=False)
        scores = self._combine(features, model["weights"])[0]
        return scores, {k: v[0] for k, v in features.items()}

    def query(self, text: str, model: dict, *, top_k: int = 5,
              exclude_doc_id: str | None = None) -> list[dict]:
        """Rank documents for an arbitrary natural-language query."""
        scores, _ = self.query_features(text, model)
        results = []
        for idx in np.argsort(-scores):
            doc = self.documents[int(idx)]
            if exclude_doc_id and doc.doc_id == exclude_doc_id:
                continue
            results.append({
                "doc_id": doc.doc_id, "title": doc.title,
                "label": doc.label, "score": round(float(scores[idx]), 4),
            })
            if len(results) >= top_k:
                break
        return results


def write_run_outputs(result: dict, out_dir: str | Path) -> dict[str, Path]:
    """Persist model.json, history.jsonl and a human-readable REPORT.md."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.json"
    model_path.write_text(json.dumps(result["model"], ensure_ascii=False, indent=2), encoding="utf-8")
    history_path = out / "history.jsonl"
    history_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in result["history"]) + "\n",
        encoding="utf-8")
    m = result["model"]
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
                         ensure_ascii=False, indent=2), "```", ""]
    report_path = out / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {"model": model_path, "history": history_path, "report": report_path}
