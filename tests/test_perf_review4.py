"""Perf review round 4: float32 compute, neighbour sampling, blocked
top-k similar edges, incremental edge updates, annotations/excepts."""

import ast
from pathlib import Path

import numpy as np
import pytest

from pgnr import GraphRetriever, SearchConfig
from pgnr.corpus import Document
from pgnr.gnn import GNNConfig, RelationGNN
from pgnr.pipeline import RELATION_ORDER, similar_pairs_topk

RELATIONS = ["doc-chunk", "doc-entity", "doc-doc-fact"]
SRC = Path(__file__).resolve().parents[1] / "src" / "pgnr"


def _encoder(compute_dtype="float64", max_neighbors=0, seed=3):
    rng = np.random.RandomState(0)
    features = rng.randn(14, 8) * 0.5
    src, dst, typ = [], [], []
    for a, b, r in [(0, 6, 0), (1, 7, 0), (2, 8, 0), (3, 9, 0),
                    (4, 10, 0), (5, 11, 0), (0, 12, 1), (1, 12, 1),
                    (2, 13, 1), (3, 13, 1), (0, 1, 2), (2, 3, 2)]:
        src += [a, b]
        dst += [b, a]
        typ += [r, r]
    config = GNNConfig(hidden_dim=5, layers=2, anchor_weight=0.7,
                       seed=seed, compute_dtype=compute_dtype,
                       max_neighbors_per_node=max_neighbors)
    return RelationGNN(features, np.array(src), np.array(dst),
                       np.array(typ), RELATIONS, 6, config), features


# --------------------------------------------------------------- float32
def test_float32_matches_float64_and_trains():
    enc64, _ = _encoder("float64")
    enc32, _ = _encoder("float32")
    assert enc32.dtype == np.float32 and enc32.X.dtype == np.float32
    assert enc64.dtype == np.float64
    # Master weights stay float64 in both (mixed precision).
    assert all(p.dtype == np.float64 for p in enc32.params.values())
    assert np.allclose(enc32.encode_docs(), enc64.encode_docs(),
                       atol=1e-5)
    positives = np.array([(0, 1), (2, 3)])
    negatives = np.array([(0, 4), (1, 5), (3, 5)])
    qf = np.random.RandomState(1).randn(6, 8) * 0.5
    kwargs = dict(query_features=qf, negatives=negatives,
                  anchor_negatives=np.array([3, 4, 5, 0, 1, 2]))
    loss64, grads64 = enc64.loss_and_grads(
        positives, set(), np.random.RandomState(2), **kwargs)
    loss32, grads32 = enc32.loss_and_grads(
        positives, set(), np.random.RandomState(2), **kwargs)
    assert np.isfinite(loss32) and abs(loss32 - loss64) < 1e-4
    for name in grads64:
        assert np.all(np.isfinite(grads32[name])), name
        assert np.allclose(grads32[name], grads64[name],
                           rtol=1e-2, atol=1e-4), name
    # Big matmul gradients really are float32, scalar heads float64.
    assert grads32["W_in"].dtype == np.float32
    assert grads32["log_scale"].dtype == np.float64
    history = enc32.fit([(0, 1), (2, 3), (0, 2), (1, 3), (4, 5)])
    assert np.all(np.isfinite(enc32.encode_docs()))
    assert history[-1]["loss"] <= history[0]["loss"] + 0.5


def test_auto_dtype_small_exact_large_float32():
    small, _ = _encoder("auto")
    assert small.dtype == np.float64  # gradient-check exactness
    rng = np.random.RandomState(0)
    n_nodes, n_docs = 600, 100
    src = np.arange(n_nodes - 1)
    edges = (np.concatenate([src, src + 1]),
             np.concatenate([src + 1, src]),
             np.zeros(2 * (n_nodes - 1), dtype=int))
    big = RelationGNN(rng.randn(n_nodes, 16) * 0.3, *edges,
                      RELATIONS, n_docs,
                      GNNConfig(hidden_dim=16, layers=2))
    assert big.dtype == np.float32
    assert np.all(np.isfinite(big.encode_docs()))


def test_compute_config_validation():
    with pytest.raises(ValueError):
        GNNConfig(compute_dtype="float16")
    with pytest.raises(ValueError):
        GNNConfig(max_neighbors_per_node=-1)


# ------------------------------------------------------- neighbour sampling
def _hub_encoder(max_neighbors):
    rng = np.random.RandomState(0)
    n_leaves = 50
    features = rng.randn(1 + n_leaves, 8) * 0.5
    src, dst, typ = [], [], []
    for leaf in range(1, n_leaves + 1):
        src += [0, leaf]
        dst += [leaf, 0]
        typ += [0, 0]
    config = GNNConfig(hidden_dim=8, layers=1, anchor_weight=0.0,
                       max_neighbors_per_node=max_neighbors)
    return RelationGNN(features, np.array(src), np.array(dst),
                       np.array(typ), RELATIONS, 4, config)


def test_neighbor_sampling_caps_fanout_and_renormalises():
    capped = _hub_encoder(5)
    edges = capped._rel_edges[0]
    counts = np.bincount(edges["src"], minlength=capped.n_nodes)
    assert counts.max() == 5 and counts[0] == 5
    # Weights renormalise over kept neighbours only.
    assert np.allclose(edges["w"][edges["src"] == 0], 1.0 / 5)
    assert np.allclose(edges["w"][edges["src"] > 0], 1.0)
    # Deterministic: same seed + edge set -> identical sample.
    again = _hub_encoder(5)
    assert np.array_equal(edges["src"], again._rel_edges[0]["src"])
    assert np.array_equal(edges["dst"], again._rel_edges[0]["dst"])
    # Off / cap above degree: small-graph behaviour unchanged.
    for cap in (0, 100):
        full = _hub_encoder(cap)._rel_edges[0]
        assert len(full["src"]) == 100
        assert np.allclose(full["w"][full["src"] == 0], 1.0 / 50)


# ------------------------------------------------------------ similar top-k
def _bruteforce_similar(emb, top_k, threshold):
    nd = len(emb)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    pairs = set()
    for i in range(nd):
        cand = np.argpartition(-sim[i], min(top_k, nd) - 1)[:top_k]
        for j in cand:
            if sim[i, j] > threshold and i != j:
                pairs.add((min(i, int(j)), max(i, int(j))))
    return pairs


def test_similar_pairs_topk_matches_bruteforce_any_block():
    rng = np.random.RandomState(4)
    emb = rng.randn(120, 32).astype(np.float32)
    # Plant near-duplicates so the threshold actually bites.
    emb[10:20] = emb[0] + rng.randn(10, 32).astype(np.float32) * 0.05
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    for top_k, threshold in [(3, 0.5), (5, 0.2), (1, 0.9), (10, -0.5)]:
        expected = _bruteforce_similar(emb, top_k, threshold)
        for block in (1, 7, 512, 100_000):
            got = similar_pairs_topk(emb, top_k=top_k,
                                     threshold=threshold,
                                     block_size=block)
            assert got == expected, (top_k, threshold, block)
    assert similar_pairs_topk(emb[:2]) == set()
    assert similar_pairs_topk(emb, top_k=0) == set()


# -------------------------------------------------------- incremental edges
def test_gnn_add_remove_update_edges_matches_fresh():
    enc, features = _encoder("float64")
    before = enc.encode_docs()
    # Add a doc-entity edge both ways; duplicates/self-loops are no-ops.
    assert enc.add_edges([4, 12, 4, 4], [12, 4, 12, 4],
                         [1, 1, 1, 1]) == 2
    assert enc.add_edges([4], [12], [1]) == 0
    assert not np.allclose(enc.encode_docs(), before)
    src, dst, typ = enc.edge_arrays()
    fresh = RelationGNN(features, src, dst, typ, RELATIONS, 6,
                        enc.config)
    assert np.allclose(enc.encode_docs(), fresh.encode_docs())
    # Excluded relation: stored, still out of message passing.
    assert enc.add_edges([0, 5], [5, 0], [2, 2]) == 2
    assert "doc-doc-fact" not in enc.relation_gates()
    # Remove restores the original embeddings exactly.
    assert enc.remove_edges([4, 12], [12, 4], [1, 1]) == 2
    assert enc.remove_edges([4], [12], [1]) == 0
    assert np.allclose(enc.encode_docs(), before)
    # update_edges: removals then additions; both-named edge survives.
    out = enc.update_edges(add=([0, 6], [6, 0], [0, 0]),
                           remove=([0, 6, 1, 7], [6, 0, 7, 1],
                                   [0, 0, 0, 0]))
    assert out == {"added": 2, "removed": 4}
    src, dst, typ = enc.edge_arrays()
    fresh = RelationGNN(features, src, dst, typ, RELATIONS, 6,
                        enc.config)
    assert np.allclose(enc.encode_docs(), fresh.encode_docs())
    with pytest.raises(ValueError):
        enc.add_edges([0], [999], [0])
    with pytest.raises(ValueError):
        enc.add_edges([0], [1], [99])


def test_gnn_add_edges_activates_empty_relation_and_respects_cap():
    capped = _hub_encoder(5)
    assert capped.add_edges([0, 3], [3, 0], [1, 1]) == 2
    assert capped._rel_edges[1] is not None
    assert "doc-entity" in capped.relation_gates()
    # Capped relation rebuild == fresh capped constructor on final set.
    capped.add_edges([0], [1], [0])  # already present: no-op
    src, dst, typ = capped.edge_arrays()
    rng = np.random.RandomState(0)
    features = rng.randn(51, 8) * 0.5
    fresh = RelationGNN(features, src, dst, typ, RELATIONS, 4,
                        capped.config)
    for r in range(len(RELATIONS)):
        a, b = capped._rel_edges[r], fresh._rel_edges[r]
        assert (a is None) == (b is None)
        if a is not None:
            assert np.array_equal(a["src"], b["src"])
            assert np.array_equal(a["dst"], b["dst"])


def _documents():
    docs = []
    topics = [("alpha", "graph propagation retrieval ranking"),
              ("beta", "options hedging portfolio risk")]
    for name, words in topics:
        for i in range(6):
            stem = f"{name}-note-{i}"
            nxt = f"{name}-note-{(i + 1) % 6}"
            text = (f"# {name.title()} Note {i}\n\n{words} discussion "
                    f"number {i} with detail about {words}.\n\n"
                    f"Related note: {nxt}\n")
            docs.append(Document(f"{name}/{stem}.md", name,
                                 f"{name.title()} Note {i}",
                                 (f"{name.title()} Note {i}",), text))
    return docs


def test_pipeline_incremental_edges_without_refit():
    retriever = GraphRetriever(
        _documents(),
        SearchConfig(rounds=0, gnn_epochs=20, gnn_hidden_dim=16))
    assert retriever.gnn is not None
    rel_id = RELATION_ORDER.index("doc-doc-similar")
    existing = {(min(a, b), max(a, b)) for a, b, t in zip(
        retriever.edge_src.tolist(), retriever.edge_dst.tolist(),
        retriever.edge_type.tolist()) if t == rel_id}
    held_out = {(min(a, b), max(a, b))
                for a, b in retriever.held_out_fact_pairs}
    pair = next((a, b) for a in range(retriever.nd)
                for b in range(a + 1, retriever.nd)
                if (a, b) not in existing and (a, b) not in held_out)
    edges_before = retriever.graph_stats["edges"]
    emb_before = retriever.gnn_doc_emb.copy()
    assert retriever.add_edges([pair]) == 1
    assert retriever.add_edges([pair]) == 0  # duplicate: no-op
    assert retriever.graph_stats["edges"] == edges_before + 1
    gnn_src, gnn_dst, gnn_typ = retriever.gnn.edge_arrays()
    assert (pair[0], pair[1], rel_id) in set(
        zip(gnn_src.tolist(), gnn_dst.tolist(), gnn_typ.tolist()))
    assert not np.allclose(retriever.gnn_doc_emb, emb_before)
    # Adjacency cache invalidated: the new edge carries mass.
    adj = retriever.adjacency(None)
    assert adj[pair[0], pair[1]] > 0
    out = retriever.update_edges(remove_pairs=[pair])
    assert out == {"added": 0, "removed": 1}
    assert retriever.graph_stats["edges"] == edges_before
    assert np.allclose(retriever.gnn_doc_emb, emb_before)
    # Held-out judged pairs can never be smuggled back in.
    assert held_out
    leaked = sorted(held_out)[0]
    with pytest.raises(ValueError):
        retriever.add_edges([leaked], relation="doc-doc-similar")
    with pytest.raises(ValueError):
        retriever.add_edges([leaked], relation="doc-doc-fact")
    with pytest.raises(ValueError):
        retriever.add_edges([(0, 1)], relation="no-such-relation")
    with pytest.raises(ValueError):
        retriever.add_edges([(0, retriever.nd)])


# ------------------------------------------------- annotations / excepts
def test_annotations_complete_and_excepts_narrow():
    for name in ("gnn.py", "pipeline.py"):
        source = (SRC / name).read_text(encoding="utf-8")
        assert "except BaseException" not in source
        assert "except:" not in source
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef,
                                     ast.AsyncFunctionDef)):
                continue
            args = (node.args.posonlyargs + node.args.args
                    + node.args.kwonlyargs)
            missing = [a.arg for a in args
                       if a.annotation is None
                       and a.arg not in ("self", "cls")]
            assert not missing, f"{name}:{node.lineno} {node.name} {missing}"
            assert node.returns is not None, \
                f"{name}:{node.lineno} {node.name} missing return type"
