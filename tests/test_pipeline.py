"""End-to-end tests on the bundled synthetic corpus."""

from pathlib import Path

import numpy as np

from pgnr import GraphRetriever, SearchConfig, load_markdown_corpus, retrieval_metrics
from pgnr.corpus import sanitise

CORPUS = Path(__file__).resolve().parents[1] / "examples" / "corpus"


def test_sanitise_redacts_credentials():
    assert "sk-" not in sanitise("key sk-abcdefghijklmnop1234 end")
    assert "hunter2" not in sanitise("password=hunter2")
    assert "@" not in sanitise("mail me at person@example.com")


def test_corpus_loads_with_labels_and_fact_edges():
    documents = load_markdown_corpus(CORPUS)
    assert len(documents) == 72
    assert {d.label for d in documents} >= {"ai", "finance", "computer-science"}
    retriever = GraphRetriever(documents, SearchConfig(rounds=1))
    assert retriever.graph_stats["fact_pairs_total"] > 20
    # Held-out protocol: graph links and judged links are disjoint halves.
    assert retriever.graph_stats["fact_pairs_in_graph"] > 0
    assert retriever.graph_stats["fact_pairs_held_out"] > 0


def test_search_beats_or_matches_bm25_baseline():
    documents = load_markdown_corpus(CORPUS)
    retriever = GraphRetriever(documents, SearchConfig(rounds=12))
    result = retriever.search(log=lambda *_: None)
    model = result["model"]
    assert model["test"]["queries"] > 0
    assert model["test"]["Hit5"] >= model["baselines_test"]["bm25"]["Hit5"] - 0.05
    assert len(result["history"]) == model["rounds_run"]


def test_query_returns_ranked_documents():
    documents = load_markdown_corpus(CORPUS)
    retriever = GraphRetriever(documents, SearchConfig(rounds=3))
    model = retriever.search(log=lambda *_: None)["model"]
    hits = retriever.query("how does graph propagation help retrieval", model, top_k=5)
    assert len(hits) == 5
    assert all("doc_id" in h and "score" in h for h in hits)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_metrics_are_bounded():
    scores = np.random.RandomState(0).rand(10, 10).astype(np.float32)
    relevance = np.eye(10, dtype=bool)
    metrics = retrieval_metrics(scores, np.arange(10), relevance)
    for key in ("Hit5", "Hit10", "P5", "MRR"):
        assert 0.0 <= metrics[key] <= 1.0


def test_chinese_tokenise_bigrams():
    from pgnr.pipeline import tokenise
    toks = tokenise("图神经网络训练")
    assert "图神" in toks and "神经" in toks and "训练" in toks
    assert "图神经" in toks
    assert tokenise("hello world") == ["hello", "world"]
