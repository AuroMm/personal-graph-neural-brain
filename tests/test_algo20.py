"""Algo-20: multi-channel fact edges, Chinese person/org extraction,
optional semantic embedding + cross-encoder rerank layers.

Semantic embedding measurement (real run, 2027-01-02, this repo's
venv-ml, sentence-transformers 6.3.0, all-MiniLM-L6-v2 local cache):
dim 384, 6 texts encoded in 0.59s; cosine(graph retrieval, personal
knowledge graph)=0.5115 vs (graph retrieval, cooking pasta
recipe)=-0.0312; Chinese pair （图神经网络检索， 个人知识图谱）=0.5731.
Cross-encoder measured the same day (ms-marco-MiniLM-L-6-v2, local
dir): 4 pairs in 0.47s; scores relevant vs irrelevant
-2.3943 vs -11.1776 (pasta query) and -4.9565 vs -11.2342 (graph
query).  The gated tests below re-run both measurements when
PGNR_ST_MODEL / PGNR_CE_MODEL point at a local model directory;
without them the layers are covered by injected mocks and no
download is attempted.
"""

import os

import numpy as np
import pytest

from pgnr.corpus import (Document, extract_zh_entities, extract_zh_orgs,
                         extract_zh_persons, parse_aliases)
from pgnr.pipeline import (GraphRetriever, SearchConfig,
                           semantic_backend_status)


def _doc(i, title, text, aliases=()):
    return Document(doc_id=f"d{i}.md", label="x", title=title,
                    headings=(title,), text=text, aliases=aliases)


def _corpus():
    return [
        _doc(0, "图神经网络检索",
             "李靖教授在清华大学研究图神经网络。参见 [[d1]]，"
             "详见《反洗钱合规审查》。核心方法见 检索图谱笔记。"
             "graph retrieval alpha beta gamma."),
        _doc(1, "个人知识图谱",
             "王小明博士与李靖教授合作，清华大学团队参与。"
             "参考 个人偏好记录。knowledge graph alpha beta delta.",
             aliases=("检索图谱笔记",)),
        _doc(2, "反洗钱合规审查",
             "赵长鹏表示合规优先。深圳微科星链科技有限公司发布方案。"
             "compliance alpha gamma delta.",
             aliases=("个人偏好记录",)),
        _doc(3, "旅行计划",
             "去北京旅行，参观清华大学。李靖教授推荐路线。"
             "travel beta gamma delta epsilon."),
        _doc(4, "烹饪笔记",
             "做意大利面，番茄酱。cooking pasta tomato basil recipe."),
        _doc(5, "深圳团队周报",
             "深圳微科星链科技有限公司周报，王小明博士汇报，"
             "赵长鹏参加。team weekly alpha beta."),
    ]


def _retriever(docs=None, **kwargs):
    config = kwargs.pop("config", SearchConfig(rounds=0,
                                                gnn_enabled=False))
    return GraphRetriever(docs or _corpus(), config, **kwargs)


# ---------------------------------------------------------- fact edges
def test_fact_edge_channels_title_alias_citation():
    r = _retriever()
    assert (0, 1) in r.fact_pairs and (0, 2) in r.fact_pairs
    assert (1, 2) in r.fact_pairs
    assert "wikilink" in r.fact_provenance[(0, 1)]
    assert "alias_mention" in r.fact_provenance[(0, 1)]
    assert "citation" in r.fact_provenance[(0, 2)]
    assert "title_mention" in r.fact_provenance[(0, 2)]
    assert "alias_mention" in r.fact_provenance[(1, 2)]
    assert r.graph_stats["fact_channels"]["citation"] >= 2
    # Co-occurrence-only pair (shared org+person, no explicit
    # reference) must NOT be a judged fact edge.
    assert (2, 5) not in r.fact_pairs
    assert r.graph_stats["cooccurrence_pairs"] >= 1


def test_fact_density_and_sparse_degradation():
    docs = [_doc(i, f"主题{i}笔记", f"独立内容{i} alpha{i} beta{i} gamma{i} "
                                   f"delta{i} epsilon{i} zeta{i}.")
            for i in range(6)]
    r = _retriever(docs)
    density = r.fact_edge_density()
    assert density["status"] in ("empty", "sparse")
    assert density["isolated_docs"] >= 4
    assert r.fact_degraded is not None
    assert r.fact_degraded["similar_top_k"] >= 5
    assert r.graph_stats["fact_degraded"] == r.fact_degraded
    # Dense corpus: no degradation.
    dense = _retriever()
    assert dense.fact_density["status"] == "ok"
    assert dense.fact_degraded is None


def test_suggest_fact_edges_with_reasons():
    r = _retriever()
    suggestions = r.suggest_fact_edges(top_k=5)
    assert suggestions
    pairs = {(s["a"], s["b"]) for s in suggestions}
    assert not pairs & set(r.fact_pairs)  # never suggest known links
    top = suggestions[0]
    assert top["reasons"] and top["doc_a"] and top["title_a"]
    assert (2, 5) in pairs  # shared org + person, not yet linked
    hit = next(s for s in suggestions if (s["a"], s["b"]) == (2, 5))
    assert "赵长鹏" in hit["shared_persons"]
    assert r.suggest_fact_edges(top_k=0) == []


def test_citation_cues_english_and_book_marks():
    docs = [
        _doc(0, "Alpha Notes", "see Beta Report for details. "
                               "alpha beta gamma delta epsilon."),
        _doc(1, "Beta Report", "beta gamma delta epsilon zeta eta."),
        _doc(2, "Gamma Memo", "cf. Alpha Notes. gamma delta epsilon."),
        _doc(3, "Delta Page", "delta epsilon zeta eta theta iota."),
    ]
    r = _retriever(docs)
    assert "citation" in r.fact_provenance[(0, 1)]
    assert "citation" in r.fact_provenance[(0, 2)]


# ------------------------------------------------- Chinese extraction
def test_zh_person_extraction_anchored_rules():
    persons = extract_zh_persons(
        "李靖教授表示，王小明博士提出方案，作者：赵长鹏。"
        "张伟说项目由刘洋负责，欧阳娜娜老师参加会议。联系人：陈小华。")
    assert {"李靖", "王小明", "赵长鹏", "张伟", "刘洋", "欧阳娜娜",
            "陈小华"} <= persons
    # Ordinary words with surname characters are not people.
    assert extract_zh_persons("王国和张开都是普通词，李子熟了。") == set()
    # Dictionary entries need no anchor.
    assert "靖汇" in extract_zh_persons("靖汇今天开会。",
                                        known_persons=("靖汇",))


def test_zh_org_extraction_suffix_rules():
    orgs = extract_zh_orgs(
        "他在清华大学就读，后加入中国建设银行。"
        "深圳微科星链科技有限公司与图灵研究院合作，"
        "深圳市反洗钱研究院有限公司发布报告，波场基金会成立。")
    assert {"清华大学", "中国建设银行", "深圳微科星链科技有限公司",
            "图灵研究院", "深圳市反洗钱研究院有限公司",
            "波场基金会"} <= orgs
    assert extract_zh_entities("李靖教授在清华大学。") == {
        "persons": {"李靖"}, "orgs": {"清华大学"}}


def test_zh_persons_and_orgs_become_nodes():
    r = _retriever()
    assert {"李靖", "王小明", "赵长鹏"} <= set(r.person_names)
    assert {"清华大学", "深圳微科星链科技有限公司"} <= set(r.org_names)
    assert set(r.org_names) <= set(r.entity_names)
    assert r.graph_stats["orgs"] == len(r.org_names)
    # Query mentioning an org hits its entity column.
    rows = r._query_entity_rows(["清华大学的研究"])
    col = r.entity_names.index("清华大学")
    assert rows[0, col] == 1.0
    # Full query path still works with org entities present.
    model = r.search(log=lambda *a: None)["model"]
    hits = r.query("清华大学 图神经网络", model, top_k=3)
    assert len(hits) == 3


def test_parse_aliases_frontmatter_forms():
    assert parse_aliases("---\naliases: [图谱笔记, 检索图]\n---\n正文") == \
        ("图谱笔记", "检索图")
    assert parse_aliases("---\naliases:\n  - 甲笔记\n  - 乙笔记\n---\nx") == \
        ("甲笔记", "乙笔记")
    assert parse_aliases("正文 aliases: [甲]") == ()
    assert parse_aliases("# 标题\n正文") == ()


# ------------------------------------------------- semantic backends
def test_semantic_backend_status_probe():
    status = semantic_backend_status()
    assert "sentence_transformers" in status
    assert "cross_encoder" in status


def test_injected_embedder_backend():
    def fake_embed(texts):
        rng = np.random.RandomState(7)
        return rng.rand(len(texts), 16) * 10  # unnormalised on purpose

    r = _retriever(embedder=fake_embed)
    assert r.embedding_info == {"backend": "injected", "dim": 16}
    assert r.doc_emb.shape == (6, 16)
    norms = np.linalg.norm(r.doc_emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)  # normalised for us
    model = r.search(log=lambda *a: None)["model"]
    assert len(r.query("graph", model, top_k=2)) == 2


def test_injected_embedder_shape_checked():
    with pytest.raises(ValueError, match="embedder returned shape"):
        _retriever(embedder=lambda texts: np.zeros((1, 4)))


def test_cross_encoder_rerank_layer_mock():
    def scorer(pairs):
        return [10.0 if "意大利面" in text else 0.0
                for _query, text in pairs]

    r = _retriever(
        config=SearchConfig(rounds=0, gnn_enabled=False,
                            cross_encoder_weight=1.0,
                            cross_encoder_top_n=6),
        cross_encoder_scorer=scorer)
    model = r.search(log=lambda *a: None)["model"]
    hits = r.query("意大利面怎么做", model, top_k=3)
    assert hits[0]["doc_id"] == "d4.md"  # CE promoted the cooking doc
    assert hits[0]["cross_encoder_score"] == 10.0
    assert "base_score" in hits[0]
    # Without the layer, no CE fields leak into results.
    plain = _retriever()
    plain_model = plain.search(log=lambda *a: None)["model"]
    plain_hits = plain.query("意大利面怎么做", plain_model, top_k=2)
    assert all("cross_encoder_score" not in h for h in plain_hits)


def test_cross_encoder_scorer_shape_checked():
    r = _retriever(cross_encoder_scorer=lambda pairs: [1.0])
    with pytest.raises(ValueError, match="cross-encoder returned"):
        r.rerank_cross_encoder("q", [0, 1], np.zeros(6))


@pytest.mark.skipif(not os.environ.get("PGNR_ST_MODEL"),
                    reason="set PGNR_ST_MODEL to a local ST model dir")
def test_sentence_transformers_real_measurement():
    r = _retriever(config=SearchConfig(
        rounds=0, gnn_enabled=False,
        embedding_backend="sentence-transformers",
        embedding_model=os.environ["PGNR_ST_MODEL"]))
    assert r.embedding_info["backend"] == "sentence-transformers"
    assert r.doc_emb.shape[0] == 6 and r.doc_emb.shape[1] >= 128
    emb = r._embed(["graph retrieval", "personal knowledge graph",
                    "cooking pasta recipe"])
    assert float(emb[0] @ emb[1]) > float(emb[0] @ emb[2]) + 0.2


@pytest.mark.skipif(not os.environ.get("PGNR_CE_MODEL"),
                    reason="set PGNR_CE_MODEL to a local CE model dir")
def test_cross_encoder_real_measurement():
    r = _retriever(config=SearchConfig(
        rounds=0, gnn_enabled=False, cross_encoder_enabled=True,
        cross_encoder_model=os.environ["PGNR_CE_MODEL"],
        cross_encoder_weight=1.0, cross_encoder_top_n=6))
    model = r.search(log=lambda *a: None)["model"]
    hits = r.query("how to cook pasta", model, top_k=3)
    assert hits and "cross_encoder_score" in hits[0]
