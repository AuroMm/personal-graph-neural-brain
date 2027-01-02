"""Quality-round features: hub penalty, time decay, explainable paths,
context gating, forget verification."""

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pgnr.corpus import Document
from pgnr.personal import PersonalBrain
from pgnr.pipeline import GraphRetriever, SearchConfig


def _docs(n=12, mtimes=None):
    docs = []
    for i in range(n):
        docs.append(Document(
            doc_id=f"doc-{i}", label="notes" if i % 2 else "skills",
            title=f"Topic {i} graph retrieval",
            headings=(f"Topic {i}",),
            text=(f"graph retrieval propagation entity relation topic{i} "
                  f"shared concept alpha beta. See doc-{(i + 1) % n} "
                  f"and doc-{(i + 2) % n} for related material. " * 3),
            mtime=(mtimes[i] if mtimes else 0.0)))
    return docs


def test_hub_penalty_discounts_high_degree_nodes():
    docs = _docs()
    plain = GraphRetriever(docs, SearchConfig(hub_penalty_enabled=False))
    penalised = GraphRetriever(docs, SearchConfig(hub_penalty_enabled=True))
    adj_plain = plain.adjacency(None).toarray()
    adj_pen = penalised.adjacency(None).toarray()
    degree = np.asarray(plain.adjacency(None).sum(axis=0)).ravel()
    # Row sums stay normalised; mass into the biggest hub shrinks.
    assert np.allclose(adj_pen.sum(axis=1)[adj_pen.sum(axis=1) > 0], 1.0, atol=1e-5)
    hub = int(np.argmax(degree))
    assert adj_pen[:, hub].sum() < adj_plain[:, hub].sum()


def test_time_decay_factors():
    now = time.time()
    docs = _docs(mtimes=[now, now - 180 * 86400, now - 360 * 86400]
                 + [0.0] * 9)
    retriever = GraphRetriever(docs, SearchConfig(time_half_life_days=180))
    factors = retriever.time_decay_factors()
    assert abs(factors[0] - 1.0) < 1e-9
    assert abs(factors[1] - 0.5) < 0.01
    assert abs(factors[2] - 0.25) < 0.01
    assert factors[3] == 1.0  # no mtime: no decay
    off = GraphRetriever(docs, SearchConfig(time_decay_enabled=False))
    assert np.all(off.time_decay_factors() == 1.0)


def _brain(tmp):
    src = Path(tmp) / "notes"
    src.mkdir()
    for i in range(8):
        (src / f"note-{i}.md").write_text(
            f"# Graph retrieval note {i}\n\nGraph propagation over entities "
            f"and relations improves retrieval of related material. "
            f"See note-{(i + 1) % 8} for the next part of this topic. "
            f"Personalisation feedback affinity topic{i}.\n",
            encoding="utf-8")
    return PersonalBrain([str(src)], str(Path(tmp) / "state"))


def test_rank_results_carry_explainable_path():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(tmp)
        hits = brain.rank("graph propagation retrieval", top_k=3)
        assert hits
        for hit in hits:
            path = hit["path"]
            assert "hops" in path and "via" in path and path["via"]
            assert path["category"] == hit["label"]
            assert "not a causal trace" in path["note"]


def test_context_pack_gating_and_budget_alias():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(tmp)
        gated = brain.context_pack("graph retrieval", min_score=1e9)
        assert "empty pack" in gated and "min_score" in gated
        gated2 = brain.context_pack("graph retrieval", min_confidence=0.999)
        assert "empty pack" in gated2
        normal = brain.context_pack("graph retrieval", max_tokens=400)
        assert "Most relevant material" in normal
        assert "Path:" in normal


def test_forget_verify_reports_residuals():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(tmp)
        brain.remember("prefers graph retrieval summaries", kind="preference")
        brain.learn("graph retrieval", used=[brain.documents[0].doc_id])
        result = brain.forget("graph retrieval summaries", verify=True)
        assert result["forgot_facts"]
        verify = result["verify"]
        assert verify["facts"] == 0
        assert verify["cache_bytes"]["documents.pkl"] == 0
        assert "learned_residual_total" in verify
        assert "corpus_documents_matching" in verify


def test_ablation_script_runs_on_synthetic_corpus():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import ablation
    root = Path(__file__).resolve().parents[1]
    report = ablation.run(root / "examples" / "corpus", rounds=3, seed=20270101)
    assert set(report["systems"]) == {
        "BM25-only", "vector-only", "hybrid, no graph",
        "full PGNR (graph + learned weights)"}
    for metrics in report["systems"].values():
        assert 0.0 <= metrics["Hit5"] <= 1.0
        assert metrics["queries"] == report["test_queries"] > 0
