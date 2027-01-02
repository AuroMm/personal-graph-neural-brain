"""GNN-as-core-engine: dominance, feedback tuning, routing, cache signing."""

import os
import stat
import tempfile
from pathlib import Path

import numpy as np

from pgnr import GraphRetriever, PersonalBrain, SearchConfig, load_markdown_corpus
from pgnr.personal import _cache_read, _cache_write

ROOT = Path(__file__).resolve().parents[1]


def _brain(tmp: Path) -> PersonalBrain:
    src = tmp / "notes"
    src.mkdir(parents=True, exist_ok=True)
    topics = [("alpha", "graph neural propagation ranking retrieval"),
              ("beta", "options hedging portfolio risk volatility")]
    for name, words in topics:
        for i in range(6):
            (src / f"{name}-note-{i}.md").write_text(
                f"# {name.title()} Note {i}\n\n{words} discussion {i} "
                f"about {words} in depth.\n\nRelated: {name}-note-{(i + 1) % 6}\n",
                encoding="utf-8")
    skill = tmp / "skills"
    skill.mkdir(exist_ok=True)
    (skill / "graph-skill.md").write_text(
        "# Graph Skill\n\nUse graph neural propagation for retrieval "
        "ranking tasks. Related: alpha-note-0\n", encoding="utf-8")
    return PersonalBrain([str(src), str(skill)], state_dir=tmp / "state")


def test_gnn_defaults_deep_and_dominant():
    cfg = SearchConfig()
    assert cfg.gnn_layers == 3 and cfg.gnn_hidden_dim == 128
    assert cfg.gnn_dominant is True
    docs = load_markdown_corpus(ROOT / "examples" / "corpus")
    retriever = GraphRetriever(docs, SearchConfig(rounds=2, gnn_epochs=40))
    model = retriever.search(log=lambda *a: None)["model"]
    weights = model["weights"]
    assert weights["gnn"] == max(weights.values())
    assert model["gnn"]["core_engine"] is True


def test_relation_gates_normalised():
    docs = load_markdown_corpus(ROOT / "examples" / "corpus")
    retriever = GraphRetriever(docs, SearchConfig(rounds=0, gnn_epochs=20))
    gates = retriever.gnn.relation_gates()
    assert abs(sum(gates.values()) - len(gates)) < 1e-3


def test_feedback_finetunes_gnn_and_lifts_used_doc():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(Path(tmp))
        query = "graph neural propagation ranking"
        before = brain.rank(query, top_k=12)
        target = before[-1]["doc_id"]
        result = brain.learn(query, used=[target])
        assert result["gnn_finetune"]["steps"] > 0
        assert result["gnn_finetune"]["loss_after"] <= \
            result["gnn_finetune"]["loss_before"] + 1e-9
        after = [r["doc_id"] for r in brain.rank(query, top_k=12)]
        assert after.index(target) < [r["doc_id"] for r in before].index(target)


def test_skill_routing_and_query_expansion_use_gnn():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(Path(tmp))
        skills = brain.recommend_skills("graph neural retrieval ranking")
        assert skills and skills[0]["basis"] == "gnn"
        expanded = brain.retriever.gnn_expand_query("graph neural ranking")
        assert expanded["entities"] and expanded["documents"]


def test_cache_hmac_and_state_permissions():
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp) / "state"
        state.mkdir()
        cache = state / "x.pkl"
        _cache_write(state, cache, {"a": 1})
        assert _cache_read(state, cache) == {"a": 1}
        raw = bytearray(cache.read_bytes())
        raw[-1] ^= 1  # tamper: signature must reject
        cache.write_bytes(bytes(raw))
        assert _cache_read(state, cache) is None
        # Legacy unsigned pickle is never read.
        import pickle
        cache.write_bytes(pickle.dumps({"a": 2}))
        assert _cache_read(state, cache) is None
        brain = _brain(Path(tmp) / "b")
        mode = stat.S_IMODE(os.stat(brain.state_dir).st_mode)
        assert mode == 0o700


def test_cache_invalidation_on_merge_change():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(Path(tmp))
        fp_before = brain._retriever_fingerprint
        brain.state["entity_merges"] = {"graph": "neural"}
        brain.save()
        brain2 = PersonalBrain(brain.sources, state_dir=brain.state_dir)
        assert brain2._retriever_fingerprint != fp_before
        assert "graph" not in brain2.retriever.entity_names


def test_empty_brain_scan():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(Path(tmp))
        report = brain.scan()
        assert report["markdown"]
        assert brain.state["facts"] == []  # no facts yet: still scans
