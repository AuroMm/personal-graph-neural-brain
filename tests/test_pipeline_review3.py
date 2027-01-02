"""Review-3 (hydrogen) regression tests: pipeline / reports / cli."""

import json

import numpy as np
import pytest

from pgnr import reports
from pgnr.cli import main
from pgnr.corpus import Document
from pgnr.pipeline import (GraphRetriever, SearchConfig, rank_normalise,
                           retrieval_metrics, write_run_outputs)


def _doc(doc_id, label, title, text, mtime=0.0):
    return Document(doc_id=doc_id, label=label, title=title,
                    headings=(title,), text=text, mtime=mtime)


def _ring_docs(n=10):
    return [_doc(f"doc-{i}.md", "x" if i % 2 else "y", f"Topic {i} graph",
                 (f"graph retrieval alpha beta gamma delta topic{i} shared "
                  f"concept entity relation. See doc-{(i + 1) % n} and "
                  f"doc-{(i + 2) % n} for related material. " * 3))
            for i in range(n)]


# I.1 entity merges + online query must not dimension-mismatch
def test_entity_merges_query_features():
    r = GraphRetriever(_ring_docs(8), SearchConfig(
        rounds=0, gnn_epochs=5,
        entity_merges={"doc-0": "doc-1", "doc-2": "doc-1"}))
    assert len(r.entity_names) < len(r.entity_idx)
    model = r.search(log=lambda *a: None)["model"]
    hits = r.query("graph alpha retrieval", model, top_k=3)
    assert len(hits) == 3
    assert "same_cat" not in r.base_scores  # II.1 no label leakage feature
    _, feats = r.query_features("graph alpha", model)
    assert set(feats) == set(r.build_features(
        r.base_scores, r.query_emb, model["spec"], mask_self=True)[0])


# I.4 Chinese / short stems form fact pairs; generic words do not
def test_chinese_and_short_stem_fact_pairs():
    docs = [
        _doc("个人偏好.md", "root", "个人偏好",
             "喜欢简洁回答。参见 [[项目A]] 和 plan.md 以及 旅行计划。"),
        _doc("项目A.md", "root", "项目A", "项目甲的检索图谱，关联 个人偏好。"),
        _doc("plan.md", "root", "plan", "weekly plan model guide notes"),
        _doc("旅行计划.md", "root", "旅行计划", "旅行安排，参考 [[个人偏好]]。"),
        _doc("notes.md", "root", "notes", "model guide notes plan prose only"),
    ]
    r = GraphRetriever(docs, SearchConfig(rounds=0, gnn_epochs=5))
    pairs = set(r.fact_pairs)
    assert (0, 1) in pairs and (0, 2) in pairs and (0, 3) in pairs
    assert all(4 not in pair for pair in pairs)  # generic prose != link
    assert r.search(log=lambda *a: None)["model"]["test"]["queries"] > 0


# I.3 empty / tiny corpora
def test_empty_and_tiny_corpus():
    with pytest.raises(ValueError, match="at least 1 document"):
        GraphRetriever([], SearchConfig())
    for n in (1, 2, 3):
        r = GraphRetriever(_ring_docs(3)[:n],
                           SearchConfig(rounds=0, gnn_enabled=False))
        scores, _ = r.query_features(
            "graph", {"spec": {"preset": 2}, "weights": {"bm25": 1.0}})
        assert scores.shape == (n,)
    assert retrieval_metrics(np.zeros((0, 0)), np.array([], dtype=int),
                             np.zeros((0, 0), dtype=bool))["queries"] == 0
    # Single-letter documents: empty vocabulary must not crash the fit.
    r = GraphRetriever([_doc("a.md", "root", "a", "a"),
                        _doc("b.md", "root", "b", "b")],
                       SearchConfig(rounds=0, gnn_enabled=False))
    assert r.nd == 2


# III.1 rank_normalise ties / non-positive semantics preserved
def test_rank_normalise_ties():
    out = rank_normalise(np.array([[3.0, 3.0, 1.0, 0.0, -1.0]]))
    assert out[0, 0] == out[0, 1] > out[0, 2] > 0
    assert out[0, 3] == 0 and out[0, 4] == 0


# II.3 time decay once, negative weights not shrunk for stale docs
def test_time_decay_applied_once_positive_only():
    now = 1_800_000_000.0
    docs = _ring_docs(6)
    docs = [Document(d.doc_id, d.label, d.title, d.headings, d.text,
                     mtime=now - i * 180 * 86400)
            for i, d in enumerate(docs)]
    r = GraphRetriever(docs, SearchConfig(rounds=0, gnn_enabled=False,
                                          time_half_life_days=180))
    feats = {"bm25": np.ones((1, 6), dtype=np.float32)}
    combined = r._combine(feats, {"bm25": 2.0})[0]
    assert combined[0] == pytest.approx(2.0)
    assert combined[1] == pytest.approx(1.0, abs=0.01)  # halved once
    negative = r._combine(feats, {"bm25": -2.0})[0]
    assert np.allclose(negative, -2.0)  # penalty not shrunk by decay


# I.6 gnn_dominant clamp refits others; weight stays highest
def test_gnn_dominant_refit():
    r = GraphRetriever(_ring_docs(10),
                       SearchConfig(rounds=1, gnn_epochs=5))
    model = r.search(log=lambda *a: None)["model"]
    w = model["weights"]
    assert w["gnn"] >= max(v for k, v in w.items() if k != "gnn")
    assert model["config"]["gnn_hidden_dim"] == 128  # I.5 config snapshot


# I.5/V.4 write outputs: npz weights + atomic json with numpy values
def test_write_run_outputs_persists_gnn_weights(tmp_path):
    r = GraphRetriever(_ring_docs(8), SearchConfig(rounds=0, gnn_epochs=5))
    result = r.search(log=lambda *a: None)
    result["model"]["numpy_value"] = np.float32(1.5)
    paths = write_run_outputs(result, tmp_path)
    model = json.loads(paths["model"].read_text(encoding="utf-8"))
    assert model["gnn_weights_path"] == "gnn_weights.npz"
    assert (tmp_path / "gnn_weights.npz").exists()
    # Loading weights into a fresh retriever does not retrain.
    with np.load(tmp_path / "gnn_weights.npz") as data:
        params = {k: data[k] for k in data.files}
    r2 = GraphRetriever(_ring_docs(8),
                        SearchConfig(rounds=0, protocol="transductive"),
                        gnn_params=params, train_gnn=False)
    assert np.allclose(r2.gnn.params["W_in"], params["W_in"])


# VI.2 gnn_expand_query top_k guards
def test_gnn_expand_top_k():
    r = GraphRetriever(_ring_docs(8), SearchConfig(rounds=0, gnn_epochs=5))
    assert r.gnn_expand_query("graph", top_k=0)["documents"] == []
    assert r.gnn_expand_query("graph", top_k=-3)["documents"] == []
    out = r.gnn_expand_query("graph", top_k=2)
    assert len(out["documents"]) == 2
    if out["entities"]:
        assert "entity" in out["entities"][0]


# reports: I.9/I.10/I.11/V.1 with a stub brain
class _StubBrain:
    def __init__(self):
        self.documents = [_doc("inbox/a.md", "inbox", "A", "alpha beta"),
                          _doc("inbox/b.md", "inbox", "B", "gamma delta"),
                          _doc("daily/c.md", "daily", "C", "epsilon zeta")]
        self.state = {
            "facts": [
                {"id": "1", "text": "prefers tea | coffee\n<script>",
                 "kind": "preference", "confidence": 0.9, "evidence": 2,
                 "source": "explicit", "created_at": None},
                {"id": "2", "text": "old duplicate fact", "kind": "fact",
                 "confidence": 0.8, "evidence": 1, "source": "explicit",
                 "created_at": "2020-01-01T00:00:00+00:00",
                 "superseded_by": "1"},
                {"id": "3", "text": "old duplicate fact!", "kind": "fact",
                 "confidence": 0.8, "evidence": 1, "source": "explicit",
                 "created_at": "2020-01-02T00:00:00+00:00"},
            ],
            "feedback": [{"ts": "2020-01-01T00:00:00+00:00"}],
            "interactions": 99, "topic_counts": {}, "audit_log": [],
            "category_affinity": {"inbox": -0.5, "daily": 0.5},
            "doc_affinity": {}, "created_at": "2020-01-01T00:00:00+00:00",
        }
        self.dedupe_report = {"exact_duplicates_removed": 0,
                              "near_duplicates_removed": 0}

    def profile(self):
        return {"top_concepts": [], "open_loops": [],
                "corpus": {"graph_nodes": 3, "graph_edges": 2},
                "maturity": self._maturity()}

    def audit(self):
        return {"possible_conflicts": [],
                "duplicates": [["old duplicate fact",
                                "old duplicate fact!"]]}

    def _maturity(self):
        return {"score": 10.0, "stage": "just met", "next_steps": []}


def test_scan_superseded_duplicate_not_conflict_and_escaped():
    report = reports.scan(_StubBrain())
    assert report["conflicting_decisions"] == []  # I.9
    assert "<script>" not in report["markdown"]  # V.1
    assert "tea \\| coffee" in report["markdown"]


def test_owner_model_no_project_category_no_fake_taboo():
    report = reports.owner_model(_StubBrain())
    assert not any("inbox" in i["text"] and i["inferred"]
                   for i in report["sections"]["projects"])  # I.10
    assert any("未识别到明确项目目录" in i["text"]
               for i in report["sections"]["background"])
    assert not any("inbox" in i["text"]
                   for i in report["sections"]["constraints"])
    assert any("检索降权" in i["text"] and "inbox" in i["text"]
               for i in report["sections"]["preferences"])


def test_growth_unknown_time_and_days_validation():
    brain = _StubBrain()
    report = reports.growth(brain, days=30)
    assert report["facts_unknown_time"] == 1  # I.11 not counted as new
    assert report["new_facts"] == 0
    assert report["interactions_before_window"] is None
    assert report["feedback_before_window"] == 1
    with pytest.raises(ValueError):
        reports.growth(brain, days=0)
    with pytest.raises(ValueError):
        reports.growth(brain, days=-5)
    # ISO offset parsing is timezone-exact.
    assert reports._parse_ts("2020-01-01T08:00:00+08:00") == \
        reports._parse_ts("2020-01-01T00:00:00+00:00")


# cli: I.7 doctor without config, I.8 install single JSON, VI.1 guards
def test_cli_doctor_without_config(tmp_path, capsys):
    rc = main(["brain", "doctor", "--state", str(tmp_path / "state")])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["missing_config"] is True


def test_cli_install_target_and_mcp_path_single_json(tmp_path, capsys):
    target = tmp_path / "skill"
    mcp = tmp_path / "mcp.json"
    rc = main(["install", "--target", str(target),
               "--mcp-config-path", str(mcp),
               "--state", str(tmp_path / "state")])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)  # one JSON object only
    assert "skill" in parsed and "mcp" in parsed


def test_cli_validation_guards(tmp_path, capsys):
    state = str(tmp_path / "state")
    assert main(["brain", "growth", "--days", "-5",
                 "--state", state]) == 2
    capsys.readouterr()
    assert main(["brain", "query", "--query", "x", "--top-k", "0",
                 "--state", state]) == 2
    capsys.readouterr()
    assert main(["serve", "--host", "0.0.0.0"]) == 2
    capsys.readouterr()
    assert main(["query", "--corpus", str(tmp_path),
                 "--model", str(tmp_path / "missing.json"),
                 "--query", "x"]) == 2
    capsys.readouterr()


def test_embedding_dim_over_128_and_padded_query_rows():
    """Full-corpus bug: query (n,132) vs doc_emb (2025,128).

    embedding_dim > 128 must keep every space aligned, and a caller
    handing build_features GNN-space rows (text+motif) must not crash.
    """
    import numpy as np
    docs = [_doc(f"d{i}.md", f"c{i % 3}", f"T{i} graph",
                 "\n\n".join(
                     " ".join(f"word{i}_{k}_{j} term{j} concept{j % 40}"
                              for j in range(40))
                     + f" graph neural memory retrieval shared. See d{(i + 1) % 12}.md and d{(i + 2) % 12}.md."
                     for k in range(20)))
            for i in range(12)]
    r = GraphRetriever(docs, SearchConfig(embedding_dim=160, rounds=1,
                                          gnn_epochs=5))
    assert r.doc_emb.shape[1] > 128
    assert r.query_emb.shape[1] == r.doc_emb.shape[1]
    assert r.gnn_node_features.shape[1] == r.doc_emb.shape[1] + 4
    padded = r._gnn_query_input(r.query_emb)
    assert padded.shape[1] == r.gnn.d_in
    assert r._gnn_query_input(padded).shape[1] == r.gnn.d_in  # no double pad
    feats, _ = r.build_features(r.base_scores, padded, {"preset": 2},
                                mask_self=True)
    assert feats["gnn"].shape == (12, 12)
    model = r.search(log=lambda *a: None)["model"]
    assert r.query("graph memory topic3", model, top_k=3)
