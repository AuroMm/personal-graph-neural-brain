"""Smarter layer: extraction, dedupe, changes, graph export, deep discovery."""

import json
import tempfile
from pathlib import Path

from pgnr import PersonalBrain, discover
from pgnr.intelligence import extract_explicit

PERSONA = Path(__file__).resolve().parents[1] / "examples" / "persona"


def test_extract_explicit_chinese_and_english():
    found = extract_explicit("以后回答简短一点，我喜欢证据先行，不要长篇大论。My goal is to launch in June.")
    kinds = {f["kind"] for f in found}
    assert "style" in kinds and "preference" in kinds and "constraint" in kinds
    assert all(f["source"] == "extracted" for f in found)


def test_learn_from_message_stores_with_provenance():
    with tempfile.TemporaryDirectory() as tmp:
        brain = PersonalBrain([PERSONA], Path(tmp) / "state")
        stored = brain.learn_from_message("记住：不要在没有证据时下结论，我偏好短句。")
        assert stored
        facts = [f for group in brain.profile()["explicit_memory"].values() for f in group]
        assert any(f["source"] == "extracted" for f in facts)
        assert brain.state["audit_log"]


def test_dedupe_and_changes_and_export():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "notes"
        root.mkdir()
        text = "# Pricing\nSimple pricing for retailers, evidence first, retention before ads.\n"
        (root / "a.md").write_text(text)
        (root / "b.md").write_text(text)  # exact duplicate
        (root / "c.md").write_text("# Launch\nBeta, pricing experiments, release. TODO: follow up with beta users.\n")
        (root / "d.md").write_text("# Decision\nDecided: flat monthly pricing. Related: a.\n")
        brain = PersonalBrain([root], Path(tmp) / "state")
        assert brain.dedupe_report["exact_duplicates_removed"] == 1
        assert brain.profile()["open_loops"]
        assert brain.profile()["recorded_decisions"]
        (root / "e.md").write_text("# New\nA brand new note about onboarding.\n")
        changes = brain.check_changes()
        assert any(p.endswith("e.md") for p in changes["added"])
        out = brain.export_graph(Path(tmp) / "graph.html")
        assert out.exists() and "Personal Graph Neural Brain" in out.read_text()


def test_deep_discovery_recommends():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "notes").mkdir()
        (root / "notes" / "x.md").write_text("# Pricing Strategy\nSimple pricing.\n")
        found = discover([root], deep=True)
        assert found["recommendation"]
        assert found["estimated_train_seconds"] > 0
        assert found["candidates"][0]["deep"]["top_headings"]


def test_http_api_round_trip():
    import json as _json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from pgnr import PersonalBrain as _PB
    from pgnr.http_server import BrainHandler
    with tempfile.TemporaryDirectory() as tmp:
        BrainHandler.brain = _PB([PERSONA], Path(tmp) / "state")
        BrainHandler.allow_anon = True  # loopback anon opt-in (new auth)
        server = ThreadingHTTPServer(("127.0.0.1", 0), BrainHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
                assert _json.loads(r.read())["ok"]
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/query",
                data=_json.dumps({"query": "pricing strategy"}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                assert _json.loads(r.read())["hits"]
        finally:
            server.shutdown()


def test_github_learning_conditions_and_scoring():
    from pgnr.github_learning import (audit_repo, ingest_repo_note,
                                      plan_learning, score_repo,
                                      search_github, should_learn)
    trigger = should_learn({"maturity": {"score": 25}, "interactions": 0})
    assert trigger["learn"] and trigger["reasons"]
    plan = plan_learning({"maturity": {"score": 25}, "interactions": 0}, rounds=3)
    assert len(plan["track_rotation"]) == 3
    good = {"full_name": "acme/agent", "stargazers_count": 30000,
            "license": {"spdx_id": "MIT"}, "pushed_at": "2027-01-01T00:00:00Z",
            "description": "agent framework", "topics": ["agent"]}
    assert score_repo(good)["adopt"]
    assert audit_repo(good)["verdict"] == "adopt"
    bad = {**good, "archived": True, "license": None}
    assert audit_repo(bad)["verdict"] != "adopt"
    offline = search_github("agent-memory", fetcher=lambda u: (_ for _ in ()).throw(OSError("offline")))
    assert offline["online"] is False
    assert all(r["score"] is None for r in offline["results"])
    with tempfile.TemporaryDirectory() as tmp:
        def _fetcher(u):
            if "api.github.com" in u:
                return json.dumps({"full_name": "acme/agent",
                                   "stargazers_count": 30000,
                                   "license": {"spdx_id": "MIT"},
                                   "pushed_at": "2027-01-01T00:00:00Z",
                                   "description": "agent framework",
                                   "topics": ["agent"]}).encode()
            return b"# Agent\nMemory and tools.\n"
        note = ingest_repo_note("acme/agent", tmp, fetcher=_fetcher)
        assert note.exists() and "Source:" in note.read_text()


def test_token_cache_and_interview():
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp) / "state"
        brain = PersonalBrain([PERSONA], state)
        assert brain.retriever.cache_stats["misses"] > 0
        brain2 = PersonalBrain([PERSONA], state)
        assert brain2.retriever.cache_stats["hits"] > 0
        questions = brain2.interview_questions()
        assert len(questions) == 5
        stored = brain2.record_interview(
            {"preference": "简短、证据先行", "goal": "六月上线"})
        assert len(stored) == 2
        assert brain2.interview_questions()[0]["answered"]
