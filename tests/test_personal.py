"""Personal-brain tests: learning loop, explicit memory, forgetting, MCP."""

import json
import tempfile
from pathlib import Path

from pgnr import PersonalBrain
from pgnr.mcp_server import handle

PERSONA = Path(__file__).resolve().parents[1] / "examples" / "persona"


def _brain(tmp: str) -> PersonalBrain:
    return PersonalBrain([PERSONA], Path(tmp) / "state")


def test_feedback_moves_ranking_toward_used_material():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(tmp)
        query = "what should we charge retailers and how do we keep them"
        used_id = next(d.doc_id for d in brain.documents
                       if d.doc_id.endswith("persona/projects/pricing-strategy.md"))
        rejected_id = next(d.doc_id for d in brain.documents
                           if d.doc_id.endswith("persona/learning/spanish-practice.md"))
        before = {h["doc_id"]: h["score"] for h in brain.rank(query, top_k=18)}
        for _ in range(6):
            brain.learn(query, used=[used_id], rejected=[rejected_id])
        after_hits = brain.rank(query, top_k=18)
        after = {h["doc_id"]: h["score"] for h in after_hits}
        assert after[used_id] > before[used_id]
        boost = {h["doc_id"]: h["personal_boost"] for h in after_hits}
        assert boost[used_id] > 0
        assert brain.state["interactions"] == 6


def test_explicit_memory_profile_and_forget():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(tmp)
        brain.remember("prefers short, direct answers", kind="style")
        brain.remember("prefers short, direct answers", kind="style")  # strengthens
        profile = brain.profile()
        facts = profile["explicit_memory"]["style"]
        assert len(facts) == 1 and facts[0]["evidence"] == 2
        assert profile["maturity"]["score"] > 0
        result = brain.forget("short, direct")
        assert result["forgot_facts"]
        assert brain.profile()["explicit_memory"] == {}


def test_context_pack_cites_and_separates_explicit_from_inferred():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(tmp)
        brain.remember("no paid ads until retention is proven", kind="constraint")
        pack = brain.context_pack("prepare the pricing decision")
        assert "no paid ads" in pack
        assert "persona/projects/" in pack  # cited doc_ids
        assert "explicit" in pack.lower()


def test_state_persists_across_restarts():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(tmp)
        brain.remember("launch goal", kind="goal")
        used_id = next(d.doc_id for d in brain.documents
                       if d.doc_id.endswith("pricing-strategy.md"))
        brain.learn("pricing", used=[used_id])
        reopened = _brain(tmp)
        assert reopened.state["interactions"] == 1
        assert reopened.profile()["explicit_memory"]["goal"]


def test_mcp_tools_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        brain = _brain(tmp)
        listed = handle(brain, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = [t["name"] for t in listed["result"]["tools"]]
        assert "brain_context" in names and "brain_feedback" in names
        called = handle(brain, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                "params": {"name": "brain_remember",
                                           "arguments": {"text": "likes evidence first",
                                                         "kind": "style"}}})
        assert not called["result"]["isError"]
        assert "likes evidence first" in json.dumps(brain.profile())


def test_vanishing_file_does_not_crash(tmp_path=None):
    """A file deleted mid-scan must be skipped, never crash onboarding."""
    import tempfile
    from pathlib import Path
    from pgnr.personal import _read_source_file, load_personal_sources
    assert _read_source_file(Path("/nonexistent/gone.md")) == ""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "a.md").write_text("# A\n" + "real content here " * 5, encoding="utf-8")
        docs = load_personal_sources([root, root / "gone.md"])
        assert len(docs) == 1


def test_dedupe_scales_and_still_catches_near_duplicates():
    import time
    from pgnr.corpus import Document
    from pgnr.personal import _dedupe
    docs = [Document(f"d{i}", "cat", f"T{i}", (), " ".join(f"w{i}_{j}" for j in range(60)))
            for i in range(3000)]
    docs.append(Document("dup", "cat", "T0", (), docs[0].text + " extra"))
    start = time.time()
    kept, report = _dedupe(docs)
    assert time.time() - start < 10
    assert report["near_duplicates_removed"] == 1, report
    assert len(kept) == 3000


def test_document_cache_round_trip():
    import tempfile, time
    from pathlib import Path
    from pgnr.personal import PersonalBrain
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "notes"; root.mkdir()
        for i in range(6):
            (root / f"n{i}.md").write_text(f"# Note {i}\n" + f"topic{i} content " * 8, encoding="utf-8")
        state = Path(d) / "state"
        b1 = PersonalBrain([root], state)
        assert (state / "documents.pkl").exists()
        start = time.time()
        b2 = PersonalBrain([root], state)
        assert len(b2.documents) == len(b1.documents) == 6
        (root / "n0.md").write_text("# Changed\n" + "newtopic " * 8, encoding="utf-8")
        b3 = PersonalBrain([root], state)
        assert any("newtopic" in doc.text for doc in b3.documents)
