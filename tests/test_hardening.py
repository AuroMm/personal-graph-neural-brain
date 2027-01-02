"""Hardening regressions: secrets, consent, HTTP, GitHub ingest, export."""

import json
import os
import tempfile
from pathlib import Path

from pgnr import PersonalBrain
from pgnr.corpus import sanitise
from pgnr.personal import load_personal_sources

PERSONA = Path(__file__).resolve().parents[1] / "examples" / "persona"


def test_ingestion_excludes_secret_files_and_dirs():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "notes"
        (root / "secrets").mkdir(parents=True)
        (root / "good.md").write_text("# Good\n" + "useful material here " * 5)
        (root / "credentials.json").write_text('{"content": "never ingest this credential file content"}')
        (root / "token-notes.md").write_text("# Token\n" + "never ingest " * 5)
        (root / "secrets" / "inner.md").write_text("# Inner\n" + "never ingest " * 5)
        docs = load_personal_sources([root, root / "credentials.json"])
        assert len(docs) == 1 and docs[0].doc_id.endswith("good.md")
        assert all("never ingest" not in d.text for d in docs)


def test_sanitise_expanded_patterns():
    assert "ghp_" not in sanitise("x ghp_" + "A" * 30 + " y")
    assert "github_pat_" not in sanitise("x github_pat_" + "B" * 30 + " y")
    assert "AKIA" not in sanitise("key AKIA" + "C" * 16 + " end")
    assert "Bearer" not in sanitise("Authorization: Bearer abcdefghijklmnop")
    jwt = "eyJ" + "a" * 15 + "." + "b" * 15 + "." + "c" * 10
    assert jwt not in sanitise(f"token {jwt} end")
    assert "hunter2" not in sanitise("密码：hunter2 请保密")


def test_forget_empty_target_refused_and_caches_cleared():
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp) / "state"
        brain = PersonalBrain([PERSONA], state)
        brain.remember("prefers short answers", kind="style")
        for bad in ("", " ", "x"):
            try:
                brain.forget(bad)
                raise AssertionError(f"forget({bad!r}) should refuse")
            except ValueError:
                pass
        assert brain.profile()["explicit_memory"]  # nothing was wiped
        assert (state / "documents.pkl").exists()
        brain.forget("short answers")
        assert not (state / "documents.pkl").exists()
        assert not (state / "retriever.pkl").exists()


def test_corrupt_state_backed_up_and_raises():
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp) / "state"
        brain = PersonalBrain([PERSONA], state)
        brain.remember("important fact", kind="fact")
        (state / "brain_state.json").write_text("{not json", encoding="utf-8")
        try:
            PersonalBrain([PERSONA], state)
            raise AssertionError("corrupt state should raise, not silently zero")
        except RuntimeError as exc:
            assert "corrupt" in str(exc)
        assert (state / "brain_state.json.corrupt").exists()


def test_onboard_cli_requires_consent_for_explicit_source():
    from pgnr.cli import main
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp) / "state"
        rc = main(["onboard", "--source", str(PERSONA), "--state", str(state),
                   "--rounds", "0"])
        assert rc == 2
        assert not (state / "brain_state.json").exists()  # nothing ingested
        rc = main(["onboard", "--source", str(PERSONA), "--state", str(state),
                   "--rounds", "0", "--yes", "--no-seed"])
        assert rc == 0
        consent = json.loads((state / "brain_state.json").read_text())["consent"]
        assert consent and consent["sources"]
        # Brain commands now default to onboard-recorded sources.
        assert main(["brain", "profile", "--state", str(state)]) == 0


def test_http_non_loopback_requires_token_and_limits():
    from pgnr.http_server import clamp_top_k, is_loopback, serve
    assert is_loopback("127.0.0.1") and not is_loopback("localhost")  # literal only
    assert not is_loopback("0.0.0.0")
    assert clamp_top_k(9999) == 50 and clamp_top_k(0) == 1
    old = os.environ.pop("PGNR_TOKEN", None)
    try:
        try:
            serve("0.0.0.0", 0)
            raise AssertionError("non-loopback without token should refuse")
        except SystemExit:
            pass
    finally:
        if old is not None:
            os.environ["PGNR_TOKEN"] = old


def test_github_ingest_validates_and_refuses_archived():
    from pgnr.github_learning import ingest_repo_note
    with tempfile.TemporaryDirectory() as tmp:
        for bad in ("../etc/passwd", "owner", "a/b/c", "owner/.."):
            try:
                ingest_repo_note(bad, tmp, fetcher=lambda u: b"{}")
                raise AssertionError(f"{bad} should be rejected")
            except ValueError:
                pass

        def archived_fetcher(url):
            if "api.github.com" in url:
                return json.dumps({"archived": True}).encode()
            return b"# Readme\ncontent"

        try:
            ingest_repo_note("acme/old", tmp, fetcher=archived_fetcher)
            raise AssertionError("archived repo should be refused")
        except ValueError:
            pass

        def ok_fetcher(url):
            if "api.github.com" in url:
                return json.dumps({"archived": False, "full_name": "acme/agent",
                                   "stargazers_count": 30000,
                                   "license": {"spdx_id": "MIT"},
                                   "pushed_at": "2027-01-01T00:00:00Z",
                                   "description": "agent framework",
                                   "topics": ["agent"]}).encode()
            return b"# Agent\n" + b"x" * 500_000  # oversized: capped

        note = ingest_repo_note("acme/agent", tmp, fetcher=ok_fetcher)
        assert note.exists() and len(note.read_text()) <= 20_600


def test_export_graph_escapes_script_close():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "notes"
        root.mkdir()
        (root / "evil.md").write_text(
            "# </script><script>alert(1)</script>\n" + "graph material " * 8)
        (root / "b.md").write_text("# Beta\n" + "other material " * 8)
        brain = PersonalBrain([root], Path(tmp) / "state")
        out = brain.export_graph(Path(tmp) / "g.html")
        page = out.read_text(encoding="utf-8")
        assert "</script><script>alert(1)" not in page
        assert "<\\/script>" in page


def test_search_rounds_zero_and_rank_normalise():
    import numpy as np
    from pgnr import GraphRetriever, SearchConfig, load_markdown_corpus
    from pgnr.pipeline import rank_normalise, tokenise
    corpus = Path(__file__).resolve().parents[1] / "examples" / "corpus"
    retriever = GraphRetriever(load_markdown_corpus(corpus), SearchConfig(rounds=0))
    logs = []
    result = retriever.search(log=logs.append)
    assert result["model"]["rounds_run"] == 0
    assert result["model"]["test"]["queries"] > 0
    assert all("test" not in line.lower() or "rounds=0" in line for line in logs)
    ranked = rank_normalise(np.array([[5.0, 5.0, 0.0, -1.0, 1.0]]))
    assert ranked[0, 0] == ranked[0, 1]  # ties share rank
    assert ranked[0, 2] == 0 and ranked[0, 3] == 0  # zero stays zero
    assert "2027" in tokenise("股价 2027 年目标 162.5")
    assert "162.5" in tokenise("股价 2027 年目标 162.5")
