"""Discovery/onboarding: the agent recognises its person's material."""

import tempfile
from pathlib import Path

from pgnr import discover, install_skill, onboard


def _fake_agent_home(root: Path) -> Path:
    workspace = root / ".openclaw" / "workspace"
    (workspace / "memory").mkdir(parents=True)
    (workspace / "skills" / "pricing").mkdir(parents=True)
    (root / "notes" / "projects").mkdir(parents=True)
    (workspace / "MEMORY.md").write_text(
        "# Memory\nOwner runs a retail product. Related: launch-notes.\n")
    (workspace / "memory" / "2027-01-01.md").write_text(
        "# Daily\nPricing decision pending. Related: launch-notes.\n")
    (workspace / "skills" / "pricing" / "SKILL.md").write_text(
        "# Pricing skill\nKeep pricing simple. Related: launch-notes.\n")
    (root / "notes" / "projects" / "launch-notes.md").write_text(
        "# Launch\nBeta then pricing experiments then release.\n")
    (workspace / ".env").write_text("SECRET_KEY=never-read-me\n")
    return root


def test_discover_finds_agent_material_and_excludes_secrets():
    with tempfile.TemporaryDirectory() as tmp:
        home = _fake_agent_home(Path(tmp))
        found = discover([home])
        assert found["total_documents"] == 4
        assert found["sensitive_files_excluded"] == 1
        paths = [c["path"] for c in found["candidates"]]
        assert any(p.endswith("workspace") for p in paths)
        assert any(p.endswith("notes") for p in paths)
        # No duplicate counting of children inside the workspace candidate.
        assert sum(c["documents"] for c in found["candidates"]) == 4


def test_onboard_ingests_trains_and_verifies():
    with tempfile.TemporaryDirectory() as tmp:
        home = _fake_agent_home(Path(tmp))
        sources = [c["path"] for c in discover([home])["candidates"]]
        report = onboard(sources, Path(tmp) / "state", train_rounds=5,
                         log=lambda *_: None)
        assert report["graph_stats"]["documents"] >= 24  # 4 owner docs + seed skills
        assert report["smoke_hits"]
        assert Path(report["config_path"]).exists()
        assert report["maturity"]["score"] > 0


def test_install_skill_writes_skill_and_mcp_config():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "skills" / "personal-graph-neural-brain"
        result = install_skill(target, sources=["~/notes"])
        assert (target / "SKILL.md").exists()
        assert (target / "mcp.json").exists()
        assert "discover" in result["next_step"]
        assert "反洗钱" in (target / "SKILL.md").read_text(encoding="utf-8")


def test_seed_skills_bundled_and_trainable():
    from pgnr import bundled_seed_skills
    seed = bundled_seed_skills()
    assert seed is not None and seed.is_dir()
    with tempfile.TemporaryDirectory() as tmp:
        report = onboard([], Path(tmp) / "state", train_rounds=5,
                         log=lambda *_: None)
        # Seed skills alone give the brain material to train on.
        assert report["graph_stats"]["documents"] >= 20
        assert report["graph_stats"]["fact_pairs_total"] >= 10
        assert report["smoke_hits"]


def test_packaged_skill_copy_in_sync():
    root = Path(__file__).resolve().parents[1]
    assert (root / "SKILL.md").read_text(encoding="utf-8") == \
        (root / "src/pgnr/SKILL.md").read_text(encoding="utf-8")


def test_discover_root_is_material_folder():
    """--root pointing AT the knowledge/skills folder must find its docs."""
    import tempfile
    from pathlib import Path
    from pgnr.discovery import discover
    with tempfile.TemporaryDirectory() as d:
        kb = Path(d) / "knowledge"
        kb.mkdir()
        (kb / "a.md").write_text("# A\n" + "content " * 10, encoding="utf-8")
        (kb / "b.md").write_text("# B\n" + "other " * 10, encoding="utf-8")
        result = discover([kb])
        assert result["total_documents"] == 2, result
