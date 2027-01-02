"""Ingest/feedback layer: trace attribution, exploration slot, skeleton
ingest + estimates, entity merging + graph health, one-click MCP config."""

import json
import re
import tempfile
from pathlib import Path

import pytest

from pgnr import (PersonalBrain, cluster_entities, discover, estimate_ingest,
                  mcp_config_snippet, onboard, write_mcp_config)
from pgnr.cli import main

PERSONA = Path(__file__).resolve().parents[1] / "examples" / "persona"
DEEP_MARKER = "zqxdeepmarker"


def _corpus(root: Path, *, near_duplicate: bool = False) -> Path:
    """Small cross-referenced corpus with a deep-body marker word."""
    notes = root / "notes"
    notes.mkdir(parents=True)
    topics = ["pricing", "embedding", "risk", "launch",
              "retention", "hiring", "budget", "roadmap"]
    for i, topic in enumerate(topics):
        other = topics[(i + 1) % len(topics)]
        paragraphs = "\n\n".join(
            f"{topic} planning paragraph {j} discusses {topic} tradeoffs, "
            f"{topic} evidence and {topic} decisions for the team."
            for j in range(12))
        (notes / f"{topic}-notes.md").write_text(
            f"# {topic.title()} Notes\n\n## {topic.title()} Overview\n\n"
            f"Related: {other}-notes. {DEEP_MARKER} appears only in the body.\n\n"
            f"{paragraphs}\n", encoding="utf-8")
    if near_duplicate:
        original = (notes / "pricing-notes.md").read_text(encoding="utf-8")
        (notes / "pricing-copy.md").write_text(
            original + "\nOne extra sentence.\n", encoding="utf-8")
    return notes


# --------------------------------------------------------------- 1. traces
def test_context_pack_trace_and_implicit_feedback():
    with tempfile.TemporaryDirectory() as tmp:
        brain = PersonalBrain([PERSONA], Path(tmp) / "state")
        pack = brain.context_pack("prepare the pricing decision", top_k=5)
        trace_id = re.search(r"trace_id: ([0-9a-f]{8})", pack).group(1)
        # Every slice carries the trace_id; mapping stored in state.
        slices = [line for line in pack.splitlines() if line.startswith("### ")]
        assert len(slices) == 5
        assert all(f"[trace:{trace_id}]" in line for line in slices)
        shown = brain.state["traces"][trace_id]["doc_ids"]
        assert len(shown) == 5
        assert all(brain.state["doc_exposure"][d] == 1 for d in shown)

        # Report citations only: cited doc gets automatic positive
        # feedback, uncited are recorded but not penalised, doc_ids that
        # were never shown are ignored and reported.
        result = brain.learn(trace_id=trace_id,
                             used_doc_ids=[shown[0], "bogus/doc.md"])
        assert result["cited_doc_ids"] == [shown[0]]
        assert result["ignored_used_doc_ids"] == ["bogus/doc.md"]
        assert set(result["uncited_doc_ids"]) == set(shown[1:])
        assert brain.state["doc_affinity"][shown[0]] > 0
        assert all(d not in brain.state["doc_affinity"] for d in shown[1:])
        # Query inferred from the traced task; trace survives a restart.
        assert brain.state["feedback"][-1]["query"] == "prepare the pricing decision"
        assert brain.state["feedback"][-1]["implicit"] is True
        reopened = PersonalBrain([PERSONA], Path(tmp) / "state")
        assert trace_id in reopened.state["traces"]
        with pytest.raises(ValueError):
            brain.learn(trace_id="deadbeef", used_doc_ids=[shown[0]])


def test_exploration_slot_opt_in_and_labelled():
    with tempfile.TemporaryDirectory() as tmp:
        brain = PersonalBrain([PERSONA], Path(tmp) / "state")
        normal = brain.rank("pricing retailers", top_k=5)
        assert not any(h["exploration"] for h in normal)  # default off
        explored = brain.rank("pricing retailers", top_k=5, explore=True)
        assert len(explored) == 5
        slots = [h for h in explored if h["exploration"]]
        assert len(slots) == 1
        assert explored[-1]["exploration"] is True
        # The kept head is untouched; the slot is a low-exposure document
        # that was not in the normal top-4.
        assert [h["doc_id"] for h in explored[:4]] == \
            [h["doc_id"] for h in normal[:4]]
        slot_id = slots[0]["doc_id"]
        assert slot_id not in {h["doc_id"] for h in normal[:4]}
        assert brain.state["doc_exposure"].get(slot_id, 0) == 0
        assert any("exploration" in why for why in slots[0]["why"])


# ------------------------------------------------- 2. layered ingest/cost
def test_estimate_formula_and_discover_output():
    small = estimate_ingest(100, 1_000_000)
    big = estimate_ingest(10_000, 100_000_000)
    fast = estimate_ingest(10_000, 100_000_000, fast=True)
    assert big["total_seconds"] > small["total_seconds"]
    assert big["memory_mb"] > small["memory_mb"]  # docs^2 matrix term
    assert fast["mode"] == "skeleton" and fast["train_seconds"] == 0
    assert fast["total_seconds"] < big["total_seconds"]
    for estimate in (small, big, fast):
        assert "docs^2" in estimate["formula"]
        assert estimate["ingest_seconds"] > 0 and estimate["memory_mb"] > 0
    with tempfile.TemporaryDirectory() as tmp:
        _corpus(Path(tmp))
        found = discover([Path(tmp)])
        assert found["ingest_estimate"]["documents"] == found["total_documents"]
        assert found["skeleton_estimate"]["mode"] == "skeleton"
        assert found["skeleton_estimate"]["total_seconds"] < \
            found["ingest_estimate"]["total_seconds"]


def test_fast_onboard_skeleton_then_full_upgrade_keeps_state():
    with tempfile.TemporaryDirectory() as tmp:
        notes = _corpus(Path(tmp))
        state = Path(tmp) / "state"
        report = onboard([notes], state, include_seed=False, fast=True,
                         log=lambda *_: None)
        assert report["mode"] == "skeleton"
        assert report["trained"] is None  # weight search skipped
        assert report["ingest_estimate"]["mode"] == "skeleton"
        assert report["smoke_hits"]  # usable immediately
        config = json.loads(Path(report["config_path"]).read_text(encoding="utf-8"))
        assert config["mode"] == "skeleton"

        # Later brain calls stay skeleton (mode recorded in state):
        # title/category/entity text only, no deep-body marker, and no
        # full-text chunking (at most one trivial chunk per document).
        brain = PersonalBrain([notes], state)
        assert brain.skeleton is True
        assert all(DEEP_MARKER not in d.text for d in brain.documents)
        assert brain.retriever.graph_stats["chunks"] <= len(brain.documents)
        assert "skeleton" in brain.context_pack("pricing notes").lower()
        assert brain.graph_health()["near_duplicate_rate"] is None
        brain.remember("prefers skeleton first, full later", kind="style")

        # Full onboard upgrades in place; learned state survives.
        report = onboard([notes], state, include_seed=False, train_rounds=3,
                         log=lambda *_: None)
        assert report["mode"] == "full"
        assert report["ingest_estimate"]["mode"] == "full"
        upgraded = PersonalBrain([notes], state)
        assert upgraded.skeleton is False
        assert any(DEEP_MARKER in d.text for d in upgraded.documents)
        assert upgraded.retriever.graph_stats["chunks"] > len(upgraded.documents)
        facts = upgraded.profile()["explicit_memory"]["style"]
        assert facts and "skeleton first" in facts[0]["text"]


def test_cli_fast_onboard_context_and_trace_feedback(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        notes = _corpus(Path(tmp))
        state = str(Path(tmp) / "state")
        assert main(["onboard", "--source", str(notes), "--state", state,
                     "--no-seed", "--fast", "--yes"]) == 0
        out = capsys.readouterr().out
        assert '"mode": "skeleton"' in out and "ingest_estimate" in out
        assert main(["brain", "context", "--state", state,
                     "--task", "pricing notes", "--explore"]) == 0
        pack = capsys.readouterr().out
        trace_id = re.search(r"trace_id: ([0-9a-f]{8})", pack).group(1)
        doc_id = re.search(r"\[([^\]]+\.md)\] \[trace:", pack).group(1)
        assert main(["brain", "feedback", "--state", state,
                     "--trace-id", trace_id, "--used-doc-id", doc_id]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["cited_doc_ids"] == [doc_id]


# ------------------------------------------------------- 3. entity merging
def test_cluster_entities_rules():
    clusters = cluster_entities([
        "Embedding", "embeddings",          # case + edit distance 1
        "风险", "risk",                       # zh-en table
        "graph-neural", "graph_neural",     # separator normalisation
        "visualisation", "visualization",   # substitution, length >= 6
        "cat", "cats",                      # too short: no merge
        "data", "date",                     # short substitution: distinct
        "unrelated",
    ])
    member_sets = [set(members) for members in clusters.values()]
    assert {"Embedding", "embeddings"} in member_sets
    assert {"风险", "risk"} in member_sets
    assert {"graph-neural", "graph_neural"} in member_sets
    assert {"visualisation", "visualization"} in member_sets
    assert not any("cat" in members for members in member_sets)
    assert not any("data" in members for members in member_sets)
    # Frequency decides the canonical member when given.
    by_freq = cluster_entities(["retailer", "retailers"],
                               {"retailer": 2, "retailers": 9})
    assert list(by_freq) == ["retailers"]


def test_merge_unmerge_and_graph_health():
    with tempfile.TemporaryDirectory() as tmp:
        brain = PersonalBrain([PERSONA], Path(tmp) / "state")
        health = brain.graph_health()
        assert health["documents"] == len(brain.documents)
        assert 0.0 <= health["isolated_document_rate"] <= 1.0
        assert health["isolated_document_rate"] == pytest.approx(
            health["isolated_documents"] / health["documents"], abs=1e-3)
        assert health["ambiguous_entity_count"] >= 2
        assert health["near_duplicate_rate"] == 0.0
        assert health["active_merges"] == 0

        # Affinity folds into the canonical entity and unmerge restores it.
        brain.state["entity_affinity"].update({"decisions": 0.3, "decision": 0.1})
        result = brain.merge_entities()
        assert result["active_merges"].get("decision") == "decisions"
        assert brain.state["entity_merges"]["decision"] == "decisions"
        assert "decision" not in brain.state["entity_affinity"]
        assert brain.state["entity_affinity"]["decisions"] == pytest.approx(0.4)
        assert brain.graph_health()["active_merges"] >= 1
        removed = brain.unmerge("decision")
        assert removed["removed_merges"] == {"decision": "decisions"}
        assert brain.state["entity_affinity"]["decisions"] == pytest.approx(0.3)
        assert brain.state["entity_affinity"]["decision"] == pytest.approx(0.1)
        with pytest.raises(ValueError):
            brain.unmerge("no-such-entity")
        brain.unmerge()  # undo everything
        assert brain.state["entity_merges"] == {}


def test_graph_health_near_duplicate_rate():
    with tempfile.TemporaryDirectory() as tmp:
        notes = _corpus(Path(tmp), near_duplicate=True)
        brain = PersonalBrain([notes], Path(tmp) / "state")
        health = brain.graph_health()
        assert health["dedupe"]["near_duplicates_removed"] == 1
        assert health["near_duplicate_rate"] == pytest.approx(1 / 9, abs=1e-3)


# ------------------------------------------------------------ 4. MCP config
def test_mcp_config_snippet_and_merge_write(tmp_path):
    snippet = mcp_config_snippet(["~/notes"], ".pgnr")
    server = snippet["mcpServers"]["pgnr-personal-brain"]
    assert server["command"] == "pgnr-mcp"
    assert json.loads(server["env"]["PGNR_SOURCES_JSON"])[0].endswith("/notes")
    assert Path(server["env"]["PGNR_STATE"]).is_absolute()

    config_path = tmp_path / "mcp.json"
    config_path.write_text(json.dumps({
        "mcpServers": {"other": {"command": "other-server"}},
        "theme": "dark",
    }), encoding="utf-8")
    result = write_mcp_config(config_path, sources=["/data/notes"],
                              state_dir="/data/.pgnr")
    merged = json.loads(config_path.read_text(encoding="utf-8"))
    assert merged["theme"] == "dark"                       # untouched
    assert merged["mcpServers"]["other"] == {"command": "other-server"}
    pgnr = merged["mcpServers"]["pgnr-personal-brain"]
    assert pgnr["command"] == "pgnr-mcp"
    assert json.loads(pgnr["env"]["PGNR_SOURCES_JSON"]) == ["/data/notes"]
    assert pgnr["env"]["PGNR_STATE"] == "/data/.pgnr"
    assert result["merged"] is True
    # Idempotent re-write; corrupt files are never overwritten.
    write_mcp_config(config_path, sources=["/data/notes"], state_dir="/data/.pgnr")
    assert json.loads(config_path.read_text(encoding="utf-8")) == merged
    config_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        write_mcp_config(config_path)
    assert config_path.read_text(encoding="utf-8") == "{not json"


def test_cli_install_mcp_config(capsys, tmp_path):
    # Snippet only: pure JSON on stdout, no --target needed.
    assert main(["install", "--mcp-config", "--source", "/data/notes",
                 "--state", "/data/.pgnr"]) == 0
    snippet = json.loads(capsys.readouterr().out)
    assert snippet["mcpServers"]["pgnr-personal-brain"]["command"] == "pgnr-mcp"
    # Merge into an existing file without clobbering other servers.
    config_path = tmp_path / "claude.json"
    config_path.write_text(json.dumps(
        {"mcpServers": {"keep-me": {"command": "keep"}}}), encoding="utf-8")
    assert main(["install", "--mcp-config", "--mcp-config-path", str(config_path),
                 "--source", "/data/notes", "--state", "/data/.pgnr"]) == 0
    capsys.readouterr()
    merged = json.loads(config_path.read_text(encoding="utf-8"))
    assert set(merged["mcpServers"]) == {"keep-me", "pgnr-personal-brain"}
    # Nothing requested is an error, not a silent no-op.
    assert main(["install"]) == 2
    capsys.readouterr()
