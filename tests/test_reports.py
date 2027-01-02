"""Report tests: Brain Scan, growth log, owner model, doctor e2e."""

import json
import time
from pathlib import Path

from pgnr import PersonalBrain
from pgnr.cli import main

DOCS = {
    "skills/python-skill.md": "# Python skill\n\nPython testing, packaging "
                              "and debugging workflows for agent tools.",
    "skills/writing-skill.md": "# Writing skill\n\nClear technical writing, "
                               "evidence first, short direct sentences.",
    "projects/alpha.md": "# Project alpha\n\nAlpha retrieval project: graph "
                         "ranking, pricing experiments, retailer retention.",
    "projects/beta.md": "# Project beta\n\nBeta onboarding project: signup "
                        "funnel, activation metrics, weekly reviews.",
    "preferences/style.md": "# Communication style\n\nPrefers short direct "
                            "answers with evidence and cited sources.",
    "notes/misc.md": "# Misc notes\n\nGardening, travel packing and other "
                     "unrelated personal notes live here.",
}


def _brain(tmp_path) -> tuple[PersonalBrain, Path, Path]:
    root = tmp_path / "material"
    for rel, text in DOCS.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    state = tmp_path / "state"
    return PersonalBrain([root], state), root, state


def _seeded(tmp_path) -> tuple[PersonalBrain, Path, Path]:
    brain, root, state = _brain(tmp_path)
    brain.remember("prefers short direct answers with evidence", kind="preference")
    brain.remember("prefers short direct answers with evidence", kind="preference")
    # Lower-trust challenger: annotated as a conflict, does not retire the
    # explicit preference above, so both stay active for the scan to flag.
    brain.remember("prefers short direct answers without evidence",
                   kind="preference", source="external")
    brain.remember("answer in Chinese, conclusion first", kind="style")
    brain.remember("never send external messages without approval",
                   kind="constraint")
    brain.remember("building project alpha retrieval", kind="project")
    alpha = next(d.doc_id for d in brain.documents if d.doc_id.endswith("alpha.md"))
    brain.learn("alpha pricing", used=[alpha], outcome="helped")
    return brain, root, state


def test_scan_dict_and_shareable_markdown(tmp_path):
    brain, root, _ = _seeded(tmp_path)
    report = brain.scan()
    assert report["documents"] == len(DOCS)
    assert report["skills"] == 2
    categories = {c["category"]: c["documents"]
                  for c in report["category_distribution"]}
    assert categories["skills"] == 2 and categories["projects"] == 2
    assert report["maturity"]["score"] > 0
    stable = [f for f in report["stable_preferences"] if f["stable"]]
    assert any("with evidence" in f["text"] and f["evidence"] == 2
               for f in stable)
    assert report["conflicting_decisions"], "conflicting preferences not flagged"
    # Superseded facts are history: excluded from stable preferences,
    # reported separately instead of posing as current beliefs.
    old = next(f for f in brain.state["facts"] if "with evidence" in f["text"])
    old["superseded_by"] = "newer-fact"
    rescanned = brain.scan()
    assert not any("with evidence" in f["text"]
                   for f in rescanned["stable_preferences"])
    assert any("with evidence" in f["text"]
               for f in rescanned["superseded_facts"])
    assert "已被取代" in rescanned["markdown"]
    md = report["markdown"]
    for heading in ("Brain Scan", "认知体检", "类目分布", "稳定偏好",
                    "冲突决策", "重复主题"):
        assert heading in md
    assert str(root) not in md  # shareable: no source paths


def test_growth_baseline_then_period_diff(tmp_path):
    brain, _, _ = _seeded(tmp_path)
    fresh = brain.growth(days=30)
    assert fresh["baseline"] is True
    assert "基线" in fresh["markdown"]
    assert fresh["new_facts"] == fresh["facts_total"] > 0
    assert fresh["recent_events"]

    # Age the brain: creation and one fact/feedback move before the window.
    old = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 60 * 86400))
    brain.state["created_at"] = old
    brain.state["facts"][0]["created_at"] = old
    brain.state["feedback"][0]["ts"] = old
    brain.save()
    aged = brain.growth(days=30)
    assert aged["baseline"] is False
    assert aged["facts_before_window"] == 1
    assert aged["new_facts"] == aged["facts_total"] - 1
    assert aged["feedback_in_window"] == 0
    assert aged["maturity_now"] >= aged["maturity_then"]
    assert aged["maturity_delta"] == round(
        aged["maturity_now"] - aged["maturity_then"], 1)
    assert "最近事件" in aged["markdown"]


def test_owner_model_sections_evidence_and_inference_labels(tmp_path):
    brain, _, _ = _seeded(tmp_path)
    report = brain.owner_model()
    sections = report["sections"]
    assert any("alpha" in i["text"] and not i["inferred"]
               for i in sections["projects"])
    assert any(i["inferred"] and i["evidence_doc_ids"]
               for i in sections["projects"])  # category inference
    assert any("without approval" in i["text"] and not i["inferred"]
               for i in sections["constraints"])
    assert any("conclusion first" in i["text"] for i in sections["voice"])
    assert any(i["inferred"] for i in sections["preferences"])  # affinity
    for items in sections.values():
        for item in items:
            assert 0 < item["confidence"] <= 1
            assert item["evidence_doc_ids"] or item["evidence_fact_id"]
    md = report["markdown"]
    for heading in ("主人模型", "## 项目", "## 偏好", "## 禁忌", "## 口吻",
                    "推断", "显式", "置信度", "证据"):
        assert heading in md


def test_owner_model_no_voice_evidence_says_so(tmp_path):
    brain, _, _ = _brain(tmp_path)
    report = brain.owner_model()
    assert report["sections"]["voice"] == []
    assert "暂无口吻证据，不推断" in report["markdown"]


def test_doctor_e2e_full_loop_isolated(tmp_path):
    brain, _, state = _seeded(tmp_path)
    facts_before = len(brain.state["facts"])
    state_bytes_before = (state / "brain_state.json").read_bytes()
    result = brain.doctor_e2e()
    assert result["ok"], result["steps"]
    steps = {s["step"]: s["ok"] for s in result["steps"]}
    for step in ("write test memory", "rank recall", "context_pack citation",
                 "learn write-back", "forget", "confirm disappearance",
                 "real brain untouched"):
        assert steps[step], result["steps"]
    assert not Path(result["isolated_state"]).exists()  # temp cleaned up
    assert len(brain.state["facts"]) == facts_before
    assert (state / "brain_state.json").read_bytes() == state_bytes_before
    assert "PASS" in result["markdown"]


def test_cli_scan_growth_owner_model_doctor(tmp_path, capsys):
    _, root, state = _seeded(tmp_path)
    base = ["brain"]
    tail = ["--source", str(root), "--state", str(state)]

    assert main(base + ["scan"] + tail) == 0
    assert "认知体检" in capsys.readouterr().out

    assert main(base + ["scan", "--json"] + tail) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["skills"] == 2 and "markdown" not in parsed

    out_file = tmp_path / "scan.md"
    assert main(base + ["scan", "--out", str(out_file)] + tail) == 0
    capsys.readouterr()
    assert "Brain Scan" in out_file.read_text(encoding="utf-8")

    assert main(base + ["growth", "--days", "7"] + tail) == 0
    assert "成长日志" in capsys.readouterr().out

    assert main(base + ["owner-model"] + tail) == 0
    assert "主人模型" in capsys.readouterr().out

    assert main(base + ["doctor"] + tail) == 0
    assert "e2e" not in json.loads(capsys.readouterr().out)

    assert main(base + ["doctor", "--e2e"] + tail) == 0
    doctor = json.loads(capsys.readouterr().out)
    assert doctor["e2e"]["ok"], doctor["e2e"]["steps"]
