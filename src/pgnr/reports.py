"""Shareable reports over a PersonalBrain: scan, growth, owner model, doctor.

Everything here is derived from state the brain already keeps (explicit
facts, feedback events, audit log, category affinities, corpus labels) —
no new inference machinery, and inferred lines are always labelled as
inferred with their evidence.  Each report returns a dict that carries a
ready-to-share ``markdown`` rendering alongside the structured data.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

from .intelligence import extract_decisions
from .pipeline import tokenise

_TS = "%Y-%m-%d %H:%M:%S"


def _now() -> str:
    return time.strftime(_TS)


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return time.mktime(time.strptime(value, _TS))
    except (ValueError, OverflowError):
        return None


def _is_skill_doc(doc) -> bool:
    label = doc.label.lower()
    return ("skill" in label or "技能" in label
            or "/skills/" in doc.doc_id or "seed-skills" in doc.doc_id)


def _active_facts(brain) -> list[dict]:
    """Current beliefs only: superseded facts are history, not beliefs."""
    return [f for f in brain.state["facts"] if not f.get("superseded_by")]


def _category_distribution(brain) -> list[dict]:
    counts = Counter(d.label for d in brain.documents)
    total = max(len(brain.documents), 1)
    return [{"category": label, "documents": n, "share": round(n / total, 3)}
            for label, n in counts.most_common()]


# --------------------------------------------------------------------- scan
def scan(brain) -> dict:
    """Cognitive check-up （认知体检）: what the brain holds, and its shape.

    Stable preferences are explicit facts only — inference never gets
    promoted into this list.  The markdown omits source paths so it can be
    shared, but it does quote explicit preferences: review before sharing.
    """
    profile = brain.profile()
    audit = brain.audit()
    facts = _active_facts(brain)
    active_texts = {f["text"] for f in facts}
    by_id = {f["id"]: f for f in brain.state["facts"]}
    superseded = [{"text": f["text"], "kind": f["kind"],
                   "superseded_by_text": by_id.get(
                       f["superseded_by"], {}).get("text", f["superseded_by"]),
                   "reason": f.get("supersede_reason"),
                   "superseded_at": f.get("superseded_at")}
                  for f in brain.state["facts"] if f.get("superseded_by")]
    stable = sorted(
        ({"text": f["text"], "kind": f["kind"],
          "confidence": f["confidence"], "evidence": f["evidence"],
          "source": f["source"], "updated_at": f.get("updated_at"),
          "stable": f["evidence"] >= 2 or f["confidence"] >= 0.9}
         for f in facts if f["kind"] in ("preference", "style")),
        key=lambda f: (-f["evidence"], -f["confidence"]))
    conflicts = [c for c in audit["possible_conflicts"]
                 if c["a"] in active_texts and c["b"] in active_texts] + [
        {"kind": "duplicate", "a": a, "b": b,
         "note": "near-identical facts — merge or forget one"}
        for a, b in audit["duplicates"]]
    decisions = extract_decisions(brain.documents)
    themes = [{"theme": c["entity"], "documents": c["documents"]}
              for c in profile["top_concepts"] if c["documents"] >= 2][:12]
    report = {
        "generated_at": _now(),
        "documents": len(brain.documents),
        "skills": sum(1 for d in brain.documents if _is_skill_doc(d)),
        "graph": {"nodes": profile["corpus"]["graph_nodes"],
                  "edges": profile["corpus"]["graph_edges"]},
        "maturity": profile["maturity"],
        "category_distribution": _category_distribution(brain),
        "explicit_facts_by_kind": dict(Counter(f["kind"] for f in facts)),
        "stable_preferences": stable,
        "conflicting_decisions": conflicts,
        "superseded_facts": superseded,
        "recorded_decisions": decisions[:10],
        "repeated_themes": themes,
        "repeated_query_topics": [
            {"topic": t, "count": n}
            for t, n in Counter(brain.state["topic_counts"]).most_common(12)],
        "duplicates_removed": (brain.dedupe_report["exact_duplicates_removed"]
                               + brain.dedupe_report["near_duplicates_removed"]),
        "interactions_learned_from": brain.state["interactions"],
        "open_loops": len(profile["open_loops"]),
    }
    report["markdown"] = _scan_markdown(report)
    return report


def _scan_markdown(r: dict) -> str:
    m = r["maturity"]
    lines = ["# Brain Scan · 认知体检", "",
             f"生成于 {r['generated_at']} · 文档 {r['documents']} 篇 · "
             f"技能 {r['skills']} 篇 · 图节点 {r['graph']['nodes']} · "
             f"边 {r['graph']['edges']}",
             f"成熟度 **{m['score']}/100**（{m['stage']}）· "
             f"已从 {r['interactions_learned_from']} 次互动学习 · "
             f"去重移除 {r['duplicates_removed']} 篇 · 未闭环事项 {r['open_loops']} 条",
             "", "## 类目分布", "",
             "| 类目 | 文档 | 占比 |", "| --- | ---: | ---: |"]
    lines += [f"| {c['category']} | {c['documents']} | {c['share']:.0%} |"
              for c in r["category_distribution"]]
    lines += ["", "## 稳定偏好（显式事实，非推断）", ""]
    if r["stable_preferences"]:
        lines += [f"- [{f['kind']}] {f['text']}（置信度 {f['confidence']:.2f}，"
                  f"证据 {f['evidence']} 次{'，稳定' if f['stable'] else ''}）"
                  for f in r["stable_preferences"]]
    else:
        lines.append("- （暂无显式偏好/风格事实——用 remember 或访谈补上）")
    lines += ["", "## 冲突决策（需主人裁决）", ""]
    if r["conflicting_decisions"]:
        lines += [f"- [{c['kind']}] 「{c['a']}」 vs 「{c['b']}」— {c['note']}"
                  for c in r["conflicting_decisions"]]
    else:
        lines.append("- 未发现相互冲突的现行显式事实。")
    if r.get("superseded_facts"):
        lines += ["", "已被取代的旧事实（历史，不再是现行信念）：", ""]
        lines += [f"- [{f['kind']}] 「{f['text']}」→「{f['superseded_by_text']}」"
                  + (f"（{f['reason']}）" if f["reason"] else "")
                  for f in r["superseded_facts"]]
    if r["recorded_decisions"]:
        lines += ["", "已记录的决策（语料原文引用）：", ""]
        lines += [f"- {d['text']}（{d['doc_id']}）" for d in r["recorded_decisions"]]
    lines += ["", "## 重复主题", ""]
    if r["repeated_themes"]:
        lines.append("语料中反复出现的概念：" + "、".join(
            f"{t['theme']}（{t['documents']} 篇）" for t in r["repeated_themes"]))
    if r["repeated_query_topics"]:
        lines.append("反复被问到的主题：" + "、".join(
            f"{t['topic']}（{t['count']} 次）" for t in r["repeated_query_topics"]))
    if not r["repeated_themes"] and not r["repeated_query_topics"]:
        lines.append("- 暂无明显重复主题。")
    if m["next_steps"]:
        lines += ["", "## 下一步", ""] + [f"- {s}" for s in m["next_steps"]]
    lines += ["", "> 本报告引用了显式偏好原文，分享前请先过目；"
              "推断信号不在此列。", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------- growth
def _maturity_with(brain, *, facts: int, feedback: int) -> float:
    """Maturity score as if only *facts*/*feedback* had happened yet.

    Mirrors PersonalBrain._maturity's formula; corpus parts are held at
    today's values because historical corpus size is not recorded — the
    growth report says so instead of pretending otherwise.
    """
    docs = brain.retriever.nd
    links = brain.retriever.graph_stats["fact_pairs_total"]
    parts = (min(35.0, 35.0 * math.log1p(docs) / math.log1p(1000))
             + min(20.0, 20.0 * math.log1p(links) / math.log1p(500))
             + min(30.0, 30.0 * math.log1p(feedback) / math.log1p(200))
             + min(15.0, 15.0 * math.log1p(facts) / math.log1p(30)))
    return round(parts, 1)


def growth(brain, *, days: int = 30) -> dict:
    """Period diff from fact/feedback/audit timestamps in state.

    With no history before the window (a young brain), this honestly
    reports a baseline period instead of inventing a comparison.
    """
    now = time.time()
    cutoff = now - days * 86400
    facts = brain.state["facts"]
    feedback = brain.state["feedback"]
    facts_new = [f for f in facts if (_parse_ts(f.get("created_at")) or 0) >= cutoff]
    facts_before = len(facts) - len(facts_new)
    feedback_new = [e for e in feedback if (_parse_ts(e.get("ts")) or 0) >= cutoff]
    interactions = brain.state["interactions"]
    interactions_before = max(0, interactions - len(feedback_new))
    created = _parse_ts(brain.state.get("created_at"))
    baseline = (facts_before == 0 and interactions_before == 0
                and (created is None or created >= cutoff))
    maturity_now = brain._maturity()["score"]
    maturity_then = _maturity_with(brain, facts=facts_before,
                                   feedback=interactions_before)
    recent = [{"ts": e["ts"], "action": e["action"], "detail": e["detail"]}
              for e in reversed(brain.state.get("audit_log", [])[-10:])]
    report = {
        "generated_at": _now(), "window_days": days,
        "baseline": baseline,
        "brain_created_at": brain.state.get("created_at"),
        "new_facts": len(facts_new),
        "new_fact_texts": [f["text"] for f in facts_new][:20],
        "facts_total": len(facts), "facts_before_window": facts_before,
        "feedback_in_window": len(feedback_new),
        "interactions_total": interactions,
        "interactions_before_window": interactions_before,
        "maturity_now": maturity_now,
        "maturity_then": maturity_then,
        "maturity_delta": round(maturity_now - maturity_then, 1),
        "recent_events": recent,
        "note": ("基线期：窗口之前没有历史，以下是自创建以来的全部变化，"
                 "不是与上一周期的对比。" if baseline else
                 "成熟度历史值按当时的事实/反馈数重算，语料部分按今天的值"
                 "持有（历史语料规模未记录），为近似值。"),
    }
    report["markdown"] = _growth_markdown(report)
    return report


def _growth_markdown(r: dict) -> str:
    lines = [f"# 成长日志 · 最近 {r['window_days']} 天", "",
             f"生成于 {r['generated_at']} · 大脑创建于 {r['brain_created_at']}"]
    if r["baseline"]:
        lines.append("**基线期**：窗口之前没有历史记录，本报告是自创建以来"
                     "的全部变化，不冒充周期对比。")
    lines += ["",
              f"- 新显式事实：{r['new_facts']} 条（累计 {r['facts_total']} 条，"
              f"窗口前 {r['facts_before_window']} 条）",
              f"- 本期反馈：{r['feedback_in_window']} 次"
              f"（累计互动 {r['interactions_total']} 次）",
              f"- 成熟度：{r['maturity_then']} → {r['maturity_now']}"
              f"（{r['maturity_delta']:+.1f}）", ""]
    if r["new_fact_texts"]:
        lines += ["## 本期新事实", ""] + [f"- {t}" for t in r["new_fact_texts"]] + [""]
    lines += ["## 最近事件", ""]
    if r["recent_events"]:
        lines += [f"- {e['ts']} [{e['action']}] {e['detail']}"
                  for e in r["recent_events"]]
    else:
        lines.append("- （暂无事件记录）")
    lines += ["", f"> {r['note']}", ""]
    return "\n".join(lines)


# -------------------------------------------------------------- owner model
_SECTIONS = (("projects", "项目", ("project", "goal")),
             ("preferences", "偏好", ("preference",)),
             ("constraints", "禁忌", ("constraint",)),
             ("voice", "口吻", ("style",)),
             ("background", "背景", ("fact", "person")))


def _supporting_doc(brain, text: str, doc_tokens: list[set]) -> str | None:
    """Best corpus doc sharing vocabulary with a fact, or None.

    Cited as supporting evidence only — the fact itself, with its id and
    provenance, remains the primary evidence.
    """
    terms = set(tokenise(text))
    if not terms:
        return None
    best, best_overlap = None, 0
    for doc, tokens in zip(brain.documents, doc_tokens):
        overlap = len(terms & tokens)
        if overlap > best_overlap:
            best, best_overlap = doc.doc_id, overlap
    if best_overlap >= 2 or (best_overlap == 1 and len(terms) <= 3):
        return best
    return None


def owner_model(brain) -> dict:
    """One-page model of the owner: 项目 / 偏好 / 禁忌 / 口吻.

    Explicit facts lead, each with confidence and evidence; category and
    affinity inferences follow, explicitly labelled 推断.  Where there is
    no evidence (e.g. voice with no style facts) it says so.
    """
    doc_tokens = [set(tokenise(d.title + " " + " ".join(d.headings)
                               + " " + d.text[:2000]))
                  for d in brain.documents]
    sections: dict[str, list[dict]] = {key: [] for key, _, _ in _SECTIONS}
    kind_to_section = {kind: key for key, _, kinds in _SECTIONS for kind in kinds}
    for fact in sorted(_active_facts(brain),
                       key=lambda f: (-f["evidence"], -f["confidence"])):
        support = _supporting_doc(brain, fact["text"], doc_tokens)
        sections[kind_to_section[fact["kind"]]].append({
            "text": fact["text"], "confidence": fact["confidence"],
            "inferred": False, "basis": f"显式事实（来源 {fact['source']}，"
                                        f"证据 {fact['evidence']} 次）",
            "evidence_fact_id": fact["id"],
            "evidence_doc_ids": [support] if support else []})

    def category_evidence(label: str, limit: int = 3) -> list[str]:
        docs = [d for d in brain.documents if d.label == label]
        docs.sort(key=lambda d: -brain.state["doc_affinity"].get(d.doc_id, 0.0))
        return [d.doc_id for d in docs[:limit]]

    distribution = _category_distribution(brain)
    project_cats = [c for c in distribution
                    if any(k in c["category"].lower()
                           for k in ("project", "项目", "work", "工作"))
                    and c["documents"] >= 2]
    for cat in (project_cats or distribution[:1]):
        sections["projects"].append({
            "text": f"材料重心包含「{cat['category']}」"
                    f"（{cat['documents']} 篇，占 {cat['share']:.0%}）",
            "confidence": round(min(0.75, 0.4 + cat["share"]), 2),
            "inferred": True, "basis": "类目分布推断",
            "evidence_fact_id": None,
            "evidence_doc_ids": category_evidence(cat["category"])})
    feedback_count = len(brain.state["feedback"])
    for label, value in sorted(brain.state["category_affinity"].items(),
                               key=lambda kv: -kv[1]):
        if abs(value) < 0.05:
            continue
        key = "preferences" if value > 0 else "constraints"
        verb = "偏好" if value > 0 else "回避"
        sections[key].append({
            "text": f"{verb}「{label}」类材料（亲和度 {value:+.2f}）",
            "confidence": round(min(0.8, 0.5 + abs(value) / 4), 2),
            "inferred": True,
            "basis": f"反馈推断（{feedback_count} 次反馈事件）",
            "evidence_fact_id": None,
            "evidence_doc_ids": category_evidence(label)})

    report = {"generated_at": _now(),
              "maturity": brain._maturity(),
              "sections": {key: items[:8] for key, items in sections.items()}}
    report["markdown"] = _owner_markdown(report)
    return report


def _owner_markdown(r: dict) -> str:
    lines = ["# 主人模型", "",
             f"生成于 {r['generated_at']} · 成熟度 {r['maturity']['score']}/100"
             f"（{r['maturity']['stage']}）· 显式事实优先，推断均已标注", ""]
    for key, title, _ in _SECTIONS:
        items = r["sections"][key]
        if key == "background" and not items:
            continue
        lines += [f"## {title}", ""]
        if not items:
            lines += [f"- （暂无{title}证据，不推断）", ""]
            continue
        for item in items:
            evidence = item["evidence_doc_ids"] or (
                [f"fact:{item['evidence_fact_id']}"]
                if item["evidence_fact_id"] else ["无"])
            lines.append(
                f"- {item['text']}（置信度 {item['confidence']:.2f}；"
                f"{'推断' if item['inferred'] else '显式'}；{item['basis']}；"
                f"证据：{', '.join(evidence)}）")
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------- doctor
def doctor_e2e(brain, *, keep: bool = False) -> dict:
    """End-to-end loop proof on an isolated temporary state.

    Writes a probe memory into a throwaway brain over the real sources
    plus a probe document, then verifies rank recall, context-pack
    citation, learn write-back, forget, and disappearance.  The real
    brain's state file is hashed before/after to prove it was untouched.
    """
    from .personal import PersonalBrain  # lazy: avoid import cycle

    def state_hash() -> str | None:
        path = brain._state_path
        return (hashlib.sha1(path.read_bytes()).hexdigest()
                if path.exists() else None)

    real_hash_before = state_hash()
    token = f"pgnrprobe{secrets.token_hex(4)}"
    tmp = Path(tempfile.mkdtemp(prefix="pgnr-doctor-"))
    steps: list[dict] = []

    def record(step: str, ok: bool, detail: str) -> bool:
        steps.append({"step": step, "ok": bool(ok), "detail": detail})
        return bool(ok)

    probe_brain = None
    probe_doc_id = None
    try:
        probe_dir = tmp / "probe"
        probe_dir.mkdir()
        (probe_dir / "doctor-probe.md").write_text(
            f"# Doctor probe\n\nThe {token} marker records a probe preference: "
            f"when {token} appears, answer with evidence first and cite "
            f"sources. This document exists only for the doctor self-check.\n",
            encoding="utf-8")
        for name, topic in (("distractor-a.md", "gardening tools and soil"),
                            ("distractor-b.md", "travel packing checklist")):
            (probe_dir / name).write_text(
                f"# {topic}\n\nNotes about {topic}, unrelated to the probe, "
                "kept as ranking distractors for the doctor self-check.\n",
                encoding="utf-8")
        try:
            probe_brain = PersonalBrain([*brain.sources, str(probe_dir)],
                                        tmp / "state")
            fact = probe_brain.remember(
                f"doctor probe preference {token}: answer with evidence first",
                kind="preference", source="doctor-e2e")
            probe_doc_id = next(d.doc_id for d in probe_brain.documents
                                if d.doc_id.endswith("doctor-probe.md"))
            record("write test memory",
                   (tmp / "state" / "brain_state.json").exists()
                   and fact["id"] in {f["id"] for f in probe_brain.state["facts"]},
                   f"fact {fact['id']} in isolated state {tmp / 'state'}")
        except Exception as exc:  # noqa: BLE001 - report, don't crash doctor
            record("write test memory", False, repr(exc))

        if probe_brain is not None and probe_doc_id:
            try:
                hits = probe_brain.rank(token, top_k=5)
                record("rank recall",
                       bool(hits) and hits[0]["doc_id"] == probe_doc_id,
                       f"top hits: {[h['doc_id'] for h in hits[:3]]}")
            except Exception as exc:  # noqa: BLE001
                record("rank recall", False, repr(exc))
            try:
                pack = probe_brain.context_pack(f"{token} preference", top_k=5)
                record("context_pack citation",
                       probe_doc_id in pack and token in pack,
                       f"pack {len(pack)} chars, cites {probe_doc_id}")
            except Exception as exc:  # noqa: BLE001
                record("context_pack citation", False, repr(exc))
            try:
                probe_brain.learn("doctor probe check", used=[probe_doc_id],
                                  outcome="doctor-e2e")
                on_disk = json.loads((tmp / "state" / "brain_state.json")
                                     .read_text(encoding="utf-8"))
                affinity = on_disk["doc_affinity"].get(probe_doc_id, 0.0)
                record("learn write-back",
                       affinity > 0 and on_disk["interactions"] >= 1,
                       f"doc_affinity[{probe_doc_id}]={affinity} on disk")
            except Exception as exc:  # noqa: BLE001
                record("learn write-back", False, repr(exc))
            try:
                result = probe_brain.forget(token, verify=True)
                record("forget", bool(result["forgot_facts"]),
                       f"forgot {result['forgot_facts']}, "
                       f"reset {result['reset_affinities']} affinities")
                residual = probe_brain.verify_forget(token)
                in_profile = token in json.dumps(
                    probe_brain.profile()["explicit_memory"], ensure_ascii=False)
                record("confirm disappearance",
                       residual["learned_residual_total"] == 0 and not in_profile,
                       f"learned_residual_total="
                       f"{residual['learned_residual_total']}, "
                       f"in explicit memory: {in_profile}")
            except Exception as exc:  # noqa: BLE001
                record("forget", False, repr(exc))
                record("confirm disappearance", False, "not run: forget failed")
        else:
            for step in ("rank recall", "context_pack citation",
                         "learn write-back", "forget", "confirm disappearance"):
                record(step, False, "not run: probe brain failed to start")

        record("real brain untouched", state_hash() == real_hash_before,
               "real state file hash unchanged" if state_hash() == real_hash_before
               else "real state file CHANGED during doctor e2e")
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)

    report = {"ok": all(s["ok"] for s in steps), "steps": steps,
              "isolated_state": str(tmp / "state"),
              "isolated_state_kept": keep,
              "note": "probe ran on a temporary state over the real sources "
                      "plus a probe document; the real brain was not written"}
    report["markdown"] = "\n".join(
        ["# Doctor 端到端自检", ""]
        + [f"- {'PASS' if s['ok'] else 'FAIL'} {s['step']} — {s['detail']}"
           for s in steps]
        + ["", f"> {report['note']}", ""])
    return report
