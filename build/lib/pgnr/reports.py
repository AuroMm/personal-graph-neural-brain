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
import secrets
import shutil
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .intelligence import extract_decisions
from .pipeline import tokenise

if TYPE_CHECKING:  # runtime import would cycle via personal.py
    from .corpus import Document
    from .personal import PersonalBrain

_TS = "%Y-%m-%d %H:%M:%S"


def _now() -> str:
    return time.strftime(_TS)


def _parse_ts(value: str | None) -> float | None:
    """Parse ISO-8601 (offset-aware) or legacy naive timestamps.

    Aware values convert exactly; naive legacy values are read as UTC
    so a state file moved across timezones/DST does not shift.  (The
    old local-time mktime parsing also silently failed on the current
    ISO-8601 state timestamps.)
    """
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.strptime(value, _TS)
        except (ValueError, OverflowError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _md_escape(text: Any) -> str:
    """Escape user/corpus text for Markdown tables and lists.

    Newlines would break table rows; ``|`` breaks columns; raw HTML
    and link syntax in a note must not become live markup in a
    shareable report.
    """
    out = str(text).replace("\r", " ").replace("\n", " ")
    return (out.replace("|", "\\|").replace("<", "&lt;")
            .replace(">", "&gt;").replace("`", "\\`")
            .replace("[", "\\[").replace("]", "\\]"))


def _is_skill_doc(doc: Document) -> bool:
    label = doc.label.lower()
    return ("skill" in label or "技能" in label
            or "/skills/" in doc.doc_id or "seed-skills" in doc.doc_id)


def _active_facts(brain: PersonalBrain) -> list[dict[str, Any]]:
    """Current beliefs only: superseded facts are history, not beliefs."""
    return [f for f in brain.state["facts"] if not f.get("superseded_by")]


def _category_distribution(brain: PersonalBrain) -> list[dict[str, Any]]:
    counts = Counter(d.label for d in brain.documents)
    total = max(len(brain.documents), 1)
    return [{"category": label, "documents": n, "share": round(n / total, 3)}
            for label, n in counts.most_common()]


# --------------------------------------------------------------------- scan
def scan(brain: PersonalBrain) -> dict[str, Any]:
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
        for a, b in audit["duplicates"]
        if a in active_texts and b in active_texts]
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


def _scan_markdown(r: dict[str, Any]) -> str:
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
    lines += [f"| {_md_escape(c['category'])} | {c['documents']} | {c['share']:.0%} |"
              for c in r["category_distribution"]]
    lines += ["", "## 稳定偏好（显式事实，非推断）", ""]
    if r["stable_preferences"]:
        lines += [f"- [{f['kind']}] {_md_escape(f['text'])}（置信度 {f['confidence']:.2f}，"
                  f"证据 {f['evidence']} 次{'，稳定' if f['stable'] else ''}）"
                  for f in r["stable_preferences"]]
    else:
        lines.append("- （暂无显式偏好/风格事实——用 remember 或访谈补上）")
    lines += ["", "## 冲突决策（需主人裁决）", ""]
    if r["conflicting_decisions"]:
        lines += [f"- [{c['kind']}] 「{_md_escape(c['a'])}」 vs 「{_md_escape(c['b'])}」— {_md_escape(c['note'])}"
                  for c in r["conflicting_decisions"]]
    else:
        lines.append("- 未发现相互冲突的现行显式事实。")
    if r.get("superseded_facts"):
        lines += ["", "已被取代的旧事实（历史，不再是现行信念）：", ""]
        lines += [f"- [{f['kind']}] 「{_md_escape(f['text'])}」→「{_md_escape(f['superseded_by_text'])}」"
                  + (f"（{_md_escape(f['reason'])}）" if f["reason"] else "")
                  for f in r["superseded_facts"]]
    if r["recorded_decisions"]:
        lines += ["", "已记录的决策（语料原文引用）：", ""]
        lines += [f"- {_md_escape(d['text'])}（{_md_escape(d['doc_id'])}）" for d in r["recorded_decisions"]]
    lines += ["", "## 重复主题", ""]
    if r["repeated_themes"]:
        lines.append("语料中反复出现的概念：" + "、".join(
            f"{_md_escape(t['theme'])}（{t['documents']} 篇）" for t in r["repeated_themes"]))
    if r["repeated_query_topics"]:
        lines.append("反复被问到的主题：" + "、".join(
            f"{_md_escape(t['topic'])}（{t['count']} 次）" for t in r["repeated_query_topics"]))
    if not r["repeated_themes"] and not r["repeated_query_topics"]:
        lines.append("- 暂无明显重复主题。")
    if m["next_steps"]:
        lines += ["", "## 下一步", ""] + [f"- {_md_escape(s)}" for s in m["next_steps"]]
    lines += ["", "> 本报告引用了显式偏好原文，分享前请先过目；"
              "推断信号不在此列。", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------- growth
def _maturity_with(brain: PersonalBrain, *, facts: int,
                   feedback: int) -> float:
    """Maturity score as if only *facts*/*feedback* had happened yet.

    Reuses PersonalBrain._maturity itself (single source of truth for
    the formula) by temporarily presenting the historical counts;
    corpus parts stay at today's values because historical corpus size
    is not recorded — the growth report says so.
    """
    state = brain.state
    saved_interactions = state.get("interactions")
    saved_facts = state.get("facts")
    try:
        state["interactions"] = feedback
        state["facts"] = list(saved_facts or [])[:facts]
        return float(brain._maturity()["score"])
    finally:
        state["interactions"] = saved_interactions
        state["facts"] = saved_facts


def growth(brain: PersonalBrain, *, days: int = 30) -> dict[str, Any]:
    """Period diff from fact/feedback/audit timestamps in state.

    With no history before the window (a young brain), this honestly
    reports a baseline period instead of inventing a comparison.
    """
    if not isinstance(days, int) or days <= 0:
        raise ValueError("days must be a positive integer")
    now = time.time()
    cutoff = now - days * 86400
    facts = brain.state["facts"]
    feedback = brain.state["feedback"]
    # Missing/unparseable timestamps are unknown-time, never silently
    # counted as new (with a huge window, 0 >= cutoff used to do that).
    facts_new = [f for f in facts
                 if (ts := _parse_ts(f.get("created_at"))) is not None
                 and ts >= cutoff]
    facts_unknown_time = sum(
        1 for f in facts if _parse_ts(f.get("created_at")) is None)
    facts_before = len(facts) - len(facts_new) - facts_unknown_time
    feedback_new = [e for e in feedback
                    if (ts := _parse_ts(e.get("ts"))) is not None
                    and ts >= cutoff]
    feedback_before = sum(
        1 for e in feedback
        if (ts := _parse_ts(e.get("ts"))) is not None and ts < cutoff)
    interactions = brain.state["interactions"]
    # Interactions and feedback events are different counters; deriving
    # one from the other fabricates history.  Report feedback-before
    # (measured) and leave interactions-before unknown (None).
    interactions_before: int | None = None
    created = _parse_ts(brain.state.get("created_at"))
    baseline = (facts_before == 0 and feedback_before == 0
                and (created is None or created >= cutoff))
    maturity_now = brain._maturity()["score"]
    maturity_then = _maturity_with(brain, facts=facts_before,
                                   feedback=feedback_before)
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
        "feedback_before_window": feedback_before,
        "facts_unknown_time": facts_unknown_time,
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


def _growth_markdown(r: dict[str, Any]) -> str:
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
        lines += ["## 本期新事实", ""] + [f"- {_md_escape(t)}" for t in r["new_fact_texts"]] + [""]
    lines += ["## 最近事件", ""]
    if r["recent_events"]:
        lines += [f"- {_md_escape(e['ts'])} [{_md_escape(e['action'])}] {_md_escape(e['detail'])}"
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


_SUPPORT_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was",
    "were", "has", "have", "not", "but", "all", "can", "will", "one",
    "two", "per", "via", "its", "it", "in", "on", "of", "to", "is",
    "be", "or", "as", "at", "an",
    "的是", "是了", "我们", "你们", "他们", "这个", "那个", "一个",
    "没有", "可以", "就是", "也是", "进行", "通过", "以及", "或者",
    "如果", "因为", "所以", "但是", "然后", "什么", "怎么",
}


def _support_terms(text: str) -> set[str]:
    # Drop CJK trigrams (they triple-count one word) and stopwords, so
    # overlap counts distinct roots, not n-gram echoes.
    return {t for t in tokenise(text)
            if t not in _SUPPORT_STOPWORDS
            and not (len(t) == 3 and "\u4e00" <= t[0] <= "\u9fff")}


def _supporting_doc(brain: PersonalBrain, text: str,
                    inverted: dict[str, list[int]]) -> str | None:
    """Best corpus doc sharing vocabulary with a fact, or None.

    Cited as supporting evidence only — the fact itself, with its id
    and provenance, remains the primary evidence.  Uses an inverted
    index (term -> doc positions) instead of scanning every document
    per fact, and requires a meaningful share of the fact's terms.
    """
    terms = _support_terms(text)
    if not terms:
        return None
    overlap: Counter[int] = Counter()
    for term in terms:
        for pos in inverted.get(term, ()):
            overlap[pos] += 1
    if not overlap:
        return None
    pos, best_overlap = overlap.most_common(1)[0]
    needed = 1 if len(terms) <= 3 else max(2, -(-len(terms) // 5))
    if best_overlap >= needed:
        return brain.documents[pos].doc_id
    return None


def owner_model(brain: PersonalBrain) -> dict[str, Any]:
    """One-page model of the owner: 项目 / 偏好 / 禁忌 / 口吻.

    Explicit facts lead, each with confidence and evidence; category and
    affinity inferences follow, explicitly labelled 推断.  Where there is
    no evidence (e.g. voice with no style facts) it says so.
    """
    inverted: dict[str, list[int]] = {}
    for pos, d in enumerate(brain.documents):
        for term in _support_terms(d.title + " " + " ".join(d.headings)
                                   + " " + d.text[:2000]):
            inverted.setdefault(term, []).append(pos)
    sections: dict[str, list[dict[str, Any]]] = {
        key: [] for key, _, _ in _SECTIONS}
    kind_to_section = {kind: key for key, _, kinds in _SECTIONS for kind in kinds}
    for fact in sorted(_active_facts(brain),
                       key=lambda f: (-f["evidence"], -f["confidence"])):
        support = _supporting_doc(brain, fact["text"], inverted)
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
    if project_cats:
        for cat in project_cats:
            sections["projects"].append({
                "text": f"材料重心包含「{cat['category']}」"
                        f"（{cat['documents']} 篇，占 {cat['share']:.0%}）",
                "confidence": round(min(0.75, 0.4 + cat["share"]), 2),
                "inferred": True, "basis": "类目分布推断",
                "evidence_fact_id": None,
                "evidence_doc_ids": category_evidence(cat["category"])})
    elif distribution:
        # No project/work category: the biggest category is background
        # context, not a project.  Never relabel inbox/daily as 项目.
        cat = distribution[0]
        sections["background"].append({
            "text": f"未识别到明确项目目录；材料重心为「{cat['category']}」"
                    f"（{cat['documents']} 篇，占 {cat['share']:.0%}）",
            "confidence": round(min(0.6, 0.3 + cat["share"]), 2),
            "inferred": True, "basis": "类目分布推断（非项目类目）",
            "evidence_fact_id": None,
            "evidence_doc_ids": category_evidence(cat["category"])})
    feedback_count = len(brain.state["feedback"])
    for label, value in sorted(brain.state["category_affinity"].items(),
                               key=lambda kv: -kv[1]):
        if abs(value) < 0.05:
            continue
        # Negative affinity only means retrieval feedback down-weighted
        # the category; it is not a 禁忌.  Constraints come from
        # explicit constraint facts only.
        verb = "偏好" if value > 0 else "检索降权"
        sections["preferences"].append({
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


def _owner_markdown(r: dict[str, Any]) -> str:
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
                f"- {_md_escape(item['text'])}（置信度 {item['confidence']:.2f}；"
                f"{'推断' if item['inferred'] else '显式'}；{_md_escape(item['basis'])}；"
                f"证据：{', '.join(_md_escape(e) for e in evidence)}）")
        lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------- doctor
def doctor_e2e(brain: PersonalBrain, *,
               keep: bool = False) -> dict[str, Any]:
    """End-to-end loop proof on an isolated temporary state.

    Writes a probe memory into a throwaway brain over the real sources
    plus a probe document, then verifies rank recall, context-pack
    citation, learn write-back, forget (verified on disk), and
    disappearance.  Every file in the real state directory is hashed
    before/after to prove none was touched.  Corpora over 60 documents
    are sampled (stratified by label) so doctor does not retrain the
    full brain; the report states the sampled size.
    """
    from .personal import PersonalBrain  # lazy: avoid import cycle

    def state_snapshot() -> dict[str, str]:
        root = Path(brain.state_dir)
        if not root.exists():
            return {}
        return {str(f.relative_to(root)):
                hashlib.sha1(f.read_bytes()).hexdigest()
                for f in sorted(root.rglob("*")) if f.is_file()}

    real_snapshot_before = state_snapshot()
    token = f"pgnrprobe{secrets.token_hex(4)}"
    tmp = Path(tempfile.mkdtemp(prefix="pgnr-doctor-"))
    steps: list[dict[str, Any]] = []

    def record(step: str, ok: bool, detail: str) -> bool:
        steps.append({"step": step, "ok": bool(ok), "detail": detail})
        return bool(ok)

    probe_brain: PersonalBrain | None = None
    probe_doc_id: str | None = None
    sampled: int | None = None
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
        sources: list[str | Path] = [*brain.sources, str(probe_dir)]
        if len(brain.documents) > 60:
            # Stratified sample written to the temp dir: full retraining
            # a thousand-document brain makes doctor time out.
            by_label: dict[str, list[Document]] = {}
            for d in brain.documents:
                by_label.setdefault(d.label, []).append(d)
            chosen: list[Document] = []
            round_no = 0
            while len(chosen) < 60:
                progressed = False
                for label in sorted(by_label):
                    if round_no < len(by_label[label]) and len(chosen) < 60:
                        chosen.append(by_label[label][round_no])
                        progressed = True
                if not progressed:
                    break
                round_no += 1
            sample_dir = tmp / "sample"
            for d in chosen:
                rel = Path(d.doc_id)
                if rel.suffix != ".md":
                    rel = rel.with_suffix(".md")
                target = sample_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_text(d.text, encoding="utf-8")
            sampled = len(chosen)
            sources = [str(sample_dir), str(probe_dir)]
        try:
            probe_brain = PersonalBrain(sources, tmp / "state")
            fact = probe_brain.remember(
                f"doctor probe preference {token}: answer with evidence first",
                kind="preference", source="doctor-e2e")
            # Locate by the unique probe token, not the file name: the
            # real corpus may contain its own doctor-probe.md.
            probe_doc_id = next(d.doc_id for d in probe_brain.documents
                                if token in d.text)
            record("write test memory",
                   (tmp / "state" / "brain_state.json").exists()
                   and fact["id"] in {f["id"] for f in probe_brain.state["facts"]},
                   f"fact {fact['id']} in isolated state {tmp / 'state'}")
        except Exception as exc:  # noqa: BLE001 - doctor boundary:
            # each step reports its failure instead of crashing the
            # whole self-check; broad on purpose, detail stays local.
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
                # Verify on disk, not only in memory: the forgotten
                # token must be gone from persisted facts/affinities.
                on_disk = json.loads((tmp / "state" / "brain_state.json")
                                     .read_text(encoding="utf-8"))
                disk_clean = (
                    token not in json.dumps(on_disk.get("facts", []),
                                            ensure_ascii=False)
                    and not any(token in str(k) for k in
                                on_disk.get("entity_affinity", {}))
                    and not any(token in str(k) for k in
                                on_disk.get("category_affinity", {})))
                record("confirm disappearance",
                       residual["learned_residual_total"] == 0
                       and not in_profile and disk_clean,
                       f"learned_residual_total="
                       f"{residual['learned_residual_total']}, "
                       f"in explicit memory: {in_profile}, "
                       f"on disk clean: {disk_clean}")
            except Exception as exc:  # noqa: BLE001
                record("forget", False, repr(exc))
                record("confirm disappearance", False, "not run: forget failed")
        else:
            for step in ("rank recall", "context_pack citation",
                         "learn write-back", "forget", "confirm disappearance"):
                record(step, False, "not run: probe brain failed to start")

        untouched = state_snapshot() == real_snapshot_before
        record("real brain untouched", untouched,
               "all real state files unchanged" if untouched
               else "real state files CHANGED during doctor e2e")
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)

    report = {"ok": all(s["ok"] for s in steps), "steps": steps,
              "isolated_state": str(tmp / "state"),
              "isolated_state_kept": keep,
              "sampled_documents": sampled,
              "note": ("probe ran on a temporary state over a stratified "
                       f"sample of {sampled} documents plus a probe "
                       "document; the real brain was not written"
                       if sampled else
                       "probe ran on a temporary state over the real "
                       "sources plus a probe document; the real brain "
                       "was not written")}
    report["markdown"] = "\n".join(
        ["# Doctor 端到端自检", ""]
        + [f"- {'PASS' if s['ok'] else 'FAIL'} {s['step']} — {_md_escape(s['detail'])}"
           for s in steps]
        + ["", f"> {report['note']}", ""])
    return report
