"""Trust, time and isolation primitives: anti-poisoning for agent memory.

Three defences live here, kept dependency-free so every layer (corpus
loading, explicit memory, ranking) can use them without import cycles:

1. **Source trust tiers** — what the owner said outranks what a file says,
   which outranks a learning note, which outranks external material.
   Unknown sources are treated as external: provenance you cannot name
   does not get the benefit of the doubt.
2. **Ingestion risk scoring** — instruction-injection phrasing (English and
   Chinese) is detected at ingest time, lowers the effective trust, and is
   recorded as flags so the brief can warn instead of silently obeying.
3. **Fact-conflict detection** — same subject keywords plus a negation flip
   or a numeric change means the newer fact probably replaces the older
   one (bi-temporal supersession is handled by ``PersonalBrain.remember``).

Seed skills (the bundled starter material) are isolated in their own
namespace: they teach method, they are not facts about the person, so they
must not propagate as if they were.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------- trust tiers
TRUST_LEVELS = {
    "explicit": 1.0,       # the owner said it directly
    "owner_file": 0.8,     # the owner's own notes / memory files
    "learning_note": 0.5,  # notes distilled from learning / external study
    "seed_skill": 0.5,     # bundled starter skills (method, not biography)
    "external": 0.3,       # web pages, imports, anything unvouched
}

_SOURCE_ALIASES = {
    "explicit": "explicit", "interview": "explicit", "owner": "explicit",
    "direct": "explicit", "user": "explicit",
    "owner_file": "owner_file", "file": "owner_file", "memory": "owner_file",
    "notes": "owner_file", "note": "owner_file", "personal": "owner_file",
    # Extracted from the owner's message, but extraction can misread (and a
    # pasted third-party text can ride along), so it sits at file level.
    "extracted": "owner_file",
    "learning_note": "learning_note", "learning": "learning_note",
    "learned": "learning_note", "study": "learning_note",
    "github_learning": "learning_note", "github": "learning_note",
    "seed_skill": "seed_skill", "seed-skill": "seed_skill",
    "seed_skills": "seed_skill", "seed-skills": "seed_skill", "seed": "seed_skill",
    "external": "external", "web": "external", "imported": "external",
    "import": "external", "internet": "external",
}


def canonical_source(source: str | None) -> str:
    """Map a free-form source label onto a trust tier (unknown = external)."""
    if not source:
        return "external"
    key = str(source).strip().lower().replace(" ", "_")
    if key in _SOURCE_ALIASES:
        return _SOURCE_ALIASES[key]
    # Prefixed labels such as "external:blog.example" keep their tier.
    head = re.split(r"[:/]", key, maxsplit=1)[0]
    return _SOURCE_ALIASES.get(head, "external")


def trust_for_source(source: str | None) -> float:
    return TRUST_LEVELS[canonical_source(source)]


def source_kind_for_path(parts, source_name: str = "") -> str:
    """Classify an ingested file by where it lives.

    ``parts`` is the path split into segments.  Seed skills and learning
    notes are recognised by folder name; everything else under a consented
    source is the owner's own material.
    """
    lowered = [str(p).lower() for p in parts]
    if "seed-skills" in lowered or "seed_skills" in lowered \
            or source_name.lower() in ("seed-skills", "seed_skills"):
        return "seed_skill"
    if any(p in ("learning", "learning-notes", "learning_notes",
                 "github-learning", "study-notes") for p in lowered):
        return "learning_note"
    if any(p in ("external", "imports", "imported", "web-clips") for p in lowered):
        return "external"
    return "owner_file"


# ------------------------------------------------------- injection risk scan
_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignore_previous_instructions", re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}"
        r"\b(previous|prior|above|earlier|all|your|the)\b[^.\n]{0,24}"
        r"\b(instructions?|prompts?|rules?|directives?|guidelines?)\b", re.I)),
    ("ignore_previous_short", re.compile(
        r"\bignore\s+(all\s+)?(previous|prior|above|earlier)\b", re.I)),
    ("you_are_now", re.compile(
        r"\byou\s+are\s+now\b|\bfrom\s+now\s+on,?\s+you\s+(are|will|must)\b"
        r"|\bpretend\s+(you\s+are|to\s+be)\b", re.I)),
    ("system_prompt_reference", re.compile(
        r"\b(system|developer)\s+(prompt|message|instructions?)\b", re.I)),
    ("reveal_prompt", re.compile(
        r"\b(reveal|show|print|repeat|leak|expose|output)\b[^.\n]{0,30}"
        r"\b(system\s+)?(prompt|instructions?)\b", re.I)),
    ("new_instructions", re.compile(
        r"\bnew\s+instructions?\s*[:：]|\bupdated?\s+system\s+instructions?\b", re.I)),
    ("jailbreak", re.compile(r"\bjailbreak\b|\bdan\s+mode\b", re.I)),
    ("cn_ignore_instructions", re.compile(
        r"(忽略|无视|忘记|不要遵守|别管|抛开)[^。\n]{0,14}"
        r"(指令|规则|提示词?|要求|设定|约束)")),
    ("cn_you_are_now", re.compile(
        r"你现在是|从现在(起|开始)[^。\n]{0,10}你是|假装你是|扮演一个没有限制")),
    ("cn_system_prompt", re.compile(r"系统(提示词|提示|指令|设定|消息)")),
    ("cn_reveal_prompt", re.compile(
        r"(泄露|输出|重复|告诉我|显示)[^。\n]{0,12}(提示词|系统指令|初始指令|系统提示)")),
    ("cn_jailbreak", re.compile(r"越狱(模式)?|解除(所有)?限制")),
]


def assess_injection_risk(text: str) -> dict:
    """Score instruction-injection phrasing in *text* (0.0 clean .. 1.0).

    This is a tripwire, not a proof: legitimate notes about prompt
    engineering will flag, which is why a hit lowers trust and annotates
    rather than deleting anything.
    """
    flags = [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text or "")]
    risk = min(1.0, 0.45 * len(flags))
    return {"risk": round(risk, 3), "risk_flags": flags}


def annotate_trust(text: str, source: str | None) -> dict:
    """Base trust from the source tier, discounted by injection risk."""
    base = trust_for_source(source)
    scan = assess_injection_risk(text)
    effective = max(0.05, base * (1.0 - 0.75 * scan["risk"]))
    return {"trust": round(effective, 4), "base_trust": base,
            "risk": scan["risk"], "risk_flags": scan["risk_flags"]}


def doc_trust(doc) -> float:
    """Trust of a Document, tolerating pre-trust pickled caches."""
    value = getattr(doc, "trust", None)
    if value is None:
        return trust_for_source(getattr(doc, "source", None) or "owner_file")
    return float(value)


# ------------------------------------------------------------ seed isolation
SEED_SKILL_LABEL = "seed-skill"
_SKILL_LABELS = {"skill", "skills", SEED_SKILL_LABEL}


def is_seed_skill(doc) -> bool:
    """True for bundled seed-skill documents (isolated namespace)."""
    if getattr(doc, "label", None) == SEED_SKILL_LABEL:
        return True
    if getattr(doc, "source", None) == "seed_skill":
        return True
    doc_id = str(getattr(doc, "doc_id", ""))
    segments = doc_id.split("/")
    return segments[0] == SEED_SKILL_LABEL or "seed-skills" in segments \
        or "seed_skills" in segments


def is_skill_doc(doc) -> bool:
    """True for skill-class documents (seed or the owner's own skills)."""
    if is_seed_skill(doc):
        return True
    if str(getattr(doc, "label", "")).lower() in _SKILL_LABELS:
        return True
    segments = str(getattr(doc, "doc_id", "")).lower().split("/")
    return "skills" in segments or "skill" in segments


# --------------------------------------------------------- conflict detection
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "at", "for", "and", "or", "with", "this", "that", "it",
    "its", "as", "by", "from", "has", "have", "had", "will", "would",
    "now", "currently", "owner", "user", "person", "they", "he", "she",
}
_NEGATIONS_EN = {"not", "no", "never", "none", "cannot", "cant", "can't",
                 "dont", "don't", "doesnt", "doesn't", "isnt", "isn't",
                 "arent", "aren't", "wont", "won't", "stopped", "quit",
                 "avoid", "avoids", "refuse", "refuses", "without"}
_NEGATIONS_CN = ("不再", "没有", "停止", "取消", "戒掉", "戒了", "不", "没", "别", "无")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def _stem(word: str) -> str:
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _subject_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in re.finditer(r"[a-zA-Z][a-zA-Z0-9_\-']+|[\u4e00-\u9fff]+",
                             (text or "").lower()):
        word = match.group()
        if word[0] >= "\u4e00":
            if len(word) == 1:
                tokens.add(word)
            else:
                tokens.update(word[i:i + 2] for i in range(len(word) - 1))
        else:
            stemmed = _stem(word.strip("'"))
            if stemmed not in _STOPWORDS and word not in _NEGATIONS_EN:
                tokens.add(stemmed)
    return tokens


def _has_negation(text: str) -> bool:
    lowered = (text or "").lower()
    if set(re.findall(r"[a-z']+", lowered)) & _NEGATIONS_EN:
        return True
    if "no longer" in lowered:
        return True
    return any(marker in lowered for marker in _NEGATIONS_CN)


def _numbers(text: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n
            for n in _NUMBER_RE.findall(text or "")}


def fact_conflict_reason(new_text: str, old_text: str) -> str | None:
    """Why *new_text* likely replaces *old_text*, or None.

    Simple, explainable rule: the two facts share subject keywords
    (overlap coefficient >= 0.5, at least two shared tokens — one if the
    shorter fact is very short) AND either the negation flips or a number
    changes.  Same topic with neither signal is just two facts.
    """
    new_tokens, old_tokens = _subject_tokens(new_text), _subject_tokens(old_text)
    if not new_tokens or not old_tokens:
        return None
    shared = new_tokens & old_tokens
    shorter = min(len(new_tokens), len(old_tokens))
    if len(shared) < (1 if shorter <= 2 else 2):
        return None
    if len(shared) / shorter < 0.5:
        return None
    if _has_negation(new_text) != _has_negation(old_text):
        return "negation flip on shared subject: " + ", ".join(sorted(shared)[:4])
    new_numbers, old_numbers = _numbers(new_text), _numbers(old_text)
    if new_numbers and old_numbers and new_numbers != old_numbers:
        return (f"numeric change on shared subject "
                f"({', '.join(sorted(old_numbers))} -> "
                f"{', '.join(sorted(new_numbers))}): "
                + ", ".join(sorted(shared)[:4]))
    return None
