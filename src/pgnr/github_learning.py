"""Conditional GitHub learning task: the agent keeps getting better.

The originator's own agent learns on GitHub in scored rounds — high-star
first, adopt only above a threshold, audit before use, verify by real call,
report what was learned.  This module packages that discipline for any
agent that installs the skill:

- **Conditions** decide *when* a learning round runs (maturity low, feedback
  plateau, new domain, scheduled cadence) — never silently, never unbounded.
- **Scoring** ranks candidate repositories (stars, recency, licence, docs).
- **Audit gate** rejects archived/unlicensed/duplicate capabilities.
- **Ingestion** saves the repo's README/docs as a cited learning note into
  the brain's sources, so the graph trains on it like everything else.
  Learning a repo is reading it; installing/running its code is a separate
  decision for the person.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

LEARNING_TRACKS: dict[str, str] = {
    "agent-frameworks": "AI agent framework language:python stars:>3000",
    "agent-memory": "agent memory knowledge graph language:python stars:>1000",
    "rag-retrieval": "RAG retrieval reranking language:python stars:>2000",
    "multi-agent": "multi-agent orchestration language:python stars:>2000",
    "agent-evaluation": "LLM evaluation agent testing language:python stars:>1000",
    "browser-agents": "browser agent automation language:python stars:>2000",
    "coding-agents": "coding agent AI pair programming stars:>3000",
    "agent-tools": "MCP server agent tools language:python stars:>1000",
}

# Well-known starting points when the API is unreachable.  Names only —
# statistics are fetched live or reported unknown, never invented.
SEED_REPOS = [
    "langchain-ai/langchain", "langchain-ai/langgraph",
    "microsoft/autogen", "crewAIInc/crewAI", "openai/openai-agents-python",
    "run-llama/llama_index", "mem0ai/mem0", "getzep/graphiti",
    "letta-ai/letta", "browser-use/browser-use",
    "huggingface/smolagents", "pydantic/pydantic-ai",
    "stanfordnlp/dspy", "agno-agi/agno",
]

_OK_LICENCES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause",
                "ISC", "MPL-2.0", "Unlicense", "CC0-1.0"}


def should_learn(profile: dict, *, days_since_last_round: float | None = None,
                 new_domain: bool = False, cadence_days: float = 7.0) -> dict:
    """Conditional trigger for a GitHub learning round."""
    reasons = []
    maturity = profile.get("maturity", {}).get("score", 0)
    if maturity < 40:
        reasons.append(f"maturity {maturity:.0f}/100 is low — seed material "
                       "plus GitHub learning accelerates day-one usefulness")
    if new_domain:
        reasons.append("person started a new domain the brain knows little about")
    if days_since_last_round is None:
        reasons.append("no GitHub learning round has run yet")
    elif days_since_last_round >= cadence_days:
        reasons.append(f"{days_since_last_round:.0f} days since last round "
                       f"(cadence {cadence_days:.0f}d)")
    feedback = profile.get("interactions_learned_from", profile.get("interactions", 0))
    if feedback >= 20 and maturity < 70:
        reasons.append("feedback is flowing but maturity is mid-range — "
                       "new methods can still move the needle")
    return {"learn": bool(reasons), "reasons": reasons,
            "cadence_days": cadence_days,
            "guardrails": ["score >= 60 to adopt", "audit licence/activity",
                           "dedupe by capability", "reading != installing code",
                           "report learned/verified/connected/still-missing"]}


def score_repo(repo: dict) -> dict:
    """0-100 adoption score; >=60 adopt, below reject (originator's rule)."""
    stars = repo.get("stargazers_count") or 0
    score = min(40.0, stars / 1000.0)                      # popularity, capped
    licence = (repo.get("license") or {}).get("spdx_id")
    if licence in _OK_LICENCES:
        score += 20
    elif licence:
        score += 5
    pushed = repo.get("pushed_at") or ""
    try:
        age_days = (datetime.now(timezone.utc)
                    - datetime.fromisoformat(pushed.replace("Z", "+00:00"))).days
        score += 20 if age_days <= 90 else 12 if age_days <= 365 else 4
    except ValueError:
        age_days = None
    if repo.get("description"):
        score += 10
    if repo.get("topics"):
        score += 10
    if repo.get("archived"):
        score = min(score, 20)
    return {"repo": repo.get("full_name"), "score": round(score, 1),
            "adopt": score >= 60, "stars": stars, "licence": licence,
            "age_days": age_days, "archived": bool(repo.get("archived"))}


def audit_repo(repo: dict, known_capabilities: list[str] | None = None) -> dict:
    """Pre-learning audit: licence, activity, capability duplication."""
    scored = score_repo(repo)
    problems = []
    if repo.get("archived"):
        problems.append("archived repository")
    if not (repo.get("license") or {}).get("spdx_id"):
        problems.append("no licence declared — read for ideas only, do not copy code")
    name = (repo.get("full_name") or "").lower()
    for capability in known_capabilities or []:
        if capability.lower() in name:
            problems.append(f"capability already covered: {capability} "
                            "(adopt only if clearly stronger, then replace)")
    return {**scored, "problems": problems,
            "verdict": "adopt" if scored["adopt"] and not problems else
                       "read-only" if scored["score"] >= 40 else "skip"}


def search_github(track: str, *, limit: int = 10, token: str | None = None,
                  fetcher=None) -> dict:
    """Search a learning track via the public GitHub API (token optional)."""
    query = LEARNING_TRACKS.get(track, track)
    url = ("https://api.github.com/search/repositories?q="
           + urllib.request.quote(query) + f"&sort=stars&per_page={limit}")
    headers = {"Accept": "application/vnd.github+json",
               "User-Agent": "pgnr-personal-brain"}
    token = token or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    fetch = fetcher or (lambda u: urllib.request.urlopen(
        urllib.request.Request(u, headers=headers), timeout=20).read())
    try:
        payload = json.loads(fetch(url))
        repos = payload.get("items", [])
        return {"track": track, "query": query, "online": True,
                "results": [audit_repo(r) for r in repos]}
    except Exception as exc:  # offline / rate-limited: honest fallback
        return {"track": track, "query": query, "online": False,
                "error": f"{type(exc).__name__}: {exc}",
                "results": [{"repo": name, "score": None, "adopt": None,
                             "verdict": "unknown-offline",
                             "problems": ["statistics not fetched; do not invent"]}
                            for name in SEED_REPOS[:limit]]}


def plan_learning(profile: dict, *, rounds: int = 5,
                  days_since_last_round: float | None = None,
                  new_domain: bool = False) -> dict:
    """A bounded learning plan: conditions, tracks in rotation, guardrails."""
    trigger = should_learn(profile, days_since_last_round=days_since_last_round,
                           new_domain=new_domain)
    tracks = list(LEARNING_TRACKS)
    rotation = [tracks[i % len(tracks)] for i in range(rounds)]
    return {"trigger": trigger, "rounds": rounds, "track_rotation": rotation,
            "per_round": ["search track (high-star first)",
                          "score + audit candidates; adopt >= 60 only",
                          "dedupe by capability against existing skills",
                          "ingest README/docs as cited learning note",
                          "rebuild brain; smoke query the new material",
                          "report: learned / verified / connected / still missing"],
            "schedule_examples": {
                "cron": "0 9 * * 1  pgnr learn plan --rounds 5 --state ~/.pgnr",
                "note": "Weekly by default; daily is fine for power users. "
                        "Learning reads public docs; installing code needs "
                        "the person's approval."}}


_REPO_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_MAX_DOWNLOAD = 200 * 1024


def _fetch_capped(url: str, fetcher=None) -> bytes:
    """Fetch at most _MAX_DOWNLOAD bytes (streaming, never unbounded)."""
    if fetcher is not None:
        data = fetcher(url)
        if isinstance(data, str):
            data = data.encode()
        return data[:_MAX_DOWNLOAD]
    request = urllib.request.Request(
        url, headers={"Accept": "application/vnd.github+json",
                      "User-Agent": "pgnr-personal-brain"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.read(_MAX_DOWNLOAD)


def ingest_repo_note(full_name: str, dest_dir: str | Path, *,
                     fetcher=None, max_chars: int = 20000) -> Path:
    """Save a repo's README as a cited learning note for the brain.

    Provenance header first, content capped, credentials redacted by the
    brain's sanitiser at ingestion.  This is reading, not installing.
    The repo name is validated, the repo is audited first (archived repos
    are refused), and downloads are size-capped while streaming.
    """
    if not _REPO_NAME.match(full_name) or ".." in full_name:
        raise ValueError(f"invalid repo name (want owner/name): {full_name!r}")
    meta_raw = _fetch_capped(f"https://api.github.com/repos/{full_name}", fetcher)
    try:
        meta = json.loads(meta_raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        meta = {}
    if isinstance(meta, dict) and meta.get("archived"):
        raise ValueError(f"refusing to ingest archived repository: {full_name}")
    url = f"https://raw.githubusercontent.com/{full_name}/HEAD/README.md"
    text = _fetch_capped(url, fetcher).decode("utf-8", errors="ignore")
    dest = Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", full_name).strip("-").lower()
    path = dest / f"github-{slug}.md"
    header = (f"# GitHub learning note: {full_name}\n\n"
              f"Source: https://github.com/{full_name} (README, fetched "
              f"{datetime.now(timezone.utc).date().isoformat()}). "
              "Learned by reading; code not installed. "
              "Related: github-learning, agent-workflow.\n\n")
    path.write_text(header + text[:max_chars], encoding="utf-8")
    return path
