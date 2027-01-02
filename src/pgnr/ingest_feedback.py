"""Ingest/feedback helpers: cost estimates, entity alias clustering, MCP config.

Kept separate from ``personal`` / ``discovery`` so the four mechanisms here
(implicit-feedback attribution support, layered ingest estimates, entity
merging, one-click MCP config) can be unit-tested without building a brain.

Everything is local and deterministic: no network, no model calls.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

# --------------------------------------------------------------------------
# 2. Ingest cost / time estimate (shown BEFORE anything is ingested)
# --------------------------------------------------------------------------
# Formula (also returned verbatim in every estimate so users can audit it):
#
#   full ingest seconds  = 1.5 + 0.020*docs + 0.80*MB
#       (fixed startup + per-file read/tokenise/dedupe + per-MB parse/TF-IDF)
#   fast (skeleton) secs = 0.3 + 0.002*docs + 0.02*effective_MB
#       where effective_MB = min(MB, docs * 16 KiB) because skeleton mode
#       only reads a 16 KiB head per file (title/headings/entities).
#   train seconds        = rounds * (0.02 + 0.0005*docs + 1e-7*docs^2)
#       (per weight-search round: feature build is linear in docs for the
#       propagation, quadratic for the doc-doc score matrices)
#   memory MB            = 100 + 3*MB_text + 24*docs^2/1e6 + 0.01*docs
#       (interpreter+sklearn base, sanitised text copies, six float32
#       doc-doc base-score matrices = 6*4 bytes per doc pair, embeddings)
#
# These are planning estimates from file count/size only, calibrated to be
# the right order of magnitude on a laptop CPU — not a promise.  The
# quadratic memory term is real: it is why very large corpora should start
# with ``onboard --fast`` and why the estimate is shown before consent.

_ESTIMATE_FORMULA = (
    "full_s=1.5+0.020*docs+0.80*MB; "
    "fast_s=0.3+0.002*docs+0.02*min(MB,docs*16KiB); "
    "train_s=rounds*(0.02+0.0005*docs+1e-7*docs^2); "
    "memory_MB=100+3*MB+24*docs^2/1e6+0.01*docs"
)


def estimate_ingest(documents: int, total_bytes: int, *, fast: bool = False,
                    train_rounds: int = 60) -> dict:
    """Estimate ingest time/memory from file count and size alone.

    See the formula block above.  ``fast=True`` estimates the skeleton
    ingest (head-only reads, no full-text chunking, no weight search), so
    its train component is zero.
    """
    docs = max(int(documents), 0)
    megabytes = max(int(total_bytes), 0) / 1e6
    if fast:
        effective_mb = min(megabytes, docs * 16 * 1024 / 1e6)
        ingest_s = 0.3 + 0.002 * docs + 0.02 * effective_mb
        train_s = 0.0
    else:
        ingest_s = 1.5 + 0.020 * docs + 0.80 * megabytes
        train_s = train_rounds * (0.02 + 0.0005 * docs + 1e-7 * docs * docs) \
            if train_rounds > 0 else 0.0
    memory_mb = 100 + 3 * megabytes + 24 * docs * docs / 1e6 + 0.01 * docs
    return {
        "mode": "skeleton" if fast else "full",
        "documents": docs,
        "megabytes": round(megabytes, 2),
        "ingest_seconds": round(ingest_s, 1),
        "train_seconds": round(train_s, 1),
        "total_seconds": round(ingest_s + train_s, 1),
        "memory_mb": round(memory_mb, 1),
        "formula": _ESTIMATE_FORMULA,
        "note": "planning estimate from file count/size only (laptop CPU, "
                "order of magnitude); memory is dominated by the doc-doc "
                "score matrices, hence the docs^2 term",
    }


# --------------------------------------------------------------------------
# 3. Entity alias clustering
# --------------------------------------------------------------------------
# Three merge signals, union-find over all of them:
#   a) case / separator normalisation: "Graph-Neural" == "graph_neural"
#      == "graph neural" (lowercase, drop [-_ ] separators);
#   b) a small zh<->en table for common concepts (风险 == risk);
#   c) edit distance <= 1 with both names length >= 4 and the same first
#      letter (embedding/embeddings, visualisation/visualization).
#      The length floor keeps cat/cats, ai/aid apart; the shared first
#      letter keeps graph/craph-style accidents out.  One refinement:
#      same-length substitution merges additionally need length >= 6,
#      because short substitutions are usually distinct words, not
#      aliases (data/date, risk/rise), while insertion/deletion at
#      length >= 4 is the classic plural/typo alias (risk/risks).
#      Candidates are found by deletion-neighbourhood
#      bucketing (SymSpell-style), never an O(n^2) scan, so tens of
#      thousands of entities cluster in well under a second.
# Canonical member: highest frequency if frequencies are given, then the
# English table target for zh/en pairs, then shortest, then alphabetical —
# fully deterministic for the same input.

ZH_EN_ALIASES: dict[str, str] = {
    "人工智能": "ai", "机器学习": "machine-learning", "深度学习": "deep-learning",
    "反洗钱": "aml", "风险": "risk", "合规": "compliance", "检索": "retrieval",
    "图谱": "graph", "向量": "vector", "嵌入": "embedding", "模型": "model",
    "数据": "data", "安全": "security", "隐私": "privacy", "记忆": "memory",
    "技能": "skill", "智能体": "agent", "代理": "agent", "训练": "training",
    "推理": "inference", "语料": "corpus", "文档": "document", "笔记": "notes",
    "财务": "finance", "交易": "trading", "投资": "investment", "银行": "bank",
    "支付": "payment", "审计": "audit", "欺诈": "fraud", "加密": "crypto",
    "区块链": "blockchain", "语言": "language", "中文": "chinese",
    "英文": "english", "项目": "project", "决策": "decision", "管理": "management",
    "自动化": "automation", "可视化": "visualisation", "评估": "evaluation",
    "知识": "knowledge", "学习": "learning", "神经": "neural", "网络": "network",
    "价格": "pricing", "客户": "customer", "产品": "product", "市场": "market",
}


def _normalise_entity(name: str) -> str:
    return re.sub(r"[-_\s]+", "", name.strip().lower())


def _edit_distance_le1(a: str, b: str) -> bool:
    """True if Levenshtein(a, b) <= 1.  Early-exit, no DP table needed."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:  # substitution
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = j = diffs = 0  # a is the shorter string; one insertion allowed
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def cluster_entities(names, frequencies: dict | None = None) -> dict:
    """Cluster entity aliases; return {canonical: [members...]} (size >= 2).

    ``names`` are the raw entity strings as they appear in the graph;
    members are returned verbatim so callers can build an alias->canonical
    map.  Singletons are omitted.
    """
    unique = sorted({str(n) for n in names if str(n).strip()})
    parent = {n: n for n in unique}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # (a) case / separator normalisation + (b) zh-en table
    by_key: dict[str, list[str]] = {}
    for name in unique:
        by_key.setdefault(_normalise_entity(name), []).append(name)
        english = ZH_EN_ALIASES.get(name.strip())
        if english:
            by_key.setdefault(_normalise_entity(english), []).append(name)
    for group in by_key.values():
        for other in group[1:]:
            union(group[0], other)

    # (c) edit distance <= 1, length >= 4, same first letter.
    # Deletion neighbourhood: two strings within edit distance 1 share a
    # string obtainable by deleting <= 1 character from each.
    buckets: dict[str, list[str]] = {}
    for name in unique:
        norm = _normalise_entity(name)
        if len(norm) < 4:
            continue
        variants = {norm} | {norm[:i] + norm[i + 1:] for i in range(len(norm))}
        for variant in variants:
            buckets.setdefault(variant, []).append(name)
    checked: set[tuple[str, str]] = set()
    for group in buckets.values():
        if len(group) < 2:
            continue
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                pair = (a, b) if a < b else (b, a)
                if pair in checked:
                    continue
                checked.add(pair)
                na, nb = _normalise_entity(a), _normalise_entity(b)
                if (len(na) >= 4 and len(nb) >= 4 and na[0] == nb[0]
                        and (len(na) != len(nb) or len(na) >= 6)
                        and _edit_distance_le1(na, nb)):
                    union(a, b)

    clusters: dict[str, list[str]] = {}
    for name in unique:
        clusters.setdefault(find(name), []).append(name)

    freq = frequencies or {}
    english_targets = set(ZH_EN_ALIASES.values())

    def canonical(members: list[str]) -> str:
        return sorted(members, key=lambda m: (
            -freq.get(m, 0),
            0 if _normalise_entity(m) in
            {_normalise_entity(t) for t in english_targets} else 1,
            len(m), m))[0]

    return {canonical(members): sorted(members)
            for members in clusters.values() if len(members) >= 2}


# --------------------------------------------------------------------------
# 4. One-click MCP config
# --------------------------------------------------------------------------

def mcp_config_snippet(sources=None, state_dir: str = ".pgnr") -> dict:
    """Standard ``mcpServers`` JSON snippet for the PGNR MCP server.

    Paths are made absolute (``~`` expanded, relative state resolved
    against the current directory) so the snippet works whatever working
    directory the MCP host launches ``pgnr-mcp`` from.
    """
    raw_sources = list(sources) if sources else ["~/notes", "~/skills", "~/memory"]
    resolved = [str(Path(s).expanduser().resolve()) for s in raw_sources]
    return {
        "mcpServers": {
            "pgnr-personal-brain": {
                "command": "pgnr-mcp",
                "env": {
                    "PGNR_SOURCES": os.pathsep.join(resolved),
                    "PGNR_STATE": str(Path(state_dir).expanduser().resolve()),
                },
            }
        }
    }


def write_mcp_config(path, sources=None, state_dir: str = ".pgnr") -> dict:
    """Merge the PGNR entry into an existing MCP config file, in place.

    Only the ``pgnr-personal-brain`` key under ``mcpServers`` is set;
    every other server and top-level key is preserved.  A corrupt
    existing file is never overwritten — ValueError is raised and the
    file is left exactly as found.  The write is atomic (tmp + replace).
    """
    target = Path(path).expanduser()
    snippet = mcp_config_snippet(sources, state_dir)
    existing: dict = {}
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                f"existing MCP config {target} is not valid JSON ({exc}); "
                "refusing to overwrite it") from exc
        if not isinstance(existing, dict):
            raise ValueError(
                f"existing MCP config {target} is not a JSON object; "
                "refusing to overwrite it")
    servers = existing.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    merged = dict(existing)
    merged["mcpServers"] = {**servers, **snippet["mcpServers"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, target)
    return {"written_to": str(target),
            "merged": bool(servers),
            "servers": sorted(merged["mcpServers"]),
            "config": merged}
