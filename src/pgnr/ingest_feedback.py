"""Ingest/feedback helpers: cost estimates, entity alias clustering, MCP config.

Kept separate from ``personal`` / ``discovery`` so the mechanisms here
(layered ingest estimates, entity merging, one-click MCP config, and the
small validation/locking helpers shared by the HTTP and MCP adapters) can
be unit-tested without building a brain.

Everything is local and deterministic: no network, no model calls.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import re
import tempfile
import time
from pathlib import Path

try:  # POSIX file locking; the package targets POSIX hosts.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

# --------------------------------------------------------------------------
# Shared adapter validation / environment helpers (review items 35, 49, 50)
# --------------------------------------------------------------------------

MAX_TOP_K = 50
FACT_KINDS = ("fact", "preference", "goal", "style", "project", "person",
              "constraint")


def clamp_top_k(value, default: int = 8) -> int:
    """Clamp a caller-supplied ``top_k`` to [1, MAX_TOP_K] (both adapters)."""
    if isinstance(value, bool):
        return default
    try:
        return max(1, min(MAX_TOP_K, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default


def sources_from_env(env=None) -> list[str]:
    """Read source paths from the environment.

    ``PGNR_SOURCES_JSON`` (a JSON array of strings) is the canonical form:
    a Unix path may legally contain ``os.pathsep``, so joining/splitting on
    the separator can silently invent extra source directories.  The legacy
    ``PGNR_SOURCES`` separator-joined form is still read as a fallback for
    configs written before the JSON form existed, but nothing writes it.
    """
    env = os.environ if env is None else env
    raw_json = env.get("PGNR_SOURCES_JSON")
    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(
                "PGNR_SOURCES_JSON is not a JSON array of paths") from exc
        if (not isinstance(parsed, list)
                or not all(isinstance(s, str) and s for s in parsed)):
            raise ValueError(
                "PGNR_SOURCES_JSON must be a JSON array of non-empty strings")
        return list(parsed)
    return [s for s in env.get("PGNR_SOURCES", "").split(os.pathsep) if s]


@contextlib.contextmanager
def state_file_lock(state_dir, *, timeout: float = 10.0):
    """Cross-process lock around one brain operation (review item 34).

    The HTTP handler lock is process-local; when HTTP and MCP share one
    ``PGNR_STATE`` they must also serialise against each other, or two
    writers can tear the checkpoint.  Both adapters take this advisory
    ``flock`` on ``<state>/.pgnr-adapter.lock`` around every brain call.
    A brain without a usable ``state_dir`` (test doubles) is a no-op.
    """
    if state_dir is None or fcntl is None:
        yield
        return
    directory = Path(state_dir).expanduser()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd = os.open(directory / ".pgnr-adapter.lock",
                     os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        yield
        return
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "brain state is busy in another process") from None
                time.sleep(0.02)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def confirmation_ok(state_dir, token, action: str) -> bool:
    """Human-confirmation gate for destructive adapter calls (item 53).

    Off unless ``PGNR_REQUIRE_CONFIRMATION=1``.  When on, the person must
    have pre-created ``<state>/.pgnr-confirm-<action>`` containing a token,
    and the caller must present that token; an agent that only has tool
    access (prompt-injected or not) cannot invent it.  The comparison is
    constant-time and the token is never echoed.
    """
    if os.environ.get("PGNR_REQUIRE_CONFIRMATION") != "1":
        return True
    if state_dir is None or not isinstance(token, str) or not token:
        return False
    try:
        expected = (Path(state_dir).expanduser()
                    / f".pgnr-confirm-{action}").read_text(
                        encoding="utf-8").strip()
    except OSError:
        return False
    return bool(expected) and hmac.compare_digest(token, expected)


# --------------------------------------------------------------------------
# Ingest cost / time estimate (shown BEFORE anything is ingested)
# --------------------------------------------------------------------------
# The estimate models what the code actually builds (review items 30, 59):
# a relation-aware GNN trained full-batch with Adam (hidden 128, 3 layers,
# ~300 epochs by default) plus ONE float32 doc-doc score matrix, not six
# dense matrices.  Nodes/edges are estimated from the document count
# (documents + chunks + entities + categories ≈ 4 nodes/doc, ≈ 24 directed
# edges/doc).  Skeleton (fast) mode builds neither the GNN nor the doc-doc
# matrix, so its memory has no docs^2 term at all.  Every coefficient lives
# in _ESTIMATE_COEFFS and the human-readable formula string is generated
# from that same dict, so the two cannot drift apart.

_ESTIMATE_COEFFS = {
    "base_mb": 100.0,               # interpreter + numpy/sklearn
    "text_mb_per_mb": 3.0,          # sanitised text copies
    "doc_doc_bytes": 4.0,           # one float32 doc-doc matrix
    "nodes_per_doc": 4.0,
    "edges_per_doc": 24.0,
    "hidden_dim": 128,
    "layers": 3,
    "gnn_epochs": 300,
    # activations (layers+1) + params/Adam m/v (3) float64 node matrices
    "gnn_node_matrices": 7.0,
    "edge_bytes": 24.0,             # src/dst/weight per directed edge
    "full_fixed_s": 1.5,
    "full_s_per_doc": 0.020,
    "full_s_per_mb": 0.80,
    "fast_fixed_s": 0.3,
    "fast_s_per_doc": 0.002,
    "fast_s_per_mb": 0.02,
    "skeleton_head_kib": 16,
    # weight-search round: linear feature build + quadratic doc-doc pass
    "search_s_per_doc": 0.0005,
    "search_s_per_doc2": 1e-7,
    "search_fixed_s": 0.02,
    # one GNN epoch ≈ edges*layers*hidden multiply-adds, laptop CPU rate
    "gnn_s_per_edge_layer_hidden": 2e-9,
}


def _estimate_formula(fast: bool) -> str:
    c = _ESTIMATE_COEFFS
    gnn_mb_per_doc = (c["nodes_per_doc"] * c["hidden_dim"] * 8
                      * c["gnn_node_matrices"] / 1e6)
    edge_mb_per_doc = c["edges_per_doc"] * c["edge_bytes"] / 1e6
    if fast:
        return (
            f"fast_s={c['fast_fixed_s']}+{c['fast_s_per_doc']}*docs"
            f"+{c['fast_s_per_mb']}*min(MB,docs*{c['skeleton_head_kib']}KiB); "
            f"train_s=0 (no GNN, no weight search); "
            f"memory_MB={c['base_mb']:.0f}+{c['text_mb_per_mb']:.0f}*MB_head"
            f"+0*docs^2 (skeleton builds no doc-doc matrix, no GNN)")
    return (
        f"full_s={c['full_fixed_s']}+{c['full_s_per_doc']}*docs"
        f"+{c['full_s_per_mb']}*MB; "
        f"train_s=rounds*({c['search_fixed_s']}+{c['search_s_per_doc']}*docs"
        f"+{c['search_s_per_doc2']}*docs^2)"
        f"+gnn_epochs*edges*layers*hidden*{c['gnn_s_per_edge_layer_hidden']} "
        f"(epochs={c['gnn_epochs']}, edges~{c['edges_per_doc']:.0f}*docs, "
        f"layers={c['layers']}, hidden={c['hidden_dim']}); "
        f"memory_MB={c['base_mb']:.0f}+{c['text_mb_per_mb']:.0f}*MB"
        f"+{c['doc_doc_bytes']:.0f}*docs^2/1e6"
        f"+{gnn_mb_per_doc:.4f}*docs (GNN node matrices)"
        f"+{edge_mb_per_doc:.6f}*docs (edge table)")


def estimate_ingest(documents: int, total_bytes: int, *, fast: bool = False,
                    train_rounds: int = 60) -> dict:
    """Estimate ingest time/memory from file count and size alone.

    ``fast=True`` estimates the skeleton ingest (head-only reads, no
    full-text chunking, no GNN, no weight search), so its train component
    is zero and its memory carries no quadratic term.  Negative inputs are
    caller bugs and raise instead of being silently clamped to zero.
    """
    for name, value in (("documents", documents),
                        ("total_bytes", total_bytes),
                        ("train_rounds", train_rounds)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if value < 0:
            raise ValueError(f"{name} must be >= 0")
    c = _ESTIMATE_COEFFS
    docs = int(documents)
    megabytes = int(total_bytes) / 1e6
    nodes = c["nodes_per_doc"] * docs
    edges = c["edges_per_doc"] * docs
    if fast:
        effective_mb = min(megabytes,
                           docs * c["skeleton_head_kib"] * 1024 / 1e6)
        ingest_s = (c["fast_fixed_s"] + c["fast_s_per_doc"] * docs
                    + c["fast_s_per_mb"] * effective_mb)
        train_s = 0.0
        memory_mb = c["base_mb"] + c["text_mb_per_mb"] * effective_mb
        components = {"base_mb": c["base_mb"],
                      "text_mb": round(c["text_mb_per_mb"] * effective_mb, 2),
                      "doc_doc_mb": 0.0, "gnn_mb": 0.0, "edge_mb": 0.0}
    else:
        ingest_s = (c["full_fixed_s"] + c["full_s_per_doc"] * docs
                    + c["full_s_per_mb"] * megabytes)
        search_s = train_rounds * (c["search_fixed_s"]
                                   + c["search_s_per_doc"] * docs
                                   + c["search_s_per_doc2"] * docs * docs)
        gnn_s = (c["gnn_epochs"] * edges * c["layers"] * c["hidden_dim"]
                 * c["gnn_s_per_edge_layer_hidden"])
        train_s = search_s + gnn_s
        doc_doc_mb = c["doc_doc_bytes"] * docs * docs / 1e6
        gnn_mb = (nodes * c["hidden_dim"] * 8
                  * c["gnn_node_matrices"] / 1e6)
        edge_mb = edges * c["edge_bytes"] / 1e6
        text_mb = c["text_mb_per_mb"] * megabytes
        memory_mb = c["base_mb"] + text_mb + doc_doc_mb + gnn_mb + edge_mb
        components = {"base_mb": c["base_mb"],
                      "text_mb": round(text_mb, 2),
                      "doc_doc_mb": round(doc_doc_mb, 2),
                      "gnn_mb": round(gnn_mb, 2),
                      "edge_mb": round(edge_mb, 2),
                      "weight_search_seconds": round(search_s, 1),
                      "gnn_seconds": round(gnn_s, 1),
                      "estimated_nodes": int(nodes),
                      "estimated_edges": int(edges)}
    return {
        "mode": "skeleton" if fast else "full",
        "documents": docs,
        "megabytes": round(megabytes, 2),
        "ingest_seconds": round(ingest_s, 1),
        "train_seconds": round(train_s, 1),
        "total_seconds": round(ingest_s + train_s, 1),
        "memory_mb": round(memory_mb, 1),
        "components": components,
        "formula": _estimate_formula(fast),
        "note": "planning estimate from file count/size only (laptop CPU, "
                "order of magnitude); full mode models the GNN node/edge "
                "matrices plus one float32 doc-doc matrix, skeleton mode "
                "builds neither",
    }


# --------------------------------------------------------------------------
# Entity alias clustering
# --------------------------------------------------------------------------
# Merge signals (review items 29, 52, 60):
#   a) case / separator normalisation: "Graph-Neural" == "graph_neural";
#   b) a small zh<->en table (风险 == risk) — a Chinese name unions ONLY
#      with the English name itself when present, never with another
#      Chinese name that happens to share the same English target
#      (智能体 and 代理 are different concepts; 代理 is not in the table,
#      and 加密 maps to "encryption", not "crypto");
#   c) edit distance <= 1, length >= 4, same first letter, organised as a
#      STAR around the highest-frequency centre: a name joins a centre it
#      is within distance 1 of, centres never merge through a typo bridge
#      (A~typo~B does not merge A and B).  Candidates come from a
#      deletion-neighbourhood index over CENTRES only, names longer than
#      64 normalised chars skip edit matching (exact/zh signals still
#      apply), and per-name candidate comparisons are capped, so short
#      common names cannot create a quadratic bucket.
# Canonical member: highest frequency, then longest (most specific), then
# alphabetical — an English table target no longer outranks a more
# specific Chinese name.  The result is a dict {canonical: [members]} for
# clusters of size >= 2, with an ``alias_of`` attribute mapping EVERY
# input name (singletons included) to its canonical name.

ZH_EN_ALIASES: dict[str, str] = {
    "人工智能": "ai", "机器学习": "machine-learning", "深度学习": "deep-learning",
    "反洗钱": "aml", "风险": "risk", "合规": "compliance", "检索": "retrieval",
    "图谱": "graph", "向量": "vector", "嵌入": "embedding", "模型": "model",
    "数据": "data", "安全": "security", "隐私": "privacy", "记忆": "memory",
    "技能": "skill", "智能体": "agent", "训练": "training",
    "推理": "inference", "语料": "corpus", "文档": "document", "笔记": "notes",
    "财务": "finance", "交易": "trading", "投资": "investment", "银行": "bank",
    "支付": "payment", "审计": "audit", "欺诈": "fraud", "加密": "encryption",
    "加密货币": "crypto", "区块链": "blockchain", "语言": "language",
    "中文": "chinese", "英文": "english", "项目": "project",
    "决策": "decision", "管理": "management", "自动化": "automation",
    "可视化": "visualisation", "评估": "evaluation", "知识": "knowledge",
    "学习": "learning", "神经": "neural", "网络": "network",
    "价格": "pricing", "客户": "customer", "产品": "product", "市场": "market",
}

_MAX_EDIT_NAME_LEN = 64
_MAX_CENTRE_COMPARISONS = 256


def _normalise_entity(name: str) -> str:
    return re.sub(r"[-_\s]+", "", name.strip().lower())


# Precomputed once (item 29): normalised English table targets.
_ENGLISH_NORM_TARGETS = frozenset(
    _normalise_entity(t) for t in ZH_EN_ALIASES.values())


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


class ClusterResult(dict):
    """``{canonical: [members]}`` plus ``alias_of`` for every input name."""

    alias_of: dict[str, str]


def cluster_entities(names, frequencies: dict | None = None) -> ClusterResult:
    """Cluster entity aliases; see the signal list above.

    Returns clusters of size >= 2 as ``{canonical: [members...]}``; the
    ``alias_of`` attribute maps every distinct input name — singletons
    included — to its canonical name, so callers need not guess whether
    an absent name was unseen or is its own canonical form.
    """
    unique = sorted({str(n) for n in names if str(n).strip()})
    freq = frequencies or {}
    norm = {n: _normalise_entity(n) for n in unique}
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

    # (a) case / separator normalisation: identical normalised forms.
    by_norm: dict[str, list[str]] = {}
    for name in unique:
        by_norm.setdefault(norm[name], []).append(name)
    for group in by_norm.values():
        for other in group[1:]:
            union(group[0], other)

    # (b) zh<->en: union the Chinese name with the English name itself
    # only.  Two Chinese names sharing a target never union through it.
    for name in unique:
        english = ZH_EN_ALIASES.get(name.strip())
        if english:
            for target in by_norm.get(_normalise_entity(english), []):
                union(name, target)

    # (c) edit distance <= 1 as a star around high-frequency centres.
    # Process in centre-priority order; a name that matches an existing
    # centre joins it, otherwise it becomes a centre itself.  Centres are
    # indexed by deletion neighbourhood, so a name only ever compares
    # against centres that could be within distance 1, length-filtered
    # and capped.
    order = sorted(unique, key=lambda n: (-freq.get(n, 0), len(norm[n]), n))
    centre_index: dict[str, list[str]] = {}

    def variants(s: str) -> set[str]:
        return {s} | {s[:i] + s[i + 1:] for i in range(len(s))}

    for name in order:
        s = norm[name]
        if not (4 <= len(s) <= _MAX_EDIT_NAME_LEN):
            continue
        candidates: list[str] = []
        seen: set[str] = set()
        for variant in variants(s):
            for centre in centre_index.get(variant, []):
                if centre not in seen:
                    seen.add(centre)
                    candidates.append(centre)
        matched = None
        for centre in candidates[:_MAX_CENTRE_COMPARISONS]:
            cs = norm[centre]
            if (abs(len(cs) - len(s)) <= 1 and cs[0] == s[0]
                    and (len(cs) != len(s) or len(s) >= 6)
                    and _edit_distance_le1(cs, s)):
                matched = centre
                break
        if matched is not None:
            union(name, matched)
        else:
            for variant in variants(s):
                centre_index.setdefault(variant, []).append(name)

    clusters: dict[str, list[str]] = {}
    for name in unique:
        clusters.setdefault(find(name), []).append(name)

    def canonical(members: list[str]) -> str:
        return sorted(members,
                      key=lambda m: (-freq.get(m, 0), -len(m), m))[0]

    result = ClusterResult()
    alias_of: dict[str, str] = {}
    for members in clusters.values():
        canon = canonical(members)
        for member in members:
            alias_of[member] = canon
        if len(members) >= 2:
            result[canon] = sorted(members)
    result.alias_of = alias_of
    return result


# --------------------------------------------------------------------------
# One-click MCP config
# --------------------------------------------------------------------------

def mcp_config_snippet(sources=None, state_dir: str = ".pgnr") -> dict:
    """Standard ``mcpServers`` JSON snippet for the PGNR MCP server.

    Paths are made absolute (``~`` expanded, relative state resolved
    against the current directory) so the snippet works whatever working
    directory the MCP host launches ``pgnr-mcp`` from.  Sources travel as
    ``PGNR_SOURCES_JSON`` (a JSON array), never separator-joined: a path
    containing ``os.pathsep`` must stay one source (item 50).
    """
    raw_sources = list(sources) if sources else ["~/notes", "~/skills", "~/memory"]
    resolved = [str(Path(s).expanduser().resolve()) for s in raw_sources]
    return {
        "mcpServers": {
            "pgnr-personal-brain": {
                "command": "pgnr-mcp",
                "env": {
                    "PGNR_SOURCES_JSON": json.dumps(resolved),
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
    file is left exactly as found.  The read-merge-write runs under an
    advisory file lock (concurrent merges cannot lose each other's
    keys), the temporary file is created with ``mkstemp`` in the target
    directory (unique name, no fixed ``.tmp`` a symlink could pre-claim),
    chmodded ``0o600`` before the atomic ``os.replace``, and cleaned up
    on any failure.
    """
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    snippet = mcp_config_snippet(sources, state_dir)
    lock_fd = None
    tmp_path: Path | None = None
    try:
        if fcntl is not None:
            lock_fd = os.open(target.parent / f".{target.name}.lock",
                              os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        existing: dict = {}
        if target.exists():
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise ValueError(
                    f"existing MCP config {target} is not valid JSON; "
                    "refusing to overwrite it") from exc
            if not isinstance(existing, dict):
                raise ValueError(
                    f"existing MCP config {target} is not a JSON object; "
                    "refusing to overwrite it")
        servers = existing.get("mcpServers")
        if not isinstance(servers, dict):
            servers = {}
        had_existing_servers = bool(servers)
        merged = dict(existing)
        merged["mcpServers"] = {**servers, **snippet["mcpServers"]}
        fd, tmp_name = tempfile.mkstemp(dir=target.parent,
                                        prefix=f".{target.name}.",
                                        suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(merged, ensure_ascii=False,
                                        indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
        os.replace(tmp_path, target)
        tmp_path = None
        return {"written_to": str(target),
                "had_existing_servers": had_existing_servers,
                # Back-compat alias for the pre-review field name.
                "merged": had_existing_servers,
                "servers": sorted(merged["mcpServers"]),
                "config": merged}
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        if lock_fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
