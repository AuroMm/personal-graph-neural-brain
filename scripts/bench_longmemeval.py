#!/usr/bin/env python3
"""Public-benchmark retrieval check: LoCoMo + LongMemEval (oracle, pooled).

What this measures
------------------
Evidence *retrieval* only (Hit@5 / Hit@10 / MRR@10 against the datasets'
own evidence annotations). It does not run an answerer or a judge, so the
numbers are **not** comparable to published LoCoMo / LongMemEval QA
accuracy. See docs/BENCHMARK.md for the recorded run and its caveats.

Datasets (downloaded on first use, cached outside the repo, <=200 MB cap)
-------------------------------------------------------------------------
- LoCoMo ``locomo10.json`` (~2.8 MB, snap-research/locomo): 10 long
  conversations, QA with ``evidence`` dialogue ids. Each conversation is
  its own corpus (turn = document, session = category label); category 5
  (adversarial, correct behaviour is refusal) and questions without
  evidence are excluded from retrieval scoring.
- LongMemEval ``longmemeval_oracle.json`` (~15.4 MB,
  xiaowu0162/longmemeval-cleaned): the oracle split pairs each question
  only with its evidence sessions (``answer_session_ids`` ==
  ``haystack_session_ids``), so native retrieval is trivial. The
  realistic splits are LongMemEval-S (~277 MB) and -M (~2.7 GB), above
  this script's download cap. As a labelled substitute, sessions from a
  seeded sample of questions are *pooled* into one corpus (session =
  document) and each question must find its answer sessions among the
  other questions' sessions. Pooled distractors come from other users'
  histories, so this is easier than LongMemEval-S; abstention questions
  (``question_id`` ending ``_abs``) are excluded. The per-turn
  ``has_answer`` flag is never read.

Systems (same queries, same relevance, one GraphRetriever per corpus)
----------------------------------------------------------------------
- ``bm25`` / ``vector``: single-feature baselines from the pipeline.
- ``fused (no graph)``: the pipeline's bm25+chunk_max+vector fusion.
- ``pgnr default``: full feature set (graph propagation included) with
  the pipeline's ``rounds=0`` default weights; no tuning on this data.
- ``pgnr tuned``: feature weights fitted by coordinate ascent on a
  validation half of the questions (stratified, seeded), reported only
  on the held-out test half, next to bm25/default on that same half.
  This mirrors PGNR's own "learn weights on validation" protocol.

Dialogue corpora contain no explicit cross-references, so there are no
fact edges and the trainable GNN encoder does not activate
(``GraphRetriever`` only trains it when fact pairs exist). The graph
signal here is propagation (PPR/APPNP) over chunk/entity/category/
person/similarity edges. ``--link-adjacent`` (LoCoMo only) adds
chronological next-turn wikilinks so fact edges exist and the GNN
trains; it is off by default because it is slow and, on the one
conversation tried, still scored below BM25 (docs/BENCHMARK.md).

Time decay is disabled (``time_decay_enabled=False``): evidence in these
benchmarks is as likely to be old as new, unlike a personal knowledge
base. Everything else uses pipeline defaults.

Usage
-----
    python scripts/bench_longmemeval.py                 # both, defaults
    python scripts/bench_longmemeval.py --dataset locomo
    python scripts/bench_longmemeval.py --dataset longmemeval --lme-limit 100
    python scripts/bench_longmemeval.py --download-only
    python scripts/bench_longmemeval.py --json-out /tmp/bench.json

Requires the package dependencies (numpy, scipy, scikit-learn), e.g.
``pip install -e .`` from the repo root. Data cache defaults to
``~/.cache/pgnr-bench`` (``--data-dir`` to override); nothing is written
into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pgnr import GraphRetriever, SearchConfig
from pgnr.corpus import Document

MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024  # hard cap: no S/M splits

DATASETS = {
    "locomo10.json": {
        "url": "https://raw.githubusercontent.com/snap-research/locomo/"
               "main/data/locomo10.json",
        "sha256": "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
        "bytes": 2_805_274,
    },
    "longmemeval_oracle.json": {
        "url": "https://huggingface.co/datasets/xiaowu0162/"
               "longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
        "sha256": "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
        "bytes": 15_388_478,
    },
}

# The pipeline's rounds=0 default spec/weights (pipeline.GraphRetriever.search).
DEFAULT_SPEC = {"preset": 2, "ppr_alpha": 0.15, "topk": 70,
                "seed_src": "fusedx", "appnp_alpha": 0.5, "hops": 2}


def default_weights(feature_keys: list[str]) -> dict[str, float]:
    return {k: (5.0 if k == "gnn"
                else 1.0 if k in ("bm25", "chunk_max", "common_entity")
                else 0.3)
            for k in feature_keys}


# ------------------------------------------------------------------ download

def ensure_dataset(name: str, data_dir: Path, *, download: bool = True) -> Path:
    """Return the cached dataset path, downloading (size-capped) if needed."""
    meta = DATASETS[name]
    if meta["bytes"] > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"{name} exceeds the {MAX_DOWNLOAD_BYTES} byte cap")
    path = data_dir / name
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"{path} not cached and --no-download given; "
                f"fetch it from {meta['url']}")
        data_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        print(f"downloading {name} ({meta['bytes'] / 1e6:.1f} MB) "
              f"from {meta['url']}", file=sys.stderr)
        with urllib.request.urlopen(meta["url"]) as resp, open(tmp, "wb") as fh:
            total = 0
            while chunk := resp.read(1 << 20):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    tmp.unlink(missing_ok=True)
                    raise ValueError(f"{name} exceeded download cap; aborted")
                fh.write(chunk)
        tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != meta["sha256"]:
        print(f"WARNING: {name} sha256 {digest} != pinned {meta['sha256']} "
              f"(upstream may have changed; numbers may not reproduce)",
              file=sys.stderr)
    return path


# ------------------------------------------------------------------ scoring

@dataclass
class Row:
    """One question: per-feature score vectors + relevance + metadata."""
    feats: dict[str, np.ndarray]
    rel: np.ndarray  # bool, len == n_docs of its corpus
    meta: dict = field(default_factory=dict)


def metrics(scores: list[np.ndarray], rows: list[Row]) -> dict:
    """Hit@5, Hit@10, MRR@10 (first relevant in top-10) over rows."""
    if not rows:
        return {"Hit5": 0.0, "Hit10": 0.0, "MRR10": 0.0, "queries": 0}
    hit5 = hit10 = rr = 0.0
    for sc, row in zip(scores, rows):
        k = min(10, len(sc))
        top = np.argpartition(-sc, k - 1)[:k]
        top = top[np.argsort(-sc[top])]
        rel = row.rel[top]
        hit5 += bool(rel[:5].any())
        hit10 += bool(rel.any())
        rr += 1.0 / (int(np.argmax(rel)) + 1) if rel.any() else 0.0
    n = len(rows)
    return {"Hit5": round(hit5 / n, 4), "Hit10": round(hit10 / n, 4),
            "MRR10": round(rr / n, 4), "queries": n}


def feature_scores(rows: list[Row], key: str) -> list[np.ndarray]:
    return [r.feats[key] for r in rows]


def weighted_scores(rows: list[Row], weights: dict[str, float]) -> list[np.ndarray]:
    return [sum(w * r.feats[k] for k, w in weights.items() if k in r.feats)
            for r in rows]


def tune_weights(rows: list[Row], keys: list[str],
                 init: dict[str, float]) -> dict[str, float]:
    """Coordinate ascent on Hit@5 + 0.3*MRR@10 (the pipeline's objective).

    Rows are padded to a common width so each candidate weight vector is
    one einsum; padding is masked to -inf relevance-free scores.
    """
    if not rows:
        return dict(init)
    width = max(len(r.rel) for r in rows)
    feats = np.full((len(rows), len(keys), width), -1e9, dtype=np.float32)
    rel = np.zeros((len(rows), width), dtype=bool)
    for i, r in enumerate(rows):
        for j, k in enumerate(keys):
            feats[i, j, :len(r.rel)] = r.feats[k]
        rel[i, :len(r.rel)] = r.rel

    def objective(w: np.ndarray) -> float:
        sc = np.einsum("k,qkd->qd", w, feats)
        top = np.argpartition(-sc, 9, axis=1)[:, :10]
        order = np.argsort(-np.take_along_axis(sc, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        hit = np.take_along_axis(rel, top, axis=1)
        hit5 = hit[:, :5].any(axis=1).mean()
        first = np.where(hit.any(axis=1), np.argmax(hit, axis=1), 10)
        mrr = np.where(first < 10, 1.0 / (first + 1), 0.0).mean()
        return float(hit5 + 0.3 * mrr)

    w = np.array([init.get(k, 0.0) for k in keys], dtype=np.float64)
    best = objective(w)
    for _ in range(2):
        improved = False
        for j in range(len(keys)):
            for cand in (-0.5, -0.2, 0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0):
                trial = w.copy()
                trial[j] = cand
                val = objective(trial)
                if val > best + 1e-9:
                    best, w, improved = val, trial, True
        if not improved:
            break
    return {k: float(v) for k, v in zip(keys, w)}


def split_rows(rows: list[Row], seed: int,
               strata_key: str) -> tuple[list[Row], list[Row]]:
    """Seeded stratified half/half split (validation, test)."""
    rng = np.random.RandomState(seed)
    groups: dict = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r.meta.get(strata_key)].append(i)
    val_idx, test_idx = [], []
    for idxs in groups.values():
        perm = rng.permutation(idxs)
        cut = len(perm) // 2
        val_idx.extend(perm[:cut].tolist())
        test_idx.extend(perm[cut:].tolist())
    return [rows[i] for i in sorted(val_idx)], [rows[i] for i in sorted(test_idx)]


def collect_rows(retriever: GraphRetriever,
                 questions: list[tuple[str, set[int], dict]]) -> list[Row]:
    """Run every question through query_features once; keep all features."""
    model = {"spec": DEFAULT_SPEC, "weights": {}}
    _, probe = retriever.query_features("probe", model)
    weights = default_weights(sorted(probe))
    model["weights"] = weights
    rows = []
    for text, rel_idx, meta in questions:
        _, feats = retriever.query_features(text, model)
        rel = np.zeros(retriever.nd, dtype=bool)
        rel[sorted(rel_idx)] = True
        rows.append(Row(feats=feats, rel=rel, meta=meta))
    return rows


def evaluate(rows: list[Row], seed: int, strata_key: str,
             tune: bool = True) -> dict:
    """Zero-shot systems on all rows + tuned system on the test half."""
    keys = sorted(rows[0].feats) if rows else []
    weights = default_weights(keys)
    systems = {
        "bm25": metrics(feature_scores(rows, "bm25"), rows),
        "vector (tfidf/svd)": metrics(feature_scores(rows, "vector"), rows),
        "fused (no graph)": metrics(feature_scores(rows, "fused"), rows),
        "pgnr default weights": metrics(weighted_scores(rows, weights), rows),
    }
    out: dict = {"features": keys, "default_weights": weights,
                 "systems_all_questions": systems}
    if tune and len(rows) >= 20:
        val, test = split_rows(rows, seed, strata_key)
        tuned = tune_weights(val, keys, weights)
        out["validation_queries"] = len(val)
        out["tuned_weights"] = {k: round(v, 3) for k, v in tuned.items()}
        out["systems_test_half"] = {
            "bm25": metrics(feature_scores(test, "bm25"), test),
            "pgnr default weights": metrics(weighted_scores(test, weights), test),
            "pgnr tuned on validation": metrics(weighted_scores(test, tuned), test),
        }
    return out


# ------------------------------------------------------------------ LoCoMo

def locomo_rows(data: list, seed: int, limit_conversations: int,
                link_adjacent: bool) -> tuple[list[Row], dict]:
    rows: list[Row] = []
    stats = {"conversations": 0, "turns": 0, "sessions": 0,
             "qa_total": 0, "qa_excluded_category5": 0,
             "qa_excluded_no_evidence": 0, "graph": []}
    for sample in data[:limit_conversations or None]:
        conv = sample["conversation"]
        session_keys = sorted(
            (k for k in conv if re.fullmatch(r"session_\d+", k)),
            key=lambda k: int(k.split("_")[1]))
        docs: list[Document] = []
        dia_index: dict[str, int] = {}
        for key in session_keys:
            date_time = conv.get(key + "_date_time", "")
            try:
                mtime = datetime.strptime(
                    date_time, "%I:%M %p on %d %B, %Y").timestamp()
            except ValueError:
                mtime = 0.0
            turns = conv[key]
            for i, turn in enumerate(turns):
                dia_index[turn["dia_id"]] = len(docs)
                stem = "turn-" + turn["dia_id"].lower().replace(":", "-")
                text = f"[{date_time}] {turn['speaker']}: {turn.get('text', '')}"
                if link_adjacent and i + 1 < len(turns):
                    nxt = "turn-" + turns[i + 1]["dia_id"].lower().replace(":", "-")
                    text += f"\n[[{nxt}]]"
                docs.append(Document(
                    doc_id=f"{sample['sample_id']}/{key}/{stem}.md",
                    label=key, title=f"{turn['speaker']} {turn['dia_id']}",
                    headings=(), text=text, mtime=mtime))
        retriever = GraphRetriever(
            docs, SearchConfig(seed=seed, time_decay_enabled=False))
        questions = []
        for qa in sample["qa"]:
            stats["qa_total"] += 1
            if qa.get("category") == 5:
                stats["qa_excluded_category5"] += 1
                continue
            rel = {dia_index[d] for d in qa.get("evidence") or []
                   if d in dia_index}
            if not rel:
                stats["qa_excluded_no_evidence"] += 1
                continue
            questions.append((qa["question"], rel,
                              {"conversation": sample["sample_id"],
                               "category": qa.get("category"),
                               "strata": (sample["sample_id"],
                                          qa.get("category"))}))
        rows.extend(collect_rows(retriever, questions))
        stats["conversations"] += 1
        stats["turns"] += len(docs)
        stats["sessions"] += len(session_keys)
        g = retriever.graph_stats
        stats["graph"].append({
            "sample_id": sample["sample_id"], "documents": g["documents"],
            "nodes": g["nodes"], "edges": g["edges"],
            "entities": g["entities"], "persons": g["persons"],
            "fact_pairs_total": g["fact_pairs_total"]})
    return rows, stats


# ------------------------------------------------------- LongMemEval pooled

def longmemeval_rows(data: list, seed: int, limit: int) -> tuple[list[Row], dict]:
    """Pool oracle sessions of a seeded question sample into one corpus."""
    usable = [x for x in data if not x["question_id"].endswith("_abs")]
    excluded_abs = len(data) - len(usable)
    if limit and limit < len(usable):
        # Stratified by question_type so the subset keeps the type mix.
        rng = np.random.RandomState(seed)
        by_type: dict[str, list] = defaultdict(list)
        for item in usable:
            by_type[item["question_type"]].append(item)
        sampled = []
        for items in by_type.values():
            take = max(1, round(limit * len(items) / len(usable)))
            idx = rng.choice(len(items), size=min(take, len(items)),
                             replace=False)
            sampled.extend(items[i] for i in sorted(idx))
        usable = sampled
    docs: list[Document] = []
    session_index: dict[str, int] = {}
    for item in usable:
        for sid, date, session in zip(item["haystack_session_ids"],
                                      item["haystack_dates"],
                                      item["haystack_sessions"]):
            if sid in session_index:
                continue
            try:
                mtime = datetime.strptime(
                    date, "%Y/%m/%d (%a) %H:%M").timestamp()
                label = datetime.fromtimestamp(mtime).strftime("%Y-%m")
            except ValueError:
                mtime, label = 0.0, "undated"
            # has_answer flags are deliberately not read (label leak).
            text = "\n".join(f"{t['role']}: {t['content']}" for t in session)
            session_index[sid] = len(docs)
            docs.append(Document(
                doc_id=f"longmemeval/{sid}.md", label=label,
                title=f"session {date}", headings=(),
                text=f"[{date}]\n{text}"[:20_000], mtime=mtime))
    retriever = GraphRetriever(
        docs, SearchConfig(seed=seed, time_decay_enabled=False))
    questions = []
    for item in usable:
        rel = {session_index[s] for s in item["answer_session_ids"]
               if s in session_index}
        if rel:
            questions.append((item["question"], rel,
                              {"question_type": item["question_type"],
                               "strata": item["question_type"]}))
    rows = collect_rows(retriever, questions)
    g = retriever.graph_stats
    stats = {"questions_total": len(data), "excluded_abstention": excluded_abs,
             "questions_sampled": len(usable),
             "question_types": dict(Counter(x["question_type"] for x in usable)),
             "pooled_sessions": len(docs),
             "graph": {"documents": g["documents"], "nodes": g["nodes"],
                       "edges": g["edges"], "entities": g["entities"],
                       "persons": g["persons"],
                       "fact_pairs_total": g["fact_pairs_total"]}}
    return rows, stats


# ------------------------------------------------------------------ report

def print_table(title: str, systems: dict) -> None:
    print(f"\n{title}\n")
    print("| system | Hit@5 | Hit@10 | MRR@10 | queries |")
    print("|---|---|---|---|---|")
    for name, m in systems.items():
        print(f"| {name} | {m['Hit5']:.4f} | {m['Hit10']:.4f} | "
              f"{m['MRR10']:.4f} | {m['queries']} |")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("locomo", "longmemeval", "both"),
                        default="both")
    parser.add_argument("--data-dir", default=str(Path.home() / ".cache" / "pgnr-bench"))
    parser.add_argument("--no-download", action="store_true",
                        help="fail instead of downloading missing data")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--limit-conversations", type=int, default=0,
                        help="LoCoMo conversations to run (0 = all 10)")
    parser.add_argument("--lme-limit", type=int, default=200,
                        help="LongMemEval questions to pool (0 = all 470 "
                             "non-abstention; slower)")
    parser.add_argument("--link-adjacent", action="store_true",
                        help="LoCoMo: add next-turn wikilinks so fact edges "
                             "exist and the GNN trains (slow)")
    parser.add_argument("--no-tune", action="store_true",
                        help="skip validation-tuned weights")
    parser.add_argument("--json-out", default=None,
                        help="also write the full result dict as JSON here")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    wanted = []
    if args.dataset in ("locomo", "both"):
        wanted.append("locomo10.json")
    if args.dataset in ("longmemeval", "both"):
        wanted.append("longmemeval_oracle.json")
    paths = {name: ensure_dataset(name, data_dir,
                                  download=not args.no_download)
             for name in wanted}
    if args.download_only:
        for name, path in paths.items():
            print(f"{name}: {path} ({path.stat().st_size} bytes)")
        return 0

    report: dict = {"seed": args.seed, "link_adjacent": args.link_adjacent,
                    "datasets": {}}
    if "locomo10.json" in paths:
        started = time.time()
        data = json.loads(paths["locomo10.json"].read_text(encoding="utf-8"))
        rows, stats = locomo_rows(data, args.seed, args.limit_conversations,
                                  args.link_adjacent)
        result = evaluate(rows, args.seed, "strata", tune=not args.no_tune)
        # Per-category Hit@5 for the two zero-shot reference systems.
        by_cat: dict = {}
        for cat in sorted({r.meta["category"] for r in rows}):
            subset = [r for r in rows if r.meta["category"] == cat]
            by_cat[str(cat)] = {
                "bm25": metrics(feature_scores(subset, "bm25"), subset),
                "pgnr default weights": metrics(
                    weighted_scores(subset, result["default_weights"]), subset)}
        result["per_category"] = by_cat
        result["stats"] = stats
        result["elapsed_s"] = round(time.time() - started, 1)
        report["datasets"]["locomo"] = result
        print(f"\n## LoCoMo (turn-level evidence retrieval, "
              f"{stats['conversations']} conversations, {stats['turns']} turns, "
              f"{len(rows)} scored questions; category 5 excluded)")
        print_table("All scored questions, zero-shot weights",
                    result["systems_all_questions"])
        if "systems_test_half" in result:
            print_table("Held-out test half (tuned weights learned on "
                        "validation half only)", result["systems_test_half"])
            print(f"\ntuned weights: {result['tuned_weights']}")
        print("\nper-category Hit@5 (1 multi-hop, 2 temporal, 3 open-domain, "
              "4 single-hop):")
        for cat, systems in by_cat.items():
            print(f"  cat {cat}: bm25 {systems['bm25']['Hit5']:.4f} | "
                  f"pgnr default {systems['pgnr default weights']['Hit5']:.4f} "
                  f"({systems['bm25']['queries']} q)")

    if "longmemeval_oracle.json" in paths:
        started = time.time()
        data = json.loads(
            paths["longmemeval_oracle.json"].read_text(encoding="utf-8"))
        rows, stats = longmemeval_rows(data, args.seed, args.lme_limit)
        result = evaluate(rows, args.seed, "strata", tune=not args.no_tune)
        result["stats"] = stats
        result["elapsed_s"] = round(time.time() - started, 1)
        report["datasets"]["longmemeval_oracle_pooled"] = result
        print(f"\n## LongMemEval oracle, pooled sessions "
              f"({stats['questions_sampled']} questions, "
              f"{stats['pooled_sessions']} pooled sessions; NOT the "
              f"official S/M protocol)")
        print_table("All sampled questions, zero-shot weights",
                    result["systems_all_questions"])
        if "systems_test_half" in result:
            print_table("Held-out test half (tuned weights learned on "
                        "validation half only)", result["systems_test_half"])
            print(f"\ntuned weights: {result['tuned_weights']}")

    if args.json_out:
        out = Path(args.json_out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print(f"\nJSON written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
