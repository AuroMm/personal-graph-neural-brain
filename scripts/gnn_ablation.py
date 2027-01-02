#!/usr/bin/env python3
"""Ablation: does the trainable relation-aware GNN layer earn its keep?

Same corpus, same held-out protocol, same seed(s), same search rounds;
the only difference between arms is ``SearchConfig.gnn_enabled``:

- 无 GNN        propagation + learned reranker only (control)
- 纯 GNN        GNN embedding scores only (gnn + gnn_expand features)
- GNN+兜底      GNN core engine (dominant weight) + BM25/vector seed
                  recall and PPR/APPNP control features
- GNN 关 anchor / 关 doc_emb: component ablations of the encoder

Weights are learned on validation queries only in both arms; test
queries are read once per arm.  With several seeds the table reports the
mean, because on 29 test queries one query is ~3.4 Hit@5 points and a
single-seed gap smaller than that is split noise, not signal.

Usage: python scripts/gnn_ablation.py [--corpus DIR] [--rounds N]
       [--seeds 20270101,20270102,20270103] [--epochs N] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pgnr import GraphRetriever, SearchConfig, load_markdown_corpus
from pgnr.pipeline import retrieval_metrics

ROOT = Path(__file__).resolve().parents[1]


def run_seed(documents, rounds: int, seed: int, epochs: int) -> dict:
    arms = {}
    arm_configs = (
        ("无 GNN", dict(gnn_enabled=False)),
        ("GNN+兜底", dict(gnn_enabled=True)),
        ("GNN 关 anchor", dict(gnn_enabled=True, gnn_anchor_weight=0.0)),
        ("GNN 关 doc_emb", dict(gnn_enabled=True, gnn_use_doc_emb=False)),
        ("MLP无消息传递", dict(gnn_enabled=True, gnn_layers=0)),
        ("冻结随机GNN", dict(gnn_enabled=True, gnn_frozen_random=True)),
    )
    for name, overrides in arm_configs:
        enabled = overrides["gnn_enabled"]
        retriever = GraphRetriever(
            documents,
            SearchConfig(rounds=rounds, seed=seed,
                         gnn_epochs=epochs, **overrides))
        model = retriever.search(log=lambda *a: None)["model"]
        arms[name] = {
            "test": model["test"],
            "validation": model["validation"],
            "gnn_weight": model["weights"].get("gnn"),
            "relation_gates": (model["gnn"].get("relation_gates")
                               if enabled else None),
            "gnn_history": (model["gnn"].get("history")
                            if enabled else None),
        }
        if name == "GNN+兜底":
            # Pure-GNN / feature-alone / PPR / vector arms are read off
            # the trained core arm only.  (Previously every enabled arm
            # overwrote them, so "pure GNN" silently reported the last
            # arm -- the frozen-random encoder.)
            scores = (retriever.gnn.encode_query(retriever._gnn_query_input(retriever.query_emb))
                      @ retriever.gnn_doc_emb.T).astype(np.float32)
            np.fill_diagonal(scores, -1e9)
            # 纯 GNN: only GNN features score, no fallback signals.
            features, _ = retriever.build_features(
                retriever.base_scores, retriever.query_emb,
                model["spec"], mask_self=True)
            pure = (5.0 * features["gnn"]
                    + 1.5 * features.get("gnn_expand", 0))
            arms["纯 GNN"] = {
                "test": retrieval_metrics(
                    pure, retriever.test_queries, retriever.relevance),
                "validation": retrieval_metrics(
                    pure, retriever.validation_queries, retriever.relevance),
            }
            arms["GNN feature alone"] = {
                "test": retrieval_metrics(
                    scores, retriever.test_queries, retriever.relevance),
                "validation": retrieval_metrics(
                    scores, retriever.validation_queries, retriever.relevance),
            }
            arms["PPR-only"] = {
                "test": retrieval_metrics(
                    features["ppr2"], retriever.test_queries, retriever.relevance),
                "validation": retrieval_metrics(
                    features["ppr2"], retriever.validation_queries, retriever.relevance),
            }
            arms["vector-only"] = {
                "test": retrieval_metrics(
                    retriever.base_scores["vector"],
                    retriever.test_queries, retriever.relevance),
                "validation": retrieval_metrics(
                    retriever.base_scores["vector"],
                    retriever.validation_queries, retriever.relevance),
            }
            graph = {k: retriever.graph_stats[k]
                      for k in ("nodes", "edges", "fact_pairs_total",
                                "fact_pairs_held_out")}
            test_queries = int(len(retriever.test_queries))
            val_queries = int(len(retriever.validation_queries))
    return {"seed": seed, "graph": graph, "test_queries": test_queries,
            "validation_queries": val_queries, "arms": arms}


def _mean(rows: list[dict], split: str, key: str) -> float:
    return float(np.mean([r[split][key] for r in rows]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(ROOT / "examples" / "corpus"))
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seeds", default="20270101,20270102,20270103,20270104,20270105")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    documents = load_markdown_corpus(args.corpus)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    runs = [run_seed(documents, args.rounds, seed, args.epochs)
            for seed in seeds]

    if args.json:
        print(json.dumps({"corpus": args.corpus, "documents": len(documents),
                          "rounds": args.rounds, "epochs": args.epochs,
                          "runs": runs}, indent=2))
        return 0

    first = runs[0]
    print(f"corpus={args.corpus} documents={len(documents)} "
          f"protocol=heldout rounds={args.rounds} gnn_epochs={args.epochs} "
          f"seeds={seeds} validation_queries={first['validation_queries']} "
          f"test_queries={first['test_queries']} graph={first['graph']}")
    for run in runs:
        print(f"\nseed {run['seed']}:")
        print("| system | val Hit@5 | val MRR | test Hit@5 | test Hit@10 | "
              "test P@5 | test MRR |")
        print("|---|---|---|---|---|---|---|")
        for name, arm in run["arms"].items():
            v, t = arm["validation"], arm["test"]
            print(f"| {name} | {v['Hit5']:.4f} | {v['MRR']:.4f} | "
                  f"{t['Hit5']:.4f} | {t['Hit10']:.4f} | {t['P5']:.4f} | "
                  f"{t['MRR']:.4f} |")
        on = run["arms"]["GNN+兜底"]
        print(f"learned gnn feature weight: {on['gnn_weight']}  "
              f"relation gates: {on['relation_gates']}")
        curve = " ".join(
            f"e{h['epoch']}:{h['loss']:.4f}/{h['val_link_auc']}"
            for h in on["gnn_history"])
        print(f"gnn training loss/val-link-AUC by epoch: {curve}")
    if len(runs) > 1:
        print(f"\nmean ± std (95% CI) over {len(runs)} seeds (test):")
        print("| system | Hit@5 | Hit@10 | MRR |")
        print("|---|---|---|---|")
        for name in runs[0]["arms"]:
            rows = [run["arms"][name] for run in runs]
            cells = []
            for key in ("Hit5", "Hit10", "MRR"):
                vals = np.array([r["test"][key] for r in rows])
                ci = 1.96 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0
                cells.append(f"{vals.mean():.4f}±{vals.std(ddof=1):.4f} (±{ci:.4f})")
            print(f"| {name} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
