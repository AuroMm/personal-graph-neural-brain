#!/usr/bin/env python3
"""Ablation: does the trainable relation-aware GNN layer earn its keep?

Same corpus, same held-out protocol, same seed(s), same search rounds;
the only difference between arms is ``SearchConfig.gnn_enabled``:

- PGNR, GNN off   propagation + learned reranker (the existing core)
- PGNR, GNN on    same core + ``gnn`` reranker feature from the trainable
                  relation-gated encoder (``pgnr.gnn``), trained by link
                  prediction on the graph's fact edges with the
                  doc-doc-fact relation excluded from message passing and
                  held-out judged pairs excluded from negative sampling
- GNN feature alone / vector-only, for context (not systems)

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
    for name, enabled in (("PGNR, GNN off", False), ("PGNR, GNN on", True)):
        retriever = GraphRetriever(
            documents,
            SearchConfig(rounds=rounds, seed=seed,
                         gnn_enabled=enabled, gnn_epochs=epochs))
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
        if enabled:
            scores = (retriever.gnn.encode_query(retriever.query_emb)
                      @ retriever.gnn_doc_emb.T).astype(np.float32)
            np.fill_diagonal(scores, -1e9)
            arms["GNN feature alone"] = {
                "test": retrieval_metrics(
                    scores, retriever.test_queries, retriever.relevance),
                "validation": retrieval_metrics(
                    scores, retriever.validation_queries, retriever.relevance),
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
    parser.add_argument("--seeds", default="20270101,20270102,20270103")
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
        on = run["arms"]["PGNR, GNN on"]
        print(f"learned gnn feature weight: {on['gnn_weight']}  "
              f"relation gates: {on['relation_gates']}")
        curve = " ".join(
            f"e{h['epoch']}:{h['loss']:.4f}/{h['val_link_auc']}"
            for h in on["gnn_history"])
        print(f"gnn training loss/val-link-AUC by epoch: {curve}")
    if len(runs) > 1:
        print(f"\nmean over {len(runs)} seeds (test):")
        print("| system | Hit@5 | Hit@10 | P@5 | MRR |")
        print("|---|---|---|---|---|")
        for name in runs[0]["arms"]:
            rows = [run["arms"][name] for run in runs]
            print(f"| {name} | {_mean(rows, 'test', 'Hit5'):.4f} | "
                  f"{_mean(rows, 'test', 'Hit10'):.4f} | "
                  f"{_mean(rows, 'test', 'P5'):.4f} | "
                  f"{_mean(rows, 'test', 'MRR'):.4f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
