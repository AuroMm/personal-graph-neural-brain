#!/usr/bin/env python3
"""Baseline + ablation comparison under one protocol, one corpus.

Systems compared on the *same* held-out test queries and relevance:

- BM25-only        lexical baseline, no graph
- vector-only      embedding cosine baseline, no graph
- hybrid, no graph rank-fusion of BM25 + chunk-max + vector, no graph
- full PGNR        graph propagation + learned reranker (weights learned
                   on validation queries only, as in normal training)

Usage: python scripts/ablation.py [--corpus DIR] [--rounds N] [--seed S]
Prints a Markdown table; numbers are whatever the run actually produced.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pgnr import GraphRetriever, SearchConfig, load_markdown_corpus
from pgnr.pipeline import rank_normalise, retrieval_metrics

ROOT = Path(__file__).resolve().parents[1]


def run(corpus: Path, rounds: int, seed: int) -> dict:
    documents = load_markdown_corpus(corpus)
    retriever = GraphRetriever(
        documents, SearchConfig(rounds=rounds, seed=seed))
    test_q, relevance = retriever.test_queries, retriever.relevance

    base = retriever.base_scores
    hybrid = (rank_normalise(base["bm25"]) + rank_normalise(base["chunk_max"])
              + rank_normalise(base["vector"])) / 3.0
    np.fill_diagonal(hybrid, -1e9)

    result = retriever.search(log=lambda *a: None)
    model = result["model"]
    features, _ = retriever.build_features(
        base, retriever.query_emb, model["spec"], mask_self=True)
    full = sum(model["weights"].get(k, 0.0) * features[k] for k in features)

    systems = {
        "BM25-only": base["bm25"],
        "vector-only": base["vector"],
        "hybrid, no graph": hybrid,
        "full PGNR (graph + learned weights)": full,
    }
    return {
        "corpus": str(corpus), "documents": len(documents),
        "protocol": model["protocol"], "seed": seed, "rounds": rounds,
        "test_queries": int(len(test_q)),
        "graph": {k: model["graph_stats"][k]
                  for k in ("nodes", "edges", "fact_pairs_total",
                            "fact_pairs_held_out")},
        "systems": {name: retrieval_metrics(scores, test_q, relevance)
                    for name, scores in systems.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(ROOT / "examples" / "corpus"))
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20270101)
    args = parser.parse_args()

    report = run(Path(args.corpus), args.rounds, args.seed)
    print(f"corpus={report['corpus']} documents={report['documents']} "
          f"protocol={report['protocol']} seed={report['seed']} "
          f"rounds={report['rounds']} test_queries={report['test_queries']} "
          f"graph={report['graph']}")
    print()
    print("| system | Hit@5 | Hit@10 | P@5 | MRR | queries |")
    print("|---|---|---|---|---|---|")
    for name, m in report["systems"].items():
        print(f"| {name} | {m['Hit5']:.4f} | {m['Hit10']:.4f} | "
              f"{m['P5']:.4f} | {m['MRR']:.4f} | {m['queries']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
