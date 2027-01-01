#!/usr/bin/env python3
"""Run the bundled demo end to end and print the report path."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pgnr import GraphRetriever, SearchConfig, load_markdown_corpus, write_run_outputs

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    documents = load_markdown_corpus(ROOT / "examples" / "corpus")
    retriever = GraphRetriever(documents, SearchConfig(rounds=30))
    print(f"graph: {retriever.graph_stats}")
    result = retriever.search()
    paths = write_run_outputs(result, ROOT / "artifacts" / "demo")
    model = result["model"]
    print(f"test Hit@5={model['test']['Hit5']} Hit@10={model['test']['Hit10']} "
          f"MRR={model['test']['MRR']} (protocol={model['protocol']})")
    print(f"report: {paths['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
