#!/usr/bin/env python3
"""Task-level evaluation: does the context pack actually cover the task?

Retrieval metrics (Hit@5/MRR on held-out links) measure ranking; this
measures the product question — when an agent is about to do a piece of
work, does the material it is handed contain what the task needs?

Setup: synthetic tasks in ``examples/task_eval_tasks.json`` (work question
+ hand-annotated required documents) over the bundled corpus + persona
notes.  Three systems, **same token budget and same max document count**:

- no context     the agent starts cold (floor; 0 by construction)
- BM25 pack      top BM25 documents, same excerpt packing, no graph,
                 no learned weights, no personalisation
- context_pack   the full installed brain: ``PersonalBrain.train()`` then
                 ``context_pack(task)`` with its ranking, excerpts,
                 reasons and paths (overhead counts against its budget)

Metrics per system: context hit rate (mean fraction of required
documents included with an excerpt), task usable rate (fraction of
tasks where *all* required documents are included), any-hit rate, mean
documents included, mean estimated tokens used (chars/4, the same
estimate context_pack budgets with).

Honesty notes: tasks and annotations are synthetic and hand-made for
this corpus, so absolute numbers do not transfer to a real personal
corpus; the comparison is what carries information.  Required documents
were annotated from document content, not from any system's output.

Usage: python scripts/task_eval.py [--rounds N] [--token-budget N]
       [--top-k N] [--detail] [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from pgnr import PersonalBrain
from pgnr.pipeline import tokenise

ROOT = Path(__file__).resolve().parents[1]
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")


def _matches(doc_id: str, required_suffix: str) -> bool:
    return doc_id.endswith("/" + required_suffix) or doc_id == required_suffix


def _covered(included_ids: list[str], required: list[str]) -> list[str]:
    return [req for req in required
            if any(_matches(doc_id, req) for doc_id in included_ids)]


def bm25_pack(brain: PersonalBrain, task: str, *, top_k: int,
              token_budget: int) -> tuple[list[str], int]:
    """Top-BM25 excerpts packed into the same budget; returns (doc_ids, chars)."""
    scores = brain.retriever._bm25_scores(task)
    order = np.argsort(-scores)
    budget_chars = token_budget * 4
    lines = [f"# Context brief for: {task}", ""]
    used = sum(len(line) for line in lines)
    included: list[str] = []
    query_terms = set(tokenise(task))
    for idx in order:
        if len(included) >= top_k or scores[idx] <= 0:
            break
        doc = brain.documents[int(idx)]
        block = [f"### {doc.title}  [{doc.doc_id}]",
                 brain._excerpt(doc, query_terms), ""]
        block_chars = sum(len(b) for b in block)
        if used + block_chars > budget_chars and included:
            continue
        lines.extend(block)
        used += block_chars
        included.append(doc.doc_id)
    return included, used


def context_pack_ids(brain: PersonalBrain, task: str, *, top_k: int,
                     token_budget: int) -> tuple[list[str], int]:
    pack = brain.context_pack(task, top_k=top_k, token_budget=token_budget)
    included = []
    for line in pack.splitlines():
        if not line.startswith("### ") or "excerpt omitted" in line:
            continue
        # First bracketed token containing a path is the doc_id; later
        # bracketed tokens (e.g. trace ids) are not documents.
        for token in _BRACKET_RE.findall(line):
            if "/" in token:
                included.append(token)
                break
    return included, len(pack)


def run(rounds: int, token_budget: int, top_k: int) -> dict:
    tasks = json.loads(
        (ROOT / "examples" / "task_eval_tasks.json").read_text(
            encoding="utf-8"))["tasks"]
    with tempfile.TemporaryDirectory(prefix="pgnr-task-eval-") as state:
        brain = PersonalBrain(
            [ROOT / "examples" / "corpus", ROOT / "examples" / "persona"],
            state_dir=state)
        known_ids = [d.doc_id for d in brain.documents]
        for task in tasks:
            for required in task["required_docs"]:
                if not any(_matches(doc_id, required)
                           for doc_id in known_ids):
                    raise ValueError(
                        f"task {task['id']}: required doc not in corpus: "
                        f"{required}")
        model = brain.train(rounds=rounds, log=lambda *a: None)

        systems = ("no context", "BM25 pack", "context_pack (full brain)")
        per_task = []
        totals = {name: {"recall": 0.0, "usable": 0, "any": 0,
                         "docs": 0, "chars": 0} for name in systems}
        for task in tasks:
            packs = {
                "no context": ([], 0),
                "BM25 pack": bm25_pack(brain, task["task"], top_k=top_k,
                                       token_budget=token_budget),
                "context_pack (full brain)": context_pack_ids(
                    brain, task["task"], top_k=top_k,
                    token_budget=token_budget),
            }
            row = {"id": task["id"], "required": task["required_docs"]}
            for name, (included, chars) in packs.items():
                covered = _covered(included, task["required_docs"])
                recall = len(covered) / len(task["required_docs"])
                totals[name]["recall"] += recall
                totals[name]["usable"] += int(
                    len(covered) == len(task["required_docs"]))
                totals[name]["any"] += int(bool(covered))
                totals[name]["docs"] += len(included)
                totals[name]["chars"] += chars
                row[name] = {"included": len(included),
                             "covered": covered, "recall": round(recall, 4)}
            per_task.append(row)

    n = len(tasks)
    summary = {
        name: {
            "context_hit_rate": round(t["recall"] / n, 4),
            "task_usable_rate": round(t["usable"] / n, 4),
            "any_hit_rate": round(t["any"] / n, 4),
            "mean_docs_included": round(t["docs"] / n, 2),
            "mean_est_tokens": round(t["chars"] / n / 4, 1),
        } for name, t in totals.items()}
    return {
        "tasks": n, "documents": len(known_ids), "rounds": rounds,
        "token_budget": token_budget, "top_k": top_k,
        "gnn_enabled": bool(brain.retriever.config.gnn_enabled),
        "trained_test_metrics": model["test"],
        "systems": summary, "per_task": per_task,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--token-budget", type=int, default=1200)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = run(args.rounds, args.token_budget, args.top_k)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    print(f"tasks={report['tasks']} documents={report['documents']} "
          f"train_rounds={report['rounds']} "
          f"token_budget={report['token_budget']} top_k={report['top_k']} "
          f"gnn_enabled={report['gnn_enabled']}")
    print()
    print("| system | context hit rate | task usable rate | any-hit rate | "
          "mean docs | mean est. tokens |")
    print("|---|---|---|---|---|---|")
    for name, m in report["systems"].items():
        print(f"| {name} | {m['context_hit_rate']:.4f} | "
              f"{m['task_usable_rate']:.4f} | {m['any_hit_rate']:.4f} | "
              f"{m['mean_docs_included']} | {m['mean_est_tokens']} |")
    if args.detail:
        print()
        for row in report["per_task"]:
            cells = "  ".join(
                f"{name}={row[name]['recall']:.2f}"
                f"({len(row[name]['covered'])}/{len(row['required'])})"
                for name in report["systems"])
            print(f"{row['id']:<26} {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
