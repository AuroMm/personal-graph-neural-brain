"""Command-line interface.

Retrieval core:  ``pgnr train`` / ``pgnr query``
Personal brain:  ``pgnr brain context|query|remember|feedback|profile|forget|train``
Reports:         ``pgnr brain scan|growth|owner-model|doctor [--e2e]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .corpus import load_markdown_corpus
from .discovery import discover, install_skill, onboard
from .ingest_feedback import mcp_config_snippet, write_mcp_config
from .personal import FACT_KINDS, PersonalBrain
from .pipeline import GraphRetriever, SearchConfig, write_run_outputs


def _load_tools(path: str | None) -> list[str]:
    if not path:
        return []
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]


def _brain_parser(sub) -> None:
    brain = sub.add_parser("brain", help="personal brain: an agent that learns its person")
    actions = brain.add_subparsers(dest="action", required=True)

    def common(p):
        p.add_argument("--source", action="append", default=[],
                       help="notes/skills/memory directory or file; repeat for "
                            "several (default: sources recorded by onboard "
                            "in <state>/config.json)")
        p.add_argument("--state", default=".pgnr", help="state directory the user owns")
        return p

    p = common(actions.add_parser("context", help="cited context brief before a task"))
    p.add_argument("--task", required=True)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--token-budget", type=int, default=1800)
    p.add_argument("--min-score", type=float, default=None,
                   help="gate: return an empty pack below this top score")
    p.add_argument("--min-confidence", type=float, default=None,
                   help="gate: return an empty pack below this confidence")
    p.add_argument("--include-seed-skills", action="store_true",
                   help="let bundled seed skills compete at full weight "
                        "(default: isolated/down-weighted)")
    p.add_argument("--explore", action="store_true",
                   help="reserve one slot for a low-exposure document "
                        "(labelled exploration; default off)")

    p = common(actions.add_parser("query", help="rank material, with reasons"))
    p.add_argument("--query", required=True)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--include-seed-skills", action="store_true",
                   help="let bundled seed skills compete at full weight")
    p.add_argument("--explore", action="store_true",
                   help="reserve one slot for a low-exposure document "
                        "(labelled exploration; default off)")

    p = common(actions.add_parser("remember", help="store an explicit fact/preference"))
    p.add_argument("--text", required=True)
    p.add_argument("--kind", choices=list(FACT_KINDS), default="fact")
    # --fact-source, not --source: the common --source already means
    # "corpus source directory" on every brain command.
    p.add_argument("--fact-source", default="explicit",
                   help="provenance tier: explicit|owner_file|learning_note|external")
    p.add_argument("--valid-from", help="when the fact became true (date/time)")
    p.add_argument("--supersedes", action="append", default=[],
                   help="fact id or text substring this fact replaces; repeatable")

    p = common(actions.add_parser("feedback", help="learn from used/rejected documents"))
    p.add_argument("--query", default="",
                   help="task/query (optional with --trace-id: the traced "
                        "task is used)")
    p.add_argument("--used", action="append", default=[])
    p.add_argument("--rejected", action="append", default=[])
    p.add_argument("--outcome")
    p.add_argument("--trace-id",
                   help="trace_id from a context pack (implicit feedback)")
    p.add_argument("--used-doc-id", action="append", default=[],
                   help="doc_id actually cited from the traced pack; repeatable")

    common(actions.add_parser("profile", help="what the brain believes, and why"))

    p = common(actions.add_parser("forget", help="forget a fact or reset a topic"))
    p.add_argument("--target", default="",
                   help="fact id or substring (omit with --revoke-source)")
    # --revoke-source, not --source: the common --source already means
    # "corpus source directory" on every brain command.
    p.add_argument("--revoke-source",
                   help="revoke every fact derived from this source")
    p.add_argument("--verify", action="store_true",
                   help="report residual references after forgetting")

    p = common(actions.add_parser("train", help="search retrieval weights on this corpus"))
    p.add_argument("--rounds", type=int, default=60)
    common(actions.add_parser("audit", help="memory governance audit"))
    common(actions.add_parser("radar", help="Brain Radar 认知巡检"))
    p = common(actions.add_parser("demo", help="with/without-brain comparison"))
    p.add_argument("--task", default="what should I focus on next")
    p = common(actions.add_parser("decide", help="Recall/Clarify/Abstain gate"))
    p.add_argument("--task", required=True)
    common(actions.add_parser("graph-health",
                              help="isolated/ambiguous/near-duplicate report"))
    common(actions.add_parser("merge-entities",
                              help="cluster + merge entity aliases (reversible)"))
    p = common(actions.add_parser("unmerge", help="undo entity alias merges"))
    p.add_argument("--target",
                   help="alias or canonical to unmerge (default: all)")
    p = common(actions.add_parser("doctor", help="self-check gate"))
    p.add_argument("--e2e", action="store_true",
                   help="also run the end-to-end loop proof on isolated "
                        "temporary state (write/recall/cite/learn/forget)")
    for name, help_text in (
            ("scan", "Brain Scan 认知体检： shareable markdown report"),
            ("growth", "growth log 成长日志： period diff from state history"),
            ("owner-model", "owner model 主人模型页： 项目/偏好/禁忌/口吻")):
        p = common(actions.add_parser(name, help=help_text))
        p.add_argument("--json", action="store_true",
                       help="print structured JSON instead of markdown")
        p.add_argument("--out", help="write the markdown report to this file")
        if name == "growth":
            p.add_argument("--days", type=int, default=30,
                           help="growth window in days (default 30)")
    p = common(actions.add_parser("backup", help="export learned state"))
    p.add_argument("--out")
    p = common(actions.add_parser("note", help="extract preferences from a message"))
    p.add_argument("--text", required=True)
    common(actions.add_parser("changes", help="what changed in sources since onboarding"))
    p = common(actions.add_parser("interview", help="cold-start interview questions/answers"))
    p.add_argument("--answers", help="JSON dict of kind -> answer")
    p = common(actions.add_parser("export-graph", help="interactive HTML graph view"))
    p.add_argument("--out", default="brain-graph.html")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pgnr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="search configurations on a Markdown corpus")
    train.add_argument("--corpus", required=True, help="directory of .md files")
    train.add_argument("--out", default="artifacts/run", help="output directory")
    train.add_argument("--rounds", type=int, default=30)
    train.add_argument("--protocol", choices=["heldout", "transductive"], default="heldout")
    train.add_argument("--seed", type=int, default=20270101)
    train.add_argument("--max-nodes", type=int, default=35_000)
    train.add_argument("--tools", help="optional text file, one tool/concept name per line")

    query = sub.add_parser("query", help="rank documents for a query using a trained model")
    query.add_argument("--corpus", required=True)
    query.add_argument("--model", required=True, help="model.json from a train run")
    query.add_argument("--query", required=True)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--tools")

    disc = sub.add_parser("discover", help="find the person's material (read-only)")
    disc.add_argument("--root", action="append", default=[],
                      help="root to scan; repeatable (default: cwd + home)")
    disc.add_argument("--deep", action="store_true",
                      help="also sample headings/freshness/language (local, opt-in)")

    onb = sub.add_parser("onboard", help="ingest consented sources, build graph, train")
    onb.add_argument("--source", action="append", default=[],
                     help="consented source; repeatable. Omit to use discovery "
                          "results (requires --yes)")
    onb.add_argument("--root", action="append", default=[])
    onb.add_argument("--state", default=".pgnr")
    onb.add_argument("--rounds", type=int, default=60)
    onb.add_argument("--no-seed", action="store_true",
                     help="do not include the bundled seed skills")
    onb.add_argument("--yes", action="store_true",
                     help="confirm ingestion of the discovered sources")
    onb.add_argument("--fast", action="store_true",
                     help="skeleton ingest: title/category/entity graph only, "
                          "skip full-text chunking + weight search; a later "
                          "full onboard upgrades it (state survives)")

    inst = sub.add_parser("install", help="install SKILL.md + MCP config for an agent")
    inst.add_argument("--target", help="agent skill directory "
                                       "(optional with --mcp-config)")
    inst.add_argument("--source", action="append", default=[])
    inst.add_argument("--state", default=".pgnr")
    inst.add_argument("--mcp-config", action="store_true",
                      help="print the standard mcpServers JSON snippet "
                           "(pgnr-mcp + PGNR_SOURCES/PGNR_STATE env)")
    inst.add_argument("--mcp-config-path",
                      help="merge the snippet into this MCP config file "
                           "without overwriting other servers")

    srv = sub.add_parser("serve", help="HTTP JSON API for any agent/framework")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8765)
    srv.add_argument("--source", action="append", default=[])
    srv.add_argument("--state", default=".pgnr")

    learn = sub.add_parser("learn", help="conditional GitHub learning task")
    lactions = learn.add_subparsers(dest="learn_action", required=True)
    lp = lactions.add_parser("plan", help="should we learn now? bounded plan")
    lp.add_argument("--source", action="append", default=[])
    lp.add_argument("--state", default=".pgnr")
    lp.add_argument("--rounds", type=int, default=5)
    ls = lactions.add_parser("search", help="search a learning track, scored")
    ls.add_argument("--track", default="agent-frameworks")
    ls.add_argument("--limit", type=int, default=10)
    li = lactions.add_parser("ingest", help="save a repo README as a learning note")
    li.add_argument("--repo", required=True, help="owner/name")
    li.add_argument("--dest", default="learning-notes")

    _brain_parser(sub)
    args = parser.parse_args(argv)

    if args.command == "learn":
        from .github_learning import ingest_repo_note, plan_learning, search_github
        if args.learn_action == "plan":
            profile = {"maturity": {"score": 0}, "interactions_learned_from": 0}
            if args.source:
                profile = PersonalBrain(args.source, args.state).profile()
            print(json.dumps(plan_learning(profile, rounds=args.rounds),
                             ensure_ascii=False, indent=1))
        elif args.learn_action == "search":
            print(json.dumps(search_github(args.track, limit=args.limit),
                             ensure_ascii=False, indent=1))
        elif args.learn_action == "ingest":
            print(ingest_repo_note(args.repo, args.dest))
        return 0
    if args.command == "serve":
        import os
        if args.source:
            os.environ["PGNR_SOURCES"] = os.pathsep.join(args.source)
        os.environ["PGNR_STATE"] = args.state
        from .http_server import serve
        serve(args.host, args.port)
        return 0
    if args.command == "discover":
        print(json.dumps(discover(args.root or None, deep=args.deep), ensure_ascii=False, indent=1))
        return 0
    if args.command == "install":
        if not args.target and not args.mcp_config and not args.mcp_config_path:
            print("Nothing to install: pass --target <skill dir> and/or "
                  "--mcp-config [--mcp-config-path <file>].")
            return 2
        sources = args.source or None
        if sources is None:  # default: what onboard recorded for this state
            config_file = Path(args.state).expanduser() / "config.json"
            if config_file.exists():
                try:
                    sources = json.loads(
                        config_file.read_text(encoding="utf-8")).get("sources") or None
                except (json.JSONDecodeError, OSError):
                    sources = None
        if args.target:
            print(json.dumps(install_skill(args.target, sources=sources,
                                           state_dir=args.state),
                             ensure_ascii=False, indent=1))
        if args.mcp_config_path:
            try:
                result = write_mcp_config(args.mcp_config_path, sources=sources,
                                          state_dir=args.state)
            except ValueError as exc:
                print(str(exc))
                return 2
            print(json.dumps({k: result[k] for k in
                              ("written_to", "merged", "servers")},
                             ensure_ascii=False, indent=1))
        elif args.mcp_config:
            # Pure snippet on stdout when no --target output precedes it,
            # so it can be piped straight into an MCP config file.
            print(json.dumps(mcp_config_snippet(sources, args.state),
                             ensure_ascii=False, indent=2))
        return 0
    if args.command == "onboard":
        sources = args.source
        if sources and not args.yes:
            # Explicit --source is not consent by itself: require --yes or
            # an existing consent record covering these sources.
            consent_sources = []
            state_file = Path(args.state).expanduser() / "brain_state.json"
            if state_file.exists():
                try:
                    consent = json.loads(state_file.read_text(encoding="utf-8")).get("consent") or {}
                    consent_sources = consent.get("sources", [])
                except (json.JSONDecodeError, OSError):
                    consent_sources = []
            wanted = {str(Path(s).expanduser()) for s in sources}
            if not wanted.issubset(set(consent_sources)):
                print("Consent required — nothing ingested. Re-run with --yes "
                      "to confirm ingestion of: " + ", ".join(sources))
                return 2
        if not sources:
            found = discover(args.root or None)
            print(json.dumps(found, ensure_ascii=False, indent=1))
            if not args.yes:
                print("\nDiscovery only — nothing ingested. Re-run with --yes "
                      "to ingest the sources above, or pass --source explicitly.")
                return 0
            sources = [c["path"] for c in found["candidates"]]
            if not sources:
                print("No candidate sources found. Point --source at the "
                      "person's notes/skills/memory manually.")
                return 1
        report = onboard(sources, args.state, train_rounds=args.rounds,
                         include_seed=not args.no_seed, fast=args.fast)
        print(json.dumps({k: report[k] for k in
                          ("mode", "ingest_estimate", "graph_stats", "trained",
                           "maturity", "smoke_query", "elapsed_s", "config_path")},
                         ensure_ascii=False, indent=1))
        print("smoke hits:", [h["doc_id"] for h in report["smoke_hits"]])
        return 0
    if args.command == "brain":
        sources = args.source
        if not sources:  # default: what onboard recorded
            config_file = Path(args.state).expanduser() / "config.json"
            if config_file.exists():
                try:
                    sources = json.loads(config_file.read_text(encoding="utf-8")).get("sources", [])
                except (json.JSONDecodeError, OSError):
                    sources = []
            if not sources:
                print("No --source given and no onboard config at "
                      f"{config_file}; run `pgnr onboard --yes` first or pass --source.")
                return 2
        brain = PersonalBrain(sources, args.state)
        if args.action == "context":
            print(brain.context_pack(args.task, top_k=args.top_k,
                                     token_budget=args.token_budget,
                                     min_score=args.min_score,
                                     min_confidence=args.min_confidence,
                                     explore=args.explore,
                                     include_seed_skills=args.include_seed_skills))
        elif args.action == "query":
            for rank, hit in enumerate(
                    brain.rank(args.query, top_k=args.top_k,
                               explore=args.explore,
                               include_seed_skills=args.include_seed_skills), 1):
                print(f"{rank}. [{hit['label']}] {hit['title']} ({hit['doc_id']}, "
                      f"score={hit['score']}, boost={hit['personal_boost']}"
                      f"{', exploration' if hit.get('exploration') else ''})")
                print(f"   why: {'; '.join(hit['why'])}")
        elif args.action == "remember":
            print(json.dumps(brain.remember(
                args.text, kind=args.kind, source=args.fact_source,
                valid_from=args.valid_from,
                supersedes=args.supersedes or None), ensure_ascii=False))
        elif args.action == "feedback":
            if not args.query and not args.trace_id:
                print("feedback needs --query and/or --trace-id")
                return 2
            try:
                result = brain.learn(args.query, used=args.used,
                                     rejected=args.rejected, outcome=args.outcome,
                                     trace_id=args.trace_id,
                                     used_doc_ids=args.used_doc_id or None)
            except ValueError as exc:
                print(str(exc))
                return 2
            print(json.dumps(result, ensure_ascii=False))
        elif args.action == "profile":
            print(json.dumps(brain.profile(), ensure_ascii=False, indent=1))
        elif args.action == "forget":
            print(json.dumps(brain.forget(args.target, verify=args.verify,
                                          source=args.revoke_source),
                             ensure_ascii=False))
        elif args.action == "audit":
            print(json.dumps({**brain.audit(), "radar": brain.radar()},
                             ensure_ascii=False, indent=1))
        elif args.action == "radar":
            print(json.dumps(brain.radar(), ensure_ascii=False, indent=1))
        elif args.action == "demo":
            print(json.dumps(brain.demo(args.task), ensure_ascii=False, indent=1))
        elif args.action == "decide":
            print(json.dumps(brain.decide(args.task), ensure_ascii=False, indent=1))
        elif args.action == "graph-health":
            print(json.dumps(brain.graph_health(), ensure_ascii=False, indent=1))
        elif args.action == "merge-entities":
            print(json.dumps(brain.merge_entities(), ensure_ascii=False, indent=1))
        elif args.action == "unmerge":
            try:
                print(json.dumps(brain.unmerge(args.target),
                                 ensure_ascii=False, indent=1))
            except ValueError as exc:
                print(str(exc))
                return 2
        elif args.action == "doctor":
            result = brain.health_check()
            if args.e2e:
                result["e2e"] = brain.doctor_e2e()
            print(json.dumps(result, ensure_ascii=False, indent=1))
            return 0 if result["ok"] and result.get("e2e", {}).get("ok", True) else 1
        elif args.action in ("scan", "growth", "owner-model"):
            report = (brain.scan() if args.action == "scan"
                      else brain.growth(days=args.days) if args.action == "growth"
                      else brain.owner_model())
            if args.out:
                Path(args.out).expanduser().write_text(
                    report["markdown"], encoding="utf-8")
                print(args.out)
            elif args.json:
                print(json.dumps({k: v for k, v in report.items()
                                  if k != "markdown"},
                                 ensure_ascii=False, indent=1))
            else:
                print(report["markdown"])
        elif args.action == "backup":
            print(brain.export_backup(args.out))
        elif args.action == "note":
            print(json.dumps(brain.learn_from_message(args.text), ensure_ascii=False))
        elif args.action == "interview":
            if args.answers:
                print(json.dumps(brain.record_interview(json.loads(args.answers)),
                                 ensure_ascii=False))
            else:
                print(json.dumps(brain.interview_questions(), ensure_ascii=False, indent=1))
        elif args.action == "changes":
            print(json.dumps(brain.check_changes(), ensure_ascii=False, indent=1))
        elif args.action == "export-graph":
            print(brain.export_graph(args.out))
        elif args.action == "train":
            model = brain.train(rounds=args.rounds)
            print(f"trained: test Hit@5={model['test']['Hit5']} "
                  f"Hit@10={model['test']['Hit10']} (protocol={model['protocol']})")
        return 0

    documents = load_markdown_corpus(args.corpus)
    config = SearchConfig(
        rounds=getattr(args, "rounds", 30),
        protocol=getattr(args, "protocol", "heldout"),
        seed=getattr(args, "seed", 20270101),
        max_nodes=getattr(args, "max_nodes", 35_000),
        tools=_load_tools(args.tools),
    )
    retriever = GraphRetriever(documents, config)
    print(f"graph: {retriever.graph_stats}")

    if args.command == "train":
        result = retriever.search()
        paths = write_run_outputs(result, args.out)
        model = result["model"]
        print(f"test Hit@5={model['test']['Hit5']} Hit@10={model['test']['Hit10']} "
              f"MRR={model['test']['MRR']} (protocol={model['protocol']})")
        for name, path in paths.items():
            print(f"{name}: {path}")
        return 0

    model = json.loads(Path(args.model).read_text(encoding="utf-8"))
    for rank, hit in enumerate(retriever.query(args.query, model, top_k=args.top_k), 1):
        print(f"{rank}. [{hit['label']}] {hit['title']}  ({hit['doc_id']}, score={hit['score']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
