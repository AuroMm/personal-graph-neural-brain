"""Command-line interface.

Retrieval core:  ``pgnr train`` / ``pgnr query``
Personal brain:  ``pgnr brain context|query|remember|feedback|profile|forget|train``
Reports:         ``pgnr brain scan|growth|owner-model|doctor [--e2e]``
Product:         ``pgnr import`` / ``pgnr watch`` / ``pgnr people`` /
                 ``pgnr brain starmap|cite``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .corpus import load_markdown_corpus
from .discovery import discover, install_skill, onboard
from .ingest_feedback import (clamp_top_k, mcp_config_snippet,
                              write_mcp_config)
from .personal import FACT_KINDS, PersonalBrain
from .pipeline import GraphRetriever, SearchConfig, write_run_outputs

# CLI resource ceilings, aligned with the HTTP/MCP adapters (review4):
# top_k clamps exactly like HTTP (clamp_top_k, max MAX_TOP_K=50);
# token_budget clamps too, while rounds/max_nodes are refused above
# the ceiling instead of silently truncated (training semantics).
MAX_TOKEN_BUDGET = 8000
MAX_ROUNDS = 500
MAX_NODES = 200_000
MAX_LEARN_ROUNDS = 20      # plan_learning's own bound
MAX_SEARCH_LIMIT = 10      # search_github's own bound
_MAX_TOOLS_BYTES = 1_000_000
_MAX_TOOLS_LINES = 10_000


def _config_sources(state: str) -> list[str] | None:
    """Sources recorded by onboard, type-validated.

    A corrupted config (e.g. ``"sources": "abc"``) must not be split
    into per-character sources; anything but list[str] is ignored.
    """
    config_file = Path(state).expanduser() / "config.json"
    if not config_file.exists():
        return None
    try:
        sources = json.loads(
            config_file.read_text(encoding="utf-8")).get("sources")
    except (json.JSONDecodeError, OSError, AttributeError):
        return None
    if (isinstance(sources, list) and sources
            and all(isinstance(x, str) and x for x in sources)):
        return sources
    return None


def _load_tools(path: str | None) -> list[str]:
    if not path:
        return []
    tools_path = Path(path)
    if tools_path.stat().st_size > _MAX_TOOLS_BYTES:
        raise ValueError(
            f"tools file too large (> {_MAX_TOOLS_BYTES} bytes): {path}")
    lines = tools_path.read_text(encoding="utf-8").splitlines()
    if len(lines) > _MAX_TOOLS_LINES:
        raise ValueError(
            f"tools file has too many lines (> {_MAX_TOOLS_LINES}): {path}")
    tools = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            tools.append(stripped)
    return tools


def _brain_parser(
        sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    brain = sub.add_parser("brain", help="personal brain: an agent that learns its person")
    actions = brain.add_subparsers(dest="action", required=True)

    def common(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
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
    p = common(actions.add_parser(
        "starmap", help="interactive star map HTML (click node -> neighbours)"))
    p.add_argument("--out", default="brain-starmap.html")
    p.add_argument("--max-nodes", type=int, default=300)
    p = common(actions.add_parser(
        "cite", help="auto citation feedback: scan an answer for doc_ids"))
    p.add_argument("--answer", help="the finished answer text")
    p.add_argument("--answer-file", help="file holding the finished answer")
    p.add_argument("--trace-id", help="trace_id from the context pack "
                                      "(default: embedded in the answer)")
    p.add_argument("--query", default="", help="task/query for the feedback")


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
                           "(pgnr-mcp + PGNR_SOURCES_JSON/PGNR_STATE env)")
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
    li.add_argument("--known-capability", action="append", default=[],
                    help="capability id already covered; repeatable "
                         "(exact-id dedupe in the audit)")
    li.add_argument("--state", default=".pgnr",
                    help="state dir holding the confirmation token file")
    li.add_argument("--confirm-token",
                    help="person's confirmation token (required only when "
                         "PGNR_REQUIRE_CONFIRMATION=1)")

    imp = sub.add_parser(
        "import", help="import PDF/DOCX/ChatGPT/Claude/Obsidian as Markdown")
    imp.add_argument("paths", nargs="+",
                     help="file(s) or directorie(s) to import")
    imp.add_argument("--dest", required=True,
                     help="directory for the imported .md mirror "
                          "(add it as a brain --source)")
    imp.add_argument("--source-tier", choices=["owner_file", "external"],
                     default="owner_file",
                     help="trust tier for imported material")
    imp.add_argument("--obsidian", action="store_true",
                     help="treat directories as Obsidian vaults")

    watch = sub.add_parser(
        "watch", help="poll sources and absorb changes into the brain")
    watch.add_argument("--source", action="append", default=[])
    watch.add_argument("--state", default=".pgnr")
    watch.add_argument("--interval", type=float, default=2.0,
                       help="poll interval seconds (default 2)")
    watch.add_argument("--debounce", type=float, default=0.5,
                       help="seconds a burst must settle (default 0.5)")
    watch.add_argument("--max-polls", type=int, default=None,
                       help="stop after N polls (default: run until Ctrl-C)")
    watch.add_argument("--hash", action="store_true",
                       help="hash file contents each poll (catches "
                            "same-size edits with restored mtime)")

    people = sub.add_parser(
        "people", help="multi-person namespaces with per-person consent")
    pactions = people.add_subparsers(dest="people_action", required=True)

    def people_common(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--root", default=".pgnr-people",
                       help="people root directory")
        return p

    p = people_common(pactions.add_parser("register",
                                          help="register + record consent"))
    p.add_argument("--person", required=True)
    p.add_argument("--source", action="append", default=[], required=True)
    p.add_argument("--yes", action="store_true",
                   help="the person explicitly consents to these sources")
    p.add_argument("--note", default="")
    people_common(pactions.add_parser("list", help="list registered people"))
    for name, help_text in (("check", "consent check, nothing ingested"),
                            ("revoke", "revoke consent (stop switch)"),
                            ("delete", "delete namespace (needs --yes)")):
        p = people_common(pactions.add_parser(name, help=help_text))
        p.add_argument("--person", required=True)
        if name == "delete":
            p.add_argument("--yes", action="store_true")

    _brain_parser(sub)
    args = parser.parse_args(argv)

    if args.command == "import":
        from .importers import import_paths, write_imported_markdown
        try:
            documents = import_paths(args.paths, source=args.source_tier,
                                     obsidian=args.obsidian)
            written = write_imported_markdown(documents, args.dest)
        except (ValueError, OSError) as exc:
            print(str(exc))
            return 2
        print(json.dumps({"imported": len(documents),
                          "dest": args.dest,
                          "files": [str(p) for p in written]},
                         ensure_ascii=False, indent=1))
        return 0
    if args.command == "watch":
        if args.interval <= 0 or args.debounce < 0:
            print("--interval must be > 0 and --debounce >= 0")
            return 2
        if args.max_polls is not None and args.max_polls <= 0:
            print("--max-polls must be positive")
            return 2
        watch_sources: list[str | Path] = list(
            args.source or _config_sources(args.state) or [])
        if not watch_sources:
            print("No --source given and no onboard config; pass --source.")
            return 2
        from .watch import watch_brain
        try:
            absorbed = watch_brain(
                watch_sources, args.state, interval=args.interval,
                debounce=args.debounce, max_polls=args.max_polls,
                hash_content=args.hash,
                on_absorb=lambda result: print(
                    json.dumps(result, ensure_ascii=False), flush=True))
        except (ValueError, OSError, PermissionError) as exc:
            print(str(exc))
            return 2
        except KeyboardInterrupt:
            return 0
        print(json.dumps({"absorbed_bursts": absorbed}))
        return 0
    if args.command == "people":
        from .multi_person import MultiPersonBrain
        manager = MultiPersonBrain(args.root)
        try:
            if args.people_action == "register":
                result = manager.register(args.person, args.source,
                                          consent=args.yes, note=args.note)
            elif args.people_action == "list":
                result = manager.list_people()
            elif args.people_action == "check":
                result = manager.check_consent(args.person)
            elif args.people_action == "revoke":
                result = manager.revoke(args.person)
            else:  # delete
                result = manager.delete_person(args.person,
                                               confirm=args.yes)
        except (ValueError, KeyError, PermissionError) as exc:
            print(str(exc))
            return 2
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0

    if args.command == "learn":
        from .github_learning import ingest_repo_note, plan_learning, search_github
        if args.learn_action == "plan":
            if not 1 <= args.rounds <= MAX_LEARN_ROUNDS:
                print(f"--rounds must be between 1 and {MAX_LEARN_ROUNDS}")
                return 2
            profile = {"maturity": {"score": 0}, "interactions_learned_from": 0}
            learn_sources: list[str | Path] = list(
                args.source or _config_sources(args.state) or [])
            if learn_sources:
                profile = PersonalBrain(learn_sources, args.state).profile()
            print(json.dumps(plan_learning(profile, rounds=args.rounds),
                             ensure_ascii=False, indent=1))
        elif args.learn_action == "search":
            if args.limit <= 0:
                print("--limit must be positive")
                return 2
            args.limit = min(args.limit, MAX_SEARCH_LIMIT)
            try:
                print(json.dumps(search_github(args.track, limit=args.limit),
                                 ensure_ascii=False, indent=1))
            except ValueError as exc:
                print(str(exc))
                return 2
        elif args.learn_action == "ingest":
            try:
                print(ingest_repo_note(
                    args.repo, args.dest,
                    known_capabilities=args.known_capability or None,
                    state_dir=args.state,
                    confirm_token=args.confirm_token))
            except (ValueError, PermissionError) as exc:
                print(str(exc))
                return 2
        return 0
    if args.command == "serve":
        if args.host not in ("127.0.0.1", "::1"):
            print(f"refusing to serve on non-loopback host {args.host!r}: "
                  "this API exposes the owner's private notes over "
                  "plaintext HTTP; bind 127.0.0.1/::1 and put a TLS "
                  "reverse proxy in front for remote access",
                  file=sys.stderr)
            return 2
        if not (0 < args.port < 65536):
            print("--port must be in 1..65535")
            return 2
        saved_env = {k: os.environ.get(k) for k in
                     ("PGNR_SOURCES_JSON", "PGNR_SOURCES", "PGNR_STATE")}
        try:
            if args.source:
                # JSON array form: a path may contain os.pathsep (item 50).
                os.environ["PGNR_SOURCES_JSON"] = json.dumps(args.source)
                os.environ.pop("PGNR_SOURCES", None)
            os.environ["PGNR_STATE"] = args.state
            from .http_server import serve
            serve(args.host, args.port)
        finally:
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        return 0
    if args.command == "discover":
        print(json.dumps(discover(args.root or None, deep=args.deep), ensure_ascii=False, indent=1))
        return 0
    if args.command == "install":
        if not args.target and not args.mcp_config and not args.mcp_config_path:
            print("Nothing to install: pass --target <skill dir> and/or "
                  "--mcp-config [--mcp-config-path <file>].")
            return 2
        install_sources: list[str] | None = (
            args.source or _config_sources(args.state))
        parts: dict[str, Any] = {}
        if args.target:
            parts["skill"] = install_skill(args.target,
                                           sources=install_sources,
                                           state_dir=args.state)
        if args.mcp_config_path:
            try:
                result = write_mcp_config(args.mcp_config_path,
                                          sources=install_sources,
                                          state_dir=args.state)
            except ValueError as exc:
                print(str(exc))
                return 2
            parts["mcp"] = {k: result[k] for k in
                            ("written_to", "merged", "servers")}
        elif args.mcp_config:
            parts["mcp_snippet"] = mcp_config_snippet(install_sources,
                                                      args.state)
        if len(parts) == 1:
            # Single component keeps its historical flat shape; the bare
            # MCP snippet stays pipeable into a config file.
            print(json.dumps(next(iter(parts.values())),
                             ensure_ascii=False, indent=2))
        else:
            # Never emit two concatenated JSON objects on stdout.
            print(json.dumps(parts, ensure_ascii=False, indent=1))
        return 0
    if args.command == "onboard":
        if not 0 <= args.rounds <= MAX_ROUNDS:
            print(f"--rounds must be between 0 and {MAX_ROUNDS}")
            return 2
        sources = list(args.source)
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
            wanted = {str(Path(s).expanduser().resolve()) for s in sources}
            recorded = {str(Path(s).expanduser().resolve())
                        for s in consent_sources if isinstance(s, str)}
            if not wanted.issubset(recorded):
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
        # Parameter boundaries first, before building the brain.
        if getattr(args, "top_k", 1) <= 0:
            print("--top-k must be positive")
            return 2
        if getattr(args, "token_budget", 1) <= 0:
            print("--token-budget must be positive")
            return 2
        if getattr(args, "days", 1) <= 0:
            print("--days must be positive")
            return 2
        if not 0 <= getattr(args, "rounds", 0) <= MAX_ROUNDS:
            print(f"--rounds must be between 0 and {MAX_ROUNDS}")
            return 2
        if not 1 <= getattr(args, "max_nodes", 1) <= 5000:
            print("--max-nodes must be between 1 and 5000")
            return 2
        # Same clamp as HTTP/MCP: top_k into [1, MAX_TOP_K].
        if hasattr(args, "top_k"):
            args.top_k = clamp_top_k(args.top_k)
        if hasattr(args, "token_budget"):
            args.token_budget = min(args.token_budget, MAX_TOKEN_BUDGET)
        brain_sources: list[str | Path] = list(
            args.source or _config_sources(args.state) or [])
        if not brain_sources:
            config_file = Path(args.state).expanduser() / "config.json"
            if args.action == "doctor":
                # Doctor must diagnose a missing/broken setup, not
                # refuse to run because of it.
                state_dir = Path(args.state).expanduser()
                checks = [
                    {"check": "onboard config present", "ok": False,
                     "detail": f"missing_config: {config_file}"},
                    {"check": "state directory exists",
                     "ok": state_dir.exists(),
                     "detail": str(state_dir)},
                    {"check": "brain state present",
                     "ok": (state_dir / "brain_state.json").exists(),
                     "detail": str(state_dir / "brain_state.json")},
                ]
                if args.e2e:
                    checks.append({"check": "doctor e2e", "ok": False,
                                   "detail": "skipped: no sources"})
                print(json.dumps({"ok": False, "missing_config": True,
                                  "checks": checks},
                                 ensure_ascii=False, indent=1))
                return 1
            print("No --source given and no onboard config at "
                  f"{config_file}; run `pgnr onboard --yes` first or pass --source.")
            return 2
        brain = PersonalBrain(brain_sources, args.state)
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
                out_path = Path(args.out).expanduser()
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(report["markdown"], encoding="utf-8")
                if args.json:
                    print(json.dumps({k: v for k, v in report.items()
                                      if k != "markdown"},
                                     ensure_ascii=False, indent=1))
                else:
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
                try:
                    answers = json.loads(args.answers)
                except json.JSONDecodeError as exc:
                    print(f"--answers is not valid JSON: {exc}")
                    return 2
                if not isinstance(answers, dict):
                    print("--answers must be a JSON object of kind -> answer")
                    return 2
                print(json.dumps(brain.record_interview(answers),
                                 ensure_ascii=False))
            else:
                print(json.dumps(brain.interview_questions(), ensure_ascii=False, indent=1))
        elif args.action == "changes":
            print(json.dumps(brain.check_changes(), ensure_ascii=False, indent=1))
        elif args.action == "export-graph":
            print(brain.export_graph(args.out))
        elif args.action == "starmap":
            from .starmap import export_starmap
            print(export_starmap(brain, args.out,
                                 max_nodes=args.max_nodes))
        elif args.action == "cite":
            if bool(args.answer) == bool(args.answer_file):
                print("cite needs exactly one of --answer / --answer-file")
                return 2
            answer = args.answer
            if args.answer_file:
                try:
                    answer = Path(args.answer_file).expanduser().read_text(
                        encoding="utf-8")
                except OSError as exc:
                    print(str(exc))
                    return 2
            from .watch import auto_citation_feedback
            result = auto_citation_feedback(
                brain, answer or "", trace_id=args.trace_id,
                query=args.query)
            print(json.dumps(result, ensure_ascii=False))
            return 0 if result["learned"] or not result["cited_doc_ids"] else 2
        elif args.action == "train":
            model = brain.train(rounds=args.rounds)
            print(f"trained: test Hit@5={model['test']['Hit5']} "
                  f"Hit@10={model['test']['Hit10']} (protocol={model['protocol']})")
        return 0

    if args.command == "train":
        if not 0 <= args.rounds <= MAX_ROUNDS:
            print(f"--rounds must be between 0 and {MAX_ROUNDS}")
            return 2
        if not 1 <= args.max_nodes <= MAX_NODES:
            print(f"--max-nodes must be between 1 and {MAX_NODES}")
            return 2
        try:
            documents = load_markdown_corpus(args.corpus)
            tools = _load_tools(args.tools)
        except (OSError, ValueError) as exc:
            print(str(exc))
            return 2
        if not documents:
            print(f"no Markdown documents found in {args.corpus}")
            return 2
        config = SearchConfig(rounds=args.rounds, protocol=args.protocol,
                              seed=args.seed, max_nodes=args.max_nodes,
                              tools=tools)
        retriever = GraphRetriever(documents, config)
        print(f"graph: {retriever.graph_stats}")
        result = retriever.search()
        paths = write_run_outputs(result, args.out)
        model = result["model"]
        print(f"test Hit@5={model['test']['Hit5']} Hit@10={model['test']['Hit10']} "
              f"MRR={model['test']['MRR']} (protocol={model['protocol']})")
        for name, path in paths.items():
            print(f"{name}: {path}")
        return 0

    if args.command != "query":  # unreachable: argparse required=True
        return 2
    # query: restore the training configuration + saved GNN weights
    # from model.json; inference builds the full (transductive) graph
    # and never retrains.
    if args.top_k <= 0:
        print("--top-k must be positive")
        return 2
    args.top_k = clamp_top_k(args.top_k)  # same clamp as HTTP/MCP
    try:
        model = json.loads(Path(args.model).expanduser()
                           .read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read model {args.model}: {exc}")
        return 2
    if not isinstance(model, dict) or "spec" not in model \
            or "weights" not in model:
        print(f"model {args.model} is missing 'spec'/'weights'")
        return 2
    try:
        documents = load_markdown_corpus(args.corpus)
        tools = _load_tools(args.tools)
    except (OSError, ValueError) as exc:
        print(str(exc))
        return 2
    if not documents:
        print(f"no Markdown documents found in {args.corpus}")
        return 2
    saved = model.get("config") or {}
    known = {f for f in SearchConfig.__dataclass_fields__}
    config_kwargs = {k: v for k, v in saved.items() if k in known}
    config_kwargs.update(rounds=0, protocol="transductive")
    if tools:
        config_kwargs["tools"] = tools
    gnn_params = None
    weights_rel = model.get("gnn_weights_path")
    if weights_rel:
        weights_path = Path(args.model).expanduser().parent / weights_rel
        try:
            import numpy as np
            with np.load(weights_path) as data:
                gnn_params = {k: data[k] for k in data.files}
        except (OSError, ValueError) as exc:
            print(f"cannot load GNN weights {weights_path}: {exc}",
                  file=sys.stderr)
            return 2
    elif (model.get("gnn") or {}).get("enabled"):
        print("warning: model has no saved GNN weights (trained before "
              "weights were persisted); GNN feature disabled for this "
              "query — retrain to persist weights", file=sys.stderr)
        config_kwargs["gnn_enabled"] = False
    config = SearchConfig(**config_kwargs)
    retriever = GraphRetriever(documents, config, gnn_params=gnn_params,
                               train_gnn=False)
    print(f"graph: {retriever.graph_stats}")
    for rank, hit in enumerate(retriever.query(args.query, model, top_k=args.top_k), 1):
        print(f"{rank}. [{hit['label']}] {hit['title']}  ({hit['doc_id']}, score={hit['score']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
