"""MCP server: plug the personal brain into any MCP-capable agent.

Run:
    PGNR_SOURCES=~/notes:~/skills:~/memory PGNR_STATE=~/.pgnr pgnr-mcp

Tools exposed: brain_context, brain_query, brain_remember, brain_feedback,
brain_profile, brain_forget.  Transport is newline-delimited JSON-RPC 2.0
over stdio, implemented directly so the package needs no extra dependency.
"""

from __future__ import annotations

import json
import os
import sys

from . import __version__
from .personal import PersonalBrain

TOOLS = [
    {"name": "brain_context",
     "description": "Before acting on a task, get a cited context brief about "
                    "this person and their most relevant material.",
     "inputSchema": {"type": "object", "properties": {
         "task": {"type": "string"}, "top_k": {"type": "integer", "default": 6}},
         "required": ["task"]}},
    {"name": "brain_query",
     "description": "Rank the person's material for a query, with reasons.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"}, "top_k": {"type": "integer", "default": 8}},
         "required": ["query"]}},
    {"name": "brain_remember",
     "description": "Store an explicit fact/preference/goal/style/constraint "
                    "about the person, with provenance.",
     "inputSchema": {"type": "object", "properties": {
         "text": {"type": "string"},
         "kind": {"type": "string", "enum": ["fact", "preference", "goal",
                                             "style", "project", "person", "constraint"],
                  "default": "fact"}},
         "required": ["text"]}},
    {"name": "brain_feedback",
     "description": "After a task, report which doc_ids helped (used) and "
                    "which misled (rejected) so the brain learns this person.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string"},
         "used": {"type": "array", "items": {"type": "string"}},
         "rejected": {"type": "array", "items": {"type": "string"}},
         "outcome": {"type": "string"}},
         "required": ["query"]}},
    {"name": "brain_note",
     "description": "Extract explicit preferences/constraints/goals from a "
                    "message the person just sent, and remember them.",
     "inputSchema": {"type": "object", "properties": {
         "text": {"type": "string"}}, "required": ["text"]}},
    {"name": "brain_profile",
     "description": "What the brain believes about the person, and why: "
                    "explicit memory, inferred preferences, maturity.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "brain_forget",
     "description": "Forget a fact (id or substring) or reset a topic's affinities.",
     "inputSchema": {"type": "object", "properties": {
         "target": {"type": "string"}}, "required": ["target"]}},
]


def _brain() -> PersonalBrain:
    sources = [s for s in os.environ.get("PGNR_SOURCES", "").split(os.pathsep) if s]
    if not sources:
        raise RuntimeError("set PGNR_SOURCES to colon-separated source paths")
    return PersonalBrain(sources, os.environ.get("PGNR_STATE", ".pgnr"))


def handle(brain: PersonalBrain, request: dict) -> dict | None:
    method = request.get("method", "")
    req_id = request.get("id")
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05",
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "pgnr-personal-brain", "version": __version__}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = request.get("params", {})
        name, args = params.get("name"), params.get("arguments", {})
        try:
            if name == "brain_context":
                text = brain.context_pack(args["task"], top_k=int(args.get("top_k", 6)))
            elif name == "brain_query":
                text = json.dumps(brain.rank(args["query"], top_k=int(args.get("top_k", 8))),
                                  ensure_ascii=False, indent=1)
            elif name == "brain_remember":
                text = json.dumps(brain.remember(args["text"], kind=args.get("kind", "fact"),
                                                 source="agent"), ensure_ascii=False)
            elif name == "brain_feedback":
                text = json.dumps(brain.learn(args["query"], used=args.get("used"),
                                              rejected=args.get("rejected"),
                                              outcome=args.get("outcome")),
                                  ensure_ascii=False)
            elif name == "brain_note":
                text = json.dumps(brain.learn_from_message(args["text"]),
                                  ensure_ascii=False)
            elif name == "brain_profile":
                text = json.dumps(brain.profile(), ensure_ascii=False, indent=1)
            elif name == "brain_forget":
                text = json.dumps(brain.forget(args["target"]), ensure_ascii=False)
            else:
                raise ValueError(f"unknown tool: {name}")
            result = {"content": [{"type": "text", "text": text}], "isError": False}
        except Exception as exc:  # surface as tool error, keep server alive
            result = {"content": [{"type": "text", "text": f"error: {exc}"}], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def main() -> int:
    brain = _brain()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        response = handle(brain, request)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
