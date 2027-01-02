"""MCP server: plug the personal brain into any MCP-capable agent.

Run:
    PGNR_SOURCES_JSON='["~/notes","~/skills","~/memory"]' \\
        PGNR_STATE=~/.pgnr pgnr-mcp

Tools exposed: brain_context, brain_query, brain_remember, brain_feedback,
brain_profile, brain_forget.  Transport is newline-delimited JSON-RPC 2.0
over stdio, implemented directly so the package needs no extra dependency.
Stdout is the protocol channel: diagnostics go to stderr only, malformed
input gets a JSON-RPC error response (never a silent hang or a crash),
and argument validation/clamping matches the HTTP adapter exactly.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from . import __version__
from .ingest_feedback import (FACT_KINDS, clamp_top_k, confirmation_ok,
                              sources_from_env, state_file_lock)
from .personal import PersonalBrain

MAX_LINE_BYTES = 1_000_000
# Protocol versions this server can speak; the client's requested version
# is echoed when supported (item 57), anything else is an error rather
# than a silent downgrade the client may not accept.
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")

TOOLS: list[dict[str, Any]] = [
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
         "kind": {"type": "string", "enum": list(FACT_KINDS),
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
         "target": {"type": "string"},
         "confirm_token": {"type": "string"}},
         "required": ["target"]}},
]


def _brain() -> PersonalBrain:
    sources: list[str | Path] = list(sources_from_env())
    if not sources:
        raise RuntimeError(
            'set PGNR_SOURCES_JSON to a JSON array of source paths, '
            'e.g. PGNR_SOURCES_JSON=\'["~/notes"]\'')
    return PersonalBrain(sources, os.environ.get("PGNR_STATE", ".pgnr"))


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id,
            "error": {"code": code, "message": message}}


def _tool_error(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": f"error: {message}"}],
            "isError": True}


def _need_str(args: dict[str, Any], field: str) -> str:
    value = args.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _str_list(args: dict[str, Any], field: str) -> list[str]:
    value = args.get(field)
    if value is None:
        return []
    if not isinstance(value, list) or not all(
            isinstance(v, str) for v in value):
        raise ValueError(f"{field} must be an array of strings")
    return list(value)


def _call_tool(brain: PersonalBrain, name: Any,
               args: Any) -> dict[str, Any]:
    """Dispatch one tool call; defaults identical to HTTP (item 35)."""
    if not isinstance(args, dict):
        return _tool_error("invalid arguments")
    try:
        with state_file_lock(getattr(brain, "state_dir", None)):
            if name == "brain_context":
                text = brain.context_pack(
                    _need_str(args, "task"),
                    top_k=clamp_top_k(args.get("top_k", 6), 6))
            elif name == "brain_query":
                text = json.dumps(brain.rank(
                    _need_str(args, "query"),
                    top_k=clamp_top_k(args.get("top_k", 8), 8)),
                    ensure_ascii=False, indent=1)
            elif name == "brain_remember":
                kind = args.get("kind", "fact")
                if kind not in FACT_KINDS:
                    raise ValueError("kind is not a known fact kind")
                text = json.dumps(brain.remember(
                    _need_str(args, "text"), kind=kind, source="agent"),
                    ensure_ascii=False)
            elif name == "brain_feedback":
                outcome = args.get("outcome") or ""
                if not isinstance(outcome, str):
                    raise ValueError("outcome must be a string")
                text = json.dumps(brain.learn(
                    _need_str(args, "query"),
                    used=_str_list(args, "used"),
                    rejected=_str_list(args, "rejected"),
                    outcome=outcome), ensure_ascii=False)
            elif name == "brain_note":
                text = json.dumps(brain.learn_from_message(
                    _need_str(args, "text")), ensure_ascii=False)
            elif name == "brain_profile":
                text = json.dumps(brain.profile(), ensure_ascii=False, indent=1)
            elif name == "brain_forget":
                if not confirmation_ok(getattr(brain, "state_dir", None),
                                       args.get("confirm_token"), "forget"):
                    return _tool_error("confirmation required")
                text = json.dumps(brain.forget(_need_str(args, "target")),
                                  ensure_ascii=False)
            else:
                return _tool_error("unknown tool")
    except ValueError as exc:
        print(f"pgnr-mcp {name} rejected: {exc}", file=sys.stderr, flush=True)
        return _tool_error("invalid arguments")
    except Exception as exc:  # noqa: BLE001 - boundary: keep server
        # alive, never echo internals to the client
        print(f"pgnr-mcp {name} failed: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return _tool_error("tool failed")
    return {"content": [{"type": "text", "text": text}], "isError": False}


def handle(brain: PersonalBrain, request: Any) -> dict[str, Any] | None:
    """Handle one JSON-RPC request object (batch arrays are refused)."""
    if not isinstance(request, dict):
        return _error(None, -32600, "invalid request")
    method = request.get("method", "")
    req_id = request.get("id")
    if not isinstance(method, str):
        return _error(req_id, -32600, "invalid request")
    if method.startswith("notifications/"):
        return None
    if method == "initialize":
        params = request.get("params")
        requested = params.get("protocolVersion") \
            if isinstance(params, dict) else None
        if requested is not None and requested not in SUPPORTED_PROTOCOL_VERSIONS:
            return _error(req_id, -32602,
                          f"unsupported protocol version; supported: "
                          f"{list(SUPPORTED_PROTOCOL_VERSIONS)}")
        result: dict[str, Any] = {
            "protocolVersion": requested or SUPPORTED_PROTOCOL_VERSIONS[-1],
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "pgnr-personal-brain",
                                 "version": __version__}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = request.get("params")
        if not isinstance(params, dict):
            return _error(req_id, -32602, "invalid params")
        result = _call_tool(brain, params.get("name"),
                            params.get("arguments", {}))
    else:
        return _error(req_id, -32601, "method not found")
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _readline_capped(stream: BinaryIO) -> bytes | None:
    """Read one line up to MAX_LINE_BYTES; None at EOF.

    An over-long line is drained to its newline and returned truncated
    with a marker length > cap so the caller can answer -32600 instead
    of buffering unbounded input (item 48).
    """
    line = stream.readline(MAX_LINE_BYTES + 2)
    if not line:
        return None
    if len(line) > MAX_LINE_BYTES and not line.endswith(b"\n"):
        while True:  # drain the rest of the over-long line
            chunk = stream.readline(MAX_LINE_BYTES + 2)
            if not chunk or chunk.endswith(b"\n"):
                break
        return b"x" * (MAX_LINE_BYTES + 1)
    return line


def main(stdin: BinaryIO | None = None,
         stdout: TextIO | None = None) -> int:
    brain = _brain()
    stream = stdin if stdin is not None else sys.stdin.buffer
    out = stdout if stdout is not None else sys.stdout
    while True:
        raw = _readline_capped(stream)
        if raw is None:
            return 0
        line = raw.strip()
        if not line:
            continue
        response: dict[str, Any] | None
        if len(line) > MAX_LINE_BYTES:
            response = _error(None, -32600, "invalid request: line too long")
        else:
            try:
                request = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                response = _error(None, -32700, "parse error")
            else:
                response = handle(brain, request)
        if response is not None:
            out.write(json.dumps(response, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":
    raise SystemExit(main())
