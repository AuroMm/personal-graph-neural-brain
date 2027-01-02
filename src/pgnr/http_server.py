"""HTTP JSON API: the universal adapter for agents without MCP or shell.

Any agent/framework that can make an HTTP request can use the brain:
LangChain, CrewAI, AutoGen, OpenAI Agents SDK, n8n, a plain script.
Standard library only.

Security posture (review items 44-47, 54, 55): loopback literals only
(``127.0.0.1`` / ``::1`` — hostnames are never trusted as loopback, and
non-loopback binds are refused outright rather than serving a bearer
token over plaintext HTTP).  Every endpoint except ``GET /health``
requires ``PGNR_TOKEN`` unless the operator explicitly sets
``PGNR_ALLOW_ANON_LOOPBACK=1``.  All brain access — reads included —
runs under one instance lock plus a cross-process state lock, sockets
time out, worker threads are bounded, and error responses never echo
exception text (details go to stderr with a request id).
"""

from __future__ import annotations

import hmac
import json
import os
import sys
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from . import __version__
from .ingest_feedback import (FACT_KINDS, MAX_TOP_K, clamp_top_k,
                              confirmation_ok, sources_from_env,
                              state_file_lock)
from .personal import PersonalBrain

__all__ = ["BrainHandler", "BrainHTTPServer", "MAX_BODY_BYTES", "MAX_TOP_K",
           "clamp_top_k", "is_loopback", "make_brain", "make_handler", "serve"]

MAX_BODY_BYTES = 1_000_000
API_VERSION = "1"
_SOCKET_TIMEOUT_S = 10.0
_MAX_WORKERS = 8
_LOOPBACK_LITERALS = {"127.0.0.1", "::1"}
_READ_PATHS = {"/context", "/query"}
_WRITE_PATHS = {"/remember", "/note", "/feedback", "/forget"}
_KNOWN_PATHS = _READ_PATHS | _WRITE_PATHS


def is_loopback(host: str) -> bool:
    """True only for the literal loopback addresses (item 55).

    ``"localhost"`` is not resolved and not trusted: a hosts file could
    point it anywhere.  ``::ffff:127.0.0.1`` is likewise refused.
    """
    return host in _LOOPBACK_LITERALS


def make_brain() -> PersonalBrain:
    sources = sources_from_env()
    state = os.environ.get("PGNR_STATE", ".pgnr")
    return PersonalBrain(sources, Path(state).expanduser())


def _audit(op: str, request_id: str, result_id=None) -> None:
    """Audit line to stderr: time, operation, ids — never request bodies."""
    print(json.dumps({"ts": datetime.now(timezone.utc).isoformat(),
                      "op": op, "request_id": request_id,
                      "result_id": result_id}),
          file=sys.stderr, flush=True)


class BrainHandler(BaseHTTPRequestHandler):
    """Request handler; ``make_handler`` binds brain/lock/token per server.

    The class attributes below exist only so a bare ``BrainHandler`` can
    still be handed to ``ThreadingHTTPServer`` in tests; ``serve()``
    always builds an instance-bound subclass, so two servers never share
    a brain or a lock (item 45).
    """

    brain: PersonalBrain | None = None
    lock = threading.RLock()
    token: str | None = None        # None -> read PGNR_TOKEN per request
    allow_anon: bool | None = None  # None -> PGNR_ALLOW_ANON_LOOPBACK

    # -- plumbing ---------------------------------------------------------
    def setup(self):  # noqa: D102 - stdlib hook
        super().setup()
        self.connection.settimeout(_SOCKET_TIMEOUT_S)
        self._request_id = uuid.uuid4().hex[:12]

    def log_message(self, format, *args):  # details to stderr, not eaten
        print(f"pgnr-http {self.address_string()} "
              f"{format % args}", file=sys.stderr, flush=True)

    def _send(self, payload, status=200):
        if isinstance(payload, dict):
            payload = {"version": API_VERSION,
                       "request_id": getattr(self, "_request_id", None),
                       **payload}
        body = json.dumps(payload, ensure_ascii=False, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id",
                         getattr(self, "_request_id", "") or "")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str):
        self._send({"error": message}, status)

    def _authorised(self) -> bool:
        token = self.token if self.token is not None \
            else os.environ.get("PGNR_TOKEN")
        if not token:
            allow = self.allow_anon if self.allow_anon is not None \
                else os.environ.get("PGNR_ALLOW_ANON_LOOPBACK") == "1"
            return bool(allow)
        return hmac.compare_digest(
            self.headers.get("Authorization", ""), f"Bearer {token}")

    @staticmethod
    def _normalise_path(raw: str) -> str:
        path = urlparse(raw).path
        if path.startswith("/v1/"):
            path = path[3:]
        return path

    def _brain_call(self, fn):
        """Run ``fn(brain)`` under the instance + cross-process locks."""
        brain = self.brain
        if brain is None:
            raise RuntimeError("brain not configured")
        with self.lock, state_file_lock(getattr(brain, "state_dir", None)):
            return fn(brain)

    # -- GET ---------------------------------------------------------------
    def do_GET(self):
        path = self._normalise_path(self.path)
        if path == "/health":  # the only anonymous endpoint
            return self._send({"ok": True, "service": "pgnr-personal-brain",
                               "service_version": __version__})
        if not self._authorised():
            return self._error(401, "unauthorised")
        if path != "/profile":
            return self._error(404, "not found")
        try:
            profile = self._brain_call(lambda brain: brain.profile())
        except Exception as exc:
            print(f"pgnr-http profile failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            return self._error(500, "internal error")
        self._send(profile if isinstance(profile, dict)
                   else {"profile": profile})

    # -- POST --------------------------------------------------------------
    def do_POST(self):
        path = self._normalise_path(self.path)
        if path not in _KNOWN_PATHS:
            return self._error(404, "not found")
        if not self._authorised():
            return self._error(401, "unauthorised")
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._error(400, "bad request")
        if length < 0:
            return self._error(400, "bad request")
        if length > MAX_BODY_BYTES:
            return self._error(413, "request body too large")
        try:
            raw = self.rfile.read(length) if length else b"{}"
            args = json.loads(raw or b"{}")
        except (ValueError, UnicodeDecodeError):
            return self._error(400, "bad request")
        except (TimeoutError, ConnectionError, OSError):
            return  # slow-drip / vanished client: socket timeout fired
        if not isinstance(args, dict):
            return self._error(422, "unprocessable entity")
        problem = _validate_args(path, args)
        if problem:
            return self._error(422, "unprocessable entity")
        try:
            result = self._brain_call(lambda brain: _dispatch(brain, path, args))
        except PermissionError:
            return self._error(403, "confirmation required")
        except ValueError as exc:
            print(f"pgnr-http {path} rejected: {exc}",
                  file=sys.stderr, flush=True)
            return self._error(422, "unprocessable entity")
        except Exception as exc:  # never echo internals to the client
            print(f"pgnr-http {path} failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            return self._error(500, "internal error")
        if path in _WRITE_PATHS:
            result_id = result.get("id") if isinstance(result, dict) else None
            _audit(path.lstrip("/"), self._request_id, result_id)
        self._send(result if isinstance(result, dict) else {"result": result})


def _validate_args(path: str, args: dict) -> str | None:
    """Schema check per endpoint; returns a problem string or None."""
    def need_str(field: str) -> str | None:
        value = args.get(field)
        return None if isinstance(value, str) and value.strip() \
            else f"{field} must be a non-empty string"

    def opt_str_list(field: str) -> str | None:
        value = args.get(field, [])
        if value is None:
            value = []
        return None if isinstance(value, list) and all(
            isinstance(v, str) for v in value) else f"{field} must be a list of strings"

    if path == "/context":
        return need_str("task")
    if path == "/query":
        return need_str("query")
    if path == "/remember":
        if args.get("kind", "fact") not in FACT_KINDS:
            return "kind is not a known fact kind"
        return need_str("text")
    if path == "/note":
        return need_str("text")
    if path == "/feedback":
        return (need_str("query") or opt_str_list("used")
                or opt_str_list("rejected")
                or (None if isinstance(args.get("outcome", ""), str)
                    else "outcome must be a string"))
    if path == "/forget":
        return need_str("target")
    return "unknown path"


def _dispatch(brain, path: str, args: dict):
    """One dispatch table, defaults identical to the MCP adapter (item 35)."""
    if path == "/context":
        return {"context": brain.context_pack(
            args["task"], top_k=clamp_top_k(args.get("top_k", 6), 6))}
    if path == "/query":
        return {"hits": brain.rank(
            args["query"], top_k=clamp_top_k(args.get("top_k", 8), 8))}
    if path == "/remember":
        return brain.remember(args["text"], kind=args.get("kind", "fact"),
                              source="agent")
    if path == "/note":
        return {"stored": brain.learn_from_message(args["text"])}
    if path == "/feedback":
        return brain.learn(args["query"],
                           used=list(args.get("used") or []),
                           rejected=list(args.get("rejected") or []),
                           outcome=args.get("outcome") or "")
    if path == "/forget":
        if not confirmation_ok(getattr(brain, "state_dir", None),
                               args.get("confirm_token"), "forget"):
            raise PermissionError("confirmation required")
        return brain.forget(args["target"])
    raise ValueError("unknown path")  # unreachable: path checked earlier


def make_handler(brain, *, token: str | None = None,
                 allow_anon: bool = False) -> type[BrainHandler]:
    """Build a handler subclass bound to one brain/lock/token (item 45)."""
    return type("BoundBrainHandler", (BrainHandler,), {
        "brain": brain,
        "lock": threading.RLock(),
        "token": token if token is not None else os.environ.get("PGNR_TOKEN"),
        "allow_anon": allow_anon,
    })


class BrainHTTPServer(ThreadingHTTPServer):
    """Threading server with a bounded worker pool (item 46)."""

    daemon_threads = True

    def __init__(self, address, handler_class, *, max_workers=_MAX_WORKERS):
        self._slots = threading.BoundedSemaphore(max_workers)
        super().__init__(address, handler_class)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\n"
                                b"Content-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    if not is_loopback(host):
        raise SystemExit(
            f"refusing to bind non-loopback host {host!r}: this API is "
            "plaintext HTTP and includes write endpoints (remember/forget); "
            "put a TLS reverse proxy in front instead")
    token = os.environ.get("PGNR_TOKEN")
    allow_anon = os.environ.get("PGNR_ALLOW_ANON_LOOPBACK") == "1"
    if not token and not allow_anon:
        raise SystemExit(
            "refusing to serve without PGNR_TOKEN: loopback is reachable "
            "by every local process. Set PGNR_TOKEN, or "
            "PGNR_ALLOW_ANON_LOOPBACK=1 to explicitly allow anonymous "
            "loopback access")
    handler = make_handler(make_brain(), token=token, allow_anon=allow_anon)
    server = BrainHTTPServer((host, port), handler)
    # stderr, not stdout (item 56): stdout stays clean for protocol use.
    print(f"pgnr brain API on http://{host}:{port} "
          "(POST /v1/context /v1/query /v1/remember /v1/note /v1/feedback "
          "/v1/forget, GET /v1/profile /health; unversioned paths also work)",
          file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    serve(port=int(os.environ.get("PGNR_PORT", "8765")))
