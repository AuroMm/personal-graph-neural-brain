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
import signal
import socket
import sys
import threading
import uuid
from collections.abc import Callable
from typing import Any, TypeVar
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
_T = TypeVar("_T")


def is_loopback(host: str) -> bool:
    """True only for the literal loopback addresses (item 55).

    ``"localhost"`` is not resolved and not trusted: a hosts file could
    point it anywhere.  ``::ffff:127.0.0.1`` is likewise refused.
    """
    return host in _LOOPBACK_LITERALS


def make_brain() -> PersonalBrain:
    sources: list[str | Path] = list(sources_from_env())
    state = os.environ.get("PGNR_STATE", ".pgnr")
    return PersonalBrain(sources, Path(state).expanduser())


def _audit(op: str, request_id: str, result_id: Any = None) -> None:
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
    lock: threading.RLock = threading.RLock()
    _request_id: str = ""
    token: str | None = None        # None -> read PGNR_TOKEN per request
    allow_anon: bool | None = None  # None -> PGNR_ALLOW_ANON_LOOPBACK

    # -- plumbing ---------------------------------------------------------
    def setup(self) -> None:  # noqa: D102 - stdlib hook
        super().setup()
        self.connection.settimeout(_SOCKET_TIMEOUT_S)
        self._request_id = uuid.uuid4().hex[:12]

    def log_message(self, format: str, *args: Any) -> None:
        # details to stderr, not eaten
        print(f"pgnr-http {self.address_string()} "
              f"{format % args}", file=sys.stderr, flush=True)

    def _send(self, payload: Any, status: int = 200) -> None:
        if isinstance(payload, dict):
            # Envelope keys are written last: a payload field named
            # version/request_id must never overwrite them (review4).
            payload = {**payload, "version": API_VERSION,
                       "request_id": self._request_id or None}
        body = json.dumps(payload, ensure_ascii=False, default=str).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type",
                             "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            # Personal data: never cache, never sniff (review4).
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Request-Id", self._request_id or "")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError, OSError):
            pass  # client vanished mid-response; nothing useful to log

    def _browser_write_rejected(self) -> bool:
        """True for browser-shaped writes (CSRF via simple requests).

        A web page can POST text/plain JSON to loopback without a CORS
        preflight; curl/agents send neither Origin nor Sec-Fetch-Site.
        Write paths therefore refuse any Origin and cross-site fetches.
        """
        if self.headers.get("Origin"):
            return True
        return self.headers.get("Sec-Fetch-Site", "").lower() == "cross-site"

    def _is_json_content_type(self) -> bool:
        media_type = self.headers.get("Content-Type", "") \
            .split(";", 1)[0].strip().lower()
        return media_type == "application/json"

    def _error(self, status: int, message: str) -> None:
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

    def _brain_call(self, fn: Callable[[PersonalBrain], _T]) -> _T:
        """Run ``fn(brain)`` under the instance + cross-process locks."""
        brain = self.brain
        if brain is None:
            raise RuntimeError("brain not configured")
        with self.lock, state_file_lock(getattr(brain, "state_dir", None)):
            return fn(brain)

    # -- GET ---------------------------------------------------------------
    def do_GET(self) -> None:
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
        except Exception as exc:  # noqa: BLE001 - boundary: 500, no echo
            print(f"pgnr-http profile failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            return self._error(500, "internal error")
        self._send(profile if isinstance(profile, dict)
                   else {"profile": profile})

    # -- POST --------------------------------------------------------------
    def do_POST(self) -> None:
        path = self._normalise_path(self.path)
        if path not in _KNOWN_PATHS:
            return self._error(404, "not found")
        if not self._authorised():
            return self._error(401, "unauthorised")
        if path in _WRITE_PATHS and self._browser_write_rejected():
            return self._error(403, "browser-origin writes are refused")
        if not self._is_json_content_type():
            return self._error(415, "unsupported media type")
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
        except Exception as exc:  # noqa: BLE001 - boundary: 500, no echo
            print(f"pgnr-http {path} failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            return self._error(500, "internal error")
        if path in _WRITE_PATHS:
            result_id = result.get("id") if isinstance(result, dict) else None
            _audit(path.lstrip("/"), self._request_id, result_id)
        self._send(result if isinstance(result, dict) else {"result": result})


def _validate_args(path: str, args: dict[str, Any]) -> str | None:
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


def _dispatch(brain: PersonalBrain, path: str,
              args: dict[str, Any]) -> dict[str, Any]:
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


def make_handler(brain: PersonalBrain, *, token: str | None = None,
                 allow_anon: bool = False) -> type[BrainHandler]:
    """Build a handler subclass bound to one brain/lock/token (item 45)."""
    return type("BoundBrainHandler", (BrainHandler,), {
        "brain": brain,
        "lock": threading.RLock(),
        "token": token if token is not None else os.environ.get("PGNR_TOKEN"),
        "allow_anon": allow_anon,
    })


class BrainHTTPServer(ThreadingHTTPServer):
    """Threading server with a bounded worker pool (item 46).

    ``daemon_threads`` is False so shutdown waits for in-flight writes
    to finish instead of cutting a state write in half (review4);
    socket timeouts bound that wait.
    """

    daemon_threads = False
    block_on_close = True

    def __init__(self, address: tuple[str, int],
                 handler_class: type[BaseHTTPRequestHandler], *,
                 max_workers: int = _MAX_WORKERS) -> None:
        self._slots = threading.BoundedSemaphore(max_workers)
        if ":" in address[0]:  # ::1 needs AF_INET6 before bind (review4)
            self.address_family = socket.AF_INET6
        super().__init__(address, handler_class)

    def server_bind(self) -> None:
        if self.address_family == socket.AF_INET6:
            try:
                self.socket.setsockopt(socket.IPPROTO_IPV6,
                                       socket.IPV6_V6ONLY, 1)
            except OSError:
                pass  # platform default; bind below still decides
        super().server_bind()

    def process_request(self, request: Any,
                        client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Length: 0\r\n"
                    b"Cache-Control: no-store\r\n"
                    b"X-Content-Type-Options: nosniff\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request: Any,
                               client_address: Any) -> None:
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
    shown_host = f"[{host}]" if ":" in host else host
    # stderr, not stdout (item 56): stdout stays clean for protocol use.
    print(f"pgnr brain API on http://{shown_host}:{port} "
          "(POST /v1/context /v1/query /v1/remember /v1/note /v1/feedback "
          "/v1/forget, GET /v1/profile /health; unversioned paths also work)",
          file=sys.stderr, flush=True)
    # Graceful exit (review4): SIGTERM/SIGINT stop accepting via a
    # helper thread (shutdown() must not run in the serve_forever
    # thread/signal handler), then server_close() joins the
    # non-daemon workers so an in-flight write finishes first.
    previous: dict[signal.Signals, Any] = {}
    if threading.current_thread() is threading.main_thread():
        def _stop(signum: int, frame: Any) -> None:
            threading.Thread(target=server.shutdown, daemon=True).start()
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, _stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        for sig, old in previous.items():
            signal.signal(sig, old)


if __name__ == "__main__":
    serve(port=int(os.environ.get("PGNR_PORT", "8765")))
