"""HTTP JSON API: the universal adapter for agents without MCP or shell.

Any agent/framework that can make an HTTP request can use the brain:
LangChain, CrewAI, AutoGen, OpenAI Agents SDK, n8n, a plain script.
Standard library only.  Binds localhost by default; binding beyond
loopback requires PGNR_TOKEN (enforced at startup, not just advised).
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .personal import PersonalBrain

MAX_BODY_BYTES = 1_000_000
MAX_TOP_K = 50
_WRITE_PATHS = {"/remember", "/note", "/feedback", "/forget"}


def is_loopback(host: str) -> bool:
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def clamp_top_k(value) -> int:
    try:
        return max(1, min(MAX_TOP_K, int(value)))
    except (TypeError, ValueError):
        return 8


def make_brain() -> PersonalBrain:
    sources = [s for s in os.environ.get("PGNR_SOURCES", "").split(os.pathsep) if s]
    state = os.environ.get("PGNR_STATE", ".pgnr")
    return PersonalBrain(sources, Path(state).expanduser())


class BrainHandler(BaseHTTPRequestHandler):
    brain: PersonalBrain  # set by serve()
    lock = threading.Lock()  # serialises writes against shared brain state

    def log_message(self, *args):  # quiet
        pass

    def _send(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorised(self) -> bool:
        token = os.environ.get("PGNR_TOKEN")
        if not token:
            return True
        return hmac.compare_digest(
            self.headers.get("Authorization", ""), f"Bearer {token}")

    def do_GET(self):
        if not self._authorised():
            return self._send({"error": "unauthorised"}, 401)
        path = urlparse(self.path).path
        if path == "/health":
            self._send({"ok": True, "service": "pgnr-personal-brain"})
        elif path == "/profile":
            self._send(self.brain.profile())
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if not self._authorised():
            return self._send({"error": "unauthorised"}, 401)
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._send({"error": "bad Content-Length"}, 400)
        if length < 0 or length > MAX_BODY_BYTES:
            return self._send({"error": "request body too large"}, 413)
        try:
            args = json.loads(self.rfile.read(length) or b"{}")
            brain = self.brain
            lock = self.lock if path in _WRITE_PATHS else threading.Lock()
            with lock:
                if path == "/context":
                    self._send({"context": brain.context_pack(
                        args["task"], top_k=clamp_top_k(args.get("top_k", 6)))})
                elif path == "/query":
                    self._send({"hits": brain.rank(
                        args["query"], top_k=clamp_top_k(args.get("top_k", 8)))})
                elif path == "/remember":
                    self._send(brain.remember(args["text"], kind=args.get("kind", "fact")))
                elif path == "/note":
                    self._send({"stored": brain.learn_from_message(args["text"])})
                elif path == "/feedback":
                    self._send(brain.learn(args["query"], used=args.get("used", []),
                                           rejected=args.get("rejected", []),
                                           outcome=args.get("outcome", "")))
                elif path == "/forget":
                    self._send(brain.forget(args["target"]))
                else:
                    self._send({"error": "not found"}, 404)
        except Exception as exc:  # keep serving after a bad request
            self._send({"error": f"{type(exc).__name__}: {exc}"}, 400)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    if not is_loopback(host) and not os.environ.get("PGNR_TOKEN"):
        raise SystemExit(
            f"refusing to bind non-loopback host {host!r} without PGNR_TOKEN: "
            "the brain API includes write endpoints (remember/forget)")
    BrainHandler.brain = make_brain()
    server = ThreadingHTTPServer((host, port), BrainHandler)
    print(f"pgnr brain API on http://{host}:{port} "
          "(POST /context /query /remember /note /feedback /forget, GET /profile)")
    server.serve_forever()


if __name__ == "__main__":
    serve(port=int(os.environ.get("PGNR_PORT", "8765")))
