"""HTTP JSON API: the universal adapter for agents without MCP or shell.

Any agent/framework that can make an HTTP request can use the brain:
LangChain, CrewAI, AutoGen, OpenAI Agents SDK, n8n, a plain script.
Standard library only.  Binds localhost by default; exposing it beyond the
machine is the operator's explicit choice (add your own auth/reverse proxy).
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .personal import PersonalBrain


def make_brain() -> PersonalBrain:
    sources = [s for s in os.environ.get("PGNR_SOURCES", "").split(os.pathsep) if s]
    state = os.environ.get("PGNR_STATE", ".pgnr")
    return PersonalBrain(sources, Path(state).expanduser())


class BrainHandler(BaseHTTPRequestHandler):
    brain: PersonalBrain  # set by serve()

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
        return self.headers.get("Authorization") == f"Bearer {token}"

    def do_GET(self):
        if not self._authorised():
            return self._send({"error": "unauthorised"}, 401)
        if self.path == "/health":
            self._send({"ok": True, "service": "pgnr-personal-brain"})
        elif self.path == "/profile":
            self._send(self.brain.profile())
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if not self._authorised():
            return self._send({"error": "unauthorised"}, 401)
        try:
            length = int(self.headers.get("Content-Length", 0))
            args = json.loads(self.rfile.read(length) or b"{}")
            brain = self.brain
            if self.path == "/context":
                self._send({"context": brain.context_pack(args["task"])})
            elif self.path == "/query":
                self._send({"hits": brain.rank(args["query"],
                                               top_k=int(args.get("top_k", 8)))})
            elif self.path == "/remember":
                self._send(brain.remember(args["text"], kind=args.get("kind", "fact")))
            elif self.path == "/note":
                self._send({"stored": brain.learn_from_message(args["text"])})
            elif self.path == "/feedback":
                self._send(brain.learn(args["query"], used=args.get("used", []),
                                       rejected=args.get("rejected", []),
                                       outcome=args.get("outcome", "")))
            elif self.path == "/forget":
                self._send(brain.forget(args["target"]))
            else:
                self._send({"error": "not found"}, 404)
        except Exception as exc:  # keep serving after a bad request
            self._send({"error": f"{type(exc).__name__}: {exc}"}, 400)


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    BrainHandler.brain = make_brain()
    server = ThreadingHTTPServer((host, port), BrainHandler)
    print(f"pgnr brain API on http://{host}:{port} "
          "(POST /context /query /remember /note /feedback /forget, GET /profile)")
    server.serve_forever()


if __name__ == "__main__":
    serve(port=int(os.environ.get("PGNR_PORT", "8765")))
