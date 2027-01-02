"""Review4 adapter hardening: HTTP CSRF/headers/envelope/IPv6,
CLI ceilings aligned with HTTP, narrowed excepts, type annotations.
"""

import ast
import http.client
import json
import pathlib
import threading
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

import pytest

from pgnr import cli
from pgnr.github_learning import ingest_repo_note, search_github
from pgnr.http_server import BrainHTTPServer, make_handler

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOKEN = "review4-test-token"


class FakeBrain:
    def __init__(self, state_dir):
        self.state_dir = pathlib.Path(state_dir)
        self.calls = []

    def profile(self):
        # Payload tries to overwrite the response envelope.
        return {"version": "evil", "request_id": "evil", "ok": True}

    def rank(self, query, top_k=8):
        self.calls.append(("rank", query, top_k))
        return [{"doc_id": "a.md", "top_k": top_k}]

    def context_pack(self, task, top_k=6):
        self.calls.append(("context", task, top_k))
        return "ctx"

    def remember(self, text, kind="fact", source="explicit"):
        self.calls.append(("remember", text, kind, source))
        return {"id": "f1", "version": "evil", "request_id": "evil"}

    def learn_from_message(self, text):
        return []

    def learn(self, query, used=None, rejected=None, outcome=""):
        return {"ok": True}

    def forget(self, target):
        return {"forgot": target}


@pytest.fixture()
def http_server(tmp_path):
    brain = FakeBrain(tmp_path / "state")
    handler = make_handler(brain, token=TOKEN, allow_anon=False)
    server = BrainHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield brain, server.server_address[1]
    server.shutdown()
    server.server_close()


def _raw(port, method, path, body=None, headers=None, auth=True):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = dict(headers or {})
    if auth:
        hdrs["Authorization"] = f"Bearer {TOKEN}"
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    out = (resp.status, dict(resp.getheaders()),
           json.loads(data) if data else {})
    conn.close()
    return out


def _post(port, path, payload, headers=None):
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    return _raw(port, "POST", path, json.dumps(payload).encode(), hdrs)


# --------------------------------------------------------------- HTTP
def test_http_requires_json_content_type(http_server):
    _, port = http_server
    body = json.dumps({"text": "likes tea"}).encode()
    # Browser simple-request shape: text/plain JSON body.
    status, _, _ = _raw(port, "POST", "/remember", body,
                        {"Content-Type": "text/plain"})
    assert status == 415
    status, _, _ = _raw(port, "POST", "/remember", body, {})
    assert status == 415
    status, _, payload = _raw(
        port, "POST", "/remember", body,
        {"Content-Type": "Application/JSON; charset=utf-8"})
    assert status == 200 and payload["id"] == "f1"


def test_http_write_paths_reject_browser_origin(http_server):
    brain, port = http_server
    status, _, _ = _post(port, "/remember", {"text": "x"},
                         {"Origin": "https://evil.example"})
    assert status == 403
    status, _, _ = _post(port, "/forget", {"target": "x"},
                         {"Sec-Fetch-Site": "cross-site"})
    assert status == 403
    assert brain.calls == []  # nothing reached the brain
    # Reads are not browser-blocked; same-site fetches pass.
    assert _post(port, "/query", {"query": "x"},
                 {"Origin": "https://example.com"})[0] == 200
    assert _post(port, "/remember", {"text": "x"},
                 {"Sec-Fetch-Site": "same-origin"})[0] == 200


def test_http_response_headers_and_envelope(http_server):
    _, port = http_server
    status, headers, payload = _raw(port, "GET", "/health", auth=False)
    assert status == 200
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    # Payload version/request_id must not overwrite the envelope.
    status, headers, payload = _raw(port, "GET", "/profile")
    assert payload["version"] == "1" and payload["request_id"] != "evil"
    assert headers["Cache-Control"] == "no-store"
    status, _, payload = _post(port, "/remember", {"text": "tea"})
    assert payload["version"] == "1" and payload["request_id"] != "evil"


def test_http_ipv6_loopback_binds(tmp_path):
    handler = make_handler(FakeBrain(tmp_path / "state"), token=TOKEN)
    try:
        server = BrainHTTPServer(("::1", 0), handler)
    except OSError:
        pytest.skip("IPv6 loopback unavailable on this host")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("::1", server.server_address[1],
                                          timeout=5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        assert resp.status == 200
        assert json.loads(resp.read())["ok"] is True
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_http_non_daemon_threads_graceful_close(tmp_path):
    assert BrainHTTPServer.daemon_threads is False
    started, finished = threading.Event(), threading.Event()
    brain = FakeBrain(tmp_path / "state")

    def slow_profile():
        started.set()
        time.sleep(0.3)
        finished.set()
        return {"ok": True}

    brain.profile = slow_profile
    server = BrainHTTPServer(("127.0.0.1", 0),
                             make_handler(brain, token=TOKEN))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    client = threading.Thread(
        target=lambda: _raw(port, "GET", "/profile"), daemon=True)
    client.start()
    assert started.wait(5)
    server.shutdown()
    server.server_close()  # must wait for the in-flight request
    assert finished.is_set()
    client.join(5)


# ---------------------------------------------------------------- CLI
def test_cli_topk_and_budget_clamp_like_http(monkeypatch, tmp_path, capsys):
    seen = {}

    class StubBrain:
        def __init__(self, sources, state):
            pass

        def context_pack(self, task, top_k=6, token_budget=1800, **kw):
            seen.update(top_k=top_k, token_budget=token_budget)
            return "pack"

    monkeypatch.setattr(cli, "PersonalBrain", StubBrain)
    rc = cli.main(["brain", "context", "--task", "t",
                   "--top-k", "999999", "--token-budget", "999999",
                   "--source", str(tmp_path), "--state", str(tmp_path)])
    assert rc == 0
    assert seen == {"top_k": 50, "token_budget": cli.MAX_TOKEN_BUDGET}
    capsys.readouterr()


def test_cli_rounds_and_nodes_ceilings(tmp_path, capsys):
    tail = ["--source", str(tmp_path), "--state", str(tmp_path)]
    assert cli.main(["brain", "train", "--rounds", "501"] + tail) == 2
    assert cli.main(["train", "--corpus", str(tmp_path),
                     "--rounds", "501"]) == 2
    assert cli.main(["train", "--corpus", str(tmp_path),
                     "--max-nodes", "200001"]) == 2
    assert cli.main(["onboard", "--rounds", "501"]) == 2
    assert cli.main(["learn", "plan", "--rounds", "21"]) == 2
    out = capsys.readouterr().out
    assert "500" in out and "200000" in out


def test_cli_load_tools_comment_and_size_cap(tmp_path):
    tools = tmp_path / "tools.txt"
    tools.write_text("  # indented comment\nalpha\n\n beta \n",
                     encoding="utf-8")
    assert cli._load_tools(str(tools)) == ["alpha", "beta"]
    tools.write_text("x" * (cli._MAX_TOOLS_BYTES + 1), encoding="utf-8")
    with pytest.raises(ValueError):
        cli._load_tools(str(tools))


# ------------------------------------------------- narrowed excepts
GOOD_META = {
    "full_name": "acme/agent", "stargazers_count": 40000,
    "license": {"spdx_id": "MIT"}, "pushed_at": "2999-01-01T00:00:00Z",
    "description": "agent memory", "topics": ["agent"],
    "archived": False, "default_branch": "main",
}


def test_github_search_narrowed_except():
    offline = search_github(
        "agent-memory",
        fetcher=lambda u: (_ for _ in ()).throw(OSError("offline")))
    assert offline["online"] is False
    with pytest.raises(RuntimeError):
        search_github(
            "agent-memory",
            fetcher=lambda u: (_ for _ in ()).throw(RuntimeError("bug")))


def test_github_ingest_readme_narrowed_except(tmp_path):
    def fetcher(url):
        if "api.github.com" in url:
            return json.dumps(GOOD_META).encode()
        raise RuntimeError("programming error, not a 404")

    with pytest.raises(RuntimeError):
        ingest_repo_note("acme/agent", tmp_path, fetcher=fetcher)


# ------------------------------------------------------- annotations
def test_adapter_modules_fully_annotated_and_mypy_configured():
    for name in ("cli", "http_server", "mcp_server",
                 "github_learning", "reports"):
        tree = ast.parse((ROOT / "src" / "pgnr" / f"{name}.py")
                         .read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            args = [*node.args.posonlyargs, *node.args.args,
                    *node.args.kwonlyargs]
            missing = [a.arg for a in args
                       if a.annotation is None
                       and a.arg not in ("self", "cls")]
            assert not missing, f"{name}.{node.name}: {missing}"
            assert node.returns is not None, f"{name}.{node.name} return"
    config = tomllib.loads((ROOT / "pyproject.toml")
                           .read_text(encoding="utf-8"))
    assert any(dep.startswith("mypy")
               for dep in config["project"]["optional-dependencies"]["dev"])
    assert config["tool"]["mypy"]["disallow_untyped_defs"] is True
    assert len(config["tool"]["mypy"]["files"]) == 7
