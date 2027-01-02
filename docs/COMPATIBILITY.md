# Compatibility: which agents can install this?

Compatibility matrix. "Install" means the agent can discover the person's
material, train, and use the brain in its loop.

Every route carries a verification status — no route is claimed working in
a host it has not actually been run in:

- **已实测 (tested)** — run end to end by the maintainers, with results.
- **接口就绪未实测 (interface ready, untested)** — the code path exists and
  is covered by the tested core below, but this specific host has not been
  run yet. Expect it to work; it is not yet proven there.
- **仅方法说明 (method only)** — no local training is possible in that
  host; only the method description can be pasted in.

## Tested core （已实测）

| Route | Entry point | Status |
|---|---|---|
| CLI | `pgnr discover / onboard / brain context / learn …` | ✅ 已实测 |
| Python API | `from pgnr import PersonalBrain` | ✅ 已实测 |
| MCP server (stdio) | `pgnr-mcp` (7 tools: `brain_context`, `brain_query`, `brain_remember`, `brain_note`, `brain_feedback`, `brain_profile`, `brain_forget`) | ✅ 已实测 (stdio protocol, tool calls) |
| HTTP JSON API | `pgnr serve` (`GET /health /profile`, `POST /context /query /remember /note /feedback /forget`; non-loopback binds require `PGNR_TOKEN` + Bearer auth, enforced at startup) | ✅ 已实测 |
| MCP config generation | `pgnr install --mcp-config` (print snippet) / `--mcp-config-path <file>` (merge without overwriting other servers) | ✅ 已实测 (config writing; the receiving host is per-host below) |

Everything below is built on this tested core; the per-host wiring is what
is untested.

## Hosts

| Agent kind | Route | Status |
|---|---|---|
| OpenClaw / Muse-style agents with SKILL.md + shell | `pgnr install` (SKILL.md + seed-skills + mcp.json) → CLI/MCP | 接口就绪未实测 — installer output exists; not yet run end to end inside that host |
| Claude Code / Codex / Cursor (file + shell access) | SKILL.md / AGENTS.md instructions + CLI, or MCP | 接口就绪未实测 |
| MCP-capable clients (Claude Desktop, IDEs, frameworks) | `pgnr-mcp` tools | 接口就绪未实测 — server side tested over stdio; individual clients not yet |
| LangChain / CrewAI / AutoGen / OpenAI Agents SDK / LlamaIndex | Python API, or HTTP API (`pgnr serve`) as tools (see `integrations/frameworks.md`) | 接口就绪未实测 — adapters wrap the tested HTTP/Python core |
| n8n / Make / workflow tools, any HTTP caller | HTTP JSON API | 接口就绪未实测 — HTTP API itself tested; those hosts not yet |
| Plain Python scripts | `from pgnr import PersonalBrain` | ✅ 已实测 |
| One-line trial via uvx (requires [uv](https://docs.astral.sh/uv/)) | `uvx --from git+https://github.com/AuroMm/personal-graph-neural-brain.git pgnr discover --deep` | 接口就绪未实测 — standard uvx form; not run by the maintainers yet |
| Chat-only products with no tools/files/shell (plain ChatGPT/Claude web chat) | Paste SKILL.md as instructions; no local training | 仅方法说明 — method only, no graph training |
| Closed agents that cannot run code or call tools | — | 仅方法说明 — cannot train locally; needs a host that can |

Requirements for full mode: Python ≥ 3.10 with NumPy/SciPy/scikit-learn,
file access to the person's material, and a writable state directory.
No GPU, no API key, no network for the core (the GNN trains locally on
CPU); GitHub learning (`pgnr learn search/ingest`) is the explicit
network exception. Current version: 0.7.0.

The universal fallback is the HTTP API: if it can POST JSON, it can use
the brain.

Ran it in a host marked untested? Open an Issue with the host and version —
that is how a row earns 已实测.
