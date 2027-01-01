# Compatibility: which agents can install this?

Honest matrix. "Install" means the agent can discover the person's
material, train, and use the brain in its loop.

| Agent kind | Route | Works? |
|---|---|---|
| OpenClaw / Muse-style agents with SKILL.md + shell | `pgnr install` (SKILL.md + seed-skills + mcp.json) | ✅ Full: auto-discover → consent → train |
| Claude Code / Codex / Cursor (file + shell access) | SKILL.md / AGENTS.md instructions + CLI, or MCP | ✅ Full |
| Any MCP-capable client (Claude Desktop, IDEs, frameworks) | `pgnr-mcp` tools | ✅ Brain tools; discovery via CLI once |
| LangChain / CrewAI / AutoGen / OpenAI Agents SDK / LlamaIndex | Python API, or HTTP API (`pgnr serve`) as tools | ✅ Full (see `integrations/frameworks.md`) |
| n8n / Make / workflow tools, any HTTP caller | HTTP JSON API | ✅ Context/query/feedback/profile |
| Plain Python scripts | `from pgnr import PersonalBrain` | ✅ Full |
| Chat-only products with no tools/files/shell (plain ChatGPT/Claude web chat) | Paste SKILL.md as instructions; no local training | ⚠️ Partial: method only, no graph training |
| Closed agents that cannot run code or call tools | — | ❌ Cannot train locally; needs a host that can |

Requirements for full mode: Python ≥ 3.10 with NumPy/SciPy/scikit-learn,
file access to the person's material, and a writable state directory.
No GPU, no API key, no network.

The universal fallback is the HTTP API: if it can POST JSON, it can use
the brain.
