# Integration examples

- `mcp.json` — generic MCP client configuration for the `pgnr-mcp` server.
  Replace the paths with the person's consented sources and state directory.
- Skill installation: `pgnr install --target <agent-skill-dir>/personal-graph-neural-brain`
  writes `SKILL.md` + `mcp.json` into the target directory.
- First activation protocol and house rules live in the repository-root
  `SKILL.md`; integration details in `docs/AGENT_INTEGRATION.md`.
