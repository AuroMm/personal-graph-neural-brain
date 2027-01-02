# Agent integration

Three surfaces, same brain: Skill instructions, MCP tools, CLI/Python API.

## 1. Skill (any agent that reads SKILL.md)

Copy the repository-root `SKILL.md` into the agent's skill directory, or:

```bash
pgnr install --target <agent-skill-dir>/personal-graph-neural-brain \
  --source ~/notes --source ~/skills --source ~/memory --state ~/.pgnr
```

The skill file contains the first-activation protocol (discover → inventory
→ consent → onboard/train → report) and the house rules (explicit beats
inferred, cite doc_ids, feedback every time, forget on request, local only).

## 2. MCP tools

```bash
PGNR_SOURCES_JSON='["~/notes","~/skills","~/memory"]' PGNR_STATE=~/.pgnr pgnr-mcp
```

Tools: `brain_context`, `brain_query`, `brain_remember`, `brain_feedback`,
`brain_profile`, `brain_forget`. Example client configs in `integrations/`
(generic MCP JSON; adapt paths to your agent).

## 3. CLI

```bash
pgnr discover
pgnr onboard --yes --rounds 60
pgnr brain context  --source ~/notes --state .pgnr --task "..."
pgnr brain query    --source ~/notes --state .pgnr --query "..."
pgnr brain remember --source ~/notes --state .pgnr --kind preference --text "..."
pgnr brain feedback --source ~/notes --state .pgnr --query "..." --used a.md --rejected b.md
pgnr brain profile|audit|doctor|backup --source ~/notes --state .pgnr
pgnr brain forget   --source ~/notes --state .pgnr --target "..."
pgnr brain train    --source ~/notes --state .pgnr --rounds 100
```

## 4. Python API

```python
from pgnr import PersonalBrain, discover, onboard

found = discover()                                   # read-only
report = onboard([c["path"] for c in found["candidates"]], ".pgnr")
brain = PersonalBrain(["~/notes", "~/skills", "~/memory"], ".pgnr")
brief = brain.context_pack("prepare the pricing decision")
hits = brain.rank("pricing strategy")
brain.learn("pricing strategy", used=[hits[0]["doc_id"]], rejected=[])
brain.remember("prefers evidence over opinions", kind="style")
print(brain.profile()["maturity"])
```

## Integration checklist for agent builders

- [ ] On first activation, run discovery and ask consent (never silent ingest).
- [ ] Call `brain_context` before substantive tasks; cite doc_ids in output.
- [ ] Send `brain_feedback` after every task that used retrieved material.
- [ ] `brain_remember` preferences/goals/constraints the person states.
- [ ] Honour `brain_forget` immediately; surface `brain_profile` on request.
- [ ] Keep state local; never upload corpus or state without instruction.
