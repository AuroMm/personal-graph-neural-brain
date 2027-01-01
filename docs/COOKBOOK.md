# Cookbook: recipes for agents and their people

## Recipe 1 — First install, agent does everything

```bash
pip install -e .
pgnr install --target ~/.openclaw/workspace/skills/personal-graph-neural-brain
# restart the agent; it discovers, shows inventory, asks consent, onboards
```

Agent script on first activation: "I found 312 documents: memory 48, skills
61, notes 203. Secret-looking files excluded: 2. May I ingest these and
train my personal brain on them? Nothing leaves this machine."

## Recipe 2 — Manual onboarding with deep discovery

```bash
pgnr discover --deep                 # headings, freshness, language mix
pgnr onboard --yes --rounds 100      # ingest + graph + weight search + verify
pgnr brain doctor --source ~/notes --source ~/skills --state .pgnr
pgnr brain profile --source ~/notes --state .pgnr
```

## Recipe 3 — Daily loop

```bash
# before a task
pgnr brain context --source ~/notes --state .pgnr --task "prepare pricing decision"
# the person states a preference in chat
pgnr brain note --source ~/notes --state .pgnr --text "以后回答简短一点，不要长篇大论"
# after the task
pgnr brain feedback --source ~/notes --state .pgnr --query "pricing" \
  --used notes/pricing-strategy.md --rejected notes/old-pricing.md --outcome helped
```

## Recipe 4 — Weekly maintenance

```bash
pgnr brain changes --source ~/notes --state .pgnr   # what changed in sources
pgnr brain audit   --source ~/notes --state .pgnr   # conflicts / stale beliefs
pgnr brain backup  --source ~/notes --state .pgnr   # dated state export
pgnr brain train   --source ~/notes --state .pgnr --rounds 100
pgnr brain export-graph --source ~/notes --state .pgnr --out brain-graph.html
```

## Recipe 5 — Python embedding in your own agent

```python
from pgnr import PersonalBrain, discover, onboard

found = discover(deep=True)
report = onboard([c["path"] for c in found["candidates"]], ".pgnr")
brain = PersonalBrain(report["sources"], ".pgnr")

brief = brain.context_pack(task)          # feed to your LLM as context
hits = brain.rank(task, top_k=8)          # or rank directly, with reasons
brain.learn(task, used=[h["doc_id"] for h in hits[:2]], rejected=[])
brain.learn_from_message(user_message)    # extract stated preferences
```

## Recipe 6 — MCP wiring

See `integrations/mcp.json`. Tools: `brain_context`, `brain_query`,
`brain_remember`, `brain_note`, `brain_feedback`, `brain_profile`,
`brain_forget`.

## Recipe 7 — When the brain is wrong

1. `pgnr brain profile` — check explicit vs inferred; inferred is soft.
2. `pgnr brain audit` — resolve conflicts with the person.
3. `pgnr brain forget --target "..."` — remove the wrong belief.
4. Send corrective feedback (used/rejected) so affinities move.
5. If rankings feel stale, `pgnr brain changes` then retrain.
