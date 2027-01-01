# Conditional GitHub learning task

The agent should keep getting better at being an agent. This skill ships
the originator's learning discipline as a conditional task.

## Trigger conditions (`pgnr learn plan`)
- Maturity below 40/100, or no learning round has run yet.
- The person starts a new domain.
- Cadence elapsed (weekly default; daily for power users).
- Feedback flowing but maturity mid-range.

## One round
1. Pick the next track in rotation: agent frameworks, agent memory,
   RAG/retrieval, multi-agent, evaluation, browser agents, coding agents,
   MCP tools.
2. `pgnr learn search --track <track>` — GitHub API, high-star first
   (optional `GITHUB_TOKEN` raises rate limits; offline falls back to a
   seed list with statistics marked unknown, never invented).
3. Score 0-100 (stars capped, licence, recency, docs). Adopt >= 60 only.
4. Audit: archived, unlicensed, capability already covered.
5. `pgnr learn ingest --repo owner/name` — README saved as a cited
   learning note; add to brain sources; rebuild; smoke-query.
6. Report: learned / verified / connected / still missing.

## Guardrails
- Learning = reading public documentation. Installing/running code needs
  the person's approval.
- Dedupe by capability: same capability already covered -> skip, or
  replace only when clearly stronger.
- Bounded rounds, scheduled explicitly (cron example in plan output).
