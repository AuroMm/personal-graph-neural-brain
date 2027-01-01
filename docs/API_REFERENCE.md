# API reference

## `pgnr.discover(roots=None, *, deep=False) -> dict`
Read-only inventory of candidate sources. Returns candidates (path, kind,
label, documents, bytes, breakdown, sensitive_excluded, optional deep scan),
totals, recommendation and estimated training time. Never ingests.

## `pgnr.onboard(sources, state_dir=".pgnr", *, train_rounds=60) -> dict`
Ingest consented sources, record consent, build graph, search weights
(held-out protocol when cross-references suffice), smoke-verify, write
config. Returns graph stats, trained metrics, maturity, smoke hits.

## `pgnr.install_skill(target_dir, *, sources=None, state_dir=".pgnr") -> dict`
Write `SKILL.md` + `mcp.json` into an agent skill directory.

## `PersonalBrain(sources, state_dir=".pgnr", model=None)`
- `rank(query, top_k=8, diversity=0.15)` — personalised ranking with reasons
  (MMR diversity reordering).
- `context_pack(task, top_k=6, token_budget=1800)` — cited Markdown brief.
- `learn(query, used, rejected, outcome, note)` — feedback learning.
- `learn_from_message(text)` — extract + store stated preferences (CN/EN).
- `remember(text, kind, confidence, source)` / `forget(target)`.
- `profile()` — explicit memory, inferred preferences, top concepts, recent
  topics, open loops, recorded decisions, dedupe report, maturity.
- `audit()` / `health_check()` / `export_backup()` — governance and QC.
- `check_changes()` / `accept_changes()` — incremental source awareness.
- `export_graph(path)` — self-contained interactive HTML graph.
- `train(rounds)` — search retrieval weights on the person's corpus.
- `record_consent(sources)` — consent record in state + audit log.

## `GraphRetriever(documents, SearchConfig)`
Retrieval core: `search()` (configuration search with held-out evaluation),
`query(text, model)`, `query_features(text, model)`, `graph_stats`.

## CLI
`pgnr discover|onboard|install|train|query` and
`pgnr brain context|query|remember|note|feedback|profile|forget|train|audit|doctor|backup|changes|export-graph`.

## MCP tools
`brain_context`, `brain_query`, `brain_remember`, `brain_note`,
`brain_feedback`, `brain_profile`, `brain_forget` via `pgnr-mcp`
(env: `PGNR_SOURCES`, `PGNR_STATE`).
