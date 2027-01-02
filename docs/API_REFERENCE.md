# API reference

Version 0.6.0. Signatures below match the code; where they disagree,
the code wins.

## Python API (`from pgnr import ...`)

Exports (`pgnr.__all__`): `Document`, `load_markdown_corpus`,
`load_personal_sources`, `GraphRetriever`, `SearchConfig`,
`PersonalBrain`, `discover`, `onboard`, `install_skill`,
`bundled_seed_skills`, `retrieval_metrics`, `write_run_outputs`,
`__version__`, `TRUST_LEVELS`, `assess_injection_risk`,
`trust_for_source`, `cluster_entities`, `estimate_ingest`,
`mcp_config_snippet`, `write_mcp_config`.

### Discovery and onboarding

- `discover(roots=None, *, max_depth=3, deep=False) -> dict` —
  read-only inventory of candidate sources (path, kind, label,
  documents, bytes, breakdown, sensitive_excluded, optional deep scan
  of headings/freshness/language), totals, recommendation, and full vs
  skeleton ingestion time estimates. Never ingests; secret-looking
  files are excluded by name and never opened.
- `onboard(sources, state_dir=".pgnr", *, train_rounds=60,
  include_seed=True, log=print, fast=False) -> dict` — ingest consented
  sources (bundled seed skills appended to the source list, never
  silently), record consent, build graph, train (held-out protocol when
  cross-references suffice), smoke-verify, write config. `fast=True`
  builds a skeleton graph (title/category/entity only) that a later full
  onboard upgrades without losing state. Returns mode, ingest estimate,
  graph stats, trained metrics, maturity, smoke hits, elapsed time.
  Consent enforcement (`--yes`) lives in the CLI layer; calling
  `onboard` directly is itself the consent act.
- `install_skill(target_dir, *, sources=None, state_dir=".pgnr") -> dict`
  — write `SKILL.md`, `seed-skills/` and `mcp.json` into an agent skill
  directory.
- `bundled_seed_skills() -> Path | None` — path of the 21 bundled seed
  skills inside the installed package.
- `estimate_ingest(documents, total_bytes, *, fast=False) -> dict` —
  ingestion cost estimate shown before consent.
- `mcp_config_snippet(sources=None, state_dir=".pgnr") -> dict` /
  `write_mcp_config(path, sources=None, state_dir=".pgnr") -> dict` —
  standard `mcpServers` JSON for `pgnr-mcp`; the writer merges into an
  existing config without overwriting other servers.

### `PersonalBrain(sources, state_dir=".pgnr", model=None, *, decay=0.999, skeleton=None, include_seed_skills=False)`

- `rank(query, top_k=8, diversity=0.15, explore=False,
  include_seed_skills=None)` — personalised ranking with per-hit
  reasons, trust and personal boost (MMR diversity reordering;
  `explore` reserves the last slot for a low-exposure document).
- `context_pack(task, top_k=6, token_budget=1800, max_tokens=None,
  min_score=None, min_confidence=None, explore=False,
  include_seed_skills=None, max_skill_hits=2)` — cited Markdown brief
  with `trace_id`; empty pack with explanation below the gates.
- `recommend_skills(query, top_k=3)` — skill routing in GNN space
  (vector fallback labelled as such when no GNN trained).
- `learn(query="", used=None, rejected=None, outcome=None, note=None,
  trace_id=None, used_doc_ids=None)` — feedback learning: affinities,
  weight deltas, and GNN encoder fine-tuning; implicit feedback via
  `trace_id` + cited `used_doc_ids`. Returns interactions, learned-from
  sets, `gnn_finetune` result, and trace attribution when applicable.
- `learn_from_message(text)` — extract + store stated
  preferences/constraints/goals (CN/EN), labelled `source="extracted"`.
- `remember(text, kind="fact", confidence=0.9, source="explicit",
  valid_from=None, learned_at=None, supersedes=None, trust=None)` —
  store an explicit fact; kinds: `fact|preference|goal|style|project|
  person|constraint`. Conflicts supersede bi-temporally unless the
  challenger is less trusted (then `conflicts_with`).
- `forget(target="", verify=False, source=None)` /
  `verify_forget(target)` / `revoke_source(source)` — forget facts,
  verify residuals, or revoke everything derived from one source
  (restoring facts it had superseded).
- `profile()` — explicit memory, inferred preferences, top concepts,
  recent topics, open loops, recorded decisions, dedupe report,
  maturity with next steps.
- `interview_questions()` / `record_interview(answers)` — 5-question
  cold-start interview.
- `decide(task)` — Recall / Clarify / Abstain gate.
- `audit()` / `radar()` / `graph_health()` — governance audit,
  cognitive patrol, isolated/ambiguous/near-duplicate report.
- `merge_entities(names=None)` / `unmerge(target=None)` — reversible
  entity-alias merging, folded into the graph.
- `scan()` / `growth(days=30)` / `owner_model()` — shareable reports
  (dict with `markdown` plus structured fields).
- `demo(task="what should I focus on next")` — with/without-brain
  comparison.
- `health_check()` / `doctor_e2e(keep=False)` — self-check gate;
  end-to-end loop proof on isolated temporary state.
- `check_changes()` / `accept_changes()` — incremental source awareness.
- `export_graph(path)` — self-contained interactive HTML graph.
- `export_backup(path=None)` — dated JSON export of learned state,
  outside the state directory.
- `train(rounds=60, log=print)` — search retrieval weights on the
  person's corpus and keep them.
- `record_consent(sources, note="")` — consent record in state + audit
  log.
- `save()` — persist state.

### Retrieval core

- `GraphRetriever(documents, SearchConfig, cache_dir=None)` —
  `search(log=print)` (configuration search, held-out evaluation,
  test read once), `query(text, model, top_k=5, exclude_doc_id=None)`,
  `query_features(text, model)`, `build_features(...)`,
  `gnn_expand_query(text, top_k=8)`, `encode_new_document(text)`
  (inductive, no retraining), `refresh_gnn_embeddings()`,
  `time_decay_factors()`, `graph_stats`, `gnn` (`RelationGNN` or None).
- `SearchConfig` key fields: `rounds=30`, `protocol="heldout"`,
  `seed=20270101`, `max_nodes=35000`, `embedding_dim=128`,
  `embedding_backend="tfidf"`, `hub_penalty=0.5` (enabled),
  `time_half_life_days=180` (enabled), `gnn_enabled=True`,
  `gnn_hidden_dim=128`, `gnn_layers=3`, `gnn_epochs=300`,
  `gnn_lr=0.01`, `gnn_dominant=True`, `gnn_use_doc_emb=True`,
  `gnn_category_weight=0.3`, `gnn_anchor_weight=1.0`,
  `gnn_frozen_random=False` (ablation), `entity_merges={}`,
  `tools=[]`, `target_hit5=None`.
- `pgnr.gnn.RelationGNN` / `GNNConfig` — the encoder itself:
  `fit(train_pairs, forbidden_pairs, query_features, anchor_indices)`,
  `fit_attention(...)`, `finetune_feedback(...)`, `encode_docs()`,
  `encode_nodes()`, `encode_query(...)`, `attention_weights(...)`,
  `relation_gates()`, `loss_and_grads(...)`. `GNNConfig` defaults:
  hidden 128, layers 3, epochs 300, lr 0.01 cosine to 0.1×,
  weight_decay 1e-4, neg_per_pos 5, teleport 0.3, anchor 0.0 (pipeline
  passes 1.0), category 0.3, feedback 1.0, focal_gamma 1.0,
  val_fraction 0.2, patience 60, `exclude_relations=("doc-doc-fact",)`.
- `load_markdown_corpus(root, max_chars=20000)`,
  `load_personal_sources(sources, skeleton=False)`,
  `retrieval_metrics(scores, queries, relevance)`,
  `write_run_outputs(result, out_dir)` (model.json + history.jsonl +
  REPORT.md; `model.json` includes the `gnn` block with relation gates
  and training history when trained).
- Trust helpers: `TRUST_LEVELS`, `trust_for_source(source)`,
  `assess_injection_risk(text)`; `cluster_entities(names, frequencies)`.

### GitHub learning (`pgnr.github_learning`)

`should_learn(profile, days_since_last_round=None, new_domain=False,
cadence_days=7.0)`, `score_repo(repo)` (0–100, adopt ≥60),
`audit_repo(repo, known_capabilities=None)`,
`search_github(track, limit=10, token=None)`,
`plan_learning(profile, rounds=5)`, `ingest_repo_note(full_name,
dest_dir)`. Eight tracks in `LEARNING_TRACKS`. Reading a repo is
learning; installing its code needs owner approval.

## CLI

Top level: `pgnr discover|onboard|install|train|query|serve|learn`.
Brain: `pgnr brain context|query|remember|note|feedback|profile|forget|
train|audit|radar|demo|decide|graph-health|merge-entities|unmerge|
doctor|scan|growth|owner-model|backup|changes|interview|export-graph`.
Brain commands share `--source` (repeatable; default: sources recorded
by onboard in `<state>/config.json`) and `--state` (default `.pgnr`).
Full command table with flags: README "Command table" section.
`pgnr onboard` without `--yes` ingests nothing, including with explicit
`--source`, unless an existing consent record covers those sources.

## MCP tools

Via `pgnr-mcp` (stdio, newline-delimited JSON-RPC 2.0; env
`PGNR_SOURCES`, `PGNR_STATE`): `brain_context`, `brain_query`,
`brain_remember`, `brain_note`, `brain_feedback`, `brain_profile`,
`brain_forget`.

## HTTP API

`pgnr serve --host 127.0.0.1 --port 8765` (env `PGNR_SOURCES`,
`PGNR_STATE`): `GET /health`, `GET /profile`;
`POST /context`, `/query`, `/remember`, `/note`, `/feedback`,
`/forget` (JSON bodies mirroring the Python calls; `top_k` clamped).
Non-loopback binds require `PGNR_TOKEN` to be set and requests to carry
`Authorization: Bearer <token>`; without a token the server refuses to
expose write endpoints beyond loopback.
