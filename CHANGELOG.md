# Changelog

## 0.7.0 — 2027-01-02

Trainable GNN as the sole core engine: 3-layer relation-gated message
passing (hidden 128, hand-written backprop + AdamW), query-conditioned
relation attention, multi-task training (focal link prediction, category,
feedback), AML motif features, feedback fine-tuning with L2 anchor and
rollback gate. BM25/vector are seed recall and cold-start fallback only;
PPR/APPNP are propagation-initialisation/control signals. Three rounds of
flagship-model review fixes (security, consent, trust/poisoning defence,
Brain Radar patrol, bi-temporal edges, anti-cocoon exploration), detailed
bilingual documentation, professional cover and release card.

## 0.6.0 — 2027-01-02

Blockwise similarity edges (no dense nd x nd matrix), temporal same-day
edges, person nodes (@mentions / Capitalised Names), optional
sentence-transformers embedding backend under the same held-out protocol,
60-second demo GIF in the README.

## 0.5.0 — 2027-01-02

Incremental tokenisation cache (rebuilds skip unchanged documents),
cold-start interview (five questions, day-one understanding), optional
HTTP bearer token, and the promotion kit: banner, badges, comparison
table, launch copy.

## 0.4.0 — 2027-01-02

Conditional GitHub learning task: the agent learns AI-agent methods on
GitHub in bounded, scored rounds (trigger conditions, track rotation,
60-point adoption gate, licence/activity/capability audit, cited learning
notes ingested into the brain, weekly schedule example). Seed skills and
SKILL.md now ship inside the pip package (fresh-install verified).

## 0.3.1 — 2027-01-02

Compatibility expansion: HTTP JSON API (`pgnr serve`) as the universal
adapter for agents without MCP/shell, compatibility matrix, and framework
adapter examples (LangChain/CrewAI/AutoGen/OpenAI Agents).

## 0.3.0 — 2027-01-02

Smarter and more detailed, across every discipline the project draws on:

- Deep discovery (headings/freshness/language, recommendation, time estimate).
- Inferred similarity edges as a separate capped relation; entity stopword
  filtering; MMR diversity reordering in personalised ranking.
- Deduplication (exact + near-duplicate shingles) with report.
- Automatic preference extraction from messages (Chinese + English),
  open-loop and recorded-decision extraction in the profile.
- Incremental change detection, consent record, audit log.
- Interactive offline graph export (HTML), brain note/changes/export-graph
  CLI, `brain_note` MCP tool.
- Cookbook, troubleshooting, API reference, FAQ/roadmap docs.

## 0.2.0 — 2027-01-02

Repositioned as what it is: **an agent skill based on anti-money-laundering
graph-neural-network training, originated by Li Jing (JING)** — install it
and the agent recognises its person's material, trains on it, and gets to
know them better with every task.

- Auto-discovery of agent layouts (OpenClaw/Claude/Codex/Cursor/generic/
  Obsidian/chat exports), read-only inventory, secret-file exclusion.
- Consent-gated onboarding: ingest everything approved, build the graph,
  search weights on the person's corpus, smoke-query verification, maturity
  report. `pgnr discover / onboard / install`.
- Personal layer: feedback learning (affinities + online weight deltas,
  decay), explicit memory with provenance, inferred-preference labelling,
  context packs with citations and reasons, profile/maturity.
- Memory governance: conflict/stale audit, forget, backup export, doctor
  self-check gate.
- MCP server (`pgnr-mcp`) with six brain tools; root `SKILL.md` with
  first-activation protocol; synthetic persona demo.

## 0.1.0 — 2027-01-01

Initial open-source release, extracted from a private personal-knowledge-base
system (method and code only; no private corpus).

- Heterogeneous graph over documents, chunks, entities, tools, categories.
- Word + character TF-IDF → SVD embeddings, self-contained BM25, chunk-max,
  entity and common-entity signals.
- Seed-recall expansion (entity diffusion) and PRF/Rocchio query expansion.
- Personalised PageRank and APPNP-style teleport propagation with searched
  relation weights; over-smoothing monitored via mean pairwise cosine.
- Learned linear reranker (negative weights allowed), coordinate ascent with
  4-fold cross-validated objective on validation queries.
- Local / ensemble / global configuration search, deterministic seeds, full
  round history.
- Held-out fact-edge evaluation by default; transductive mode available and
  explicitly labelled.
- Synthetic 72-document demo corpus, CLI, tests, Kaggle notebook, CI.
