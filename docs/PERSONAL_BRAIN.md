# The personal brain: learning loop, profile, forgetting, governance

## What "getting to know the person" means here, mechanically

Four kinds of knowledge, kept separate because they deserve different trust:

1. **Corpus knowledge** — everything ingested, searchable through the
   GNN core plus control signals. Evidence: the documents themselves,
   cited by doc_id, each with a trust level (below).
2. **Explicit memory** — facts, preferences, goals, style, projects,
   persons and constraints the person stated (`FACT_KINDS`), stored with
   provenance, trust, confidence, evidence count and valid-from time.
   Always outranks inference.
3. **Inferred affinities** — document/category/entity preferences learned
   from used/rejected feedback. Always labelled inferred, with the
   feedback count behind them. Decayed (×0.999 per feedback event) and
   capped to [-1, 1] so old interests fade and no filter bubble locks in.
4. **Learned parameters** — reranking weight deltas from feedback
   (perceptron-style, capped) on top of the corpus-searched
   configuration, **and the GNN encoder itself**, incrementally
   fine-tuned by each feedback event (see loop below).

## Trust tiers and anti-poisoning (`src/pgnr/trust.py`)

Every document and fact carries a trust level by provenance:
owner said it directly (`explicit`) 1.0, owner's own files
(`owner_file`) 0.8, learning notes and seed skills 0.5, external
material 0.3; unknown provenance is treated as external. Ranking
multiplies scores by a trust factor (`0.35 + 0.65·trust`), so
low-trust material cannot out-propagate the owner's own.

Ingestion scans for instruction-injection phrasing (English and
Chinese patterns); a hit lowers effective trust and records risk flags
so briefs can warn instead of silently obeying. It is a tripwire, not a
proof: legitimate notes about prompt engineering will flag, which is
why a hit annotates rather than deletes.

Seed skills (the 21 bundled starter skills) are isolated in their own
namespace: they teach method, they are not facts about the person, and
by default they are down-weighted in ranking and capped in context
packs (`max_skill_hits=2`) so method material never crowds out personal
facts. `--include-seed-skills` / `include_seed_skills=True` lets them
compete at full weight.

Fact conflicts are bi-temporal: a newer fact that conflicts with a
current same-kind fact (shared subject keywords plus a negation flip or
numeric change) marks the old one `superseded_by`, with timestamp and
reason; both remain visible in context packs, current first. But a
**less-trusted challenger cannot retire a more-trusted fact** — it is
recorded as `conflicts_with` and the old fact stays current. External
material must not overwrite what the owner said. Explicit
`supersedes=[...]` always wins. Re-asserting a superseded fact makes it
current again and retires the challenger.

## The loop

```
before task:  context_pack(task)  -> explicit memory + inferred signals
                                     + cited relevant material + reasons
                                     + trace_id
after task:   learn(query, used, rejected, outcome)
              or learn(trace_id=..., used_doc_ids=[cited...])
              -> affinity updates (doc/category/entity, decayed, capped)
              -> reranking weight deltas (used vs rejected contrast)
              -> GNN encoder fine-tune (25 steps, lr 0.005,
                 L2-anchored to pre-feedback params, rollback if
                 loss worsens; attention params frozen)
any time:     remember(...) explicit facts; forget(...) on request
```

Implicit feedback: every context pack stores its `trace_id → doc_ids`
mapping (last 200 packs) and exposure counts. Reporting the cited
doc_ids gives those documents positive feedback; shown-but-uncited
documents are recorded but **not** penalised (not citing is weak
evidence). Doc_ids outside the traced pack are ignored and reported,
never learned from. Unknown trace_ids raise.

Feedback is the training signal, the same role investigator dispositions
play in AML model training: the system proposes, the human disposes, the
model updates — here including the encoder weights themselves. An agent
that never sends feedback gets a static brain; the skill instructions
make feedback part of finishing a task.

Context packs are extractive only (the person's own words with doc_ids)
and gated: below `min_score` / `min_confidence` (margin-based
confidence, top/(top+runner-up)) an empty pack explains why instead of
serving confident-looking irrelevant context. `explore=True` reserves
one slot for a low-exposure document, labelled as exploration (off by
default for deterministic packs; auto-on at top_k ≥ 10). Ranking itself
applies MMR diversity reordering (`diversity=0.15`).

`decide(task)` is a Recall / Clarify / Abstain gate over the same
signals, for agents that should ask or stay silent instead of recalling
weakly. `recommend_skills(task)` routes to skill documents by GNN-space
similarity (vector fallback only when no GNN trained).

## Profile, maturity and reports

`profile()` returns explicit memory grouped by kind, inferred
preferences, top concepts, recent topics, open loops, recorded
decisions, dedupe report, interaction count and a maturity score
(0–100: corpus breadth, cross-references, feedback, explicit memory)
with concrete next steps. Maturity measures coverage absorbed, not
understanding or consciousness, and the output says so.

Shareable reports (`src/pgnr/reports.py`, CLI `brain scan|growth|owner-model`,
markdown by default, `--json` / `--out` available):

- `scan()` — Brain Scan 认知体检： what the brain holds and its shape.
- `growth(days=30)` — growth log 成长日志： period diff from
  fact/feedback/audit timestamps in state.
- `owner_model()` — owner model 主人模型页： 项目/偏好/禁忌/口吻，
  current facts only (superseded facts are history, not beliefs), each
  with supporting-document evidence where found.
- `radar()` — cognitive patrol: contradictions (superseded facts),
  low-trust/polluted documents, staleness signals. `audit` CLI output
  includes the radar.
- `demo(task)` — with/without-brain comparison for the same task.

## Governance (learned from production agent memory)

- `audit()` — duplicate facts, possible conflicts (same kind,
  overlapping topic, different wording), low-confidence facts,
  superseded facts, low-trust facts/documents, very strong affinities.
  Reports; never deletes silently. Conflicts are resolved with the person.
- `forget(target, verify=False)` — remove facts by id/substring and
  reset matching affinities immediately; `verify=True` (CLI
  `--verify`) reports residual references after forgetting.
  `forget(source=...)` / CLI `--revoke-source` revokes every fact
  derived from one source — the poisoning clean-up path — and restores
  facts that source had superseded.
- `merge_entities()` / `unmerge()` — cluster entity aliases and fold
  them into the graph itself (alias nodes collapse into the canonical
  node before edges are built); fully reversible.
- `graph_health()` — isolated documents, ambiguous entities,
  near-duplicate report.
- `check_changes()` / `accept_changes()` — incremental source awareness
  since onboarding.
- `export_backup()` — dated JSON export of learned state, stored
  outside the state directory so backups are not re-ingested as
  duplicate memory.
- `health_check()` / `pgnr brain doctor` — self-check gate: sources
  exist, graph built, state writable, smoke query answers, no
  secret-looking files ingested. `doctor --e2e` additionally proves the
  full write/recall/cite/learn/forget loop on isolated temporary state.
- `export_graph(path)` — self-contained interactive HTML graph view
  (no external assets).
- Consent is recorded in state with an audit log (`record_consent`);
  deleting the state directory resets the brain entirely.

## Humanisation, honestly

The brain feels more human when three things hold: it starts from the
person's own material instead of generic knowledge, it remembers what
they said and shows its sources, and it visibly improves from
correction. It is not a person and does not claim to be. Warmth belongs
in the agent's voice; the brain's job is evidence, memory and learning.
