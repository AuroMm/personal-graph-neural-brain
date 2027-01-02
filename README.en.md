# Personal Graph Neural Brain

**An agent skill based on anti-money-laundering (AML) graph-neural-network training · Originated by Li Jing (JING)**

[中文版](README.md)

![Personal Graph Neural Brain](assets/banner.svg)

![demo](assets/demo.gif)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-86%20passing-brightgreen.svg)](tests/)
[![Local first](https://img.shields.io/badge/local--first-no%20API%20key-purple.svg)](docs/PRIVACY.md)

Current version: **0.6.0** (`pyproject.toml` / `pgnr.__version__`).

## An agent skill based on AML graph-neural-network training<br>Originated by Li Jing (JING)

> **This project was originated by Li Jing (JING).**
> Anti-money-laundering systems use graph neural networks to track entities
> and relationships: risk propagates along relationships, seed expansion
> uncovers the whole network, and investigation outcomes train the model
> back. The same method, transferred to a personal agent: relevance replaces
> risk propagation, task outcomes replace investigation feedback. Once
> installed, the agent gets better at its work and knows its owner better.

**In one line**: install it, and the agent first discovers its owner's
memory, skills, notes and conversations read-only; with the owner's
consent it ingests everything, deduplicates, builds a heterogeneous graph
and trains a graph neural network (GNN) on the owner's own corpus; before
each task it queries the graph for a cited context pack, after each task
it feeds back what actually helped — the more it is used, the better it
knows the person.

Who it is for: people who have already accumulated memory, skills or notes
for their agent and want the agent to actually use that accumulation,
instead of starting from zero or keyword-searching every time.

Who it is not for: chat-only products with no local file/tool access
(they can only take the method description, see
`docs/COMPATIBILITY.md`); anyone expecting it to replace the language
model — it supplies "what is remembered, what to look at, what was
learned"; reasoning stays with the host model.

## What it is, what it solves

Once an agent has accumulated hundreds or thousands of memory, skill and
note files, four failure modes show up:

1. **Stored but unusable**: material sits in folders; at task time only
   keyword/BM25 search runs, paraphrases miss, and related material that
   shares no keywords stays buried.
2. **Relations are invisible**: which note supports which decision, which
   skill fits which task, which person appears in which projects — none
   of that exists in a filesystem.
3. **No learning from use**: what helped and what misled this time is
   repeated next time; preferences the owner stated explicitly are mixed
   with model inference and can be overwritten by external material.
4. **Not auditable, not forgettable**: why a document was recommended is
   unanswerable; deleting a file leaves caches and affinities behind.

PGNR transfers the whole discipline of AML graph neural networks:

| AML graph neural network | Personal Graph Neural Brain |
|---|---|
| Entity nodes: accounts, devices, merchants | Document, chunk, entity (concept), tool, category, person nodes; skills enter the graph as document nodes |
| Relationship edges: transfers, logins, shared devices | 10 typed relations: citation, shared concept, category, skill association, temporal, person, … |
| Risk propagates along relationships | Relevance propagates along relationships (GNN message passing as the core, PPR/APPNP as control signals) |
| Expand from a suspicious seed to find the network | Expand from a query seed to find related material (seed-recall expansion, entity/person neighbour expansion) |
| Relation weights: which relation is more suspicious | Relation gates: which relation better signals "related", learned by gradient descent on the owner's corpus |
| Hard-case mining: focus on hard-to-judge cases | Focal loss: hard-to-separate links weigh more, easy ones down-weight themselves |
| Investigation outcomes (confirmed / cleared) train the model | Task feedback (useful / misleading) fine-tunes the GNN encoder itself |
| False-positive suppression, negative weights | Interference suppression, negative reranking weights (category edges are often suppressed) |
| Auditable case evidence chain | Every recommendation gives reasons, cites `doc_id`, and labels trust — auditable |
| Compliance boundary: data stays in-domain, access controlled | Local first: data stays on the machine, hard consent gate, owner can make it forget, verifiably |

Claim layering, up front: this project **borrows the AML graph method**
(entity–relation graph building, risk propagation → relevance
propagation, investigation feedback → task feedback, hard-case mining →
focal loss, graph-structure features → motif features). **No**
anti-money-laundering data was used to train any weight; all weights are
learned on the owner's own corpus.

## The GNN synaptic architecture

The core engine is `RelationGNN` in `src/pgnr/gnn.py`: pure NumPy,
hand-written backpropagation, Adam gradient descent, no autograd
framework, no GPU, no API key. On by default
(`SearchConfig.gnn_enabled=True`); if a corpus has no usable fact edges
it does not start, and the system falls back to BM25/vector seed recall
plus propagation control signals instead of pretending it trained.

Think of relation gates as **synaptic strengths**: each relation type is
a class of synapse whose strength is learned; query-conditioned
attention is "which synapses should fire harder for this task"; feedback
fine-tuning is use-it-or-lose-it. That is only an analogy — the
implementation follows.

### Input layer: text embeddings + AML motif features

- Text: word TF-IDF (≤40,000 features; English words + Chinese
  bi/trigrams) concatenated with character TF-IDF (≤20,000, 2–4 grams),
  truncated SVD to 128 dims (shrinks automatically on small corpora),
  L2-normalised. Optional `sentence-transformers` backend (extra install,
  not the default).
- Node embeddings: documents/chunks use their text embedding; entity
  nodes average the embeddings of containing documents/chunks;
  tool/category/person nodes start at zero and get their representation
  from neighbours via message passing.
- **AML motif features** (4 dims per node, scaled 0.5, appended to the
  embedding): ① log-degree (log1p degree, normalised; fan-in = fan-out
  because edges are symmetrised); ② a document-only copy of the degree
  (0 for non-documents); ③ relation diversity (how many of the 10
  relation types touch the node); ④ triangle closure on the document
  fact graph (fraction of neighbours that interconnect, capped at 1).
  This is the AML "fan-in/fan-out, relation variety, cycle closure"
  structural signal: what a node looks like in the graph is itself a
  feature. Query text has no graph structure, so its motif columns are
  zero-padded.

### The graph: 6 node types, 10 relations

Nodes: `document`, `chunk`, `entity`, `tool`, `category`, `person`
(@mentions and capitalised English names appearing in ≥2 documents,
capped at 200). Node budget defaults to 35,000: documents, chunks,
tools and categories take their share first, entities fill the rest
ranked by `df·idf`, with document frequency filtered to
`[2, max(80, 0.25·N)]` — neither hapax noise nor stop-word hubs.

Relations (`RELATION_ORDER`, edges written both ways):

| relation | meaning | how it is derived |
|---|---|---|
| `doc-chunk` | document contains chunk | chunking |
| `chunk-adjacent` | neighbouring chunks | document order |
| `doc-entity` / `chunk-entity` | shared concept term | entity term occurrence |
| `doc-tool` | mentions the same tool | optional tool list matching |
| `doc-category` | same folder/category | label |
| `doc-doc-fact` | explicit cross-reference | document text mentions another document's file stem |
| `doc-doc-similar` | inferred similarity | embedding cosine top-3 and > 0.5; held-out judged pairs are removed to prevent leakage |
| `doc-doc-temporal` | same-day document chain | same mtime day, group ≤10, only if the corpus spans ≥3 distinct days |
| `doc-person` | document mentions a person | @mention / name extraction |

### Message passing: 3 layers, hidden 128, normalised relation gates

```
H0 = X @ W_in  (+ doc_emb, document rows only; doc_emb is trainable)
per layer:  M  = Σ_r gate_r · (A_r @ H)     # A_r = row-normalised adjacency per relation
            H' = 0.3·H0 + 0.7·tanh(M @ W_layer)
output:     z  = L2-normalised document rows; link score = scale·cos(z_a, z_b) + bias
```

- **3 layers, hidden_dim=128** (`GNNConfig` defaults; `SearchConfig`
  passes `gnn_layers=3, gnn_hidden_dim=128`).
- **Normalised relation gates**: one trainable scalar per relation;
  active relations go through a softmax scaled by the number of active
  relations, so gates always sum to that count. Gates compete for a
  fixed budget — one relation strengthening must crowd out others, no
  single relation can explode and drown the graph, and learned gate
  values are directly readable (`relation_gates()`, also written to
  `model.json`). The `doc-doc-fact` relation is excluded from message
  passing: it is the prediction target, feeding it in would copy the
  answer into the input.
- **Teleport 0.3**: each layer pulls 30% back to the input projection
  H0 (APPNP-style), the guard against over-smoothing. Training logs
  also record mean pairwise document-embedding cosine; drifting toward
  1 means representations are collapsing.
- Trainable parameters: input projection `W_in`, per-layer matrices
  `W_0..W_2`, relation gates, trainable document embeddings `doc_emb`,
  link-score `scale/bias`, and the three heads below. All gradients are
  hand-derived analytic expressions, checked parameter-by-parameter
  against finite differences in `tests/test_gnn.py` (see the evaluation
  doc).

### Query-conditioned relation attention

Global gates answer "which relation matters overall"; attention answers
"which relation matters for **this** query". Implementation: compute
document embeddings with only one relation active
(`relation_doc_embeddings`); the query projection produces softmax
relation weights α via `W_att/b_att`; GNN score = 0.5·full-graph score
+ 0.5·Σ_r α_r·single-relation score. `W_att` is trained after the main
fit (`fit_attention`, 200 steps, lr 0.05, relation embeddings frozen)
so the anchor document scores above a random document under the
attended mixture; training-side anchors only, held-out documents never
participate.

Query alignment: the raw query projection is pulled toward the centroid
of its top-5 BM25/vector seed documents' GNN embeddings
(`q + 0.5·centroid`, renormalised), landing the text query on the
document manifold the encoder trained. In evaluation the query document
itself is excluded from its own seeds.

### Multi-task: three heads

Beyond the main task, three heads share one encoder representation and
regularise each other:

1. **Link-prediction head (main)**: known fact edges are positives,
   5 negatives sampled per positive, focal loss (γ=1.0) — easy links
   down-weight themselves and gradient concentrates on hard links, the
   direct transfer of AML hard-case mining.
2. **Category-prediction head** (weight 0.3): document embedding →
   category cross-entropy, training-side documents only. Forces the
   embedding to keep "which domain is this" structure.
3. **Feedback/anchor head** (anchor weight 1.0, feedback weight 1.0):
   a query projection should land on its own document, far from a
   random one (anchor loss, calibrating the text-query projection);
   the score carries a learnable interaction term
   `Σ (q⊙z)·W_fb + b_fb`. Task-feedback fine-tuning uses this same
   head: used documents pull toward the query, rejected ones push away.

### Training process and anti-leak rules

- Optimisation: full-batch Adam (β=0.9/0.999), lr 0.01 with cosine
  decay to 0.001, up to 300 epochs; weight decay 1e-4 on matrices and
  `doc_emb` only.
- Early stopping: 20% of fact edges held as validation, validation link
  AUC checked every 10 epochs, stop after 60 epochs without
  improvement, restore best parameters.
- Large-corpus auto-scaling: >1,000 documents → epoch cap 160 and
  per-relation edge-sampling cap 250,000; >2,000 → 100 epochs /
  150,000 edges. Deterministic sampling; same corpus, same result.
- **Two hard anti-leak rules**: ① `doc-doc-fact` never enters message
  passing, so a training edge is never its own input; ② held-out judged
  pairs are never positives and are excluded from negative sampling —
  the model is never taught they are non-links. Anchor and category
  heads likewise train on training-side documents only.
- New documents encode inductively (`encode_new_document`): project and
  find neighbours in GNN space, no retraining.

### Where the GNN sits in ranking (stated plainly)

The GNN is the main signal in a set of reranking features, not the only
one. Features: `gnn`, `gnn_expand` (the query's entity/person GNN
neighbours expanded to documents), `vector`, `chunk_max`, `bm25`,
`entity`, `common_entity`, `same_cat`, `fused`, `qexp`
(pseudo-relevance-feedback expansion), `rr20`, `ppr2`, `appnp2`, all
rank-normalised per query. `fused` itself is GNN-led (0.55·gnn +
0.15·bm25 + 0.15·vector + 0.15·chunk_max). Reranking weights are
learned by coordinate ascent on validation queries (4-fold CV objective
Hit@5 + 0.3·MRR, negative weights allowed), with one constructive
constraint stated openly: with `gnn_dominant=True` (default) the `gnn`
weight is forced to be the highest (≥ runner-up + 0.5 and ≥ 2.5) —
that is a design decision, not something learned, and it is not hidden.
PPR/APPNP remain as initialisation/control features; BM25/vector are
seed recall and cold-start fallback. Two further default-on corrections:
hub penalty (propagation mass discounted by destination degree^-0.5, so
mega-hub categories/entities cannot dominate every query) and time
decay (document weight half-life 180 days from the newest mtime in the
corpus; no timestamp, no decay).

Configuration search (relation-weight presets/perturbations, PPR α,
seed top-k up to 140, seed source, APPNP α, hops) selects on validation
only: local perturbation 55%, 2–3-member PPR ensembles 25%, global
exploration 20%. The test set is read once, after the winner is frozen.

## The five layers

### Layer 1: discovery and consent (inventory first, ingest after)

`pgnr discover --deep` scans read-only: OpenClaw workspaces, Claude Code
project memory and `CLAUDE.md`, Codex, `AGENTS.md`, Cursor rules,
`memory/`, `skills/`, `notes/`, `knowledge/`, Obsidian vaults, ChatGPT
exports and similar layouts, listing candidate sources, document
counts, bytes, sensitive files excluded, language/freshness sampling
(`--deep`), and full vs skeleton ingestion time estimates. **The consent
gate is hard**: `onboard` without `--yes` only shows the inventory and
ingests nothing; an explicit `--source` is not consent by itself —
`--yes` or an existing consent record covering those sources is
required. Secret-looking files are excluded by name and never opened,
even if named explicitly.

### Layer 2: graph building (ingest, dedupe, trust tiers)

After consent: each document truncated at 20,000 characters, sanitised,
exact + near-duplicate deduplication (newest copy kept, dedupe report
available). Skeleton mode (`--fast`) builds a title/category/entity
graph first for seconds-to-usable, and a later full `onboard` upgrades
it without losing state. Every document gets a trust tier by provenance
— owner said it 1.0, owner's files 0.8, learning notes / seed skills
0.5, external material 0.3, unknown provenance counts as external;
ingestion scans for instruction-injection phrasing (English and
Chinese), and a hit lowers trust and is flagged — content is not
deleted and not silently obeyed. 21 bundled seed skills give a fresh
install something to train on, isolated in their own namespace: they
teach method, they are not facts about the owner, and by default they
are down-weighted/capped so they do not crowd out the owner's material
(`--include-seed-skills` lets them compete at full weight). Then the
heterogeneous graph above is built.

### Layer 3: GNN training (on the owner's corpus)

Half the fact edges build the graph, half are held out for judging
(held-out protocol, the default); the GNN trains as above,
configuration search and reranking weights learn on validation queries,
a smoke query verifies, and maturity score plus graph stats are written
to state. Maturity measures material coverage and feedback absorption,
not consciousness, and the output says so.

### Layer 4: the use loop (query before, feed back after)

- Before work: `brain context --task "..."` returns a cited context
  pack — explicit memory (what the owner said, outranking inference),
  inferred signals (labelled with their basis), relevant excerpts with
  per-hit reasons, `doc_id`s and trust levels, under a token budget;
  below score/confidence gates it returns an empty pack with the reason
  — no context beats confident-looking irrelevant context. Every pack
  carries a `trace_id`.
- Skill routing: task embedding matched against skill nodes in GNN
  space (`recommend_skills`).
- After work: `brain feedback` with used/rejected, or just the
  `trace_id` plus the `doc_id`s actually cited (implicit feedback;
  shown-but-uncited is not penalised — not citing is weak evidence).
  Feedback updates four things: document/category/entity affinities
  (decayed, capped against filter bubbles), reranking weight deltas,
  **the GNN encoder itself via incremental fine-tuning** (25 small-lr
  steps, L2-anchored against catastrophic forgetting, automatic
  rollback if loss worsens), and topic counts. A brain that never gets
  feedback is static; the skill instructions make feedback part of
  finishing a task.
- Explicit memory: `remember` stores fact/preference/goal/style/
  project/person/constraint with provenance, trust and valid-from time;
  a conflicting newer fact marks the old one `superseded_by`
  (bi-temporal), but lower-trust material cannot retire a higher-trust
  fact — external material does not overwrite what the owner said. A
  5-question cold-start interview (`brain interview`) makes preferences
  available from day one.

### Layer 5: continuous learning (conditional, bounded)

When maturity is low, a new domain appears, a cadence elapses (default
7 days), or feedback is flowing but maturity is mid-range,
`pgnr learn plan` produces a bounded learning plan; eight tracks rotate
(agent frameworks / memory / RAG / multi-agent / evaluation / browser /
coding / tools), candidate repositories are scored on stars, licence,
activity and docs, **adopt only at score ≥ 60**, and archived /
unlicensed / capability-duplicate repos fail the audit gate. Learning
means reading and saving a cited learning note into the graph;
installing code is a separate decision needing owner approval. Source
changes are tracked incrementally (`brain changes`); entity aliases can
be merged reversibly (`merge-entities` / `unmerge`).

## Measured results (existing measurements, protocols labelled)

Three different corpora appear below; they are not interchangeable and
must not be cherry-picked. Full protocol and tables:
`docs/EVALUATION.md`, `docs/ORIGIN_AND_RESULTS.md`.

**Private corpus (held-out protocol: half the fact edges in the graph,
half judged)**

| corpus | Hit@5 | Hit@10 | MRR |
|---|---|---|---|
| 477 documents (early snapshot) | 43.95% → 60.54% | 63.23% → 73.09% | 27.77% → 43.70% |
| Full 1,936 documents, 595 test questions | 43.5% → 64.9% | 48.6% → 75.0% | 30.6% → 46.2% |

Before the arrow is the baseline, after it the full system (the chart
below is the full-corpus protocol). A transductive number also exists,
Hit@5 90.95% (all known links in the graph; 1,384 documents, 1,215
queries, 7,641 search rounds): an easier task, always labelled
transductive wherever quoted, never compared with held-out numbers.

**Bundled synthetic corpus (72 documents, held-out, reproducible)**

Graph on/off ablation (seed 20270101, 30 search rounds, 29 test
queries, graph 542 nodes / 2,912 edges, 85 of 170 fact pairs held out):

| system | Hit@5 | Hit@10 | P@5 | MRR |
|---|---|---|---|---|
| BM25-only | 0.4483 | 0.4828 | 0.1172 | 0.2822 |
| vector-only | 0.7241 | 0.7931 | 0.2690 | 0.4593 |
| hybrid, no graph | 0.6897 | 0.7241 | 0.2276 | 0.4435 |
| full PGNR (graph + learned weights) | 0.7931 | 0.8966 | 0.2621 | 0.5248 |

GNN on/off ablation (mean over 3 seeds, test; that run's GNN was the
then-current 2-layer / hidden-64 configuration — the current default is
3 layers / hidden 128, and a fresh ablation lands at the placeholder
below):

| system | Hit@5 | Hit@10 | P@5 | MRR |
|---|---|---|---|---|
| PGNR, GNN off | 0.7866 | 0.9100 | 0.2629 | 0.5418 |
| PGNR, GNN on | 0.8762 | 0.9774 | 0.3171 | 0.5837 |
| GNN feature alone | 0.9218 | 0.9778 | 0.3196 | 0.4743 |
| vector-only | 0.6747 | 0.7088 | 0.2474 | 0.4360 |

Reading, honestly: test Hit@5 rose on all three seeds (+6.9, +6.7,
+13.3 points; mean +9.0) and validation Hit@5 rose 10–14 points per
seed, so the gain is not a test-split artefact; MRR fell on one seed
(0.533 → 0.497) — the GNN feature is strong on recall, weaker on exact
rank. 29–30 test queries is small (one query ≈ 3.4 points); treat the
exact size of the gain as provisional until a larger-corpus rerun. A
separate synthetic-demo protocol reports Hit@5 0.759, Hit@10 0.862
(protocol in `docs/ORIGIN_AND_RESULTS.md`; small corpus, has variance,
not passed off as a generalisation score).

**GNN ablation (synthetic 72 docs, held-out, 5 seeds, rounds=5, epochs≤100, mean±std, 95% CI in parentheses)**

| 系统 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|
| No GNN | 0.8108±0.0380 (±0.0333) | 0.8924±0.0424 | 0.5874±0.0546 |
| **GNN+fallback (core)** | **0.8379±0.0491 (±0.0430)** | **0.9122±0.0298** | 0.5823±0.0599 |
| Pure GNN | 0.6018±0.0610 | 0.7439±0.0525 | 0.4288±0.0449 |
| PPR-only | 0.5145±0.1028 | 0.6225±0.1099 | 0.3303±0.0698 |
| MLP no message passing | 0.8515±0.0958 | 0.9460±0.0506 | 0.5657±0.0798 |
| Frozen random GNN | 0.8310±0.0238 | 0.8789±0.0496 | 0.5899±0.0552 |
| GNN no anchor | 0.8239±0.0883 | 0.8919±0.0598 | 0.5683±0.0636 |
| GNN no doc_emb | 0.8444±0.0391 | 0.9124±0.0505 | 0.5945±0.0561 |

诚实读数：GNN+兜底 Hit@5 高于No GNN（+2.7 点，CI 重叠，小语料噪声内）；
Pure GNN 明显弱于混合（查询投影是瓶颈）；MLP/冻结随机对照不弱于训练版，
说明小语料上消息传递增量尚未被证伪式证明——大语料复核进行中，数字不挑。
复现：`python scripts/gnn_ablation.py --rounds 5 --epochs 100`。


**Task-level evaluation (context coverage, synthetic tasks)**

28 synthetic work tasks, 3 required documents each (annotated from
document content, not from any system's output), same token budget
(1,200 estimated) and same top_k=8 for every system:

| system | context hit rate | task usable rate (all required docs present) |
|---|---|---|
| no context | 0.0000 | 0.0000 |
| BM25 pack | 0.6429 | 0.1786 |
| context_pack (full brain) | 0.8333 | 0.5714 |

Sensitivity: at top_k=20 under the same budget, BM25 packs many short
excerpts and nearly catches up (0.8214 / 0.5357 vs context_pack
0.8452 / 0.5714) — much of the top_k=8 gap is ranking quality per slot,
not magic. Tasks and annotations are synthetic; absolute numbers do not
transfer to a real personal corpus, the comparison is what carries
information.

![Training loop](assets/training-loop.png)

![After training](assets/metrics.png)

## How it differs from similar projects (honest comparison)

| dimension | this project | Mem0 | HippoRAG | Graphiti | LightRAG |
|---|---|---|---|---|---|
| Local first | ✓ pure local, no key | △ self-hostable, cloud-led | ✓ research code, local | △ needs a graph database | ✓ local deployment possible |
| Consent gate (discover → inventory → confirm before ingest) | ✓ hard gate | — | — | — | — |
| Learnable weights (propagation/reranking trained on the owner's corpus) | ✓ held-out protocol search | — extraction-based memory | △ fixed PPR parameters | — | — |
| Trainable GNN encoder (gradient descent, feedback fine-tunes it) | ✓ pure-NumPy hand-written backprop | — | — | — | — |
| Skills in the graph (agent skills as nodes in ranking/routing) | ✓ 21 seed skills + owner's skills | — | — | — | — |
| Forgettable (delete facts + reset affinities + clear caches + verifiable) | ✓ `forget --verify` | △ deletable memories | — | △ deletable nodes | △ deletable documents |

Their strengths, stated plainly: Mem0's ecosystem and hosted service are
mature; HippoRAG's academic benchmarks are solid (hippocampus-inspired
knowledge graph + PPR); Graphiti's temporal knowledge graph and
real-time incremental updates are strong; LightRAG's graph+vector
dual-level retrieval deploys fast. This project's differentiators are
the consent gate, skills in the graph, weights and a GNN encoder learned
on the owner's own corpus, and auditability/forgetting — not "better at
everything", a different position.

## Install and use, end to end

Requirements: Python ≥ 3.10, NumPy / SciPy / scikit-learn. CPU only, no
GPU, no API key; the core has no telemetry and data does not leave the
machine — GitHub learning and the HTTP interface are explicit opt-in
exceptions.

### 0. Easiest: let the agent install it itself

Send this repository's `SKILL.md` to your agent and say "install this
skill for yourself" — it installs, discovers read-only, asks you to
confirm the inventory, then trains. Or `pgnr install --target
<skill-dir>` writes `SKILL.md` + seed skills + `mcp.json` into a skills
directory.

### 1. Install

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"
# one-line try-out, no install (requires uv):
uvx --from git+https://github.com/AuroMm/personal-graph-neural-brain.git pgnr discover --deep
```

### 2. Discover (read-only) → consent → ingest and train

```bash
pgnr discover --deep             # read-only discovery: inventory + time estimates
pgnr onboard --yes --rounds 60   # after consent: ingest, dedupe, build graph, train GNN, verify
# large corpus first skeleton: pgnr onboard --yes --fast  (title/category/entity graph; full onboard upgrades later)
# explicit sources: pgnr onboard --yes --source ~/notes --source ~/skills --state .pgnr
pgnr brain interview             # 5-question cold-start interview, preferences from day one
pgnr brain doctor --e2e          # self-check + full write/recall/cite/learn/forget loop on isolated state
```

State lives in `.pgnr/` (`--state` to change): consent record, explicit
memory, affinities, weight deltas and audit log — owned by the person.
Delete the state directory and it is back to "just met".

### 3. The daily loop

```bash
pgnr brain context --task "prepare a pricing decision"   # before work: cited context pack (with trace_id)
pgnr brain query --query "why did pricing change last time"  # ranking + per-hit reasons
pgnr brain feedback --trace-id <id> --used-doc-id <doc_id>   # after work: report what was cited
pgnr brain feedback --query "pricing" --used <id> --rejected <id>  # or explicit useful/misleading
pgnr brain remember --text "quote a range first, not a single number" --kind preference
pgnr brain profile               # what it believes, why, maturity score
pgnr brain scan                  # cognitive check-up report (shareable markdown)
pgnr learn plan                  # conditional trigger: should it learn from GitHub now?
```

### 4. Host integration

- **Skill**: drop the root `SKILL.md` into a skills directory, or
  `pgnr install`.
- **MCP**: `pgnr-mcp` (stdio, 7 tools: `brain_context`, `brain_query`,
  `brain_remember`, `brain_note`, `brain_feedback`, `brain_profile`,
  `brain_forget`); `pgnr install --mcp-config` prints the standard
  `mcpServers` snippet, `--mcp-config-path <file>` merges it in without
  overwriting other servers. Env: `PGNR_SOURCES` / `PGNR_STATE`.
- **HTTP**: `pgnr serve` (default 127.0.0.1:8765;
  `POST /context /query /remember /note /feedback /forget`,
  `GET /health /profile`). Non-loopback binds require `PGNR_TOKEN` and
  `Authorization: Bearer <token>` — write endpoints are never exposed
  bare.
- **Python API**: `from pgnr import PersonalBrain, discover, onboard`.
- **CLI retrieval core**: `pgnr train --corpus <dir>` /
  `pgnr query --corpus <dir> --model <model.json> --query "..."` runs
  held-out training and querying on any Markdown corpus.

Mainstream agents (OpenClaw, Claude Code, Codex, Cursor, MCP clients,
…) can install it; per-route verification status is in
`docs/COMPATIBILITY.md` — untested hosts are not claimed as tested.
Chat-only products can only take the method description.

## Command table

Top-level commands:

| command | what it does |
|---|---|
| `pgnr discover [--deep] [--root …]` | read-only discovery, inventory only (no ingestion) |
| `pgnr onboard --yes [--source …] [--rounds 60] [--fast] [--no-seed]` | after consent: ingest, build graph, train, verify; without `--yes` it only displays |
| `pgnr install --target <skill-dir>` / `--mcp-config [--mcp-config-path <file>]` | install the skill / print or merge MCP config |
| `pgnr train --corpus <dir> [--rounds 30] [--protocol heldout\|transductive]` | retrieval core: configuration-search training, writes model/history/REPORT |
| `pgnr query --corpus <dir> --model <model.json> --query "…"` | rank with a trained model |
| `pgnr serve [--host 127.0.0.1] [--port 8765]` | HTTP JSON API (non-loopback needs `PGNR_TOKEN`) |
| `pgnr learn plan\|search\|ingest` | GitHub learning: conditional plan / scored track search / save a learning note |

`pgnr brain <action>` (common flags: repeatable `--source`, `--state`
default `.pgnr`; without `--source` it reads the sources onboard
recorded):

| action | what it does |
|---|---|
| `context --task "…" [--top-k 6] [--token-budget 1800] [--min-score] [--min-confidence] [--explore]` | cited context pack before a task |
| `query --query "…" [--top-k 8] [--explore]` | ranking with per-hit reasons |
| `remember --text "…" [--kind fact\|preference\|goal\|style\|project\|person\|constraint] [--supersedes …]` | store an explicit fact (conflicts auto-marked superseded) |
| `note --text "…"` | extract and store preferences from one message (CN/EN) |
| `feedback --query "…" --used <id> --rejected <id>` / `--trace-id <id> --used-doc-id <id>` | feedback learning (affinities + weights + GNN fine-tune) |
| `profile` | what it believes, why, maturity and next steps |
| `forget --target "…" [--verify]` / `--revoke-source <source>` | forget a fact / reset a topic / revoke everything from a source, with residual verification |
| `train [--rounds 60]` | re-search retrieval weights on the owner's corpus |
| `audit` / `radar` | memory-governance audit / cognitive patrol (contradictions, pollution, staleness) |
| `decide --task "…"` | Recall / Clarify / Abstain gate: recall, ask, or stay silent |
| `demo [--task "…"]` | with/without-brain comparison |
| `graph-health` / `merge-entities` / `unmerge` | isolated/ambiguous/near-duplicate report; entity-alias merging (reversible) |
| `doctor [--e2e]` | self-check gate; `--e2e` proves the full loop on isolated temporary state |
| `scan` / `growth [--days 30]` / `owner-model` | cognitive check-up / growth log / owner-model page (`--json` / `--out`) |
| `interview [--answers <JSON>]` | 5-question cold-start interview / record answers |
| `changes` | what changed in sources since onboarding |
| `backup [--out <file>]` | export learned state (outside the state dir, so backups are not re-ingested) |
| `export-graph [--out brain-graph.html]` | self-contained interactive HTML graph view |

## Honest notes and limits

- **What is trained**: both layers genuinely train. ① GNN encoder
  parameters (projection, layer matrices, relation gates, document
  embeddings, three heads, attention) by hand-written backpropagation +
  Adam; ② propagation/reranking parameters (relation-weight presets,
  seed recall, PPR/APPNP strength, reranking weights) searched on the
  owner's corpus under a held-out protocol, with a constructive floor
  on the `gnn` weight (see architecture section, not hidden). No
  anti-money-laundering data is used anywhere.
- **No fact edges, no GNN**: without explicit cross-references the GNN
  does not start and held-out evaluation has nothing to judge; the
  system falls back to seed recall + propagation control signals.
  Documents referencing each other by file name are what the graph
  learns from — more references, more to learn.
- **Scale**: dense document×document score matrices cost O(N²) memory;
  comfortable to ~5k documents, workable to ~20k with RAM headroom.
  Beyond that, candidate generation (ANN + inverted index) with
  propagation over candidate subgraphs is the path, see
  `docs/ARCHITECTURE.md`. Each document is truncated at 20,000
  characters; very short and near-duplicate documents are deduplicated;
  entity and person nodes are capped.
- **Entity extraction is term-based**, not NER; it works because
  personal notes repeat their own vocabulary, and a domain NER model is
  a drop-in upgrade. Person extraction covers @mentions and capitalised
  English names; Chinese names are not extracted — a known gap, stated
  here.
- **The maturity score** measures material coverage and feedback
  absorption, not consciousness.
- **Privacy**: the core runs locally — no telemetry, no API key, data
  does not leave the machine; GitHub learning (network search) and the
  HTTP interface are explicit opt-in exceptions. Injection-phrasing
  scanning is a tripwire, not a proof: a hit lowers trust and is
  flagged, content is not deleted.

## FAQ

**Is this really a graph neural network?**
Yes. `src/pgnr/gnn.py` is a relation-aware message-passing encoder
(3 layers, hidden 128, normalised relation gates, query-conditioned
attention, three multi-task heads, focal loss), pure NumPy with
hand-written backpropagation + Adam, gradients verified against finite
differences. It coexists with propagation + reranking as the main
signal (constructively highest weight), and feedback fine-tunes the
encoder directly. Older docs said "not back-propagation" — that
predated the GNN layer and has been corrected throughout.

**Will it read my whole computer?**
No. Discovery scans known agent workspace/home layouts, read-only;
secret-looking files are excluded by name and never opened; ingestion
requires consent to specific sources. State is local; nothing is
uploaded.

**What if my agent already has memory/skills?**
That is the point: everything it already knows — memory, skills, notes,
conversations — goes into the graph instead of starting from zero. Seed
skills are only a cold-start floor; the owner's material takes priority.

**How fast does it get to know me?**
Day one: your material, searchable by relation, plus the 5-question
interview stored as preferences. Maturity then grows with corpus
breadth, cross-references, explicit preferences and feedback; feedback
is the fastest lever, and `profile` tells you what to add next.

**Can it forget?**
Yes: `forget` removes facts, resets matching affinities and clears
caches, `--verify` reports residual references; `--revoke-source`
revokes everything derived from one source (facts it had superseded are
restored); deleting the state directory resets the brain entirely. The
audit log records what changed.

**Chinese material?**
Tokenisation covers Chinese bi/trigrams and English; preference
extraction covers both; `discover --deep` reports the language mix.
Person nodes do not yet extract Chinese names (see limits).

**A corpus with no cross-references?**
Retrieval and context packs still work (seed recall + propagation +
non-GNN signals), but GNN link training and held-out evaluation need
fact edges. Having important documents reference each other by file
name is the highest-value fix.

## Roadmap

- Incremental embedding updates (only changed documents re-embedded;
  tokenisation cache already landed).
- Optional transformer embeddings / cross-encoder reranker, judged
  under the same held-out protocol — no protocol switching.
- Chinese name extraction and a domain-NER entity layer.
- Large-corpus candidate generation (ANN + inverted index) replacing
  dense matrices.
- Multi-person brains with strict separation and per-person consent.
- Watch mode: absorb source changes automatically, with audit entries.
- Already landed (no longer roadmap): trainable GNN core, temporal
  edges and time decay, person nodes, query-conditioned attention,
  feedback fine-tuning of the encoder, trust tiers and anti-poisoning,
  skeleton layered ingestion, implicit-feedback traces,
  scan/growth/owner-model reports.

Installed it? A Star is welcome, and share your maturity score and
corpus size in an Issue.

## Documentation

Start here: [Discovery & onboarding](docs/DISCOVERY_AND_ONBOARDING.md) ·
[Personal brain](docs/PERSONAL_BRAIN.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Evaluation protocol](docs/EVALUATION.md) ·
[GitHub learning](docs/GITHUB_LEARNING.md) ·
[Compatibility](docs/COMPATIBILITY.md) · [Privacy](docs/PRIVACY.md) ·
[API](docs/API_REFERENCE.md) · [FAQ & roadmap](docs/FAQ_AND_ROADMAP.md) ·
[Origin & internal results](docs/ORIGIN_AND_RESULTS.md) ·
[Performance](docs/PERFORMANCE.md) · [Cookbook](docs/COOKBOOK.md) ·
[Troubleshooting](docs/TROUBLESHOOTING.md)

## License

MIT, copyright Li Jing (JING).
