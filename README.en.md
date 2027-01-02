# Personal Graph Neural Brain

**An agent skill based on anti-money-laundering (AML) graph-neural-network training · Originated by Li Jing (JING)**

[中文版](README.md)

![Personal Graph Neural Brain](assets/banner.svg)

![demo](assets/demo.gif)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-220%20passing-brightgreen.svg)](tests/)
[![Local first](https://img.shields.io/badge/local--first-no%20API%20key-purple.svg)](docs/PRIVACY.md)
[![CI](https://github.com/AuroMm/personal-graph-neural-brain/actions/workflows/ci.yml/badge.svg)](https://github.com/AuroMm/personal-graph-neural-brain/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/AuroMm/personal-graph-neural-brain)](https://github.com/AuroMm/personal-graph-neural-brain/releases)

Current version: **0.7.0** (`pyproject.toml` / `pgnr.__version__`).

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"
pgnr discover --deep   # read-only discovery; ingest only after consent
```

Full-corpus held-out evaluation (1,936 documents, 595 test questions): **Hit@5 43.5% -> 64.9% · Hit@10 48.6% -> 75.0% · MRR 30.6% -> 46.2%**

## An agent skill based on AML graph-neural-network training<br>Originated by Li Jing (JING)

> **This project was originated by Li Jing (JING).**
> Anti-money-laundering systems use graph neural networks to track entities
> and relationships: risk propagates along relationships, seed expansion
> uncovers the whole network, and investigation outcomes train the model
> back. The same method, transferred to a personal agent: relevance
> replaces risk propagation, task outcomes replace investigation feedback.
> The method is applied to personal-agent memory and skill management.

**Overview**: PGNR discovers the owner's memory, skills, notes and
conversations read-only; with consent it ingests, deduplicates and builds a heterogeneous graph, then trains a graph neural network (GNN) on the owner's own corpus. Before each task it retrieves a cited context pack; after each task, useful/misleading feedback updates the GNN parameters.

**Scope**: agent environments that have accumulated memory, skill or note
files. **Limits**: chat-only products without local file/tool access can use the method description only (see [compatibility](docs/COMPATIBILITY.md)); reasoning stays with the host model — PGNR provides the memory-retrieval, relational-inference and continual-learning layer.

## What it is, what it solves

Once an agent has accumulated hundreds or thousands of memory, skill and note files, four failure modes show up:

1. **Stored but unusable**: only keyword/BM25 search runs at task time; paraphrases miss, and related material sharing no keywords stays buried.
2. **Relations are invisible**: which note supports which decision, which skill fits which task, which person appears in which projects.
3. **No learning from use**: what helped and what misled this time repeats next time; owner-stated preferences mix with model inference and can be overwritten by external material.
4. **Not auditable, not forgettable**: why a document was recommended is unclear; deleting the file leaves caches and affinities behind.

PGNR transfers the full AML graph-neural-network discipline:

| AML graph neural network | Personal graph neural brain |
|---|---|
| Entity nodes: accounts, devices, merchants | Document, chunk, entity, tool, category, person nodes; skills enter as documents |
| Relation edges: transfers, logins, shared devices | 10 typed edges: citation, shared concepts, category, skill links, time, person, ... |
| Risk propagates along relationships | Relevance propagates (GNN message passing; PPR/APPNP as control signals) |
| Seed expansion uncovers the crime network | Query-seed expansion finds related material (seed recall, entity/person neighbours) |
| Relation weights: which relation is more suspicious | Relation gates: which relation means "related", learned by gradient on the owner's corpus |
| Hard-case mining | Focal loss: hard links weigh more, easy ones down-weight automatically |
| Investigation outcomes retrain the model | Task feedback (useful/misleading) fine-tunes the GNN encoder itself |
| False-positive suppression, negative weights | Distractor suppression; rerank weights may go negative (e.g. category edges) |
| Auditable case evidence chains | Every recommendation carries a reason, a `doc_id` citation and a trust tier |
| Compliance boundary: data stays in-domain | Local-first: data stays on the machine, hard consent gate, verifiable forgetting |

Stated plainly: this project **borrows** AML graph methods (entity-relation graphs, risk -> relevance propagation, investigation -> task feedback, hard-case mining -> focal loss, graph-structure -> motif features). It trains on **no** AML data; all weights are learned on the owner's corpus. Mapping details: [AML method transfer](docs/aml-to-personal-brain.md).

## The GNN synaptic architecture

The core engine is `RelationGNN` in `src/pgnr/gnn.py`: pure NumPy, hand-written backpropagation, Adam — no autodiff framework, no GPU, no API key. On by default; with no usable fact edges it does not start and the system falls back to BM25/vector seed recall plus propagation controls instead of pretending it trained. Think of relation gates as **synaptic strengths**: each relation is a synapse type whose strength is learned; query-conditioned attention is "which synapses should fire for this task"; feedback fine-tuning is use-it-or-lose-it. That is an analogy; below is the implementation.

- **Input layer**: word TF-IDF (cap 40,000, English + Chinese n-grams) concatenated with character TF-IDF (cap 20,000, 2-4 grams), truncated SVD to 128 dims, L2-normalised; plus 4 AML motif features per node (log-degree, document-degree copy, relation diversity, triangle closure). Optional `sentence-transformers` backend, off by default.
- **Graph**: 6 node types (document, chunk, entity, tool, category, person), 10 relations (`doc-chunk`, `chunk-adjacent`, `doc-entity`, `chunk-entity`, `doc-tool`, `doc-category`, `doc-doc-fact`, `doc-doc-similar`, `doc-doc-temporal`, `doc-person`), edges written both ways; node budget 35,000 by default, entities ranked by `df·idf`.
- **Message passing**: 3 layers, hidden 128, normalised relation gates (softmax x active-relation count, competing in a fixed budget, readable after training), teleport 0.3 against over-smoothing; `doc-doc-fact` is the prediction target and is excluded from message passing.

```
H0 = X @ W_in  (+ doc_emb, document rows only; doc_emb is trainable)
layer: M  = sum_r gate_r * (A_r @ H)      # A_r row-normalised adjacency
       H' = 0.3*H0 + 0.7*tanh(M @ W_layer)
out:   z  = L2-normalised document rows; link score = scale*cos(z_a, z_b) + bias
```

- **Query-conditioned attention**: global gates answer "which relation matters overall"; attention answers "which relation matters for **this** query". GNN score = 0.5*full-graph embedding score + 0.5*sum_r alpha_r * single-relation score; attention trains after the main run with relation embeddings frozen.
- **Multi-task, three heads**: link prediction (main, focal loss gamma=1.0, 5 negatives per positive), category prediction (weight 0.3), feedback/anchor head (1.0 each; task feedback fine-tunes through it).
- **Training and anti-leak**: full-batch Adam, lr 0.01 cosine-decayed, up to 300 epochs, validation-AUC early stopping, automatic downscaling on large corpora. Two hard rules: `doc-doc-fact` never enters message passing; held-out scoring edges are neither positives nor negatives.
- **Where the GNN sits in ranking (stated plainly)**: it is the main signal in a rerank feature group (vector, BM25, entity, PPR/APPNP, ...), rank-normalised per query; with `gnn_dominant=True` (default) the `gnn` weight is constructively forced highest — a design decision, not a learned one, stated here rather than hidden.

Full architecture detail (motif formulas, relation table, attention, config search): [architecture doc](docs/ARCHITECTURE.md).

## The five layers

| Layer | What it does | Key discipline |
|---|---|---|
| 1 Discovery & consent | `discover --deep` read-only scan of known layouts; candidate sources, counts, time estimates | Hard consent gate: no `--yes`, inventory only; secret-like files excluded by name, never opened |
| 2 Graph building | Ingest, 20,000-char truncation, exact+near dedupe, heterogeneous graph; `--fast` skeleton first, full upgrade later | Trust tiers (owner-stated 1.0 / owner files 0.8 / learning notes & seeds 0.5 / external 0.3); injection phrases downgrade trust; 21 seed skills in an isolated namespace |
| 3 GNN training | Half the fact edges build the graph, half are held out for scoring; GNN training + config search + smoke checks | Maturity measures material coverage and feedback absorption, not consciousness — stated in output |
| 4 Use loop | Before a task, `brain context` returns a cited context pack (with `trace_id`); after, `brain feedback` reports citations / useful / misleading | Low scores return an empty pack instead of fake relevance; feedback updates affinities, rerank weights, the GNN encoder itself (auto-rollback if loss worsens) and topic counts; explicit memory is bi-temporal, low trust cannot override high trust |
| 5 Continuous learning | Conditionally triggered (low maturity / new domain / cadence / rising feedback), `learn plan` proposes a bounded plan across eight tracks | Candidates need 60+ to adopt; archived / unlicensed / duplicate-capability repos fail the audit gate; installing code needs owner approval |

Details: [discovery & onboarding](docs/DISCOVERY_AND_ONBOARDING.md),
[personal brain](docs/PERSONAL_BRAIN.md), [GitHub learning](docs/GITHUB_LEARNING.md).

## Measured results

**Full corpus (held-out protocol: half the fact edges build, half score)**

| Corpus | Hit@5 | Hit@10 | MRR |
|---|---|---|---|
| Full 1,936 documents, 595 test questions | 43.5% -> 64.9% | 48.6% -> 75.0% | 30.6% -> 46.2% |

Before the arrow is the baseline, after it the full system. Protocol and anti-leak detail: [evaluation](docs/EVALUATION.md); origin and reporting basis: [origin](docs/ORIGIN_AND_RESULTS.md).

![Training loop](assets/training-loop.png)

![Measured results](assets/metrics.png)

## How it differs from similar projects

| Dimension | This project | Mem0 | HippoRAG | Graphiti | LightRAG |
|---|---|---|---|---|---|
| Local-first | Yes, pure local, no key | Partial: self-hostable, cloud-led | Yes, research code local | Partial: needs a graph DB | Yes, local deployable |
| Consent gate (discover -> inventory -> confirm) | Yes, hard gate | No | No | No | No |
| Learnable weights on the owner's corpus | Yes, held-out search | No, extractive memory | Partial: fixed PPR params | No | No |
| Trainable GNN encoder (feedback fine-tunes it) | Yes, pure-NumPy hand-written backprop | No | No | No | No |
| Skills in the graph (routing/ranking nodes) | Yes, 21 seed + owner skills | No | No | No | No |
| Verifiable forgetting | Yes, `forget --verify` | Partial: delete memory | No | Partial: delete nodes | Partial: delete documents |

Their strengths, stated plainly: Mem0 has a mature ecosystem and hosted service; HippoRAG has solid academic benchmarks; Graphiti is strong on temporal knowledge graphs and real-time incremental updates; LightRAG deploys fast with graph+vector retrieval. This project's difference is the consent gate, skills in the graph, weights and a GNN encoder learned on the owner's own corpus, and auditable, forgettable memory — a different position, not uniformly stronger.

## Install and use, end to end

Requires Python >= 3.10, NumPy / SciPy / scikit-learn. Pure CPU, no GPU, no key, no telemetry in the core, data stays on the machine; GitHub learning and the HTTP interface are explicit opt-in exceptions.

### 0. Easiest: let the agent install it itself

Send your agent this repo's `SKILL.md` and say "install this skill on yourself": it installs, discovers read-only, asks you to confirm the inventory, then trains. Or `pgnr install --target <skills-dir>` writes `SKILL.md` + seed skills + `mcp.json` into a skills directory.

### 1. Install

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"
# try discovery without installing (requires uv):
uvx --from git+https://github.com/AuroMm/personal-graph-neural-brain.git pgnr discover --deep
```

Or download `personal-graph-neural-retrieval-v0.7.0.zip` from
[Releases](https://github.com/AuroMm/personal-graph-neural-brain/releases),
unzip, and run `pip install .`.

### 2. Discover (read-only) -> consent -> ingest and train

```bash
pgnr discover --deep             # read-only: memory/skills/notes/chats, inventory + time estimate
pgnr onboard --yes --rounds 60   # after owner consent: ingest, dedupe, graph, GNN training, checks
# large corpus skeleton first: pgnr onboard --yes --fast  (title/category/entity graph, upgrade later)
# explicit sources:  pgnr onboard --yes --source ~/notes --source ~/skills --state .pgnr
pgnr brain interview             # five cold-start questions; preferences from day one
pgnr brain doctor --e2e          # self-check + full write/recall/cite/learn/forget loop in isolation
```

State lives in `.pgnr/` (`--state` to change): consent records, explicit memory, affinities, weight deltas and the audit log — owned by the owner. Delete the state directory to go back to "just met".

### 3. The daily loop

```bash
pgnr brain context --task "prepare pricing decision"   # before: cited context pack (with trace_id)
pgnr brain query --query "why did pricing change"      # ranking + a reason per item
pgnr brain feedback --trace-id <id> --used-doc-id <doc_id>  # after: report actual citations
pgnr brain feedback --query "pricing" --used <id> --rejected <id>  # or explicit useful/misleading
pgnr brain remember --text "quote a range, not a point" --kind preference
pgnr brain profile               # what it believes, why, and its maturity
pgnr brain scan                  # cognitive health report (shareable markdown)
pgnr learn plan                  # conditionally triggered: learn a GitHub round or not
```

### 4. Host integration

- **Skill**: put the root `SKILL.md` in a skills directory, or `pgnr install`.
- **MCP**: `pgnr-mcp` (stdio, 7 tools); `pgnr install --mcp-config` prints a standard `mcpServers` snippet, `--mcp-config-path <file>` merges it in without overwriting other servers.
- **HTTP**: `pgnr serve` (default 127.0.0.1:8765); non-loopback binds require `PGNR_TOKEN` and `Authorization: Bearer <token>` — write endpoints never run naked.
- **Python API**: `from pgnr import PersonalBrain, discover, onboard`.
- **CLI retrieval core**: `pgnr train --corpus <dir>` / `pgnr query --corpus <dir> --model <model.json> --query "..."`.

Mainstream agents (OpenClaw, Claude Code, Codex, Cursor, MCP clients, ...) can install it; per-route tested status is in
[compatibility](docs/COMPATIBILITY.md) — untested hosts are not claimed
as tested. Integration detail: [agent integration](docs/AGENT_INTEGRATION.md),
[API reference](docs/API_REFERENCE.md), [cookbook](docs/COOKBOOK.md).

## Command table

| Command | What it does |
|---|---|
| `pgnr discover [--deep] [--root ...]` | Read-only discovery, inventory only (no ingest) |
| `pgnr onboard --yes [--source ...] [--rounds 60] [--fast] [--no-seed]` | Consent, ingest, graph, train, verify; without `--yes`, inventory only |
| `pgnr install --target <skills-dir>` / `--mcp-config [--mcp-config-path <file>]` | Install the Skill / print or merge MCP config |
| `pgnr train --corpus <dir> [--rounds 30]` / `pgnr query --corpus <dir> --model <model.json> --query "..."` | Retrieval core: held-out training and ranking |
| `pgnr serve [--host 127.0.0.1] [--port 8765]` | HTTP JSON API (non-loopback needs `PGNR_TOKEN`) |
| `pgnr learn plan\|search\|ingest` | GitHub learning: plan (conditional) / scored search / store notes |
| `pgnr brain context --task "..."` / `query --query "..."` | Pre-task context pack / ranking with reasons |
| `pgnr brain remember --text "..." [--kind ...]` / `note --text "..."` | Store explicit facts (conflicts marked superseded) / extract preferences |
| `pgnr brain feedback --trace-id <id> --used-doc-id <id>` | Feedback learning (affinities + weights + GNN fine-tune) |
| `pgnr brain profile` / `scan` / `growth` / `owner-model` | Maturity & beliefs / health report / growth log / owner model page |
| `pgnr brain forget --target "..." [--verify]` / `--revoke-source <source>` | Forget facts / revoke a source's facts, verifiable residue |
| `pgnr brain decide --task "..."` | Recall / Clarify / Abstain gate |
| `pgnr brain doctor [--e2e]` / `audit` / `radar` / `changes` | Self-check loop / memory audit / cognitive patrol / source changes |
| `pgnr brain interview` / `backup` / `export-graph` | Five cold-start questions / export learned state / interactive HTML graph |

Common `pgnr brain` flags: `--source` repeatable, `--state` default `.pgnr`; without `--source` it reads the onboard-recorded sources. Full flags: [API reference](docs/API_REFERENCE.md).

## Notes and limits

- **What is trained**: both layers, for real. (1) GNN encoder parameters via hand-written backpropagation + Adam; (2) propagation/rerank parameters searched on the owner's corpus under the held-out protocol, with a constructive floor on the `gnn` weight (see architecture, not hidden). No AML data is used anywhere.
- **No fact edges**: the GNN does not start and held-out evaluation has nothing to score; the system falls back to seed recall + propagation controls. The more documents cite each other by filename, the more the graph has to learn from.
- **Scale**: dense document x document score matrix, memory O(N^2); ~5k documents comfortable, ~20k needs memory headroom; beyond that, candidate generation (ANN + inverted index) — see [architecture](docs/ARCHITECTURE.md) and [performance](docs/PERFORMANCE.md).
- **Entity extraction is term-level**, not NER; person extraction is @mentions + capitalised English names, Chinese names are not extracted — a known shortcoming, stated here.
- **Maturity** measures material coverage and feedback absorption, not consciousness.
- **Privacy**: core runs locally, no telemetry, no key, data stays on the machine; GitHub learning and HTTP are explicit opt-ins. Injection scanning is a tripwire, not a proof. Detail: [privacy](docs/PRIVACY.md).

## FAQ

**Is this a real graph neural network?** Yes. `src/pgnr/gnn.py` is a
relation-aware message-passing encoder (3 layers, hidden 128, normalised relation gates, query-conditioned attention, three heads, focal loss), pure-NumPy hand-written backpropagation + Adam, gradients checked by finite differences; feedback fine-tunes the encoder directly.

**Will it read my whole computer?** No. Discovery scans known agent
workspace/home layouts, read-only; secret-like files are excluded by name and never opened; ingest requires consent per source. State is local.

**How soon does it know me?** Day one: your material is queryable by
relation and the five interview answers store preferences. Maturity then grows with corpus breadth, cross-references, explicit preferences and feedback; feedback is the fastest lever, and `profile` says what to add.

**Can it forget? Chinese material?** Forgetting: `forget --verify`
reports residue, `--revoke-source` revokes a source's facts, deleting the state directory resets the brain. Chinese tokenisation covers bi/tri-grams and preference extraction works in both languages; person nodes do not yet extract Chinese names.

More: [FAQ & roadmap](docs/FAQ_AND_ROADMAP.md),
[troubleshooting](docs/TROUBLESHOOTING.md).

## Roadmap

- Incremental embedding updates (re-embed changed documents only; tokenisation cache already landed).
- Optional transformer embeddings / cross-encoder rerank, same held-out protocol, no metric switching.
- Chinese person-name extraction and a domain-NER entity layer.
- Large-corpus candidate generation (ANN + inverted index).
- Strict multi-person isolation with per-person consent; watch mode absorbing source changes with audit entries.

Installed it? A Star helps, and post your maturity score and corpus size in an Issue.

## Documentation

Start here: [discovery & onboarding](docs/DISCOVERY_AND_ONBOARDING.md) ·
[personal brain](docs/PERSONAL_BRAIN.md) · [architecture](docs/ARCHITECTURE.md) ·
[evaluation](docs/EVALUATION.md) · [GitHub learning](docs/GITHUB_LEARNING.md) ·
[compatibility](docs/COMPATIBILITY.md) · [privacy](docs/PRIVACY.md) ·
[API](docs/API_REFERENCE.md) · [FAQ & roadmap](docs/FAQ_AND_ROADMAP.md) ·
[origin](docs/ORIGIN_AND_RESULTS.md) ·
[performance](docs/PERFORMANCE.md) · [cookbook](docs/COOKBOOK.md) ·
[troubleshooting](docs/TROUBLESHOOTING.md) ·
[AML method transfer](docs/aml-to-personal-brain.md) ·
[agent integration](docs/AGENT_INTEGRATION.md)

## License

MIT, copyright Li Jing (JING).
