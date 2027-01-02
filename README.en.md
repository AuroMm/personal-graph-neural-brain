# Personal Graph Neural Brain

**An agent skill based on anti-money-laundering (AML) graph-neural-network training · Originated by Li Jing (JING)**

[中文版](README.md)

![Personal Graph Neural Brain](assets/banner.svg)

![demo](assets/demo.gif)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-36%20passing-brightgreen.svg)](tests/)
[![Local first](https://img.shields.io/badge/local--first-no%20API%20key-purple.svg)](docs/PRIVACY.md)

## An agent skill based on AML graph-neural-network training<br>Originated by Li Jing (JING)

> **This project was originated by Li Jing (JING).**
> Anti-money-laundering systems use graph neural networks to track entities
> and relationships: risk propagates along relationships, seed expansion
> uncovers the whole network, and investigation outcomes train the model
> back. The same method, transferred to a personal agent: relevance replaces
> risk propagation, task outcomes replace investigation feedback. Once
> installed, the agent gets better at its work and knows its owner better.

**In one line**: install it, and the agent first discovers its owner's
memory, skills, notes and conversations; with consent it ingests everything,
deduplicates, builds a graph and trains; before each task it queries the
graph, after each task it feeds back the outcome — the more it is used, the
better it knows the person.

Who it is for: people who have already accumulated memory, skills or notes
for their agent and want the agent to actually use that accumulation.

## AML → personal agent: the method transfer

| AML graph neural network | Personal Graph Neural Brain |
|---|---|
| Entity nodes: accounts, devices, merchants | Document, chunk, concept, skill, category nodes |
| Relationship edges: transfers, logins, shared devices | Citation, shared-concept, category, skill-association edges |
| Risk propagates along relationships | Relevance propagates along relationships (PPR + APPNP) |
| Expand from a suspicious seed to find the network | Expand from a query seed to find related material (seed recall expansion) |
| Relation weights: which relation is more suspicious | Relation weights: which relation better signals "related" |
| Investigation outcomes (confirmed / cleared) train the model | Task feedback (useful / misleading) trains the model |
| False-positive suppression, negative weights | Interference suppression, negative-weight reranking |
| Auditable case evidence chain | Every recommendation gives reasons and cites doc_id, auditable |
| Compliance boundary: data stays in-domain, access controlled | Local first: data stays on the machine, the owner can make it forget |

## Install it and it trains itself (after consent)

Don't want to type commands? Send this repository's `SKILL.md` to your agent
and say "install this skill for yourself" — it installs, discovers, asks you
to confirm the inventory, then trains.

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"

pgnr discover --deep            # read-only discovery: memory/skills/notes/conversations, listed
pgnr onboard --yes --rounds 60  # after owner consent: ingest all, build graph, train, verify
pgnr brain interview            # 5-question cold-start interview, preferences from day one
pgnr brain context --task "prepare a pricing decision"  # before work: cited context pack
pgnr learn plan                 # conditional trigger: learn AI agents from GitHub
```

One-line try-out, no install (requires [uv](https://docs.astral.sh/uv/)):

```bash
uvx --from git+https://github.com/AuroMm/personal-graph-neural-brain.git pgnr discover --deep
```

- **The consent gate is hard**: without `--yes` it only shows the inventory
  and ingests nothing; secret-looking files are excluded by name and never
  opened.
- **Discovery scope**: OpenClaw workspaces, Claude Code, Codex, `AGENTS.md`,
  Cursor rules, `memory/`, `skills/`, `notes/`, `knowledge/`, Obsidian,
  ChatGPT exports.
- **Seed skills**: 21 bundled, so there is material to train on from the
  start; the owner's own material and explicit memory always take priority.
- **Knows you better over time**: feedback updates affinities and reranking
  weights; preferences the owner states explicitly are stored separately and
  override inference; inference is always labelled with its basis.
  `forget` / `audit` / `doctor` inspect, delete and self-check.
- **Keeps improving**: when maturity is low, a new domain appears, or a
  period elapses, it runs a GitHub learning round (eight tracks in rotation,
  adopt only at score ≥ 60, audit before it enters the graph); installing
  code needs owner approval.

Integration: drop the root `SKILL.md` into a skills directory, or
`pgnr install --target <skill-dir>`, or use MCP (`pgnr-mcp`), the CLI, the
Python API, or HTTP. Mainstream agents (OpenClaw, Claude Code, Codex,
Cursor, MCP clients) can install it; chat-only products can only take the
method description. Details in `integrations/` and
`docs/COMPATIBILITY.md`; measured cost and latency in
`docs/PERFORMANCE.md`.

## Training

![Training loop](assets/training-loop.png)

![After training](assets/metrics.png)

## Honest notes

- What is trained is graph-propagation retrieval parameters (relation
  weights, seed recall, propagation strength, reranking weights), searched
  on the owner's own corpus under a held-out protocol; it is not
  back-propagation training of neural-network weights. The mathematics and
  the trainable-GNN extension path are in `docs/ARCHITECTURE.md`.
- Internal measurements (private corpus, held-out protocol): at 477
  documents, Hit@5 43.95%→60.54%, MRR 27.77%→43.70%; at the full 1,936
  documents with 595 test questions, Hit@5 43.5%→64.9%, Hit@10
  48.6%→75.0%, MRR 30.6%→46.2% (the chart above is this protocol: half the
  fact edges build the graph, half judge). Repository synthetic corpus:
  Hit@5 0.759, Hit@10 0.862 (small corpus, has variance; protocol in
  `docs/ORIGIN_AND_RESULTS.md` — no cherry-picking, no passing these off as
  generalisation scores).
- Each document is truncated at 20,000 characters on ingestion; very short
  and near-duplicate documents are deduplicated; entity and person nodes are
  capped. Scale limits and degradation behaviour: `docs/ARCHITECTURE.md`;
  measured ingestion/retrieval cost: `docs/PERFORMANCE.md`.
- The maturity score measures material coverage and feedback absorption, not
  consciousness. Core runs locally: no telemetry, no API key, data does not
  leave the machine; GitHub learning and the HTTP interface are explicit
  opt-in exceptions. Delete the state directory and it is back to "just met".

Installed it? A Star is welcome, and share your maturity score and corpus
size in an Issue.

## Documentation

Start here: [Discovery & onboarding](docs/DISCOVERY_AND_ONBOARDING.md) ·
[Personal brain](docs/PERSONAL_BRAIN.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Evaluation protocol](docs/EVALUATION.md) · [Performance](docs/PERFORMANCE.md) ·
[GitHub learning](docs/GITHUB_LEARNING.md) ·
[Compatibility](docs/COMPATIBILITY.md) · [Privacy](docs/PRIVACY.md) ·
[API](docs/API_REFERENCE.md) · [FAQ](docs/FAQ_AND_ROADMAP.md)

Requirements: Python ≥ 3.10, NumPy / SciPy / scikit-learn. CPU only, no GPU,
no API key.

## License

MIT, copyright Li Jing (JING).
