# Discovery and onboarding: how the agent recognises its person's material

The core design question of this skill: *after installation, can the agent
find its person's existing knowledge, skills and memory by itself, and start
training on it?*  This document is the answer, end to end.

## The five steps

### 1. Discover (read-only)

`pgnr discover [--root PATH ...]` scans the agent's own workspace and home
for known layouts:

| Layout | Kind |
|---|---|
| `.openclaw/workspace` (MEMORY.md, memory/, skills/) | workspace |
| `.claude/projects`, `CLAUDE.md`, `.claude/CLAUDE.md` | conversations / memory |
| `AGENTS.md`, `.codex` | memory / workspace |
| `.cursor/rules` | skills |
| `MEMORY.md`, `memory/`, `skills/`, `notes/`, `knowledge/`, `docs/`, `journal/` | memory / skills / notes |
| Obsidian vaults (`.obsidian/` marker, shallow scan) | notes |
| `conversations.json`, `chatgpt-export/` | conversations |

Discovery reads **directory listings and file sizes only**. It never opens
document contents. Secret-looking files (`.env`, `*secret*`, `*credential*`,
`*.pem`, `*.key`, `id_rsa`, wallets, seed phrases, …) are excluded by name
and counted, never opened. Parent/child duplicates are collapsed so counts
are exact, and each candidate carries a subfolder breakdown so the person
can see what is inside before deciding.

### 2. Show the inventory, ask for consent

The agent presents paths, document counts and kinds, and asks which sources
may be ingested. This is a hard gate in code, not just in prose:
`pgnr onboard` without `--yes` prints the inventory and ingests nothing.

### 3. Ingest everything consented

Markdown, text, JSONL conversation exports and JSON are loaded, sanitised
(credential-looking strings redacted), chunked, embedded (word+char TF-IDF →
SVD), and built into one heterogeneous graph: documents, chunks, entities,
tools, categories; seven typed relations. Nothing is dropped because it
came from a different folder — skills and memory are first-class nodes,
exactly as the originator specified: *everything the agent knows goes in*.

### 4. Train on the person's own corpus

Retrieval weights are searched (relation weights, seed recall, propagation,
reranker) under the held-out protocol in `docs/EVALUATION.md`. If the corpus
has too few cross-references for held-out evaluation, onboarding completes
with default weights and says so; feedback learning is active either way.

### 5. Verify and report

A smoke query must answer before success is declared. The report includes
graph statistics, trained metrics (with protocol), maturity score and
next steps. Config and state are written to the state directory the person
owns; deleting it resets the brain without touching the corpus.

## Failure modes, handled plainly

- **Nothing found** → say so, ask where notes/skills/memory live. Never
  widen the scan beyond the agent's workspace/home uninvited.
- **Too little material** → brain still works; maturity report says what to
  add first.
- **No cross-references** → default weights + feedback learning; suggest
  referencing notes by file name so the graph can travel.
- **Sensitive material in scope** → excluded by name at discovery, redacted
  at ingestion, auditable via `pgnr brain doctor`.
- **Other people's private material** → not the owner's to consent for;
  leave it out.

## Programmatic use

```python
from pgnr import discover, onboard, install_skill

found = discover()                      # read-only inventory
# ... show found to the person, get consent ...
report = onboard([c["path"] for c in found["candidates"]], ".pgnr")
print(report["maturity"], report["smoke_hits"])
install_skill("~/.openclaw/workspace/skills/personal-graph-neural-brain")
```
