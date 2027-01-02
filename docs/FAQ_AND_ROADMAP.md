# FAQ and roadmap

## FAQ

**Is this really a graph neural network?**
Yes. `src/pgnr/gnn.py` is a relation-aware message-passing encoder —
3 layers, hidden 128, normalised relation gates (softmax over active
relations, scaled to a fixed budget), query-conditioned relation
attention, AML motif node features, and three multi-task heads (focal
link loss, category prediction, feedback/anchor) — pure NumPy with
hand-written backpropagation and Adam, gradients verified against
finite differences in `tests/test_gnn.py`. It is the core ranking
signal (its reranking weight is constructively the highest,
`gnn_dominant=True`, stated openly), and task feedback fine-tunes the
encoder itself. Propagation (PPR/APPNP) and learned reranking weights
coexist as control signals. Older versions of this FAQ said "not
back-propagation training of neural weights" — that predated the GNN
core and has been corrected. What has never changed: no
anti-money-laundering data trains any weight; the AML contribution is
method, not data.

**Will it read my whole computer?**
No. Discovery scans known agent workspace/home layouts, read-only,
excludes secret-looking files by name (never opened, even if named
explicitly), and ingestion requires consent to specific sources —
`onboard` without `--yes` ingests nothing. State is local; nothing is
uploaded. GitHub learning (network search) and the HTTP interface are
explicit opt-ins; non-loopback HTTP binds require `PGNR_TOKEN`.

**What if my agent already has memory/skills?**
That is the point: everything it already knows goes into the graph —
memory, skills, notes, conversations — instead of starting from zero.
The 21 bundled seed skills are a cold-start floor, isolated by trust
tier so they teach method without posing as facts about the owner.

**How fast does it get to know me?**
Day one: your material, searchable by relation, plus a 5-question
cold-start interview stored as explicit preferences. Maturity grows
with corpus breadth, cross-references, explicit preferences and
feedback. Feedback is the fastest lever — it updates affinities,
reranking weights and the GNN encoder — and `profile` tells you what
to add next.

**Can it forget?**
Yes: `forget` removes facts and resets matching affinities immediately,
`--verify` reports residual references, `--revoke-source` revokes
everything derived from one source and restores facts it had
superseded; deleting the state directory resets the brain entirely.
Audit log records what changed.

**What if my documents don't cross-reference each other?**
Retrieval and context packs still work on seed recall + propagation +
non-GNN signals, but GNN link training and held-out evaluation need
fact edges (a document mentioning another's file stem). Without them
the GNN does not start and the system says so rather than pretending.
Having important documents reference each other by file name is the
highest-value fix.

**Chinese material?**
Tokenisation covers Chinese bi/trigrams and English; preference
extraction covers both; deep discovery reports language mix. Known
gap: person nodes extract @mentions and capitalised English names
only — Chinese names are not extracted yet.

**How large a corpus can it handle?**
Dense document×document score matrices cost O(N²) memory: comfortable
to ~5k documents, workable to ~20k with RAM headroom. GNN training
auto-caps epochs and per-relation edges above 1k/2k documents. Each
document is truncated at 20,000 characters on ingestion; `--fast`
skeleton onboarding gives a usable graph first on large corpora.

**Is the maturity score consciousness?**
No. It measures material coverage and feedback absorption, and the
output says so wherever the score appears.

## Roadmap

- Incremental embedding updates (only changed documents re-embedded;
  the tokenisation cache already landed).
- Optional transformer embeddings / cross-encoder reranker behind the
  same held-out evaluation protocol — no protocol switching to make
  numbers look better.
- Chinese name extraction and a domain-NER entity layer (entity
  extraction is term-based today).
- Large-corpus candidate generation (ANN + inverted index) replacing
  dense score matrices, propagation over candidate subgraphs only.
- Multi-person brains with strict separation and per-person consent.
- Watch mode: absorb source changes automatically, with audit entries.

Already landed (removed from this roadmap because they shipped):
trainable GNN core (3×128, normalised gates, attention, multi-task
heads, focal loss, motif features), temporal edges and time decay,
person nodes, feedback fine-tuning of the encoder, trust tiers and
anti-poisoning, skeleton layered ingestion, implicit-feedback traces,
entity-alias merging, scan/growth/owner-model reports, MCP config
generation/merging, token-gated HTTP API.
