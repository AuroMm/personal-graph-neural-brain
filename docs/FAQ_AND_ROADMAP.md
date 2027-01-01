# FAQ and roadmap

## FAQ

**Is this really a graph neural network?**
It is graph propagation (PPR + APPNP teleport) with learned relation and
reranker weights, searched on the person's corpus, plus online feedback
learning — the AML GNN training pattern transferred to a personal agent.
It is not back-propagation training of neural weights, and the docs say so
wherever numbers are quoted. `docs/ARCHITECTURE.md` gives the trainable-GNN
extension path.

**Will it read my whole computer?**
No. Discovery scans the agent's workspace/home layouts, read-only, excludes
secret-looking files by name, and ingestion requires consent to specific
sources. State is local; nothing is uploaded.

**What if my agent already has memory/skills?**
That is the point: everything it already knows goes into the graph —
memory, skills, notes, conversations — instead of starting from zero.

**How fast does it get to know me?**
Day one: your material, searchable by relation. Maturity grows with corpus
breadth, cross-references, explicit preferences and feedback. Feedback is
the fastest lever; the profile tells you what to add next.

**Can it forget?**
Yes: `forget` removes facts and resets affinities immediately; deleting the
state directory resets the brain entirely. Audit log records what changed.

**Chinese material?**
Tokenisation covers CJK and English; preference extraction covers both;
deep discovery reports language mix.

## Roadmap

- Incremental embedding updates (only changed documents re-embedded).
- Optional transformer embeddings / cross-encoder reranker behind the same
  evaluation protocol.
- Trainable GNN core (GraphSAGE/GAT) with contrastive loss when judged
  relevance data exists; distillation from the searched hybrid.
- Temporal graph edges (same-day, before/after) and project timelines.
- Multi-person brains with strict separation and per-person consent.
- Watch mode: absorb source changes automatically, with audit entries.
