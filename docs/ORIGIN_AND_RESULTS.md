# Origin

## Origin

This skill was **originated by Li Jing (JING)**, based on
**anti-money-laundering (AML) graph-neural-network training**. The transfer:
AML systems model entities and typed relations, propagate risk along edges,
expand from suspicious seeds to uncover networks, and learn from
investigator dispositions. PGNR applies the same machinery to a personal
agent — everything the agent already knows (knowledge, skills, memory) goes
into the graph, relevance propagates instead of risk, and task feedback is
the disposition signal. The agent gets to know its person better with every
task, under the same discipline AML demands: evidence chains, auditability,
and hard data boundaries.

PGNR was developed against a private personal knowledge base (knowledge
notes, skills, memory and project files). That corpus is private and is
**not** part of this repository. The bundled synthetic corpus exists so
anyone can run the pipeline end to end and verify the mechanics.

## Full-corpus result

Held-out protocol (half the fact edges in the graph, half judged),
full corpus of 1,936 documents, 595 test questions:
Hit@5 43.5% → 64.9%, Hit@10 48.6% → 75.0%, MRR 30.6% → 46.2%
(README metrics chart). Protocol details: `docs/EVALUATION.md`.

## Design decisions carried into the open-source version

- Heterogeneous typed graph with searched relation weights.
- Seed expansion before propagation (recall first, precision second).
- APPNP teleport + mean-cosine monitoring against over-smoothing.
- Negative reranker weights to suppress interfering signals.
- Local / ensemble / global search mix; deterministic seeds; full round logs.
- Held-out evaluation by default; transductive available but labelled.
- Privacy boundary: method and code public, corpus private, synthetic demo.
