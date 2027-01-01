# Origin and internal results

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
notes, skills, memory and project files — 1,384 Markdown documents at the
final scale, ~35,000 graph nodes, ~569,000 edges). That corpus is private
and is **not** part of this repository; the numbers below are reported for
provenance, with protocols stated, and are not reproducible from this code
alone. The bundled synthetic corpus exists so anyone can run the pipeline
end to end and verify the mechanics.

## What was learned, in order

1. **Pure graph retrieval lost to vectors** on same-category retrieval
   (recall@5 93.92% vs 95.18%) with fixed propagation weights — the graph was
   too coarse and the metric was near its ceiling.
2. **Hybrid won where it matters.** With relation weights learned by
   cross-validation, PRF query expansion and embedding smoothing, held-out
   fact-edge retrieval (half the links removed from the graph) improved from
   Hit@5 43.95% → 60.54%, Hit@10 63.23% → 73.09%, MRR 27.77% → 43.70%
   (477-document corpus, 223 queries, 5-fold CV). Title-query and
   fine-category retrieval also improved; coarse-category retrieval tied.
3. **Seed recall was the bottleneck.** Error analysis of missed queries
   showed relevant documents usually never entered the seed top-20. Entity-
   diffusion seeds and PRF expansion, larger seed top-k (up to 140), and
   perturbing the incumbent's own relation weights (an earlier version
   perturbed preset weights instead — a real bug, found by inspecting why
   local search plateaued) each moved the result.
4. **Long configuration search** (7,641 rounds) on the full 1,384-document
   corpus reached Hit@5 90.95% / Hit@10 94.40% / MRR 0.829 over 1,215
   queries — under the **transductive** protocol (all known links in the
   graph). That number describes link-graph retrieval with known links; it
   is not a held-out generalisation estimate and should never be quoted
   without the protocol label. This repository defaults to the held-out
   protocol precisely so new users do not repeat that ambiguity.

## Design decisions carried into the open-source version

- Heterogeneous typed graph with searched relation weights.
- Seed expansion before propagation (recall first, precision second).
- APPNP teleport + mean-cosine monitoring against over-smoothing.
- Negative reranker weights to suppress interfering signals.
- Local / ensemble / global search mix; deterministic seeds; full round logs.
- Held-out evaluation by default; transductive available but labelled.
- Privacy boundary: method and code public, corpus private, synthetic demo.
