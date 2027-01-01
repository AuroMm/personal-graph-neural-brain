# Evaluation protocol

## Task definition

For each document with at least one explicit cross-reference, the query is
its title plus early headings, and the relevant set is the documents it is
linked to. This measures "find the related material", which is the job the
system exists for, without needing hand-judged queries.

Metrics: Hit@5, Hit@10 (any relevant document in top-k), Precision@5, MRR.

## The two leaks this protocol closes

1. **Graph leak.** If judged links are edges in the graph, propagation walks
   straight to the answer. Fix: split fact pairs in half; only the training
   half becomes graph edges, relevance is judged on the held-out half.
2. **Selection leak.** If weights, configuration or stopping time are chosen
   by test performance, the test set is training data. Fix: stratified
   validation/test query split; coordinate ascent uses 4-fold CV inside
   validation; early stopping watches validation only; test is read once for
   the winning configuration.

## Transductive mode

`--protocol transductive` puts all known links in the graph and judges on
all of them. This matches deployment when links are known at query time
(e.g. a wiki whose link graph is given), and it is how the original private
run reached its headline number. It is an easier task. Reports generated in
this mode say so in the first line. Never compare transductive numbers with
held-out numbers, and never quote a transductive number without the label.

## Reporting checklist

- State protocol, corpus size, graph size, query counts per split.
- Always print baselines (vector, BM25, chunk-max, common-entity) beside the
  hybrid, including when a baseline wins.
- Report the seed; rerun with a second seed before claiming a difference
  smaller than the split noise (on 29 test queries, one query ≈ 3.4 points).
- Category retrieval (same-folder relevance) is reported separately; it is
  near-ceiling on coarse categories and mostly measures folder hygiene.
