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
(e.g. a wiki whose link graph is given). It is an easier task. Reports
generated in this mode say so in the first line. Never compare transductive
numbers with held-out numbers, and never quote a transductive number
without the label.

## Reporting checklist

- State protocol, corpus size, graph size, query counts per split.
- Always print baselines (vector, BM25, chunk-max, common-entity) beside the
  hybrid, including when a baseline wins.
- Report the seed; rerun with a second seed before claiming a difference
  smaller than the split noise.
- Category retrieval (same-folder relevance) is reported separately; it is
  near-ceiling on coarse categories and mostly measures folder hygiene.

## Full-corpus result

| corpus | protocol | size | headline |
|---|---|---|---|
| Private corpus, full | held-out (half the fact edges in graph, half judged) | 1,936 docs, 595 test queries | Hit@5 43.5% → 64.9%, Hit@10 48.6% → 75.0%, MRR 30.6% → 46.2% (README metrics chart) |

## Trainable GNN core

`src/pgnr/gnn.py` is a genuinely trainable relation-aware graph encoder,
pure NumPy with hand-written backpropagation and Adam gradient descent
(no autograd framework). It is the core engine: its document embeddings
are the primary ranking signal (`gnn` feature, weight forced highest by
`SearchConfig.gnn_dominant=True` — a stated design constraint, not a
learned outcome), entity/person neighbours expand queries
(`gnn_expand`), skill routing and feedback fine-tuning run through it.
PPR/APPNP are control features; BM25/vector are seed recall and fallback.

**Current architecture (0.7.0 defaults)**: 3 message-passing layers,
hidden dim 128, teleport 0.3 back to the input projection,
**normalised relation gates** (`n_active · softmax(raw_gates)` over
active relations — gates compete for a fixed budget), AML motif node
features (log-degree, relation diversity, triangle closure; 4 dims
appended to the text embedding), query-conditioned relation attention
(`W_att/b_att`, trained after the main fit with relation embeddings
frozen), and three multi-task heads: focal link loss (γ=1.0, 5
negatives per positive), category prediction (weight 0.3,
training-side documents only), feedback/anchor head (anchor weight 1.0,
feedback weight 1.0, learnable interaction term `W_fb`). Trained
parameters: input projection `W_in`, per-layer matrices, relation
gates, trainable document embeddings, link-score scale/bias, head and
attention parameters. Full-batch Adam, lr 0.01 cosine-decayed, up to
300 epochs (auto-capped on large corpora), early stopping on validation
link AUC with best-parameter restore.

Training objective: link prediction on the graph's known fact edges,
plus a query-anchor loss. Anti-leak rules: the `doc-doc-fact` relation
is excluded from message passing, so a training edge is never its own
input; held-out judged pairs are never positives and are excluded from
negative sampling, so the model is never taught they are non-links.
Anchor/category heads train on training-side documents only.
Early stopping watches link AUC on a validation slice of the training
pairs and restores the best parameters. Gradient correctness is checked
against finite differences for every parameter, with and without the
anchor loss (`tests/test_gnn.py::test_gradients_match_finite_differences`).
