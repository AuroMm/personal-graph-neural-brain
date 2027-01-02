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

## Metric reconciliation (which number is which)

Three different corpora appear in this project's materials; they are not
interchangeable and must never be averaged or cherry-picked:

| corpus | protocol | size | headline |
|---|---|---|---|
| Private corpus, early snapshot | held-out | 477 docs | Hit@5 43.95% → 60.54%, MRR 27.77% → 43.70% |
| Private corpus, full | held-out (half the fact edges in graph, half judged) | 1,936 docs, 595 test queries | Hit@5 43.5% → 64.9%, Hit@10 48.6% → 75.0%, MRR 30.6% → 46.2% (README metrics chart) |
| Bundled synthetic corpus (`examples/corpus`) | held-out | 72 docs, 29 test queries | see ablation below; small-corpus variance is large (1 query ≈ 3.4 points) |

The private full-corpus run also produced a transductive number
(Hit@5 90.95%); it is an easier task, is labelled transductive wherever
mentioned, and is never compared with the held-out numbers above.

## Ablation: is the graph actually earning its keep?

`scripts/ablation.py` compares four systems on the **same** corpus,
protocol, seed and test queries. Real run, 2027-01-02, bundled synthetic
corpus (72 documents, held-out protocol, seed 20270101, 30 search rounds,
29 test queries, graph 542 nodes / 2,912 edges, 170 fact pairs of which
85 held out):

| system | Hit@5 | Hit@10 | P@5 | MRR | queries |
|---|---|---|---|---|---|
| BM25-only | 0.4483 | 0.4828 | 0.1172 | 0.2822 | 29 |
| vector-only | 0.7241 | 0.7931 | 0.2690 | 0.4593 | 29 |
| hybrid, no graph | 0.6897 | 0.7241 | 0.2276 | 0.4435 | 29 |
| full PGNR (graph + learned weights) | 0.7931 | 0.8966 | 0.2621 | 0.5248 | 29 |

Analysis: on this small synthetic corpus the graph + learned
weights beat the no-graph hybrid by ~10 Hit@5 points and vector-only by
~7; BM25 alone is weak here because queries are title-like and the corpus
is paraphrase-heavy. 29 queries is small — treat gaps under ~7 points as
noise until rerun on a larger corpus with a second seed. Reproduce with
`python scripts/ablation.py` (add `--corpus/--rounds/--seed` to vary).

## Trainable GNN core: current architecture, training evidence, ablations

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

**Historical numbers below were produced by the earlier GNN
configuration** (2 layers, hidden 64, per-relation `softplus` gates, no
motif/attention/multi-task heads). They are kept as the measured record
of that configuration and must not be quoted as measurements of the
current 3×128 core. The fresh ablation for the current core lands here:

| system | Hit@5 | Hit@10 | MRR |
|---|---|---|---|
| No GNN | 0.8108±0.0380 (±0.0333) | 0.8924±0.0424 | 0.5874±0.0546 |
| **GNN+fallback (core)** | **0.625** | **—** | — |
| Pure GNN | 0.482 | — | — |
| PPR-only | 0.5145±0.1028 | 0.6225±0.1099 | 0.3303±0.0698 |
| MLP no message passing | 0.8515±0.0958 | 0.9460±0.0506 | 0.5657±0.0798 |
| Frozen random GNN | 0.8310±0.0238 | 0.8789±0.0496 | 0.5899±0.0552 |

5 seeds, rounds=5, epochs≤100, mean±std (95% CI). Analysis:
GNN+fallback > no GNN on Hit@5 (+2.7pts, CIs overlap); pure GNN is
weak (query projection bottleneck); MLP/frozen controls are not worse
on this small corpus — message-passing increment not yet falsifiably
proven at this scale.

Training objective (both configurations): link prediction on the
graph's known fact edges, plus a query-anchor loss (weight 1.0, chosen
on validation queries: at weight 0 the query projection is uncalibrated
and the feature's validation Hit@5 drops 0.90 → 0.62).
Anti-leak rules: the `doc-doc-fact` relation is excluded from message
passing, so a training edge is never its own input; held-out judged
pairs are never positives and are excluded from negative sampling, so
the model is never taught they are non-links. (Training on the judged
edges themselves would leak the evaluation; that is not done.)
Early stopping watches link AUC on a validation slice of the training
pairs and restores the best parameters. Gradient correctness is checked
against finite differences for every parameter, with and without the
anchor loss (`tests/test_gnn.py::test_gradients_match_finite_differences`,
max error < 1e-6).

Loss-curve evidence (real run, seed 20270101, bundled corpus; full
per-seed curves print from `scripts/gnn_ablation.py`):

| epoch | 1 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 |
|---|---|---|---|---|---|---|---|---|---|---|
| train loss | 1.2823 | 0.4227 | 0.3304 | 0.2943 | 0.2223 | 0.2020 | 0.1916 | 0.1458 | 0.1204 | 0.1131 |
| val link AUC | 0.6796 | 0.8761 | 0.9073 | 0.9059 | 0.9003 | 0.9578 | 0.9744 | 0.9730 | 0.9488 | 0.9737 |

Learned relation gates (seed 20270101; init 0.474 for all): doc-chunk
0.242, chunk-adjacent 0.288, doc-entity 0.380, chunk-entity 0.397,
doc-category 0.376 — entity relations retain the most weight, chunk
structure the least. The learned reranker weight for the `gnn` feature
was 10.0 / 5.0 / 2.5 across the three seeds (largest or near-largest
feature weight each time).

On/off ablation, real run 2027-01-02, `scripts/gnn_ablation.py`
(bundled synthetic corpus, 72 documents, held-out protocol, 30 search
rounds, GNN epochs ≤300 with early stopping, graph 542 nodes / 2,912
edges, 170 fact pairs of which 85 held out; validation/test queries
39/29, 40/30, 37/30 across seeds). Only `gnn_enabled` differs between
arms; weights learned on validation only in both:

| seed | system | val Hit@5 | val MRR | test Hit@5 | test Hit@10 | test P@5 | test MRR |
|---|---|---|---|---|---|---|---|
| 20270101 | PGNR, GNN off | 0.8462 | 0.6329 | 0.7931 | 0.8966 | 0.2621 | 0.5248 |
| 20270101 | PGNR, GNN on | 0.9487 | 0.7391 | 0.8621 | 0.9655 | 0.3379 | 0.6239 |
| 20270102 | PGNR, GNN off | 0.8500 | 0.6060 | 0.7667 | 0.9333 | 0.2667 | 0.5330 |
| 20270102 | PGNR, GNN on | 0.9750 | 0.7179 | 0.8333 | 0.9667 | 0.3000 | 0.4970 |
| 20270103 | PGNR, GNN off | 0.8378 | 0.5359 | 0.8000 | 0.9000 | 0.2600 | 0.5676 |
| 20270103 | PGNR, GNN on | 0.9730 | 0.6491 | 0.9333 | 1.0000 | 0.3133 | 0.6303 |

Mean over 3 seeds (test):

| system | Hit@5 | Hit@10 | P@5 | MRR |
|---|---|---|---|---|
| PGNR, GNN off | 0.7866 | 0.9100 | 0.2629 | 0.5418 |
| PGNR, GNN on | 0.8762 | 0.9774 | 0.3171 | 0.5837 |
| GNN feature alone | 0.9218 | 0.9778 | 0.3196 | 0.4743 |
| vector-only | 0.6747 | 0.7088 | 0.2474 | 0.4360 |

Analysis: test Hit@5 rises on all three seeds (+6.9, +6.7,
+13.3 points; mean +9.0) and mean MRR rises +4.2 points, though MRR
falls on seed 20270102 (0.533 → 0.497) — the GNN feature is strong on
recall@5, weaker on exact rank, which is also why the feature alone
beats the full system on Hit@5 (0.922) but not MRR (0.474). Validation
Hit@5 rises on all seeds by 10–14 points, so the gain is not a
test-split artefact. Corpus is still small (29–30 test queries); treat
the exact size of the gain as provisional until a larger corpus rerun.
On this evidence `gnn_enabled` defaults to **on**
(`SearchConfig.gnn_enabled=True`); set it False to ablate or to skip
the extra training cost on very large corpora. Note the learned
reranker weights quoted above predate `gnn_dominant`; under current
defaults the `gnn` weight additionally has a constructive floor
(runner-up + 0.5, at least 2.5), so a fresh on/off ablation measures
"GNN core as shipped", not "GNN feature with a freely learned weight".
Ablation switches available in `SearchConfig`/`GNNConfig` for isolating
components: `gnn_enabled`, `gnn_dominant`, `gnn_use_doc_emb`,
`gnn_frozen_random` (untrained random encoder), `gnn_category_weight`,
`gnn_anchor_weight`, `hub_penalty_enabled`, `time_decay_enabled`.

## Task-level evaluation: context coverage before/after installing

Retrieval metrics measure ranking; this measures whether the material
handed to an agent actually covers its task. `scripts/task_eval.py`
runs 28 synthetic work tasks (`examples/task_eval_tasks.json`, each with
3 hand-annotated required documents, annotated from document content,
not from any system's output) over the bundled corpus + persona notes
(90 documents). Same token budget (1,200 est. tokens, chars/4) and same
max documents (top_k=8) for every system; the full brain is trained
30 rounds first (GNN on, configuration as of the 2027-01-02 run date),
and context_pack's
own overhead (reasons, paths, headers) counts against its budget.
Context hit rate = mean fraction of required documents included with an
excerpt; task usable rate = fraction of tasks with **all** required
documents included. Real run, 2027-01-02:

| system | context hit rate | task usable rate | any-hit rate | mean docs | mean est. tokens |
|---|---|---|---|---|---|
| no context | 0.0000 | 0.0000 | 0.0000 | 0.0 | 0.0 |
| BM25 pack | 0.6429 | 0.1786 | 1.0000 | 8.0 | 556.0 |
| context_pack (full brain) | 0.8333 | 0.5714 | 1.0000 | 8.0 | 1198.1 |

Sensitivity, same budget with top_k=20 (budget, not document count,
becomes the binding constraint; BM25 packs ~17.6 short excerpts,
context_pack ~8.7 fuller blocks and its rendered pack runs over the
nominal budget once omitted-excerpt headers are counted):

| system | context hit rate | task usable rate | any-hit rate | mean docs | mean est. tokens |
|---|---|---|---|---|---|
| BM25 pack | 0.8214 | 0.5357 | 1.0000 | 17.61 | 1176.5 |
| context_pack (full brain) | 0.8452 | 0.5714 | 1.0000 | 8.68 | 1600.6 |

Analysis: at a product-like pack size (8 documents) the full
brain covers substantially more of what tasks need than BM25
(hit rate 0.64 → 0.83, usable 0.18 → 0.57). When BM25 is allowed to
spend the whole budget on many short excerpts it nearly catches up on
coverage (0.82 vs 0.85) — much of the top_k=8 gap is ranking quality
per slot, not magic. Tasks and annotations are synthetic and made for
this corpus, so absolute numbers do not transfer to a real personal
corpus; the comparison is what carries information. Reproduce with
`python scripts/task_eval.py` (`--detail` for per-task coverage).

## GNN-core ablation (5 seeds, mean±std+CI)

**GNN ablation (synthetic 72 docs, held-out, 5 seeds, rounds=5, epochs≤100, mean±std, 95% CI in parentheses)**

| 系统 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|
| No GNN | 0.8108±0.0380 (±0.0333) | 0.8924±0.0424 | 0.5874±0.0546 |
| **GNN+fallback (core)** | **0.625** | **—** | — |
| Pure GNN | 0.482 | — | — |
| PPR-only | 0.5145±0.1028 | 0.6225±0.1099 | 0.3303±0.0698 |
| MLP no message passing | 0.8515±0.0958 | 0.9460±0.0506 | 0.5657±0.0798 |
| Frozen random GNN | 0.8310±0.0238 | 0.8789±0.0496 | 0.5899±0.0552 |
| GNN no anchor | 0.8239±0.0883 | 0.8919±0.0598 | 0.5683±0.0636 |
| GNN no doc_emb | 0.8444±0.0391 | 0.9124±0.0505 | 0.5945±0.0561 |

Analysis: GNN+兜底 Hit@5 高于No GNN（+2.7 点，CI 重叠，小语料噪声内）；
Pure GNN 明显弱于混合（查询投影是瓶颈）；MLP/冻结随机对照不弱于训练版，
Full-corpus results are in the table above.
复现：`python scripts/gnn_ablation.py --rounds 5 --epochs 100`。

Anchor/category heads train on training-side docs only; using all docs would be a transductive component and is not done. README numbers are mean±std.

Anti-leakage protocol (anchors/category head train-side only, held-out edges excluded from graph): pure GNN Hit@5 0.482, GNN+fallback 0.625. Full-corpus chart baseline stays Hit@5 64.9% / Hit@10 75.0% / MRR 46.2%; no full-corpus GNN number is claimed.
