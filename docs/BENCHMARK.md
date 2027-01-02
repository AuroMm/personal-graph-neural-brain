# Public benchmark check: LoCoMo + LongMemEval (evidence retrieval)

Recorded run: 2027-01-02, `scripts/bench_longmemeval.py` with default
arguments, seed `20270101`, Python 3.12.3, numpy 2.6.0, scipy 1.18.1,
scikit-learn 1.10.0, CPU only, shared VM under parallel load
(LoCoMo 154 s + LongMemEval 124 s wall; treat timings as upper bounds).

## Headline, stated plainly

**PGNR's default weights do not transfer to dialogue evidence retrieval.**
On both datasets the pipeline's own BM25 feature beats the full
default-weight system by a wide margin, and weights tuned on a validation
half of the questions only recover to roughly BM25 level on the held-out
test half — they do not beat it. Anyone quoting this project on public
memory benchmarks should quote that, not the internal-corpus numbers in
`docs/EVALUATION.md`.

This measures **evidence retrieval only** (Hit@5 / Hit@10 / MRR@10 against
each dataset's own evidence annotations). No answerer or judge model was
run, so nothing here is comparable to published LoCoMo / LongMemEval QA
accuracy.

## Data actually obtained

No local copies existed. Both files were downloaded fresh (total
~18 MB, under this check's 200 MB cap) and SHA-256 verified against the
pinned hashes in the script:

| dataset | file | size | SHA-256 (prefix) | source |
|---|---|---|---|---|
| LoCoMo | `locomo10.json` | 2,805,274 B | `79fa87e9…` | `snap-research/locomo`, `data/locomo10.json` |
| LongMemEval | `longmemeval_oracle.json` | 15,388,478 B | `821a2034…` | HF `xiaowu0162/longmemeval-cleaned` |

LongMemEval's realistic splits could **not** be run under the cap:
LongMemEval-S is 277,383,467 B (~277 MB) and LongMemEval-M ~2.7 GB.
The oracle split pairs each question only with its evidence sessions
(verified in the downloaded file: `answer_session_ids` ==
`haystack_session_ids` for all 500 items), so native retrieval on it is
trivial and meaningless. The LongMemEval numbers below therefore use a
labelled substitute protocol (pooled oracle sessions) that is **easier**
than LongMemEval-S and must not be presented as an official result.
Running the official protocol needs the S download plus an answerer and
judge; the script's download cap refuses it on purpose.

## Protocol

One `GraphRetriever` per corpus, pipeline defaults except
`time_decay_enabled=False` (benchmark evidence is as likely old as new).
Systems compared on identical queries/relevance: `bm25`, `vector`
(TF-IDF/SVD), `fused (no graph)` (bm25+chunk_max+vector), and
`pgnr default weights` (all features incl. PPR/APPNP propagation, the
pipeline's `rounds=0` weights: bm25/chunk_max/common_entity = 1.0, other
features 0.3). `pgnr tuned on validation` fits feature weights by
coordinate ascent (objective Hit@5 + 0.3·MRR, the pipeline's own) on a
seeded stratified validation half and is reported **only** on the
held-out test half, beside bm25/default on that same half.

Dialogue corpora contain no explicit cross-references, so there are no
fact edges (`fact_pairs_total = 0` in every corpus below) and the
trainable GNN encoder never activates — `GraphRetriever` only trains it
when fact pairs exist. The graph signal tested here is propagation over
chunk/entity/category/person/similarity edges. See "GNN variant tried"
for the one experiment that forced fact edges in.

### LoCoMo

Each of the 10 conversations is its own corpus (no cross-conversation
leakage): turn = document (5,882 turns, 272 sessions, graphs of
1,344–2,390 nodes), session = category label, session date in the text
and as `mtime`. Relevance = the QA `evidence` dialogue ids.
Category 5 (adversarial; correct behaviour is refusal, 446 questions)
and 9 questions without usable evidence are excluded, leaving 1,531
scored questions.

All scored questions, zero-shot weights:

| system | Hit@5 | Hit@10 | MRR@10 | queries |
|---|---|---|---|---|
| bm25 | **0.5225** | **0.6068** | **0.3982** | 1531 |
| vector (tfidf/svd) | 0.4853 | 0.5957 | 0.3521 | 1531 |
| fused (no graph) | 0.5082 | 0.5963 | 0.3642 | 1531 |
| pgnr default weights | 0.2234 | 0.3560 | 0.1507 | 1531 |

Held-out test half (weights learned on the validation half only):

| system | Hit@5 | Hit@10 | MRR@10 | queries |
|---|---|---|---|---|
| bm25 | **0.5245** | **0.6147** | **0.4024** | 776 |
| pgnr default weights | 0.2204 | 0.3531 | 0.1441 | 776 |
| pgnr tuned on validation | 0.5142 | 0.6095 | 0.3537 | 776 |

Tuned weights: `appnp2 5.0, bm25 5.0, chunk_max 2.0, common_entity -0.2,
entity -0.2, fused 5.0, ppr2 0.3, qexp -0.5, rr20 1.0, vector -0.5` —
tuning mostly re-weights toward lexical/fused signals and suppresses
entity/common-entity diffusion.

Per-category Hit@5 (all scored questions): multi-hop (281 q) bm25 0.3345
vs default 0.2242; temporal (320 q) 0.5938 vs 0.2437; open-domain
(89 q) 0.2697 vs 0.1573; single-hop (841 q) 0.5850 vs 0.2224. The
default-weight failure is uniform across categories, not one bad slice.

### LongMemEval oracle, pooled (substitute protocol, not official)

Seeded stratified sample of 200 of the 470 non-abstention questions
(30 `_abs` questions excluded; type mix preserved). Their 384 oracle
sessions are pooled into one corpus (session = document, text capped at
20,000 chars, year-month category label; graph 28,390 nodes /
425,960 edges). Each question must retrieve its answer sessions among
other questions' sessions. Distractors come from other users' histories,
so this is materially easier than LongMemEval-S, where distractors are
the same user's sessions. The per-turn `has_answer` flag was never read.

All sampled questions, zero-shot weights:

| system | Hit@5 | Hit@10 | MRR@10 | queries |
|---|---|---|---|---|
| bm25 | **0.8400** | **0.8900** | **0.7115** | 200 |
| vector (tfidf/svd) | 0.4900 | 0.5700 | 0.3398 | 200 |
| fused (no graph) | 0.6500 | 0.7500 | 0.4826 | 200 |
| pgnr default weights | 0.5000 | 0.6200 | 0.3336 | 200 |

Held-out test half:

| system | Hit@5 | Hit@10 | MRR@10 | queries |
|---|---|---|---|---|
| bm25 | **0.8431** | **0.8824** | **0.7201** | 102 |
| pgnr default weights | 0.4804 | 0.6176 | 0.3068 | 102 |
| pgnr tuned on validation | 0.7843 | 0.8431 | 0.5741 | 102 |

Tuned weights: `appnp2 -0.5, bm25 5.0, chunk_max -0.2,
common_entity 0.1, entity 2.0, fused 0.5, ppr2 0.5, qexp -0.2,
rr20 0.1, vector 0.5`.

## GNN variant tried (one conversation, not in the tables above)

`--link-adjacent` adds chronological next-turn wikilinks to LoCoMo turns
so fact edges exist (400 pairs on conv-26) and the GNN encoder trains.
On conv-26 (149 scored questions): default-weight Hit@5 improved from
0.1745 to 0.3356 but stayed well below BM25's 0.4899 on the same
questions, and fitting took ~153 s under load vs ~6–21 s without.
Adjacency link prediction is not evidence relevance; this is recorded as
a negative result, not a recommended configuration.

## Reading of the result

The default weights and propagation presets were shaped for a linked
personal knowledge base, where graph neighbours of a good hit are usually
relevant. In dialogue, session/category and entity hubs connect many
topically-adjacent but non-evidence turns, so propagation smears score
mass away from the exact evidence turn, and the 0.3-weight graph/entity
features collectively outvote BM25. Validation tuning fixes the balance
but, on these two datasets, the graph features add nothing over BM25
once re-weighted. That is a statement about this configuration on
dialogue retrieval, not about the held-out fact-edge task in
`docs/EVALUATION.md`, where the same machinery is measured on the job it
was built for.

## Reproduce

```bash
pip install -e .            # numpy / scipy / scikit-learn
python scripts/bench_longmemeval.py                 # both datasets
python scripts/bench_longmemeval.py --dataset locomo
python scripts/bench_longmemeval.py --dataset longmemeval --lme-limit 100
python scripts/bench_longmemeval.py --download-only
python scripts/bench_longmemeval.py --json-out /tmp/bench.json
```

Data is cached in `~/.cache/pgnr-bench` (override with `--data-dir`),
SHA-256 checked against pinned hashes, downloads capped at 200 MB, and
nothing is written into the repository. `--no-download` fails instead of
fetching; `--link-adjacent` runs the GNN variant above (slow);
`--no-tune` skips the validation-tuned system.

## Limitations

- Retrieval only; no answer generation or judging, so no QA-accuracy
  claim in either direction.
- LongMemEval numbers are the pooled-oracle substitute, not S/M.
- One seed; the tuned-vs-BM25 gaps (LoCoMo 0.5142 vs 0.5245 on 776
  questions; pooled LongMemEval 0.7843 vs 0.8431 on 102) are within or
  near split noise for the smaller set — rerun with other seeds before
  claiming a difference, per `docs/EVALUATION.md`.
- Turn-level LoCoMo scoring is strict: retrieving a neighbouring turn of
  the evidence counts as a miss.
