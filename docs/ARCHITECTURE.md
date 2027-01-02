# Architecture

Current implementation, as of version 0.7.0. The trainable GNN
(`src/pgnr/gnn.py`) is the core engine; PPR/APPNP are retained as
initialisation/control features, BM25/vector as seed recall and
cold-start fallback. Where this document and the code disagree, the
code wins and this document is the bug.

## Pipeline

```
Markdown corpus (consented sources; seed skills isolated by trust tier)
  └─ documents (label = first folder) ── paragraph chunks
  └─ word TF-IDF (≤40k) + char TF-IDF (≤20k) ── truncated SVD (≤128d)
  └─ BM25 statistics (k1=1.5, b=0.75)
  └─ entities (df-filtered, IDF-ranked terms), tools (optional list),
     categories, persons (@mentions / capitalised names, cap 200)
  └─ AML motif features per node (4 dims, see below)
  └─ heterogeneous graph (6 node types, 10 typed relations)
        │
Query ─ BM25/vector seed recall (fallback + seed alignment)
      ─ GNN CORE: 3-layer relation-gated message passing (hidden 128,
        teleport 0.3 anti-over-smoothing, normalised relation gates,
        query-conditioned relation attention, focal link loss +
        category + feedback/anchor multi-task heads)
      ─ GNN doc embeddings = primary ranking signal (weight forced
        highest, see "Learned reranker"); entity/person GNN neighbours
        expand the query (`gnn_expand`); skill routing matches the task
        embedding to skill documents in GNN space
      ─ PPR/APPNP retained as control features (`ppr2`, `appnp2`)
      ─ feedback (`learn`) fine-tunes the GNN encoder directly
        (25 steps, L2-anchored, rollback-gated), plus affinity and
        reranking-weight updates
```

If the corpus has no graph fact pairs, the GNN does not start
(`GraphRetriever.gnn is None`) and ranking falls back to the non-GNN
features. Nothing pretends to have trained.

## Graph schema

Node types: `document`, `chunk`, `entity`, `tool`, `category`,
`person`. Skills are document nodes (identified by label/source), not a
separate node type. Node budget defaults to 35,000; entities fill
whatever budget remains after documents, chunks, tools and categories,
ranked by `df · idf` with document frequency filtered to
`[2, max(80, 0.25·N)]` so entities are neither hapax noise nor
stop-word hubs. Person nodes (names in ≥2 documents, cap 200) are
appended after the budget calculation, so the budget is soft by up to
the person cap.

Relations (`RELATION_ORDER` in `pipeline.py`; edges written both ways):

| relation | meaning | derivation |
|---|---|---|
| `doc-chunk` | containment | chunking |
| `chunk-adjacent` | local context continuity | document order |
| `doc-entity` / `chunk-entity` | shared terminology | entity term occurrence (alias merges folded in) |
| `doc-tool` | shared tool/concept mention | optional tool list |
| `doc-category` | same folder | label |
| `doc-doc-fact` | explicit cross-reference | document text mentions another's file stem (stem ≥5 chars, generic stems excluded) |
| `doc-doc-similar` | inferred similarity | embedding cosine top-3 per doc and > 0.5, blockwise; held-out judged pairs removed so they cannot re-enter disguised as similarity |
| `doc-doc-temporal` | same-day chain | same mtime day, group ≤10, only when the corpus spans ≥3 distinct days (a one-day copy must not become a clique) |
| `doc-person` | document mentions a person | @mentions + capitalised English names |

Adjacency for propagation is symmetrised (`A ← max(A, Aᵀ)`), optionally
hub-penalised (destination columns scaled by `degree^-0.5` before
renormalisation, default on), then row-normalised (`Â = D⁻¹A`).

Relation-weight presets for the propagation features live in
`RELATION_PRESETS` (fact edges strongest, category weakest); the search
perturbs them log-normally around the incumbent.

## Node features and AML motif features

Text embedding: word TF-IDF + char TF-IDF → truncated SVD to
`embedding_dim=128` (capped by corpus size), L2-normalised; optional
`sentence-transformers` backend behind the same protocol. Documents and
chunks use their text embedding; entities average containing
documents/chunks; tools/categories/persons start at zero.

Motif features (4 dims, scaled 0.5, appended to the embedding;
`motif_features` / `gnn_node_features` in `pipeline.py`):

1. log-degree: `log1p(degree)` normalised by the max (fan-in = fan-out;
   edges are symmetrised).
2. Document-only copy of (1); 0 for non-document nodes.
3. Relation diversity: distinct relation types touching the node / 10.
4. Triangle closure on the document fact graph: neighbours of a
   document that interconnect, capped at 1.

Query text has no graph structure; its motif columns are zero-padded
(`_gnn_query_input`).

## The trainable GNN core (`src/pgnr/gnn.py`)

Pure NumPy, hand-written backpropagation, Adam. Defaults
(`GNNConfig`, wired from `SearchConfig.gnn_*`):

| parameter | value |
|---|---|
| layers / hidden_dim | 3 / 128 |
| epochs (cap) | 300; >1,000 docs → 160; >2,000 docs → 100 |
| lr | 0.01, cosine decay to 0.1× |
| weight decay | 1e-4, matrices + `doc_emb` only |
| teleport | 0.3 |
| negatives per positive | 5 |
| focal_gamma | 1.0 |
| anchor_weight / category_weight / feedback_weight | 1.0 / 0.3 / 1.0 |
| val_fraction / patience | 0.2 of training pairs / 60 epochs |
| edge cap per relation | 0 (unlimited); >1,000 docs → 250,000; >2,000 → 150,000 (deterministic sampling) |
| excluded from message passing | `doc-doc-fact` |

Forward:

```
H0 = X @ W_in (+ doc_emb on document rows; doc_emb trainable)
M  = Σ_r gate_r · (A_r @ H)          # A_r row-normalised per relation
H' = teleport·H0 + (1−teleport)·tanh(M @ W_layer)     ×3 layers
z  = L2-normalised document rows
link score = exp(log_scale)·cos(z_a, z_b) + bias
```

**Normalised relation gates**: `gate = n_active · softmax(raw_gates)`
over active relations. Gates sum to the active-relation count and
compete for a fixed budget; no relation can explode and drown the rest,
and learned values are interpretable (`relation_gates()`, persisted in
`model.json`). This replaced an earlier per-relation `softplus` gate;
older evaluation numbers were produced under the old gate/architecture
and are labelled as such in `docs/EVALUATION.md`.

**Query-conditioned relation attention**: per-relation document
embeddings (only one relation active, rescaled to the full gate budget)
are blended by `α = softmax(q @ W_att + b_att)`; the `gnn` score is
`0.5·full + 0.5·Σ α_r·single-relation`. `W_att/b_att` are trained after
the main fit by `fit_attention` (200 steps, lr 0.05, relation
embeddings frozen, training-side anchors vs random negatives). In the
main loss their gradient is zero by construction.

**Query alignment**: the query projection is pulled toward the weighted
centroid of its top-5 BM25/vector seed documents' GNN embeddings
(`q + 0.5·centroid`, renormalised). Evaluation masks the query document
out of its own seeds.

**Multi-task heads** (shared encoder):

1. Link prediction with focal loss (γ=1.0; exact derivative including
   the focal weight's own derivative).
2. Category prediction (cross-entropy, weight 0.3, training-side
   documents only — `anchor_indices`).
3. Anchor/feedback head: query projection vs own document (anchor,
   weight 1.0) and used-vs-rejected documents (feedback, weight 1.0),
   score `scale·cos + Σ(q⊙z)·W_fb + b_fb + bias`.

**Anti-leak rules**: `doc-doc-fact` excluded from message passing;
held-out judged pairs are never positives and are excluded from
negative sampling (`forbidden_pairs`); anchor/category heads train on
training-side documents only. Similar edges also have held-out pairs
removed at graph construction.

**Optimisation**: full-batch Adam (β 0.9/0.999, ε 1e-8), cosine LR,
early stopping on validation link AUC (checked every 10 epochs,
patience 60 epochs, best parameters restored). History records epoch,
loss, lr, mean document cosine (over-smoothing monitor), val AUC.

**Feedback fine-tuning** (`finetune_feedback`): 25 Adam steps at
lr 0.005 on the feedback loss only, gradient L2-anchored to the
pre-feedback parameters (coefficient 0.01), attention parameters frozen,
rollback to the anchor parameters if final loss > initial loss.
`PersonalBrain.learn` calls it and refreshes cached embeddings.

**Inductive encoding**: `encode_new_document` projects unseen text and
returns GNN-space neighbours without retraining. `encode_nodes` exposes
all node embeddings (entity/person expansion, skill routing).

## Propagation control features

**Personalised PageRank.** Seeds are top-k documents from a seed source
(`gnn`, `bm25x`, `fusedx`, `qexp`, `bm25`, `fused`, `chunk_max`),
weighted by score and time-decay factor. With teleport α and 2–3 hops:

```
p₀ = seed distribution
p  = α·p₀ + Σ_h (1−α)^h · (p₀ Â^h)      (truncated)
```

**APPNP-style embedding propagation.** Two layers with teleport back to
raw node embeddings; score is cosine of query to propagated document
rows. Mean pairwise cosine is logged per round; the original long run
stayed in the 0.30–0.51 band.

These are control/initialisation signals. The GNN embedding is the
primary ranking signal; removing PPR/APPNP changes the feature set, not
the core.

## Seed recall expansion

Error analysis on the original corpus found seed recall was the
bottleneck: of missed queries, only a minority had a relevant document
in the seed top-20. Expansions:

- **Entity diffusion** (`bm25x`, `fusedx`): top-20 seeds weighted by
  rank score, multiplied through the common-entity matrix, blended
  50/50 with the original ranking.
- **Pseudo-relevance feedback** (`qexp`): query embedding pulled toward
  the centroid of its BM25 top-10 (Rocchio β=0.5).
- **GNN expansion** (`gnn_expand`): query similarity to entity/person
  node embeddings, propagated to their documents.
- `rr20`: fused score masked to its top-20, rewarding documents already
  near the top before propagation.

## Learned reranker

Features: `vector`, `chunk_max`, `bm25`, `entity`, `common_entity`,
`same_cat`, `fused`, `qexp`, `rr20`, `ppr2`, `appnp2`, plus `gnn` and
`gnn_expand` when the GNN trained. `fused` is GNN-led when available
(0.55·gnn + 0.15·bm25 + 0.15·vector + 0.15·chunk_max), else the mean of
bm25/chunk_max/vector. All features are rank-normalised per query
(positive scores only; non-positive stays exactly 0), then multiplied
by a per-document time-decay factor (half-life 180 days from the newest
mtime; unknown mtime never decays) so the combined score inherits
exactly one decay factor.

Weights are fitted by coordinate ascent over a grid including negative
values, maximising 4-fold cross-validated `Hit@5 + 0.3·MRR` on
validation queries, with a small L1-style penalty. **Constructive
constraint, stated openly**: with `gnn_dominant=True` (default) the
`gnn` weight is then forced to at least runner-up + 0.5 and at least
2.5. The GNN being the highest-weighted feature is a design decision,
not a learned outcome.

## Configuration search

Each round samples a configuration (relation preset or log-normal
perturbation of incumbent relation weights, PPR α, seed top-k up to 140,
seed source, APPNP α, hops) in one of three modes: local (55%),
ensemble of 2–3 PPR members averaged in rank space (25%), global
exploration (20%). Selection is by validation score only; test metrics
and baselines are computed once after the winner is frozen. The search
is deterministic given `--seed`; every round is appended to
`history.jsonl`. `rounds <= 0` returns default weights (gnn 5.0,
bm25/chunk_max/common_entity 1.0, rest 0.3) without searching.

## Complexity and limits

- Dense document×document score matrices: memory `O(N²)` floats per
  feature. Comfortable to ~5k documents, workable to ~20k with RAM
  headroom. Beyond that, replace dense matrices with top-k candidate
  generation (ANN index + inverted index) and propagate only over
  candidate subgraphs. Similar-edge construction is already blockwise
  and never materialises the full matrix.
- GNN aggregation is segment-sum (`np.add.reduceat`) over sorted edge
  lists, not `np.add.at` per edge; full-batch training cost scales with
  edges × hidden² per layer. Large corpora get epoch/edge caps (above).
- BM25 scoring is a Python loop over documents per query term; fine for
  personal corpora, replace with an inverted index for large ones.
  Tokenisation is cached by content hash in the state directory.
- Entity extraction is term-based, not NER. Person extraction covers
  @mentions and capitalised English names only; Chinese names are not
  extracted. Both are drop-in upgrade points.
- Fact edges require explicit cross-references by file stem. Without
  them the GNN does not train and held-out evaluation needs another
  relevance source (judged queries, click logs, citation links).

See `docs/aml-to-personal-brain.md` for the AML→personal-brain primitive
mapping and `docs/EVALUATION.md` for the evaluation protocol.
