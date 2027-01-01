# Architecture

## Pipeline

```
Markdown corpus
  └─ documents (label = first folder) ── paragraph chunks
  └─ word TF-IDF + char TF-IDF ── truncated SVD ── embeddings
  └─ BM25 statistics
  └─ entities (df-filtered, IDF-ranked terms), tools (optional list), categories
  └─ heterogeneous graph (typed edges, relation weights)
        │
Query ─ seed recall (BM25 / vector / chunk-max, rank-fused)
      ─ seed expansion (entity diffusion, PRF/Rocchio)
      ─ propagation (PPR from seeds; APPNP teleport propagation of embeddings)
      ─ feature set (rank-normalised) ─ learned linear reranker ─ ranked docs
```

## Graph schema

Node types: `document`, `chunk`, `entity`, `tool`, `category`.
Node budget defaults to 35,000; entities fill whatever budget remains after
documents, chunks, tools and categories, ranked by `df · idf` with document
frequency filtered to `[2, max(80, 0.25·N)]` so entities are neither hapax
noise nor stop-word hubs.

Relation types and their evidence meaning:

| relation | meaning | typical searched weight |
|---|---|---|
| doc–chunk | containment | 0.5–2 |
| chunk–adjacent | local context continuity | 0.2–1 |
| doc–entity / chunk–entity | shared terminology | 0.3–1.5 |
| doc–tool | shared tool/concept mention | 0.5–3 |
| doc–category | same folder | 0–0.5 (often suppressed) |
| doc–doc-fact | explicit cross-reference by file stem | 1–5 (strongest) |

Adjacency is symmetrised (`A ← max(A, Aᵀ)`) and row-normalised
(`Â = D⁻¹A`), so propagation is a random walk with relation-weighted steps.

## Propagation

**Personalised PageRank.** Seeds are the top-k documents from a seed source
(BM25, fused rank, chunk-max, or an expanded variant). With teleport α and
2–3 hops:

```
p₀ = seed distribution
p  = Σ_h (1−α)^h · (p₀ Â^h)      (truncated, α-weighted)
```

**APPNP-style embedding propagation.** Two layers with teleport back to the
raw embeddings, the standard over-smoothing guard:

```
H₀ = X
H ← α·X + (1−α)·ÂH        (×2)
score = cos(query, H_doc)
```

Mean pairwise cosine of document embeddings is logged every round; values
drifting toward 1 mean representations are collapsing and α or hop count
must change. In the original long run it stayed in the 0.30–0.51 band.

## Seed recall expansion

Error analysis on the original corpus found the bottleneck was seed recall:
of the missed queries, only a minority had a relevant document inside the
seed top-20, so no propagation setting could recover them. Two expansions:

- **Entity diffusion** (`bm25x`, `fusedx`): top-20 seeds weighted by rank
  score, multiplied through the IDF-weighted common-entity matrix, blended
  50/50 with the original ranking.
- **Pseudo-relevance feedback** (`qexp`): query embedding pulled toward the
  centroid of its BM25 top-10 documents (Rocchio, β=0.5).

A `rr20` feature (fused score masked to its top-20) lets the reranker reward
documents that were already near the top before propagation.

## Learned reranker

Features: `vector`, `chunk_max`, `bm25`, `entity`, `common_entity`,
`same_cat`, `fused`, `qexp`, `rr20`, `ppr2`, `appnp2` — all rank-normalised
per query so scales are comparable. Weights are fitted by coordinate ascent
over a grid that includes negative values, maximising a 4-fold
cross-validated `Hit@5 + 0.3·MRR` on validation queries, with a small
L1-style penalty to prefer simpler weight vectors on metric plateaus.

## Configuration search

Each round samples a configuration (relation preset or log-normal
perturbation of incumbent relation weights, PPR α, seed top-k up to 140,
seed source, APPNP α, hops) in one of three modes: local (55%), ensemble of
2–3 PPR members averaged in rank space (25%), global exploration (20%).
Selection is by validation score only. The search is deterministic given
`--seed`; every round is appended to `history.jsonl`.

## Complexity and limits

- Dense document×document score matrices: memory `O(N²)` floats per feature.
  Comfortable to ~5k documents, workable to ~20k with RAM headroom. Beyond
  that, replace dense matrices with top-k candidate generation (ANN index +
  inverted index) and propagate only over candidate subgraphs.
- BM25 scoring is a Python loop over documents per query term; fine for
  personal corpora, replace with an inverted index for large ones.
- Entity extraction is term-based, not NER. It works because personal notes
  repeat their own vocabulary; a domain NER model is a drop-in upgrade.
- Fact edges require explicit cross-references by file stem. Corpora without
  them can still use the graph, but held-out evaluation needs another
  relevance source (judged queries, click logs, citation links).

## Extending to a trainable GNN

When labelled relevance data exists (query → relevant documents), replace or
augment the propagation core with a trained model, keeping the graph schema,
features and evaluation protocol unchanged:

1. **GCN / GraphSAGE / GAT** over the same heterogeneous graph (e.g. PyTorch
   Geometric `HeteroData`), initialised from the SVD embeddings, trained with
   a contrastive or BPR loss on (query document, relevant, negative) triples.
2. **Relation attention** instead of searched scalar relation weights.
3. **Distillation**: train the GNN to reproduce the searched hybrid's
   rankings, then fine-tune on judged data.

Keep the held-out fact-edge protocol for any comparison; a trained model
evaluated on links it saw during training proves nothing.
