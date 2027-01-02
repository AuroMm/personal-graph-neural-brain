# Performance: ingestion cost, retrieval latency, memory

Measured, not estimated — except the 10k row, which is an explicit
extrapolation with its formula shown. If a number here ever disagrees with
your machine, trust your machine and open an Issue with the corpus shape.

## How this was measured

- **Corpus**: synthetic Markdown, deterministic seed. 10 topic folders,
  ~2,960 characters per document (title, heading, 6 paragraphs), each
  document cross-referencing two same-topic neighbours by file stem, so
  fact edges exist. 100 docs ≈ 0.30M chars; 1,000 docs ≈ 2.96M chars.
  Real notes vary; longer documents cost more, mostly in tokenisation.
- **Ingestion** = cold `PersonalBrain(sources, state_dir)` construction:
  load + sanitise + dedupe + TF-IDF/SVD embeddings + graph build + cache
  write to the state directory. It excludes interpreter/library import and
  excludes `train()` weight search (see below).
- **Retrieval** = `brain.rank(query, top_k=8)`, 50 queries (10 distinct,
  each warmed once), median reported.
- **Machine**: shared 4-vCPU VM (AMD EPYC), Python 3.12, CPU only. The VM
  was under heavy parallel load during measurement (load average 4–11), so
  wall-clock times were inflated several-fold and are **not** reported as
  representative. Times below are **single-thread CPU time**
  (`OMP_NUM_THREADS=1` etc., `time.process_time()`), which is stable under
  contention; on an idle core, wall-clock ≈ CPU time plus small I/O.
  The 100-doc tier was run twice: ingestion 1.45–1.63 s CPU, rank median
  10.9–14.9 ms CPU — the table uses the mean.
- **Memory** = peak RSS of the process (`ru_maxrss`), including the
  ~123 MB interpreter + NumPy/SciPy/scikit-learn baseline.

## Results

| Documents | Status | Ingestion (cold, CPU) | Rank latency (median, CPU) | Peak RSS | Graph | State dir |
|---|---|---|---|---|---|---|
| 100 | ✅ measured | ~1.5 s | ~13 ms | ~158 MB | 1,104 nodes / 20,568 edges | 6.5 MB |
| 1,000 | ✅ measured | ~19 s | ~67 ms | ~373 MB | 10,104 nodes / 209,070 edges | 68 MB |
| 10,000 | ⚠️ extrapolated, see formula | ~240 s (≈4 min) | ~0.35 s | ~3–4 GB | ~101k nodes / ~2.1M edges | ~0.7 GB |

Warm restart (cached retriever, unchanged sources) is effectively free at
these sizes: measured 0.01–0.19 s wall even under load, at both tiers.
Day-to-day use pays ingestion once, then rank latency per task.

## The 10k extrapolation, honestly

Two measured points give a power law `T(N) = T(1000) · (N/1000)^e`:

- Ingestion: ratio 19.4/1.54 ≈ 12.6 per 10× documents → `e ≈ 1.10` →
  `19.4 · 10^1.10 ≈ 244 s` CPU at 10k.
- Rank: ratio 66.7/12.9 ≈ 5.2 per 10× → `e ≈ 0.71` →
  `66.7 · 10^0.71 ≈ 345 ms` CPU at 10k.
- Nodes/edges/state size scale ~linearly in this corpus shape
  (~10 nodes and ~209 edges per document; state dir ~68 KB/document).

Why these are lower bounds, not promises:

1. **Dense document×document matrices.** The retriever keeps 6 dense
   `N×N` float32 feature matrices plus a duplicate common-entity matrix
   and a boolean relevance matrix. At 1k that is ~29 MB — invisible. At
   10k it is `7 · 10,000² · 4 B ≈ 2.8 GB` (+100 MB boolean), which is why
   the 10k memory figure is 3–4 GB rather than the ~1.9 GB a naive
   power-law fit of the measured deltas (35 MB → 250 MB) would give.
   `docs/ARCHITECTURE.md` already states the consequence: comfortable to
   ~5k documents, workable to ~20k with RAM headroom, beyond that replace
   dense matrices with top-k candidate generation.
2. **BM25 is a Python loop** over documents per query term, so part of
   rank latency is strictly linear in N; at 10k the linear component
   alone would put rank closer to ~0.7 s if it dominated.
3. **Ingestion has quadratic components** (doc–doc similarity, dedupe)
   that are still small at 1k; if they dominate at 10k, ingestion moves
   from ~4 min toward tens of minutes. Measure before committing a
   10k corpus: ingest a 1k slice of *your* documents first and scale
   with the formulas above.

## Not measured here

- `train()` / `pgnr onboard --rounds 60` weight search: cost grows with
  rounds × validation queries and is not in the table. Ingestion above is
  graph construction only.
- Multi-threaded wall-clock on an idle machine (BLAS threading should
  help ingestion; rank is mostly sparse/Python work).
- Corpora with much longer documents (ingestion truncates each document
  at 20,000 characters) or heavy cross-referencing.

## Try it on your own corpus

```bash
pip install "git+https://github.com/AuroMm/personal-graph-neural-brain.git"
pgnr discover --deep   # read-only inventory first; nothing ingested without --yes
```

No-install trial (requires [uv](https://docs.astral.sh/uv/)):

```bash
uvx --from git+https://github.com/AuroMm/personal-graph-neural-brain.git pgnr discover --deep
```

## GNN on/off at 2,000 documents (measured 2027-01-02)

Synthetic 2,000 docs / 4,040 nodes / 14,427 edges, shared VM under
parallel load (wall-clock inflated): GNN off fit 44.8s RSS 332MB;
GNN on (160 epochs at measurement time) fit 315.5s RSS 674MB.
Auto-scaling now caps epochs at 80 (>1k docs) / 50 (>2k docs) with
per-relation edge sampling, roughly halving the GNN-on figure.
