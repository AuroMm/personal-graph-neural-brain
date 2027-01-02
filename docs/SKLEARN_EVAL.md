# Dropping scikit-learn: feasibility evaluation

Status: **evaluation only — no code changed.** Measured 2027-01-02 on
Python 3.12 / linux x86_64 with numpy 2.6.0, scipy 1.18.1,
scikit-learn 1.10.0 (the versions pip resolves today for the declared
floors). A throwaway prototype of the replacement was run against
sklearn on a synthetic 300-document corpus (800 Latin terms + CJK
terms, 20–120 tokens/doc); numbers below are from that run.

## What sklearn is actually used for

Only `src/pgnr/pipeline.py` imports it, three symbols:

| Symbol | Use sites | Parameters that matter |
|---|---|---|
| `TfidfVectorizer` (word) | fit on pre-tokenised docs+chunks, `transform` for queries, `get_feature_names_out()`, `idf_` for entity candidate ranking | `max_features=40_000`, `ngram_range=(1,1)`, custom `tokenizer=_word_tokenizer`, `preprocessor=identity`, `lowercase=False`, `token_pattern=None`, `sublinear_tf=True`, `min_df=2` (1 if <8 docs) |
| `TfidfVectorizer` (char) | same fit/transform pair | `max_features=20_000`, `analyzer="char_wb"`, `ngram_range=(2,4)`, `sublinear_tf=True`, `min_df=2` (1 if <8 docs), default `lowercase=True` |
| `TruncatedSVD` | `fit_transform` on hstack(word, char), `transform` for queries | `n_components=min(embedding_dim=128, min(shape)-1)`, `random_state=7`, default `algorithm="randomized"`, `n_iter=5` |
| `normalize` | 9 call sites, dense and sparse (`doc_entity`, embeddings, query vectors) | default `norm="l2"`, `axis=1`; zero rows stay zero |

Nothing else in `src/`, `tests/` or `scripts/` touches sklearn
(one comment in `ingest_feedback.py` mentions it in a size estimate).
BM25 is already self-contained. So the removal surface is one file,
~4 call patterns, and the empty-vocabulary error handling
(`_is_empty_vocabulary_error`) that exists only to catch sklearn's
`ValueError` messages.

## Size win (measured)

Clean-venv install of the built wheel, `pip download` sizes and
installed `site-packages` sizes:

| Package | Wheel download | Installed | Needed after removal? |
|---|---|---|---|
| personal-graph-neural-retrieval 0.7.0 | 0.19 MB | — | yes |
| numpy 2.6.0 | 16 MB | 47 MB + 25 MB `.libs` | yes (core) |
| scipy 1.18.1 | 34 MB | 108 MB | yes (sparse graph ops + `svds` option) |
| **scikit-learn 1.10.0** | **9.2 MB** | **50 MB** | **no** |
| joblib + threadpoolctl + narwhals + cloudpickle (sklearn-only deps) | 0.85 MB | ~2 MB | no |

Dropping sklearn saves ≈ **10 MB download / ≈ 52 MB installed** and
4 transitive packages. It does **not** make the install light —
scipy+numpy are ~50 MB download / ~180 MB installed and stay. The
real wins are: one less compiled dependency to break on a new
Python (3.13/3.14 wheels), faster cold install in `uvx` trials, and
no sklearn version drift changing TF-IDF/SVD numerics under us.

## Self-rolled replacement: measured equivalence

Prototype (~90 lines: vocab/df counting, TF-IDF build, `char_wb`
ngrams, row L2 normalize, Halko randomized SVD) vs sklearn with
pipeline.py's exact parameters:

| Piece | Result |
|---|---|
| Word TF-IDF | Vocabulary identical (806 terms); `idf_` max diff **0.0**; matrix max diff **1.1e-16** (float64 rounding). Formula is just `idf = ln((1+n)/(1+df)) + 1` (smooth_idf), `tf' = 1 + ln(tf)` (sublinear), row L2. |
| Char TF-IDF | Vocabulary identical (2,702 terms); matrix max diff **1.4e-16** after column alignment. `char_wb` = whitespace split, pad each word with one space each side, all 2–4-grams, lowercase first. Note CJK runs have no spaces, so a whole CJK run is one "word" — same behaviour to replicate, not fix, in a drop-in swap. |
| `normalize` | Sparse and dense max diff ≤ 1.1e-16, zero rows preserved. ~10 lines with `scipy.sparse.diags`. |
| Randomized SVD (power=5, oversample=20, seed 7) | Relative reconstruction error **0.5084 vs sklearn 0.5099** (slightly better); top-3 singular values identical to 3 decimals; 1.7 s vs 3.2 s on this corpus. Top-5 neighbour overlap of the normalised embeddings only **0.73** — at dim 128 on 300 docs the tail dimensions are noise-dominated, so any reimplementation (or sklearn version bump) reshuffles tail neighbours. Embeddings are not bit-identical and retrieval metrics must be re-measured, not assumed. |
| `scipy.sparse.linalg.svds` alternative | Also worked (1.8 s, same head singular values), but ARPACK requires `k < min(shape)` strictly, can fail to converge on clustered spectra, and sign/order need fixing. The hand-rolled randomized SVD has no convergence failure mode and mirrors sklearn's own algorithm — preferred. |
| Speed | Pure-Python vocab counting is 2–4× slower than sklearn's Cython path on this corpus (word 0.08 s vs 0.02 s, char 0.79 s vs 0.24 s at 300 docs). At 2,000 docs that extrapolates to a few seconds of extra ingestion — acceptable next to graph build + training, but it is a real cost, and `max_features` pruning must keep the counting pass single-pass. |

## Risks / details a swap must handle

1. **`max_features` tie-breaking.** sklearn keeps top terms by total
   term frequency; ties at the 40k/20k cutoff break by its internal
   ordering. A self-rolled sort must pick a deterministic rule
   (e.g. `(-tf, term)`) and accept that the kept vocabulary can
   differ from sklearn's on ties. Only matters on corpora that hit
   the cap.
2. **Empty vocabulary.** Today `_is_empty_vocabulary_error` string-
   matches sklearn messages to zero the text signal. Self-rolled code
   checks `len(vocab) == 0` directly — simpler, and the string
   matching can be deleted.
3. **Query-side transform.** `_embed` calls `vec.transform(texts)`
   with raw strings; the word vectorizer re-tokenises via
   `_word_tokenizer`, the char one lowercases. The replacement needs
   the same two entry points (pre-tokenised lists for fit, raw text
   for queries) or `_embed` changes shape.
4. **`idf_` / feature names** are consumed for entity extraction
   (`df`, `idf`, vocab order). Keep them as plain arrays in sorted
   vocabulary order — prototype already produces identical values.
5. **Numeric drift in reported metrics.** TF-IDF is exact; SVD tail
   is not. Every published Hit@5/MRR number must be re-run after the
   swap and the docs updated in the same change, or the numbers
   silently stop describing the shipped code.
6. **Determinism.** Seed the randomized SVD (`default_rng(7)`) and
   fix sign convention (largest-|loading| entry positive, like
   sklearn's `svd_flip`) so repeated fits on the same corpus are
   stable across runs and platforms.
7. **`sentence-transformers` backend** also calls sklearn's
   `normalize`; the self-rolled one covers it unchanged.

## Recommendation

Feasible and low-risk as a focused change to `pipeline.py` only
(~120–150 lines replacing 3 imports), **provided** it lands with:
(a) an equivalence test (TF-IDF exact-match on a fixture corpus,
SVD reconstruction within tolerance), (b) a full eval re-run with
docs numbers updated, (c) `scikit-learn` removed from
`pyproject.toml` + `requirements.txt` in the same commit. Expected
payoff is install robustness and ~52 MB, not speed — ingestion gets
slightly slower. Not done in this change; this file is the
evaluation record.
