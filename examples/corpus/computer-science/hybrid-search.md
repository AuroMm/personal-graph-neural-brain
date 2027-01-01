# Hybrid Search

## Overview

Hybrid search fuses lexical BM25, dense vectors and graph propagation, usually after rank normalisation so incomparable score scales do not dominate. Fusion weights should be learned on validation queries, not guessed.

## Related notes

- Related note: graph-retrieval
- Related note: reranking-models
- Related note: bm25-ranking
