# PGNR run report

- Protocol: **heldout** (half the fact links held out of the graph; weights learned on validation queries, final numbers on untouched test queries)
- Rounds run: 30  Seed: 20270101
- Graph: {'documents': 72, 'chunks': 146, 'entities': 317, 'tools': 0, 'categories': 7, 'nodes': 542, 'edges': 2912, 'persons': 0, 'temporal_pairs': 0, 'fact_pairs_total': 170, 'fact_pairs_in_graph': 85, 'fact_pairs_held_out': 85, 'similar_pairs_inferred': 0, 'token_cache': {'hits': 0, 'misses': 0}, 'label_counts': {'ai': 15, 'computer-science': 19, 'data': 9, 'finance': 15, 'management': 5, 'media': 4, 'security': 5}}

## Test metrics (held-out fact-edge retrieval)

| system | Hit@5 | Hit@10 | P@5 | MRR | queries |
|---|---|---|---|---|---|
| baseline: vector | 0.7241 | 0.7931 | 0.2759 | 0.5081 | 29 |
| baseline: bm25 | 0.4483 | 0.4828 | 0.1172 | 0.2822 | 29 |
| baseline: chunk_max | 0.8276 | 0.8276 | 0.2828 | 0.6063 | 29 |
| baseline: common_entity | 0.5517 | 0.7241 | 0.131 | 0.2523 | 29 |
| **PGNR hybrid** | **0.7586** | **0.8621** | **0.2552** | **0.5454** | 29 |

## Winning configuration

```json
{
  "spec": {
    "preset": 1,
    "ppr_alpha": 0.322,
    "topk": 70,
    "seed_src": "qexp",
    "appnp_alpha": 0.7,
    "hops": 2
  },
  "weights": {
    "vector": -0.2,
    "chunk_max": 10.0,
    "bm25": 0.2,
    "entity": 0.2,
    "common_entity": 2.0,
    "same_cat": 2.5,
    "fused": 0,
    "qexp": 0.5,
    "rr20": -0.2,
    "ppr2": 0.1,
    "appnp2": 0
  }
}
```
