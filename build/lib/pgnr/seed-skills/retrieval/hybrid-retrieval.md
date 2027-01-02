# Hybrid Retrieval 混合检索

Fuse lexical BM25, dense vectors and graph propagation after rank normalisation. Learn fusion weights on validation queries, allow negative weights to suppress interference, and always print baselines beside the hybrid. Seed recall is usually the bottleneck: expand seeds through shared entities and pseudo-relevance feedback before blaming propagation. Related: graph-propagation, evaluation-discipline, seed-recall.
