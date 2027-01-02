# Graph Propagation 图传播

Personalised PageRank from seed nodes plus APPNP teleport propagation: H = alpha*X + (1-alpha)*A_norm*H. Teleport is the over-smoothing guard; monitor mean pairwise cosine and back off when it drifts toward 1. Typed relations carry different evidence, so search relation weights instead of using one untyped graph. Related: hybrid-retrieval, aml-graph-thinking, seed-recall.
