"""Trainable relation-aware GNN layer: gradients, training, pipeline switch."""

import numpy as np

from pgnr import GraphRetriever, SearchConfig
from pgnr.corpus import Document
from pgnr.gnn import GNNConfig, RelationGNN

RELATIONS = ["doc-chunk", "doc-entity", "doc-doc-fact"]


def _tiny_encoder(anchor_weight=0.0, seed=3):
    rng = np.random.RandomState(0)
    n_nodes, n_docs, d_in = 14, 6, 8
    features = rng.randn(n_nodes, d_in) * 0.5
    src, dst, typ = [], [], []
    edges = [(0, 6, 0), (1, 7, 0), (2, 8, 0), (3, 9, 0), (4, 10, 0),
             (5, 11, 0), (0, 12, 1), (1, 12, 1), (2, 13, 1), (3, 13, 1),
             (6, 7, 2), (0, 1, 2), (2, 3, 2)]
    for a, b, r in edges:
        src += [a, b]
        dst += [b, a]
        typ += [r, r]
    config = GNNConfig(hidden_dim=5, layers=2, anchor_weight=anchor_weight,
                       weight_decay=1e-3, seed=seed)
    encoder = RelationGNN(features, np.array(src), np.array(dst),
                          np.array(typ), RELATIONS, n_docs, config)
    return encoder, rng


def test_gradients_match_finite_differences():
    for anchor_weight in (0.0, 0.7):
        encoder, rng = _tiny_encoder(anchor_weight=anchor_weight)
        positives = np.array([(0, 1), (2, 3), (0, 2)])
        negatives = np.array([(0, 4), (1, 5), (3, 5), (4, 5)])
        query_features = rng.randn(6, 8) * 0.5
        anchor_negatives = np.array([3, 4, 5, 0, 1, 2])
        kwargs = dict(query_features=query_features, negatives=negatives,
                      anchor_negatives=anchor_negatives)
        _, grads = encoder.loss_and_grads(positives, set(), rng, **kwargs)
        eps = 1e-6
        for name, param in encoder.params.items():
            numeric = np.zeros_like(param)
            for idx in np.ndindex(param.shape):
                old = param[idx]
                param[idx] = old + eps
                loss_plus, _ = encoder.loss_and_grads(
                    positives, set(), rng, **kwargs)
                param[idx] = old - eps
                loss_minus, _ = encoder.loss_and_grads(
                    positives, set(), rng, **kwargs)
                param[idx] = old
                numeric[idx] = (loss_plus - loss_minus) / (2 * eps)
            assert np.max(np.abs(numeric - grads[name])) < 1e-6, name


def test_fact_relation_excluded_from_message_passing():
    encoder, _ = _tiny_encoder()
    gates = encoder.relation_gates()
    assert "doc-doc-fact" not in gates
    assert set(gates) == {"doc-chunk", "doc-entity"}


def test_negative_sampling_respects_forbidden_pairs():
    encoder, rng = _tiny_encoder()
    forbidden = {(0, 1), (2, 3), (0, 2), (1, 4)}
    negatives = encoder._sample_negatives(
        np.array([(0, 1), (2, 3)]), forbidden, rng)
    assert len(negatives) > 0
    for a, b in negatives:
        assert a != b
        assert (min(a, b), max(a, b)) not in forbidden


def _clustered_encoder(seed=11):
    """Two topic clusters sharing entity nodes; links live inside clusters."""
    rng = np.random.RandomState(5)
    n_docs, d_in = 20, 16
    centres = rng.randn(2, d_in)
    doc_features = np.vstack([
        centres[0] + rng.randn(10, d_in) * 0.4,
        centres[1] + rng.randn(10, d_in) * 0.4])
    entity_features = centres + rng.randn(2, d_in) * 0.2
    features = np.vstack([doc_features, entity_features])
    src, dst, typ = [], [], []
    for i in range(n_docs):
        entity = n_docs + (0 if i < 10 else 1)
        src += [i, entity]
        dst += [entity, i]
        typ += [1, 1]
    config = GNNConfig(hidden_dim=16, layers=2, epochs=200, lr=0.02,
                       seed=seed)
    return RelationGNN(features, np.array(src), np.array(dst),
                       np.array(typ), RELATIONS, n_docs, config)


def test_training_learns_cluster_links():
    encoder = _clustered_encoder()
    rng = np.random.RandomState(7)
    train_pairs = []
    for base in (0, 10):
        for _ in range(25):
            a, b = rng.randint(base, base + 10, size=2)
            if a != b:
                train_pairs.append((int(a), int(b)))
    history = encoder.fit(train_pairs)
    assert history[0]["loss"] > history[-1]["loss"]
    # Held-out-style check: fresh within-cluster pairs score above
    # cross-cluster pairs.
    z = encoder.encode_docs()
    within, across = [], []
    for _ in range(50):
        a, b = rng.randint(0, 10, size=2)
        within.append(float(z[a] @ z[b]))
        a, b = rng.randint(0, 10), rng.randint(10, 20)
        across.append(float(z[a] @ z[b]))
    assert np.mean(within) > np.mean(across) + 0.2
    assert np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5)


def test_training_is_deterministic_per_seed():
    pairs = [(i, i + 1) for i in range(0, 18, 2)]
    first, second = _clustered_encoder(), _clustered_encoder()
    first.fit(pairs)
    second.fit(pairs)
    assert np.allclose(first.encode_docs(), second.encode_docs())


def _synthetic_documents():
    docs = []
    topics = [("alpha", "graph propagation retrieval ranking"),
              ("beta", "options hedging portfolio risk")]
    for t, (name, words) in enumerate(topics):
        for i in range(6):
            stem = f"{name}-note-{i}"
            nxt = f"{name}-note-{(i + 1) % 6}"
            text = (f"# {name.title()} Note {i}\n\n{words} discussion "
                    f"number {i} with detail about {words}.\n\n"
                    f"Related note: {nxt}\n")
            docs.append(Document(f"{name}/{stem}.md", name,
                                 f"{name.title()} Note {i}",
                                 (f"{name.title()} Note {i}",), text))
    return docs


def test_pipeline_gnn_switch_adds_feature():
    documents = _synthetic_documents()
    off = GraphRetriever(documents, SearchConfig(rounds=0, gnn_enabled=False))
    assert off.gnn is None
    features_off, _ = off.build_features(
        off.base_scores, off.query_emb,
        {"preset": 2, "seed_src": "fusedx"}, mask_self=True)
    assert "gnn" not in features_off

    on = GraphRetriever(documents, SearchConfig(
        rounds=2, gnn_enabled=True, gnn_epochs=60, gnn_hidden_dim=16))
    assert on.gnn is not None
    assert on.gnn_doc_emb.shape == (on.nd, 16)
    # Held-out judged pairs were never GNN training positives.
    assert not (set(on.graph_fact_pairs) & set(on.held_out_fact_pairs))
    result = on.search(log=lambda *a: None)
    assert result["model"]["gnn"]["enabled"] is True
    assert "doc-doc-fact" not in result["model"]["gnn"]["relation_gates"]
    hits = on.query("graph propagation retrieval", result["model"], top_k=3)
    assert len(hits) == 3
