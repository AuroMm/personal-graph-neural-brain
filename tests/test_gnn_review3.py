"""Regression tests for the round-3 GNN review fixes (gnn.py only)."""

import numpy as np
import pytest

from pgnr.gnn import GNNConfig, RelationGNN

RELATIONS = ["doc-chunk", "doc-entity", "doc-category", "doc-doc-fact"]


def _encoder(n_docs=8, d_in=6, hidden=5, labels=None, relations=RELATIONS,
             **cfg_kw):
    rng = np.random.RandomState(0)
    n_nodes = n_docs + 4
    features = rng.randn(n_nodes, d_in) * 0.5
    src, dst, typ = [], [], []
    edges = [(i, n_docs + (i % 4), 0) for i in range(n_docs)]
    edges += [(i, n_docs + (i // 4), 1) for i in range(n_docs)]
    if "doc-category" in relations:
        edges += [(i, n_docs + (i % 2), 2) for i in range(n_docs)]
    fact = relations.index("doc-doc-fact")
    edges += [(0, 1, fact), (2, 3, fact)]
    for a, b, r in edges:
        if r >= len(relations):
            continue
        src += [a, b]
        dst += [b, a]
        typ += [r, r]
    cfg_kw.setdefault("epochs", 30)
    cfg = GNNConfig(hidden_dim=hidden, layers=2, seed=3, **cfg_kw)
    return RelationGNN(features, np.array(src), np.array(dst), np.array(typ),
                       relations, n_docs, cfg, doc_labels=labels)


def test_anchor_on_by_default():
    assert GNNConfig().anchor_weight > 0


def test_config_validation():
    for kw in (dict(layers=-1), dict(hidden_dim=0), dict(teleport=1.5),
               dict(neg_per_pos=0), dict(focal_gamma=-1.0), dict(lr=0.0),
               dict(val_fraction=1.0), dict(lr_schedule="bogus")):
        with pytest.raises(ValueError):
            GNNConfig(**kw)
    with pytest.raises(TypeError):
        GNNConfig(exclude_relations="doc-doc-fact")  # bare string leaks


def test_exclude_relations_unknown_raises():
    with pytest.raises(ValueError):
        _encoder(exclude_relations=("doc-doc-factx",))


def test_graph_and_label_validation():
    rng = np.random.RandomState(0)
    feats = rng.randn(6, 4)
    with pytest.raises(ValueError):  # n_docs > n_nodes
        RelationGNN(feats, np.array([]), np.array([]), np.array([]),
                    RELATIONS, 7, GNNConfig(hidden_dim=3))
    with pytest.raises(ValueError):  # edge endpoint out of range
        RelationGNN(feats, np.array([0]), np.array([6]), np.array([0]),
                    RELATIONS, 4, GNNConfig(hidden_dim=3))
    with pytest.raises(ValueError):  # label length mismatch
        _encoder(labels=np.array([0, 1, 0]))
    with pytest.raises(ValueError):  # label below -1
        _encoder(labels=np.array([0, 1, -2, 0, 1, 0, 1, 0]))


def test_pair_and_index_validation():
    enc = _encoder()
    rng = np.random.RandomState(1)
    with pytest.raises(ValueError):  # negative id must not wrap
        enc.loss_and_grads(np.array([(-1, 2)]), set(), rng)
    with pytest.raises(ValueError):
        enc.fit([(0, 99)])
    with pytest.raises(ValueError):
        enc.finetune_feedback(np.zeros(enc.d_in), [0], [0])
    with pytest.raises(ValueError):
        enc.finetune_feedback(np.zeros(enc.d_in), [-1], [])


def test_query_features_shape_contract():
    enc = _encoder()
    rng = np.random.RandomState(1)
    with pytest.raises(ValueError):  # rows must be indexed by doc id
        enc.loss_and_grads(np.array([(0, 1)]), set(), rng,
                           query_features=np.zeros((3, enc.d_in)))
    with pytest.raises(ValueError):
        enc.fit_attention(np.zeros((3, enc.d_in)), np.array([0, 1]))
    # Full (n_docs, d_in) works in fit_attention with subset anchors.
    out = enc.fit_attention(np.random.RandomState(2).randn(8, enc.d_in),
                            np.array([0, 1, 2]), steps=5)
    assert out["trained"]


def test_negative_sampling_vectorised_contract():
    enc = _encoder()
    rng = np.random.RandomState(4)
    forbidden = {(0, 1), (2, 3)}
    negs = enc._sample_negatives(np.array([(0, 1), (2, 3)]), forbidden, rng)
    assert len(negs) == 2 * enc.config.neg_per_pos  # never silently fewer
    for a, b in negs:
        assert a != b and (min(a, b), max(a, b)) not in forbidden
    # Forbidden covering every pair raises instead of returning empty.
    all_pairs = {(i, j) for i in range(8) for j in range(i + 1, 8)}
    with pytest.raises(RuntimeError):
        enc._sample_negatives(np.array([(0, 1)]), all_pairs, rng)
    # Anchor negatives never equal the owner.
    owners = np.arange(8)
    kept, anchor_negs = enc._sample_anchor_negatives(owners, forbidden, rng)
    assert np.all(kept != anchor_negs)


def test_auc_rank_sum_matches_brute_force_with_ties():
    rng = np.random.RandomState(5)
    pos = rng.randint(0, 4, size=50).astype(float)
    neg = rng.randint(0, 4, size=70).astype(float)
    brute = (np.sum(pos[:, None] > neg[None, :])
             + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (50 * 70)
    assert RelationGNN._auc(pos, neg) == pytest.approx(brute)


def test_category_head_needs_anchor_indices_and_excludes_category_edges():
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    enc = _encoder(labels=labels)
    # doc-category excluded from message passing while head is on.
    assert "doc-category" not in enc.relation_gates()
    rng = np.random.RandomState(1)
    pos = np.array([(0, 2), (1, 3)])
    negs = np.array([(0, 1), (2, 3)])
    loss_no_anchor, grads = enc.loss_and_grads(
        pos, set(), rng, negatives=negs)  # no anchor_indices: no cat loss
    assert np.all(grads["W_cat"] == 0)
    loss_anchor, grads2 = enc.loss_and_grads(
        pos, set(), rng, negatives=negs,
        anchor_indices=np.array([0, 1, 2, 3]))
    assert loss_anchor != loss_no_anchor
    assert np.any(grads2["W_cat"] != 0)
    # -1 labels are masked, not indexed into the last class.
    enc2 = _encoder(labels=np.array([0, 1, -1, -1, 0, 1, 0, 1]))
    loss, _ = enc2.loss_and_grads(
        pos, set(), rng, negatives=negs,
        anchor_indices=np.arange(8))
    assert np.isfinite(loss)


def test_category_gradient_finite_difference():
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    enc = _encoder(labels=labels, anchor_weight=0.7)
    rng = np.random.RandomState(1)
    kwargs = dict(negatives=np.array([(0, 4), (1, 5), (2, 6)]),
                  query_features=np.random.RandomState(2).randn(8, enc.d_in),
                  anchor_negatives=np.array([4, 5, 6, 7]),
                  anchor_indices=np.array([0, 1, 2, 3]))
    pos = np.array([(0, 2), (1, 3)])
    _, grads = enc.loss_and_grads(pos, set(), rng, **kwargs)
    eps = 1e-6
    for name in ("W_cat", "W_in", "gates", "doc_emb", "W_0"):
        param = enc.params[name]
        numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            old = param[idx]
            param[idx] = old + eps
            lp, _ = enc.loss_and_grads(pos, set(), rng, **kwargs)
            param[idx] = old - eps
            lm, _ = enc.loss_and_grads(pos, set(), rng, **kwargs)
            param[idx] = old
            numeric[idx] = (lp - lm) / (2 * eps)
        assert np.max(np.abs(numeric - grads[name])) < 1e-6, name


def test_focal_gamma_zero_is_plain_bce_gradient():
    enc = _encoder(focal_gamma=0.0, anchor_weight=0.0, category_weight=0.0)
    rng = np.random.RandomState(1)
    pos = np.array([(0, 2)])
    negs = np.array([(0, 1), (2, 3)])
    _, grads = enc.loss_and_grads(pos, set(), rng, negatives=negs)
    eps = 1e-6
    param = enc.params["bias"]
    old = param[0]
    param[0] = old + eps
    lp, _ = enc.loss_and_grads(pos, set(), rng, negatives=negs)
    param[0] = old - eps
    lm, _ = enc.loss_and_grads(pos, set(), rng, negatives=negs)
    param[0] = old
    assert abs((lp - lm) / (2 * eps) - grads["bias"][0]) < 1e-6


def test_zero_vector_safety():
    enc = _encoder(use_doc_emb=False, anchor_weight=0.0, category_weight=0.0)
    enc.X[:] = 0.0
    enc.params["W_in"][:] = 0.0
    z = enc.encode_docs()
    assert np.all(z == 0) and np.all(np.isfinite(z))
    q = enc.encode_query(np.zeros((2, enc.d_in)))
    assert np.all(q == 0)
    rng = np.random.RandomState(1)
    loss, grads = enc.loss_and_grads(
        np.array([(0, 1)]), set(), rng,
        negatives=np.array([(0, 2), (1, 3)]),
        feedback_query=np.zeros(enc.d_in), feedback_pos=[0],
        feedback_neg=[1])
    assert np.isfinite(loss)
    for name, grad in grads.items():
        assert np.all(np.isfinite(grad)), name
        assert np.max(np.abs(grad)) < 1e6, name  # no dz/1e-12 explosion


def test_edge_sampling_symmetric_and_init_independent():
    relations = ["doc-entity", "doc-doc-fact"]
    plain = _encoder(relations=relations, max_edges_per_relation=0)
    capped = _encoder(relations=relations, max_edges_per_relation=4)
    # Same seed: cap must not change parameter initialisation.
    assert np.allclose(plain.params["W_in"], capped.params["W_in"])
    edges = capped._rel_edges[0]
    pairs = {(int(a), int(b)) for a, b in zip(edges["src"], edges["dst"])}
    for a, b in pairs:
        assert (b, a) in pairs  # undirected symmetry preserved


def test_frozen_docs_get_no_gradient():
    enc = _encoder()
    enc.freeze_docs([0, 1])
    assert list(enc.frozen_doc_ids) == [0, 1]
    rng = np.random.RandomState(1)
    _, grads = enc.loss_and_grads(
        np.array([(0, 2), (1, 3), (4, 6)]), set(), rng,
        negatives=np.array([(0, 4), (1, 5), (2, 3)]),
        anchor_indices=np.array([0, 1, 2, 3]))
    assert np.all(grads["doc_emb"][[0, 1]] == 0)
    before = enc.params["doc_emb"].copy()
    enc.fit([(0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5)],
            query_features=np.random.RandomState(2).randn(8, enc.d_in),
            anchor_indices=np.arange(8))
    assert np.allclose(enc.params["doc_emb"][[0, 1]], before[[0, 1]])


def test_val_fraction_zero_keeps_all_pairs_and_fixed_negatives():
    enc = _encoder(val_fraction=0.0)
    history = enc.fit([(0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5)])
    assert all(r["val_link_auc"] is None for r in history)
    assert enc._val_pairs_fixed is None
    enc2 = _encoder(val_fraction=0.34)
    enc2.fit([(0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6),
              (3, 7)])
    assert enc2._val_pairs_fixed is not None
    assert enc2._val_negatives_fixed is not None
    assert "restored_epoch" in enc2.history[-1]


def test_finetune_freezes_heads_and_rolls_back_cleanly():
    enc = _encoder()
    enc.fit([(0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6),
             (3, 7)],
            query_features=np.random.RandomState(2).randn(8, enc.d_in),
            anchor_indices=np.arange(8))
    frozen = {k: enc.params[k].copy()
              for k in ("log_scale", "bias", "W_fb", "b_fb", "W_cat",
                        "W_att", "b_att", "gates", "W_0", "W_1")}
    doc_before = enc.params["doc_emb"].copy()
    q = np.random.RandomState(3).randn(enc.d_in)
    result = enc.finetune_feedback(q, used=[0], rejected=[1])
    for name, before in frozen.items():
        assert np.array_equal(enc.params[name], before), name
    # Only involved doc_emb rows may move.
    moved = np.flatnonzero(
        np.any(enc.params["doc_emb"] != doc_before, axis=1))
    assert set(moved.tolist()) <= {0, 1}
    assert result["loss_after"] <= result["loss_before"] + 1e-9
    if result["rolled_back"]:
        assert result["loss_after"] == result["loss_before"]


def test_finetune_diverging_lr_rolls_back_to_identical_params():
    enc = _encoder()
    before = {k: v.copy() for k, v in enc.params.items()}
    q = np.random.RandomState(3).randn(enc.d_in)
    result = enc.finetune_feedback(q, used=[0], rejected=[1],
                                   steps=25, lr=20.0)
    assert result["rolled_back"]
    assert result["loss_after"] == result["loss_before"]
    for name, param in enc.params.items():
        assert np.array_equal(param, before[name]), name


def test_score_query_docs_matches_feedback_objective():
    enc = _encoder()
    enc.params["W_fb"][:] = np.linspace(-0.5, 0.5, enc.config.hidden_dim)
    enc.params["b_fb"][:] = 0.25
    q = np.random.RandomState(3).randn(enc.d_in)
    scores = enc.score_query_docs(q, [0, 1])
    # Manual canonical formula.
    qn = enc.encode_query(q[None, :])[0].astype(np.float64)
    z = enc.encode_docs().astype(np.float64)
    scale = float(np.exp(enc.params["log_scale"][0]))
    manual = (scale * (z[[0, 1]] @ qn)
              + (z[[0, 1]] * qn) @ enc.params["W_fb"]
              + enc.params["b_fb"][0] + enc.params["bias"][0])
    assert np.allclose(scores, manual, atol=1e-5)
    # Feedback loss is exactly the BCE of those scores.
    loss = enc._feedback_loss(q, np.array([0]), np.array([1]))
    expected = 0.5 * (np.logaddexp(0, -scores[0])
                      + np.logaddexp(0, scores[1]))
    assert loss == pytest.approx(enc.config.feedback_weight * expected)


def test_log_scale_clipped_after_fit():
    enc = _encoder(epochs=50, lr=0.5)
    enc.params["log_scale"][:] = 100.0
    enc.fit([(0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5)])
    assert enc.params["log_scale"][0] <= 3.0 + 1e-9


def test_attention_negatives_never_owner_and_rollback_field():
    enc = _encoder()
    out = enc.fit_attention(np.random.RandomState(2).randn(8, enc.d_in),
                            np.arange(8), steps=20)
    assert out["trained"] and "rolled_back" in out
    assert out["loss"] <= out["loss_before"] + 1e-9


def test_anchor_infonce_and_query_adapter():
    assert GNNConfig().anchor_mode == "infonce"
    assert GNNConfig().query_adapter is False
    for kw in (dict(anchor_mode="bogus"), dict(anchor_temperature=0.0),
               dict(doc_emb_scale=-1.0)):
        with pytest.raises(ValueError):
            GNNConfig(**kw)
    # Adapter starts at identity: encode_query unchanged until trained.
    enc = _encoder(query_adapter=True)
    q = np.random.RandomState(3).randn(2, enc.d_in)
    plain = _encoder(query_adapter=False)
    plain.params["W_in"] = enc.params["W_in"].copy()
    assert np.allclose(enc.encode_query(q), plain.encode_query(q))
    # InfoNCE anchor gradient flows into W_q.
    rng = np.random.RandomState(1)
    _, grads = enc.loss_and_grads(
        np.array([(0, 2)]), set(), rng,
        negatives=np.array([(0, 1), (2, 3)]),
        query_features=np.random.RandomState(2).randn(8, enc.d_in),
        anchor_indices=np.arange(8))
    assert np.any(grads["W_q"] != 0)


def test_anchor_default_excludes_frozen_docs():
    # No anchor_indices: frozen (judged) docs must not anchor their own
    # query even if the caller forgot the argument.
    enc = _encoder()
    enc.freeze_docs([6, 7])
    qf = np.random.RandomState(4).randn(8, enc.d_in)
    _, grads = enc.loss_and_grads(
        np.array([(0, 2)]), set(), np.random.RandomState(1),
        negatives=np.array([(0, 1), (2, 3)]), query_features=qf)
    assert np.all(grads["doc_emb"][6:] == 0)
    # All docs frozen -> anchor term vanishes, loss still finite.
    enc.freeze_docs(range(8))
    loss, _ = enc.loss_and_grads(
        np.array([(0, 2)]), set(), np.random.RandomState(1),
        negatives=np.array([(0, 1), (2, 3)]), query_features=qf)
    assert np.isfinite(loss)


def test_infonce_chunked_matches_unchunked_gradient():
    # Force tiny chunks via many owners is impractical here; instead
    # verify the analytic W_q gradient against finite differences,
    # which exercises the chunked InfoNCE path end to end.
    enc = _encoder(hidden=4, query_adapter=True)
    qf = np.random.RandomState(5).randn(8, enc.d_in)
    kw = dict(negatives=np.array([(0, 1), (2, 3)]), query_features=qf,
              anchor_indices=np.arange(8))

    def loss_only():
        return enc.loss_and_grads(np.array([(0, 2)]), set(),
                                  np.random.RandomState(1), **kw)[0]

    _, grads = enc.loss_and_grads(np.array([(0, 2)]), set(),
                                  np.random.RandomState(1), **kw)
    eps = 1e-6
    for i, j in [(0, 1), (2, 3)]:
        orig = enc.params["W_q"][i, j]
        enc.params["W_q"][i, j] = orig + eps
        plus = loss_only()
        enc.params["W_q"][i, j] = orig - eps
        minus = loss_only()
        enc.params["W_q"][i, j] = orig
        assert (plus - minus) / (2 * eps) == pytest.approx(
            grads["W_q"][i, j], abs=1e-5)


def test_finetune_never_moves_frozen_doc_emb():
    enc = _encoder()
    enc.freeze_docs([0])
    before = enc.params["doc_emb"][0].copy()
    enc.finetune_feedback(np.random.RandomState(6).randn(enc.d_in),
                          used=[0], rejected=[1], steps=10, lr=0.05)
    assert np.array_equal(enc.params["doc_emb"][0], before)
