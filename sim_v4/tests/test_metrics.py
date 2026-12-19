import numpy as np
import pytest

from sim_v4 import baselines, metrics, simulation


def test_katz_out_edges_matches_networkx_on_reversed_graph():
    nx = pytest.importorskip("networkx")
    g, _ = simulation.generate_dag(np.random.default_rng(0), 30, 0.8, 2)
    ours = metrics.katz_scores(g, 0.1, 1.0, "out")
    G = nx.DiGraph()
    G.add_nodes_from(range(30))
    for i, j in zip(*np.nonzero(g)):
        G.add_edge(int(i), int(j), weight=float(g[i, j]))
    ref = nx.katz_centrality_numpy(G.reverse(), alpha=0.1, beta=1.0, weight="weight")
    np.testing.assert_allclose(ours, [ref[i] for i in range(30)], rtol=1e-10)
    # the in-edge variant matches networkx on the original graph
    ref_in = nx.katz_centrality_numpy(G, alpha=0.1, beta=1.0, weight="weight")
    np.testing.assert_allclose(metrics.katz_scores(g, 0.1, 1.0, "in"),
                               [ref_in[i] for i in range(30)], rtol=1e-10)


def test_katz_out_edges_leaves_share_minimum():
    # with out-edge Katz, nodes without children all score beta (before normalization)
    g, _ = simulation.generate_dag(np.random.default_rng(1), 50, 0.9, 3)
    x = metrics.katz_scores(g)
    leaves = ~(g > 0).any(axis=1)
    np.testing.assert_allclose(x[leaves], x.min())
    assert np.all(x[~leaves] > x.min())
    ranking = metrics.extract_rankings(g)
    assert ranking[0][0] == pytest.approx(x.max())


def test_katz_divergence_detected():
    A = np.array([[0, 20.0], [20.0, 0]])
    with pytest.raises(ValueError):
        metrics.katz_scores(A, alpha=0.1)


def test_rank_correlation_constant_is_nan():
    assert np.isnan(metrics.rank_correlation(np.ones(5), np.arange(5)))
    assert metrics.rank_correlation(np.arange(5), np.arange(5)) == pytest.approx(1.0)


def test_edge_confusion():
    gt = np.zeros((4, 4))
    gt[0, 1] = gt[1, 2] = gt[2, 3] = 1
    pred = np.zeros((4, 4))
    pred[0, 1] = pred[1, 2] = pred[0, 3] = 1
    r = metrics.edge_confusion(gt, pred)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)
    empty = metrics.edge_confusion(gt, np.zeros((4, 4)))
    assert empty["f1"] == 0.0 and np.isnan(empty["precision"])


def test_auroc_auprc():
    gt = np.zeros((3, 3))
    gt[0, 1] = gt[1, 2] = 1
    scores = gt * 2 + 0.1
    np.fill_diagonal(scores, 99)  # diagonal must be ignored
    assert metrics.auroc_auprc(scores, gt) == (pytest.approx(1.0), pytest.approx(1.0))
    auroc, _ = metrics.auroc_auprc(-scores, gt)
    assert auroc == pytest.approx(0.0)


def test_fp_taxonomy_hand_built():
    n = 7
    g = np.zeros((n, n))
    for i, j in [(0, 1), (1, 2), (0, 3), (3, 4), (5, 6)]:
        g[i, j] = 0.5
    triads = (np.array([6]), np.array([[2, 4]]))
    s = metrics.GroundTruthStructure.build(g, triads)
    expected = {(2, 6): "triad_direct", (1, 0): "reverse", (0, 2): "transitive",
                (1, 6): "triad_mediated", (2, 0): "reverse_transitive", (1, 3): "sibling",
                (5, 2): "other"}
    pred = np.zeros((n, n))
    pred[0, 1] = 1  # a true positive
    for i, j in expected:
        pred[i, j] = 1
    assert {(i, j): c for i, j, c in metrics.false_positive_edges(s, pred)} == expected
    tax = metrics.fp_taxonomy(s, pred)
    assert all(tax[f"fp_{c}"] == 1 for c in metrics.FP_CATEGORIES)
    assert tax["triad_pairs_not_gt"] == 2 and tax["triad_pairs_detected"] == 1
    assert tax["triad_detection_rate"] == pytest.approx(0.5)


def test_triad_diagnostics_on_synthetic_xor():
    rng = np.random.default_rng(5)
    T, n = 8000, 6
    X = rng.binomial(1, 0.5, size=(n, T))
    X[0, 1:] = X[1, :-1] ^ X[2, :-1]  # target 0, contributors 1, 2
    from sim_v4.te import te_matrix
    te = te_matrix(X)
    triads = (np.array([0]), np.array([[1, 2]]))
    s = metrics.GroundTruthStructure.build(np.zeros((n, n)), triads)
    rows = metrics.triad_diagnostics(X, te, triads, s)
    r = rows[0]
    assert r["te_c0"] < 0.01 and r["te_c1"] < 0.01
    assert r["cte_c0_given_c1"] > 0.95 and r["synergy_minus_redundancy"] > 0.95
    assert 0.0 <= r["pct_c0"] <= 1.0
    summ = metrics.summarize_triads(rows)
    assert summ["triad_mean_te_joint"] > 0.95


def test_activity_diagnostics():
    series = np.ones((4, 100), dtype=np.int64)
    series[3] = 0
    w = np.zeros((4, 4))
    w[0, 1] = 0.5
    w[0, 2] = 0.3
    w[1, 2] = 0.2
    d = metrics.activity_diagnostics(series, w, in_degree=2, Qmax=0.5)
    assert d["frac_nodes_saturated"] == pytest.approx(0.75)
    assert d["frac_nodes_silent"] == pytest.approx(0.25)
    assert d["R_theory"] == pytest.approx(0.51)
    assert d["R_realized"] == pytest.approx((0.5 + 0.5) / 2)


def test_baselines():
    rng = np.random.default_rng(0)
    T = 5000
    X = rng.binomial(1, 0.5, size=(3, T))
    X[1, 1:] = X[0, :-1]
    C = baselines.lagged_correlation_matrix(X)
    assert C[0, 1] > 0.99 and abs(C[1, 0]) < 0.05 and C[0, 0] == 0
    const = np.vstack([X[:2], np.ones(T)])
    assert np.all(np.isfinite(baselines.lagged_correlation_matrix(const)))
    np.testing.assert_array_equal(baselines.message_volume_scores([[1, 2], [0, 0]]), [3, 0])
    assert sorted(baselines.random_scores(4, rng)) == [0, 1, 2, 3]
