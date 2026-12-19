import numpy as np
import pytest

from sim_v4 import te as te_mod


def _driven_pair(T=5000, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.binomial(1, 0.5, T)
    y = np.zeros(T, dtype=np.int64)
    flip = rng.binomial(1, noise, T)
    y[1:] = x[:-1] ^ flip[1:]
    return x, y


def _random_system(N=6, T=3000, base=2, seed=1):
    """Random discrete series with some lagged dependencies."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, base, size=(N, T))
    X[1, 1:] = np.where(rng.random(T - 1) < 0.7, X[0, :-1], X[1, 1:])
    X[2, 1:] = np.where(rng.random(T - 1) < 0.5, X[1, :-1], X[2, 1:])
    X[3, 2:] = np.where(rng.random(T - 2) < 0.4, X[3, :-2], X[3, 2:])
    return X


def test_direction_source_to_target():
    x, y = _driven_pair()
    te = te_mod.te_matrix(np.vstack([x, y]))
    assert te[0, 1] > 0.4          # T_{x -> y}: row = source, column = target
    assert te[1, 0] < 0.01         # T_{y -> x}
    assert te[0, 0] == 0 and te[1, 1] == 0


@pytest.mark.parametrize("base,k", [(2, 1), (2, 2), (4, 1), (3, 2)])
def test_matrix_matches_pyinform(base, k):
    pyinform = pytest.importorskip("pyinform")
    X = _random_system(base=base)
    te = te_mod.te_matrix(X, k=k, base=base)
    for i in range(X.shape[0]):
        for j in range(X.shape[0]):
            if i != j:
                ref = pyinform.transfer_entropy(X[i], X[j], k)
                assert te[i, j] == pytest.approx(ref, abs=1e-10)


def test_single_pair_matches_matrix():
    X = _random_system()
    te = te_mod.te_matrix(X, k=2)
    for i, j in [(0, 1), (1, 2), (3, 0), (2, 1)]:
        assert te_mod.transfer_entropy(X[i], X[j], k=2) == pytest.approx(te[i, j], abs=1e-10)


def test_conditional_matches_pyinform():
    pyinform = pytest.importorskip("pyinform")
    X = _random_system()
    for (i, j, c) in [(0, 2, 1), (1, 2, 0), (4, 1, 0)]:
        ours = te_mod.transfer_entropy(X[i], X[j], conditions=X[c], k=1)
        ref = pyinform.transfer_entropy(X[i], X[j], 1, condition=X[c])
        assert ours == pytest.approx(ref, abs=1e-10)


@pytest.mark.parametrize("k,conds", [(1, ()), (1, (1,)), (2, (0, 3)), (1, (0, 1, 4))])
def test_cte_all_sources_matches_single(k, conds):
    X = _random_system()
    target = 2
    vec = te_mod.cte_all_sources(X, target, list(conds), k=k)
    for i in range(X.shape[0]):
        if i == target or i in conds:
            continue
        cond = X[list(conds)] if conds else None
        ref = te_mod.transfer_entropy(X[i], X[target], conditions=cond, k=k)
        assert vec[i] == pytest.approx(ref, abs=1e-10)


def test_xor_is_synergistic():
    rng = np.random.default_rng(3)
    T = 20000
    x1, x2 = rng.binomial(1, 0.5, T), rng.binomial(1, 0.5, T)
    y = np.zeros(T, dtype=np.int64)
    y[1:] = x1[:-1] ^ x2[:-1]
    assert te_mod.transfer_entropy(x1, y) < 0.005
    assert te_mod.transfer_entropy(x2, y) < 0.005
    assert te_mod.transfer_entropy(x1, y, conditions=x2) > 0.98
    assert te_mod.transfer_entropy(np.vstack([x1, x2]), y) > 0.98


def test_zscore_threshold_excludes_diagonal():
    te = np.array([[0.0, 0.1, 0.5], [0.2, 0.0, 0.1], [0.1, 0.3, 0.0]])
    off = np.array([0.1, 0.5, 0.2, 0.1, 0.1, 0.3])
    expected = off.mean() + 1.0 * off.std()
    assert te_mod.zscore_threshold_value(te, 1.0) == pytest.approx(expected)
    legacy = te.ravel().mean() + te.ravel().std()
    assert te_mod.zscore_threshold_value(te, 1.0, include_diagonal=True) == pytest.approx(legacy)
    kept = te_mod.threshold_zscore(te, 1.0)
    assert (kept > 0).sum() == np.sum(off >= expected)


def test_topk():
    te = np.array([[9.0, 0.1, 0.5], [0.2, 9.0, 0.4], [0.1, 0.3, 9.0]])
    kept = te_mod.threshold_topk(te, 2)
    assert set(zip(*np.nonzero(kept))) == {(0, 2), (1, 2)}


def test_benjamini_hochberg():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.6])
    np.testing.assert_array_equal(te_mod.benjamini_hochberg(p, 0.05), [True, True, False, False, False])


def test_surrogate_significance():
    x, y = _driven_pair(T=3000, noise=0.2)
    z = np.random.default_rng(7).binomial(1, 0.5, 3000)
    X = np.vstack([x, y, z])
    p = te_mod.surrogate_pvalues(X, n_surrogates=299, rng=np.random.default_rng(1))
    assert p[0, 1] == pytest.approx(1 / 300)
    assert p[2, 1] > 0.05 and p[1, 0] > 0.05
    kept = te_mod.threshold_significance(te_mod.te_matrix(X), p, 0.05)
    assert set(zip(*np.nonzero(kept))) == {(0, 1)}


def test_analytic_pvalues_calibrated_under_null():
    # independent series: about 5% of pairwise TE values should have p < 0.05
    X = np.random.default_rng(21).binomial(1, 0.3, size=(40, 3000))
    te = te_mod.te_matrix(X)
    off = ~np.eye(40, dtype=bool)
    p = te_mod.analytic_pvalue(te[off], dof=2, n_obs=2999)  # (2-1)^2 * 2 history states
    assert 0.03 < np.mean(p < 0.05) < 0.07
    _, dof, n_obs = te_mod.cte_all_sources(X, 0, [1, 2], return_dof=True)
    assert dof == 8 and n_obs == 2999


@pytest.mark.parametrize("test", ["analytic", "permutation"])
def test_multivariate_prunes_transitive_edge(test):
    rng = np.random.default_rng(11)
    T = 4000
    X = rng.binomial(1, 0.5, size=(4, T))
    X[1, 1:] = np.where(rng.random(T - 1) < 0.9, X[0, :-1], X[1, 1:])
    X[2, 1:] = np.where(rng.random(T - 1) < 0.9, X[1, :-1], X[2, 1:])
    # X[0] -> X[2] at lag 2 only; X[3] independent
    net, selected = te_mod.multivariate_te_network(X, n_perm=50, rng=np.random.default_rng(2),
                                                   test=test)
    assert selected[1] == [0]
    assert selected[2] == [1]
    assert selected[0] == [] and selected[3] == []
    assert net[0, 1] > 0 and net[0, 2] == 0
