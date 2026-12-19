import importlib.util
import os

import numpy as np
import pytest

from sim_v4 import simulation as sim
from conftest import ROOT


def _load_v3():
    path = os.path.join(ROOT, "sim_v3", "social_media_data_sim_v3.py")
    spec = importlib.util.spec_from_file_location("v3", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:  # v3 imports seaborn, pyinform, ...
        pytest.skip(f"v3 dependencies unavailable: {exc}")
    return mod


@pytest.mark.parametrize("d", [1, 2, 3])
def test_graph_identical_to_v3(d):
    v3 = _load_v3()
    g3, p3 = v3.generate_tree_graph(np.random.default_rng(5), 100, 0.7, branching_factor=d)
    g4, p4 = sim.generate_dag(np.random.default_rng(5), 100, 0.7, in_degree=d)
    np.testing.assert_array_equal(g3, g4)
    assert list(p3) == p4


@pytest.mark.parametrize("d", [1, 2, 3])
def test_dag_properties(d):
    Q = 0.6
    g, path = sim.generate_dag(np.random.default_rng(1), 60, Q, in_degree=d)
    assert not np.tril(g).any(), "edges only go from lower to higher index (acyclic)"
    n_parents = (g > 0).sum(axis=0)
    assert n_parents[0] == 0
    assert all(n_parents[n] == min(n, d) for n in range(1, 60))
    on_path = np.zeros_like(g, dtype=bool)
    for a, b in zip(path[:-1], path[1:]):
        on_path[a, b] = True
        assert g[a, b] == 0.9
    w = g[(g > 0) & ~on_path]
    assert w.min() >= 0.01 and w.max() < Q
    assert path[0] == 0 and not (g[path[-1]] > 0).any()


def test_nested_triads_disjoint_and_nested():
    t, c = sim.generate_nested_triads(np.random.default_rng(3), 100, 30)
    nodes = np.concatenate([t, c.ravel()])
    assert len(set(nodes.tolist())) == 90
    t10, c10 = sim.select_triads((t, c), 10)
    np.testing.assert_array_equal(t10, t[:10])
    np.testing.assert_array_equal(c10, c[:10])
    with pytest.raises(ValueError):
        sim.generate_nested_triads(np.random.default_rng(0), 10, 4)


def test_v3_triad_generator_disjoint():
    t, c = sim.generate_triads(np.random.default_rng(0), 100, 20)
    assert len(set(t.tolist()) | set(c.ravel().tolist())) == 60


def test_no_edges_no_triads_returns_innovation():
    rng = np.random.default_rng(0)
    innov = sim.generate_innovation(rng, 5, 200, 0.3)
    out, hop = sim.simulate(np.zeros((5, 5)), innov, rng)
    np.testing.assert_array_equal(out, innov)
    assert not hop.any()


def test_propagation_cap_and_certain_edge():
    w = np.zeros((2, 2))
    w[0, 1] = 1.0
    innov = np.zeros((2, 3), dtype=np.int64)
    innov[0, 0] = 150
    out, _ = sim.simulate(w, innov, np.random.default_rng(0), cap=100)
    assert out[1, 1] == 100
    out, _ = sim.simulate(w, innov, np.random.default_rng(0), cap=1000)
    assert out[1, 1] == 150


def _triad_setup(c1_counts, c2_counts):
    T = len(c1_counts) + 1
    innov = np.zeros((3, T), dtype=np.int64)
    innov[1, :-1] = c1_counts
    innov[2, :-1] = c2_counts
    triads = (np.array([0]), np.array([[1, 2]]))
    return innov, triads


def test_geomean_semantics():
    c1 = [4, 10, 1, 1, 0, 2]
    c2 = [9, 0, 0, 1, 0, 8]
    innov, triads = _triad_setup(c1, c2)
    out, hop = sim.simulate(np.zeros((3, 3)), innov, np.random.default_rng(0), triads,
                            "geomean", strength=1.0)
    # floor(sqrt(max(c1,.1) * max(c2,.1))): 6, floor(sqrt(1.0))=1, floor(sqrt(.1))=0, 1, 0, 4
    np.testing.assert_array_equal(hop[0, 1:], [6, 1, 0, 1, 0, 4])
    np.testing.assert_array_equal(out[0], hop[0])


def test_xor_semantics():
    c1 = [1, 0, 1, 0, 5]
    c2 = [0, 1, 1, 0, 0]
    innov, triads = _triad_setup(c1, c2)
    _, hop = sim.simulate(np.zeros((3, 3)), innov, np.random.default_rng(0), triads,
                          "xor", strength=1.0)
    np.testing.assert_array_equal(hop[0, 1:], [1, 1, 0, 0, 1])


def _triad_te(mode, P, T=60000, seed=8):
    """TE from each contributor and from both jointly to a target driven only by a triad."""
    from sim_v4.te import transfer_entropy
    rng = np.random.default_rng(seed)
    innov = np.zeros((3, T), dtype=np.int64)
    innov[1:] = rng.binomial(1, P, size=(2, T))
    out, _ = sim.simulate(np.zeros((3, 3)), innov, rng, (np.array([0]), np.array([[1, 2]])),
                          mode, strength=0.9)
    X = sim.binarize(out)
    pair = max(transfer_entropy(X[1], X[0]), transfer_entropy(X[2], X[0]))
    return pair, transfer_entropy(X[1:], X[0])


@pytest.mark.parametrize("P", [0.15, 0.5])
def test_synergy_mode_has_no_pairwise_dependence(P):
    pair, joint = _triad_te("synergy", P)
    assert pair < 0.001                     # each contributor alone: ~no information
    assert joint > 0.03 and joint > 50 * pair  # both together: substantial information


def test_plain_xor_is_localizable_at_low_activity():
    pair_xor, _ = _triad_te("xor", 0.15)
    pair_syn, _ = _triad_te("synergy", 0.15)
    assert pair_xor > 0.01 and pair_xor > 10 * pair_syn


def test_synergy_never_fires_when_both_active_and_rates_below_half():
    # running rates start at the innovation rate (4/15 here), so a, b < 0.5 and
    # q(1, 1) = kappa * (M - (1-a)(1-b)) = 0 exactly
    innov, triads = _triad_setup([1, 0, 1, 0], [0, 1, 1, 0])
    _, hop = sim.simulate(np.zeros((3, 3)), innov, np.random.default_rng(0), triads,
                          "synergy", strength=1.0)
    assert hop[0, 3] == 0


def test_mode_none_ignores_triads():
    innov, triads = _triad_setup([3, 3], [3, 3])
    _, hop = sim.simulate(np.zeros((3, 3)), innov, np.random.default_rng(0), triads, "none", 1.0)
    assert not hop.any()


def test_seed_determinism():
    g, _ = sim.generate_dag(np.random.default_rng(2), 40, 0.8, 3)
    triads = sim.generate_nested_triads(np.random.default_rng(2), 40, 5)
    innov = sim.generate_innovation(np.random.default_rng(2), 40, 500, 0.4)
    a = sim.simulate(g, innov, np.random.default_rng(9), triads, "geomean", 0.8)
    b = sim.simulate(g, innov, np.random.default_rng(9), triads, "geomean", 0.8)
    np.testing.assert_array_equal(a[0], b[0])
    c = sim.simulate(g, innov, np.random.default_rng(10), triads, "geomean", 0.8)
    assert not np.array_equal(a[0], c[0])


def test_propagation_rate_matches_weight():
    # child forwards each parent message independently with probability w
    w = np.zeros((2, 2))
    w[0, 1] = 0.3
    rng = np.random.default_rng(4)
    innov = np.zeros((2, 20001), dtype=np.int64)
    innov[0] = rng.binomial(1, 0.5, 20001)
    out, _ = sim.simulate(w, innov, rng)
    rate = out[1, 1:].sum() / innov[0, :-1].sum()
    assert abs(rate - 0.3) < 0.02


def test_binarize_and_coarse_grain():
    s = np.array([[0, 1, 2, 5]])
    np.testing.assert_array_equal(sim.binarize(s), [[0, 1, 1, 1]])
    np.testing.assert_array_equal(sim.coarse_grain(s, 3), [[0, 1, 2, 3]])
