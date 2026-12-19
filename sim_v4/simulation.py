"""Ground-truth network, triads, and the message-cascade simulation.

Ported from ``social_media_data_sim_v3.py`` (``generate_tree_graph``,
``define_higher_order_relationships`` and ``run_simuation``) with these changes:

* every random draw comes from an explicitly seeded ``numpy.random.Generator``;
* the triad mechanism is selectable (``none``, ``geomean`` as in v3, or ``xor``);
* the triad strength is a parameter (v3 hard-wired it to Qmax);
* the per-parent message cap (100 in v3) is a parameter;
* integer truncation of the geometric mean is explicit (``floor``);
* the triad-driven component of each series is returned for diagnostics.

Conventions: ``weights[i, j] > 0`` is a directed edge i -> j (j propagates i's
messages with probability ``weights[i, j]``). Series are ``(nodes, time_steps)``.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from numba import njit

TRIAD_MODES = {"none": 0, "geomean": 1, "xor": 2, "synergy": 3}
GEOMEAN_FLOOR = 0.1  # v3: max(contributor_messages, 0.1)
SYNERGY_EMA_RATE = 0.01  # running estimate of each contributor's activity rate


# --------------------------------------------------------------------------- graph
def generate_dag(rng: np.random.Generator, nodes: int, max_Q: float, in_degree: int = 3,
                 path_weight: float = 0.9):
    """Random DAG rooted at node 0 with a high-influence path (v3 ``generate_tree_graph``).

    Node ``n`` (n >= 1) receives edges from ``min(n, in_degree)`` distinct earlier
    nodes. Weights are U[0.01, max_Q). A random walk from node 0 to a node with no
    children sets each traversed edge to ``path_weight``. The sequence of RNG calls is
    identical to v3, so the same generator state yields the same graph.

    Returns ``(weights, path)``.
    """
    g = np.zeros((nodes, nodes))
    w = rng.uniform(low=0.01, high=max_Q, size=(nodes, nodes))
    for node in range(1, nodes):
        parents = rng.permutation(range(node))[0:min(node, in_degree)]
        for parent in parents:
            g[parent][node] = 1.0
    g = g * w

    path = deque([0])
    pos = 0
    while np.sum(g[pos]) > 0:
        child = rng.permutation(g[pos].nonzero()[0])[0]
        g[pos][child] = path_weight
        pos = child
        path.append(child)
    return g, list(path)


# --------------------------------------------------------------------------- triads
def empty_triads(size: int = 2):
    return np.zeros(0, dtype=np.int64), np.zeros((0, size), dtype=np.int64)


def generate_triads(rng: np.random.Generator, nodes: int, num_triads: int, size: int = 2):
    """v3 ``define_higher_order_relationships``: distinct targets, then distinct
    contributors drawn from the non-targets."""
    if num_triads == 0:
        return empty_triads(size)
    targets = rng.choice(range(nodes), replace=False, size=num_triads)
    pool = [i for i in range(nodes) if i not in targets]
    contributors = rng.choice(pool, replace=False, size=(num_triads, size))
    return targets.astype(np.int64), contributors.astype(np.int64)


def generate_nested_triads(rng: np.random.Generator, nodes: int, max_triads: int, size: int = 2):
    """Disjoint triads in a random order, so the first ``m`` triads give the
    ``m``-triad condition. Each triad's nodes are uniformly random and disjoint from
    other triads, the same distribution as :func:`generate_triads`, but the conditions
    are nested, which supports paired comparisons across triad prevalence."""
    if max_triads * (size + 1) > nodes:
        raise ValueError("not enough nodes for the requested number of disjoint triads")
    if max_triads == 0:
        return empty_triads(size)
    block = rng.permutation(nodes)[: max_triads * (size + 1)].reshape(max_triads, size + 1)
    return block[:, 0].astype(np.int64).copy(), block[:, 1:].astype(np.int64).copy()


def select_triads(triads, m: int):
    targets, contributors = triads
    return targets[:m].copy(), contributors[:m].copy()


# --------------------------------------------------------------------------- simulation
def generate_innovation(rng: np.random.Generator, nodes: int, time_steps: int, P: float):
    """One Bernoulli(P) innovation check per agent per time step."""
    return rng.binomial(1, P, size=(nodes, time_steps)).astype(np.int64)


def _parent_csr(weights: np.ndarray):
    nodes = weights.shape[0]
    ptr = np.zeros(nodes + 1, dtype=np.int64)
    idx, wts = [], []
    for child in range(nodes):
        parents = np.nonzero(weights[:, child] > 0)[0]
        idx.extend(parents.tolist())
        wts.extend(weights[parents, child].tolist())
        ptr[child + 1] = ptr[child] + len(parents)
    return ptr, np.asarray(idx, dtype=np.int64), np.asarray(wts, dtype=np.float64)


@njit(cache=True)
def _simulate_kernel(rng, parent_ptr, parent_idx, parent_w, innovation,
                     triad_targets, triad_contribs, mode, strength, cap, ema_rate, ema_init):
    nodes, T = innovation.shape
    prop = np.zeros((nodes, T), dtype=np.int64)
    hop = np.zeros((nodes, T), dtype=np.int64)
    ema = np.full((triad_targets.shape[0], 2), ema_init)
    for t in range(1, T):
        # dyadic propagation: one Bernoulli(w) check per incoming message (capped)
        for child in range(nodes):
            acc = 0
            for e in range(parent_ptr[child], parent_ptr[child + 1]):
                p = parent_idx[e]
                incoming = innovation[p, t - 1] + prop[p, t - 1] + hop[p, t - 1]
                if incoming > cap:
                    incoming = cap
                if incoming > 0:
                    acc += rng.binomial(incoming, parent_w[e])
            prop[child, t] = acc
        # higher-order (triad) propagation, based on contributors' output at t-1
        if mode != 0:
            for r in range(triad_targets.shape[0]):
                tgt = triad_targets[r]
                c0 = triad_contribs[r, 0]
                c1 = triad_contribs[r, 1]
                m0 = innovation[c0, t - 1] + prop[c0, t - 1] + hop[c0, t - 1]
                m1 = innovation[c1, t - 1] + prop[c1, t - 1] + hop[c1, t - 1]
                if mode == 1:  # geometric mean of per-contributor counts (v3)
                    a = max(float(m0), 0.1)
                    b = max(float(m1), 0.1)
                    n = int(np.floor(np.sqrt(a * b)))
                    if n > 0:
                        hop[tgt, t] += rng.binomial(n, strength)
                elif mode == 2:  # XOR of contributor activity
                    if (m0 > 0) != (m1 > 0):
                        hop[tgt, t] += rng.binomial(1, strength)
                elif mode == 3:  # interaction-only (purely synergistic) rule
                    x0 = 1.0 if m0 > 0 else 0.0
                    x1 = 1.0 if m1 > 0 else 0.0
                    a = min(max(ema[r, 0], 0.01), 0.99)
                    b = min(max(ema[r, 1], 0.01), 0.99)
                    M = max((1 - a) * (1 - b), a * b)
                    kappa = strength / (M + max((1 - a) * b, a * (1 - b)))
                    q = kappa * (M - (x0 - a) * (x1 - b))
                    q = min(max(q, 0.0), 1.0)
                    hop[tgt, t] += rng.binomial(1, q)
                    ema[r, 0] += ema_rate * (x0 - ema[r, 0])
                    ema[r, 1] += ema_rate * (x1 - ema[r, 1])
    return innovation + prop + hop, hop


def simulate(weights: np.ndarray, innovation: np.ndarray, rng: np.random.Generator,
             triads=None, mode: str = "none", strength: float = 0.5, cap: int = 100):
    """Run the cascade simulation.

    Parameters
    ----------
    weights : (N, N) array, ``weights[i, j]`` = propagation probability on edge i -> j.
    innovation : (N, T) int array of innovation messages (shared across conditions
        when pairing).
    rng : generator used for propagation draws.
    triads : ``(targets, contributors)`` with contributors of shape (m, 2).
    mode : ``"none"``, ``"geomean"``, ``"xor"`` or ``"synergy"``.
    strength : per-check success probability for triad-driven messages (for
        ``synergy``, the maximum firing probability).
    cap : maximum messages from one parent considered per step.

    The ``synergy`` rule makes the target send one extra message with probability
    ``kappa * (M - (x1 - a)(x2 - b))``, where x1, x2 are the contributors' activity
    (0/1) at t-1 and a, b running (exponential moving average) estimates of their
    activity rates. For independent contributors, E[q | x1] = E[q | x2] = kappa * M, so
    neither contributor alone carries information about the triad-driven messages
    (zero pairwise dependence) whatever the activity rates; with a = b = 0.5 the rule is
    XOR with probability ``strength``. M = max((1-a)(1-b), ab) keeps q >= 0, and kappa
    scales the largest firing probability to ``strength``. Plain ``xor`` is synergistic
    only when activity rates are near 0.5.

    Returns ``(messages, triad_component)``, both (N, T) int arrays, where ``messages``
    is the number of messages each agent sent at each step.
    """
    if mode not in TRIAD_MODES:
        raise ValueError(f"unknown triad mode {mode!r}")
    if triads is None or mode == "none":
        triads = empty_triads()
    targets = np.ascontiguousarray(triads[0], dtype=np.int64)
    contributors = np.asarray(triads[1], dtype=np.int64)
    if contributors.size and (contributors.ndim != 2 or contributors.shape[1] != 2):
        raise NotImplementedError("only triads (two contributors) are implemented")
    contributors = np.ascontiguousarray(contributors.reshape(-1, 2))
    ptr, idx, wts = _parent_csr(np.asarray(weights, dtype=np.float64))
    innovation = np.ascontiguousarray(innovation, dtype=np.int64)
    ema_init = float(np.clip((innovation > 0).mean(), 0.01, 0.99)) if innovation.size else 0.5
    return _simulate_kernel(
        rng, ptr, idx, wts, innovation, targets, contributors,
        TRIAD_MODES[mode], float(strength), int(cap), SYNERGY_EMA_RATE, ema_init,
    )


def binarize(series: np.ndarray) -> np.ndarray:
    """Active (>= 1 message) vs inactive, as used for TE estimation in v3."""
    return (np.asarray(series) > 0).astype(np.int64)


def coarse_grain(series: np.ndarray, max_state: int = 3) -> np.ndarray:
    """Counts mapped to states 0, 1, ..., max_state (``max_state`` means >= max_state)."""
    return np.minimum(np.asarray(series), max_state).astype(np.int64)
