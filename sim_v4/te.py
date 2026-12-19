"""Transfer entropy estimators and edge-selection rules.

All estimators are plug-in (maximum-likelihood) estimates on discrete series, in bits,
matching ``pyinform.transfer_entropy`` (used in v3). For target Y with history length
k and source X (source history length l = 1, lag 1)::

    T_{X->Y} = sum p(y_{t+1}, y_t^{(k)}, x_t) log2 [ p(y_{t+1} | y_t^{(k)}, x_t)
                                                     / p(y_{t+1} | y_t^{(k)}) ]

Conditioning series W (conditional TE) enter at the same time index as the source.

Matrix convention: ``te[i, j] = T_{i -> j}`` (row = source, column = target), which
is also the edge direction of the TE network (edge i -> j).
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- helpers


def _as_int2d(X):
    X = np.asarray(X)
    if X.ndim == 1:
        X = X[None, :]
    if not np.issubdtype(X.dtype, np.integer):
        if not np.all(np.mod(X, 1) == 0):
            raise ValueError("series must be integer-valued (discretize first)")
    X = X.astype(np.int64)
    if X.min(initial=0) < 0:
        raise ValueError("series must be non-negative")
    return X


def _infer_base(*arrays):
    return max(2, max(int(a.max(initial=0)) for a in arrays if a.size) + 1)


def _aligned(X, k):
    """Return (future, history_code, present) for target rows of X with history k.

    Observation m (m = 0 .. T-k-1) uses history X[:, m:m+k], future X[:, m+k] and
    present (source/condition time index) X[:, m+k-1].
    """
    T = X.shape[1]
    if T <= k:
        raise ValueError("series too short for the history length")
    return X[:, k:], X[:, k - 1:T - 1]


def _history_code(X, k, base):
    T = X.shape[1]
    code = np.zeros((X.shape[0], T - k), dtype=np.int64)
    for lag in range(k):
        code = code * base + X[:, lag:lag + T - k]
    return code


def _te_from_counts(counts, n_obs):
    """counts[c, a, g, ...]: source state c, target future a, target history/condition
    state g. Returns TE summed over (c, a, g) with the remaining axes kept."""
    n_cag = counts
    n_cg = counts.sum(axis=1, keepdims=True)
    n_ag = counts.sum(axis=0, keepdims=True)
    n_g = n_ag.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (n_cag * n_g) / (n_cg * n_ag)
        terms = np.where(n_cag > 0, n_cag * np.log2(np.where(n_cag > 0, ratio, 1.0)), 0.0)
    te = terms.sum(axis=(0, 1, 2)) / n_obs
    return np.maximum(te, 0.0)  # remove -0.0 / rounding below zero


# --------------------------------------------------------------------------- pairwise


def te_matrix(target_X, k: int = 1, base: int | None = None, source_X=None, zero_diagonal=None):
    """All-pairs pairwise TE, vectorized.

    Parameters
    ----------
    target_X : (N_t, T) integer series used as targets.
    k : target history length.
    base : alphabet size; inferred if None.
    source_X : (N_s, T) series used as sources; defaults to ``target_X``.
    zero_diagonal : set ``te[i, i] = 0``; defaults to True when ``source_X`` is None.

    Returns ``te`` of shape (N_s, N_t) with ``te[i, j] = T_{source i -> target j}``.
    """
    Xt = _as_int2d(target_X)
    Xs = Xt if source_X is None else _as_int2d(source_X)
    if Xs.shape[1] != Xt.shape[1]:
        raise ValueError("source and target series must have equal length")
    if base is None:
        base = _infer_base(Xt, Xs)
    if zero_diagonal is None:
        zero_diagonal = source_X is None

    T = Xt.shape[1]
    n_obs = T - k
    fut, _ = _aligned(Xt, k)
    hist = _history_code(Xt, k, base)
    src = Xs[:, k - 1:T - 1]
    H = base ** k
    N_s, N_t = Xs.shape[0], Xt.shape[0]

    S = np.concatenate([(src == c) for c in range(base)], axis=0).astype(np.float64)  # (base*N_s, n_obs)
    counts = np.zeros((base, base, H, N_s, N_t))
    for a in range(base):
        fa = fut == a
        for h in range(H):
            A = fa & (hist == h)
            if not A.any():
                continue
            counts[:, a, h] = (S @ A.T.astype(np.float64)).reshape(base, N_s, N_t)
    te = _te_from_counts(counts, n_obs)
    if zero_diagonal:
        np.fill_diagonal(te, 0.0)
    return te


# --------------------------------------------------------------------------- general


def _joint_code(rows, base):
    code = np.zeros(rows.shape[1], dtype=np.int64)
    for r in rows:
        code = code * base + r
    return code


def _entropy_of_codes(*codes):
    if len(codes) == 1:
        joint = codes[0]
    else:
        joint = np.stack(codes, axis=1)
    _, cnt = np.unique(joint, axis=0 if joint.ndim > 1 else None, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log2(p)).sum())


def transfer_entropy(source, target, conditions=None, k: int = 1, base: int | None = None):
    """Pairwise, joint-source or conditional TE for one target.

    ``source`` may be 1-D (one source) or 2-D (rows form a joint source, e.g. both
    triad contributors). ``conditions`` is None, 1-D or 2-D (rows are conditioning
    series W, aligned with the source time index).

    Computed as H(Y+, Yk, W) - H(Yk, W) - H(Y+, Yk, X, W) + H(Yk, X, W).
    """
    Xs = _as_int2d(source)
    y = _as_int2d(target)
    Wc = None if conditions is None else _as_int2d(conditions)
    arrays = [Xs, y] + ([Wc] if Wc is not None and Wc.size else [])
    if base is None:
        base = _infer_base(*arrays)
    T = y.shape[1]
    fut = y[0, k:]
    hist = _history_code(y, k, base)[0]
    x = _joint_code(Xs[:, k - 1:T - 1], base)
    if Wc is not None and Wc.size:
        w = _joint_code(Wc[:, k - 1:T - 1], base)
        hw = (hist, w)
    else:
        hw = (hist,)
    te = (_entropy_of_codes(fut, *hw) - _entropy_of_codes(*hw)
          - _entropy_of_codes(fut, *hw, x) + _entropy_of_codes(*hw, x))
    return max(te, 0.0)


def cte_all_sources(X, target: int, conditions=(), k: int = 1, base: int | None = None,
                    source_X=None, return_dof: bool = False):
    """Conditional TE ``T_{i -> target | W}`` for every source row i at once.

    ``conditions`` are row indices of ``X`` forming W. ``source_X`` (default ``X``)
    supplies the candidate sources, which lets surrogate sources be scored in one call.
    Entries for the target itself and for conditioning rows are meaningless when
    ``source_X`` is ``X``; callers should ignore them.

    With ``return_dof`` also returns the degrees of freedom of the asymptotic null
    distribution, ``(base - 1)^2 * #observed (history, condition) states``.
    """
    X = _as_int2d(X)
    Xs = X if source_X is None else _as_int2d(source_X)
    if base is None:
        base = _infer_base(X, Xs)
    T = X.shape[1]
    n_obs = T - k
    y = X[target:target + 1]
    fut = y[0, k:]
    g = _history_code(y, k, base)[0]
    G = base ** k
    for c in conditions:
        g = g * base + X[c, k - 1:T - 1]
        G *= base
    src = Xs[:, k - 1:T - 1]
    S = np.concatenate([(src == c) for c in range(base)], axis=0).astype(np.float64)

    # one-hot of the joint (future, g) state, restricted to observed states
    joint = fut * G + g
    states, inv = np.unique(joint, return_inverse=True)
    onehot = np.zeros((len(states), n_obs))
    onehot[inv, np.arange(n_obs)] = 1.0
    c_states = (S @ onehot.T).reshape(base, Xs.shape[0], len(states))  # (c, source, state)

    # scatter into dense (c, a, g') with g' indexing observed history/condition states
    a_of = states // G
    g_vals, g_of = np.unique(states % G, return_inverse=True)
    counts = np.zeros((base, base, len(g_vals), Xs.shape[0]))
    for s_idx in range(len(states)):
        counts[:, a_of[s_idx], g_of[s_idx], :] = c_states[:, :, s_idx]
    te = _te_from_counts(counts, n_obs)
    if return_dof:
        return te, (base - 1) ** 2 * len(g_vals), n_obs
    return te


def analytic_pvalue(te_bits, dof, n_obs):
    """Asymptotic p-value of a plug-in (conditional) TE estimate.

    Under conditional independence, ``2 * n_obs * ln(2) * TE`` (the G-statistic) is
    asymptotically chi-squared with ``dof`` degrees of freedom.
    """
    from scipy.stats import chi2
    return chi2.sf(2.0 * n_obs * np.log(2.0) * np.asarray(te_bits), dof)


# --------------------------------------------------------------------------- thresholds


def _offdiag(M):
    return M[~np.eye(M.shape[0], dtype=bool)]


def zscore_threshold_value(te, z: float = 2.0, include_diagonal: bool = False):
    """``mean + z * SD`` of the TE values. v3 included the diagonal (legacy)."""
    vals = te.ravel() if include_diagonal else _offdiag(te)
    return float(np.mean(vals) + z * np.std(vals))


def threshold_zscore(te, z: float = 2.0, include_diagonal: bool = False):
    """Keep edges with ``te >= mean + z * SD`` (Algorithm 4); diagonal always removed."""
    thr = zscore_threshold_value(te, z, include_diagonal)
    out = np.where(te >= thr, te, 0.0)
    np.fill_diagonal(out, 0.0)
    return out


def threshold_topk(te, k_edges: int):
    """Keep the ``k_edges`` largest off-diagonal values (ties broken by order)."""
    out = np.zeros_like(te)
    mask = ~np.eye(te.shape[0], dtype=bool)
    flat = np.where(mask, te, -np.inf).ravel()
    k_edges = int(min(k_edges, mask.sum()))
    if k_edges > 0:
        top = np.argpartition(flat, -k_edges)[-k_edges:]
        out.ravel()[top] = te.ravel()[top]
    return out


def benjamini_hochberg(pvals, alpha: float = 0.05):
    """Boolean mask of discoveries under BH-FDR control."""
    p = np.asarray(pvals).ravel()
    m = p.size
    order = np.argsort(p)
    passed = p[order] <= alpha * np.arange(1, m + 1) / m
    mask = np.zeros(m, dtype=bool)
    if passed.any():
        mask[order[: np.max(np.nonzero(passed)[0]) + 1]] = True
    return mask.reshape(np.shape(pvals))


def surrogate_pvalues(X, te_obs=None, n_surrogates: int = 200, k: int = 1, base=None,
                      rng: np.random.Generator | None = None, min_shift: int | None = None):
    """Permutation p-values for every TE edge using circularly shifted sources.

    Each surrogate shifts every source row by an independent random offset, which keeps
    each source's own autocorrelation but breaks its timing relative to the targets.
    p = (1 + #{surrogate >= observed}) / (1 + n_surrogates).
    """
    X = _as_int2d(X)
    rng = np.random.default_rng() if rng is None else rng
    if te_obs is None:
        te_obs = te_matrix(X, k=k, base=base)
    N, T = X.shape
    min_shift = max(k + 1, T // 20) if min_shift is None else min_shift
    exceed = np.zeros_like(te_obs)
    rows = np.arange(N)[:, None]
    for _ in range(n_surrogates):
        shifts = rng.integers(min_shift, T - min_shift, size=N)
        cols = (np.arange(T)[None, :] - shifts[:, None]) % T
        surr = te_matrix(X, k=k, base=base, source_X=X[rows, cols], zero_diagonal=False)
        exceed += surr >= te_obs
    p = (1.0 + exceed) / (1.0 + n_surrogates)
    np.fill_diagonal(p, 1.0)
    return p


def analytic_pvalue_matrix(te, X, k: int = 1, base: int | None = None):
    """Asymptotic p-values for every pairwise TE entry (diagonal set to 1).

    dof = (base - 1)^2 * base^k (all target-history states). With 9,900 pairs, BH-FDR
    needs p-values far below what a feasible number of surrogates can produce, so this
    is the practical significance rule for whole-network edge selection.
    """
    X = _as_int2d(X)
    if base is None:
        base = _infer_base(X)
    p = analytic_pvalue(te, (base - 1) ** 2 * base ** k, X.shape[1] - k)
    p = np.array(p, dtype=np.float64)
    np.fill_diagonal(p, 1.0)
    return p


def threshold_significance(te, pvals, alpha: float = 0.05):
    """Keep edges significant under BH-FDR across all off-diagonal pairs."""
    mask = np.zeros(te.shape, dtype=bool)
    off = ~np.eye(te.shape[0], dtype=bool)
    mask[off] = benjamini_hochberg(pvals[off], alpha)
    return np.where(mask, te, 0.0)


# --------------------------------------------------------------------------- multivariate


def _shifted_copies(x, n, rng, min_shift):
    T = x.shape[0]
    shifts = rng.integers(min_shift, T - min_shift, size=n)
    cols = (np.arange(T)[None, :] - shifts[:, None]) % T
    return x[cols]


def multivariate_te_network(X, k: int = 1, max_sources: int = 3, n_perm: int = 100,
                            alpha: float = 0.05, base: int | None = None,
                            rng: np.random.Generator | None = None, test: str = "analytic"):
    """Greedy multivariate TE network inference (simplified IDTxl-style).

    For each target: repeatedly add the candidate source with the largest TE
    conditional on the sources already selected, while that maximum is significant.
    Then prune: drop the weakest selected source while its TE conditional on all other
    selected sources is not significant at ``alpha``.

    ``test="analytic"`` (default, fast) uses the asymptotic chi-squared null of the
    plug-in estimator (:func:`analytic_pvalue`), Bonferroni-corrected over the
    remaining candidates during selection. ``test="permutation"`` uses a
    maximum-statistic test for selection (``n_perm`` surrogates in which all candidate
    sources are circularly shifted by a common random offset; the observed maximum is
    compared with the surrogate maxima) and shifted surrogates of the source for
    pruning. The permutation test is ~100x slower.

    Like other greedy forward-selection schemes, this cannot pick up a purely
    synergistic pair (e.g. XOR) whose members have zero pairwise TE in the first
    round; conditional TE given the true partner is reported separately in the triad
    diagnostics.

    Returns ``(net, selected)``: ``net[i, j]`` = final conditional TE of i -> j given
    the other selected sources of j (0 if not selected); ``selected[j]`` = list of
    sources of j.
    """
    if test not in ("analytic", "permutation"):
        raise ValueError("test must be 'analytic' or 'permutation'")
    X = _as_int2d(X)
    rng = np.random.default_rng() if rng is None else rng
    if base is None:
        base = _infer_base(X)
    N, T = X.shape
    min_shift = max(k + 1, T // 20)
    net = np.zeros((N, N))
    selected_all = []

    def analytic_ok(j, cand, cond, level):
        vals, dof, n_obs = cte_all_sources(X, j, cond, k=k, base=base, return_dof=True)
        return analytic_pvalue(vals[cand], dof, n_obs) <= level

    def significant(j, cand, cond, observed, level):
        if test == "analytic":
            return analytic_ok(j, cand, cond, level)
        surr = _shifted_copies(X[cand], n_perm, rng, min_shift)
        null = cte_all_sources(X, j, cond, k=k, base=base, source_X=surr)
        p = (1.0 + np.sum(null >= observed)) / (1.0 + n_perm)
        return p <= level

    def significant_max(j, cond, observed, level):
        excluded = np.zeros(N, dtype=bool)
        excluded[j] = True
        excluded[cond] = True
        exceed = 0
        for _ in range(n_perm):
            shift = rng.integers(min_shift, T - min_shift)
            null = cte_all_sources(X, j, cond, k=k, base=base, source_X=np.roll(X, shift, axis=1))
            exceed += np.max(null[~excluded]) >= observed
        return (1.0 + exceed) / (1.0 + n_perm) <= level

    for j in range(N):
        selected: list[int] = []
        while len(selected) < max_sources:
            cte = cte_all_sources(X, j, selected, k=k, base=base)
            cte[j] = -np.inf
            cte[selected] = -np.inf
            best = int(np.argmax(cte))
            if not np.isfinite(cte[best]) or cte[best] <= 0:
                break
            if test == "analytic":
                n_cand = N - 1 - len(selected)
                ok = analytic_ok(j, best, selected, alpha / max(n_cand, 1))
            else:
                ok = significant_max(j, selected, cte[best], alpha)
            if not ok:
                break
            selected.append(best)
        # pruning (minimum-statistic style, one pass from weakest)
        changed = True
        while changed and selected:
            changed = False
            vals = [cte_all_sources(X, j, [s for s in selected if s != i], k=k, base=base)[i]
                    for i in selected]
            weakest = int(np.argmin(vals))
            others = [s for s in selected if s != selected[weakest]]
            if not significant(j, selected[weakest], others, vals[weakest], alpha):
                selected.pop(weakest)
                changed = True
        for i in selected:
            others = [s for s in selected if s != i]
            net[i, j] = cte_all_sources(X, j, others, k=k, base=base)[i]
        selected_all.append(sorted(selected))
    return net, selected_all
