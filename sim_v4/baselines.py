"""Baselines for attributing reconstruction quality to transfer entropy itself.

* lag-1 Pearson correlation network (thresholded with the same rule as TE, then
  ranked by Katz centrality);
* message-volume ranking (total messages sent);
* random ranking.
"""

from __future__ import annotations

import numpy as np


def lagged_correlation_matrix(X, lag: int = 1, zero_diagonal: bool = True):
    """``C[i, j] = corr(x_i(t), x_j(t + lag))`` for all pairs (row = source).

    Rows with zero variance give correlation 0.
    """
    X = np.asarray(X, dtype=np.float64)
    past, fut = X[:, :-lag], X[:, lag:]

    def standardize(A):
        mu = A.mean(axis=1, keepdims=True)
        sd = A.std(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = np.where(sd > 0, (A - mu) / sd, 0.0)
        return Z

    C = standardize(past) @ standardize(fut).T / past.shape[1]
    if zero_diagonal:
        np.fill_diagonal(C, 0.0)
    return C


def lagged_correlation_scores(X, lag: int = 1):
    """Non-negative edge scores for thresholding (negative correlations set to 0)."""
    return np.clip(lagged_correlation_matrix(X, lag), 0.0, None)


def message_volume_scores(series):
    """Total messages sent per agent over the whole run."""
    return np.asarray(series).sum(axis=1).astype(np.float64)


def random_scores(n: int, rng: np.random.Generator):
    return rng.permutation(n).astype(np.float64)
