"""Evaluation metrics: Katz rankings, rank correlation, edge-level accuracy,
false-positive taxonomy, triad diagnostics and activity diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, spearmanr

from .te import transfer_entropy

# --------------------------------------------------------------------------- Katz


def katz_scores(graph, alpha: float = 0.1, beta: float = 1.0, direction: str = "out",
                check_convergence: bool = True):
    """Katz centrality ``x = (I - alpha A)^{-1} beta 1`` with ``A[i, j]`` = weight i -> j.

    ``direction="out"`` (the v3 convention): x_i = beta + alpha sum_j A_ij x_j, so a
    node scores highly when it reaches many (weighted) downstream nodes.
    ``direction="in"`` uses A^T (networkx's convention). Scores are normalized as in v3
    (unit Euclidean norm, positive sum); normalization does not affect rankings.
    """
    A = np.asarray(graph, dtype=np.float64)
    if direction == "in":
        A = A.T
    elif direction != "out":
        raise ValueError("direction must be 'out' or 'in'")
    n = A.shape[0]
    if check_convergence and A.any():
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        if alpha * rho >= 1.0:
            raise ValueError(f"Katz series diverges: alpha*rho = {alpha * rho:.3f} >= 1")
    x = np.linalg.solve(np.eye(n) - alpha * A, np.full(n, beta))
    norm = np.sign(x.sum()) * np.linalg.norm(x)
    return x / norm


def extract_rankings(graph, nodes=None, alpha: float = 0.1, beta: float = 1.0):
    """v3-compatible: list of ``(score, node)`` sorted by decreasing out-Katz score."""
    x = katz_scores(graph, alpha, beta, "out", check_convergence=False)
    return sorted([(x[i], i) for i in range(len(x))], reverse=True)


def rank_correlation(scores_a, scores_b):
    """Spearman correlation; NaN if either vector is constant (e.g. an empty network)."""
    a, b = np.asarray(scores_a), np.asarray(scores_b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(a, b).statistic)


# --------------------------------------------------------------------------- edges


def _offdiag_mask(n):
    return ~np.eye(n, dtype=bool)


def edge_confusion(gt, pred):
    """Edge-level confusion against the ground-truth edge set (off-diagonal only)."""
    gt = np.asarray(gt) > 0
    pred = np.asarray(pred) > 0
    off = _offdiag_mask(gt.shape[0])
    tp = int(np.sum(gt & pred & off))
    fp = int(np.sum(~gt & pred & off))
    fn = int(np.sum(gt & ~pred & off))
    tn = int(np.sum(~gt & ~pred & off))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    if tp:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0 if (fp or fn) else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_edges": tp + fp,
            "precision": precision, "recall": recall, "f1": f1}


def auroc_auprc(scores, gt):
    """Threshold-free AUROC (Mann-Whitney) and average precision of raw edge scores."""
    off = _offdiag_mask(np.asarray(gt).shape[0])
    s = np.asarray(scores, dtype=np.float64)[off]
    y = (np.asarray(gt) > 0)[off]
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    r = rankdata(s)
    auroc = (r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    order = np.argsort(-s, kind="mergesort")
    hits = y[order]
    precision_at = np.cumsum(hits) / np.arange(1, hits.size + 1)
    auprc = float(precision_at[hits].sum() / n_pos)
    return float(auroc), auprc


# --------------------------------------------------------------------------- structure


def reachability(adj):
    """``R[i, j]`` True if a directed path of length >= 1 leads from i to j."""
    A = (np.asarray(adj) > 0).astype(np.int64)
    R = A > 0
    while True:
        R_new = R | ((R.astype(np.int64) @ A) > 0)
        if np.array_equal(R_new, R):
            return R
        R = R_new


FP_CATEGORIES = ("triad_direct", "reverse", "transitive", "triad_mediated",
                 "reverse_transitive", "sibling", "other")


@dataclass
class GroundTruthStructure:
    """Pre-computed relations of the ground truth used to classify edges."""

    gt: np.ndarray            # dyadic GT edges
    triad: np.ndarray         # contributor -> target pairs
    long_path: np.ndarray     # GT path of length >= 2
    reach_gt: np.ndarray      # GT path of length >= 1
    reach_eff: np.ndarray     # path in GT plus triad pairs
    sibling: np.ndarray       # common direct GT parent
    unrelated: np.ndarray     # no path either way in GT plus triad pairs

    @classmethod
    def build(cls, weights, triads=None):
        gt = np.asarray(weights) > 0
        n = gt.shape[0]
        triad = np.zeros_like(gt)
        if triads is not None:
            targets, contributors = triads
            for t, cs in zip(targets, contributors):
                triad[cs, t] = True
        Ai = gt.astype(np.int64)
        reach_gt = reachability(gt)
        long_path = (Ai @ reach_gt.astype(np.int64)) > 0
        reach_eff = reachability(gt | triad)
        sibling = (Ai.T @ Ai) > 0
        off = _offdiag_mask(n)
        sibling &= off
        unrelated = off & ~reach_eff & ~reach_eff.T
        return cls(gt, triad, long_path, reach_gt, reach_eff, sibling, unrelated)

    def classify(self, i, j):
        if self.triad[i, j]:
            return "triad_direct"
        if self.gt[j, i]:
            return "reverse"
        if self.long_path[i, j]:
            return "transitive"
        if self.reach_eff[i, j]:
            return "triad_mediated"
        if self.reach_gt[j, i]:
            return "reverse_transitive"
        if self.sibling[i, j]:
            return "sibling"
        return "other"


def false_positive_edges(structure: GroundTruthStructure, pred):
    """List of ``(i, j, category)`` for every predicted edge absent from the GT."""
    pred = np.asarray(pred) > 0
    off = _offdiag_mask(pred.shape[0])
    ii, jj = np.nonzero(pred & ~structure.gt & off)
    return [(int(i), int(j), structure.classify(i, j)) for i, j in zip(ii, jj)]


def fp_taxonomy(structure: GroundTruthStructure, pred):
    """Counts of false positives per category, plus triad-pair detection statistics."""
    counts = {f"fp_{c}": 0 for c in FP_CATEGORIES}
    for _, _, cat in false_positive_edges(structure, pred):
        counts[f"fp_{cat}"] += 1
    pred_b = np.asarray(pred) > 0
    triad_non_gt = structure.triad & ~structure.gt
    n_pairs = int(triad_non_gt.sum())
    counts["triad_pairs_in_gt"] = int((structure.triad & structure.gt).sum())
    counts["triad_pairs_not_gt"] = n_pairs
    counts["triad_pairs_detected"] = int((triad_non_gt & pred_b).sum())
    counts["triad_detection_rate"] = (counts["triad_pairs_detected"] / n_pairs) if n_pairs else float("nan")
    return counts


# --------------------------------------------------------------------------- triads


def triad_diagnostics(X_bin, te, triads, structure: GroundTruthStructure, k: int = 1):
    """Per-triad information measures on the (binarized) series.

    For target Y and contributors X1, X2 (all conditioned on Y's own history):
    pairwise TE X1->Y and X2->Y; conditional TE X1->Y | X2 and X2->Y | X1; joint TE
    {X1, X2}->Y; and ``synergy_minus_redundancy`` = joint - TE1 - TE2 (the
    conditional interaction information; > 0 means net synergy). Each pairwise TE is
    also given as a percentile of the TE values between unrelated node pairs.
    """
    targets, contributors = triads
    null = np.sort(te[structure.unrelated])
    rows = []
    for tgt, (c0, c1) in zip(targets, contributors):
        y, x0, x1 = X_bin[tgt], X_bin[c0], X_bin[c1]
        te0, te1 = float(te[c0, tgt]), float(te[c1, tgt])
        joint = transfer_entropy(np.vstack([x0, x1]), y, k=k)
        row = {
            "target": int(tgt), "c0": int(c0), "c1": int(c1),
            "te_c0": te0, "te_c1": te1,
            "cte_c0_given_c1": transfer_entropy(x0, y, conditions=x1, k=k),
            "cte_c1_given_c0": transfer_entropy(x1, y, conditions=x0, k=k),
            "te_joint": joint,
            "synergy_minus_redundancy": joint - te0 - te1,
            "pct_c0": float(np.searchsorted(null, te0, side="left") / null.size) if null.size else float("nan"),
            "pct_c1": float(np.searchsorted(null, te1, side="left") / null.size) if null.size else float("nan"),
            "c0_in_gt": bool(structure.gt[c0, tgt]), "c1_in_gt": bool(structure.gt[c1, tgt]),
        }
        rows.append(row)
    return rows


def summarize_triads(rows):
    if not rows:
        return {}
    keys = ["te_c0", "te_c1", "cte_c0_given_c1", "cte_c1_given_c0", "te_joint",
            "synergy_minus_redundancy", "pct_c0", "pct_c1"]
    out = {f"triad_mean_{k}": float(np.nanmean([r[k] for r in rows])) for k in keys}
    pair_te = [r["te_c0"] for r in rows] + [r["te_c1"] for r in rows]
    pair_pct = [r["pct_c0"] for r in rows] + [r["pct_c1"] for r in rows]
    out["triad_mean_pairwise_te"] = float(np.mean(pair_te))
    out["triad_mean_pairwise_pct"] = float(np.nanmean(pair_pct))
    return out


# --------------------------------------------------------------------------- activity


def activity_diagnostics(series, weights, in_degree: int, Qmax: float, cap: int = 100):
    """Saturation and criticality indicators for one simulated run.

    ``R_theory = in_degree * E[w] = in_degree * (Qmax + 0.01) / 2`` ignores the
    high-influence path; ``R_realized`` is the mean summed in-weight over non-root nodes.
    """
    series = np.asarray(series)
    active = (series > 0).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(active * np.log2(active) + (1 - active) * np.log2(1 - active))
    h = np.nan_to_num(h)
    in_strength = np.asarray(weights).sum(axis=0)
    has_parent = (np.asarray(weights) > 0).any(axis=0)
    return {
        "mean_active_frac": float(active.mean()),
        "frac_nodes_saturated": float(np.mean(active > 0.95)),
        "frac_nodes_silent": float(np.mean(active < 0.05)),
        "mean_binary_entropy": float(h.mean()),
        "mean_messages": float(series.mean()),
        "max_messages": int(series.max()),
        "frac_steps_at_cap": float(np.mean(series >= cap)),
        "R_theory": in_degree * (Qmax + 0.01) / 2.0,
        "R_realized": float(in_strength[has_parent].mean()) if has_parent.any() else 0.0,
    }
