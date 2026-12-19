"""One seeded trial: graph -> triads -> simulations -> TE networks -> records.

Design (non-legacy):
* one graph, one nested set of triads and one innovation matrix per trial, shared by
  every triad condition (common random numbers), and the propagation RNG is re-seeded
  identically for each condition, so conditions differ only through the triads;
* the TE threshold excludes the diagonal.

``legacy=True`` mimics v3 for regression checks: each condition draws its own
innovation and propagation randomness, and the threshold includes the diagonal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import baselines, metrics, simulation, te as te_mod


@dataclass
class TrialConfig:
    nodes: int = 100
    time_steps: int = 4000
    in_degree: int = 3
    P: float = 0.5
    Qmax: float = 0.5
    path_weight: float = 0.9
    triad_counts: tuple = (0, 10, 20, 30)   # 0/30/60/90 % participation with N = 100
    triad_mode: str = "geomean"             # "geomean" or "xor"
    triad_strength: float | None = None     # None -> Qmax (v3 behaviour)
    cap: int = 100
    discretization: str = "binary"          # "binary" (v3) or "coarse4" (0, 1, 2, 3+ messages)
    history_k: int = 1
    multivariate: bool = False              # add greedy multivariate TE ("mte")
    mte_test: str = "analytic"              # or "permutation" (~100x slower)
    mte_n_perm: int = 100
    mte_max_sources: int = 3
    z: float = 2.0
    z_sweep: tuple = ()
    topk: bool = True                       # also report top-|E_GT| thresholding
    fdr_method: str = "none"                # "analytic" or "surrogate": add a BH-FDR edge rule
    n_surrogates: int = 200                 # only for fdr_method="surrogate"
    fdr_alpha: float = 0.05
    katz_alpha: float = 0.1
    katz_beta: float = 1.0
    baselines: bool = True
    triad_diagnostics: bool = True
    legacy: bool = False
    keep_matrices: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def strength(self):
        return self.Qmax if self.triad_strength is None else self.triad_strength


def _katz(cfg, A):
    return metrics.katz_scores(A, cfg.katz_alpha, cfg.katz_beta, "out")


def _network_record(cfg, structure, true_scores, net, raw_scores=None, true_scores_in=None):
    try:
        rec = {"spearman": metrics.rank_correlation(true_scores, _katz(cfg, net)),
               "katz_diverged": False}
        if true_scores_in is not None:  # in-edge Katz variant (supplement)
            rec["spearman_katz_in"] = metrics.rank_correlation(
                true_scores_in, metrics.katz_scores(net, cfg.katz_alpha, cfg.katz_beta, "in"))
    except ValueError:  # alpha >= 1 / spectral radius of the reconstructed network
        rec = {"spearman": float("nan"), "spearman_katz_in": float("nan"), "katz_diverged": True}
    rec.update(metrics.edge_confusion(structure.gt, net))
    rec.update(metrics.fp_taxonomy(structure, net))
    if raw_scores is not None:
        rec["auroc"], rec["auprc"] = metrics.auroc_auprc(raw_scores, structure.gt)
    return rec


def run_trial(cfg: TrialConfig, seed: int):
    """Run every triad condition of one trial.

    Returns ``(records, artifacts)``: ``records`` is a list of flat dicts (one per
    condition x method x threshold); ``artifacts`` holds the GT and, if
    ``keep_matrices``, the series and raw TE matrices.
    """
    ss = np.random.SeedSequence(seed)
    s_graph, s_triads, s_innov, s_dyn = ss.spawn(4)
    g, path = simulation.generate_dag(np.random.default_rng(s_graph), cfg.nodes, cfg.Qmax,
                                      cfg.in_degree, cfg.path_weight)
    all_triads = simulation.generate_nested_triads(np.random.default_rng(s_triads), cfg.nodes,
                                                   max(cfg.triad_counts))
    true_scores = _katz(cfg, g)
    true_scores_in = metrics.katz_scores(g, cfg.katz_alpha, cfg.katz_beta, "in")
    gt_edges = int((g > 0).sum())
    innov_rng = np.random.default_rng(s_innov)
    shared_innov = None if cfg.legacy else simulation.generate_innovation(
        innov_rng, cfg.nodes, cfg.time_steps, cfg.P)
    dyn_children = s_dyn.spawn(len(cfg.triad_counts))

    base = {k: v for k, v in asdict(cfg).items() if k not in ("triad_counts", "z_sweep", "extra")}
    base.update(cfg.extra)
    base.update({"seed": seed, "gt_edges": gt_edges, "path_length": len(path)})

    records, artifacts = [], {"gt": g, "path": path, "triads": all_triads, "conditions": {}}
    for ci, m in enumerate(cfg.triad_counts):
        triads = simulation.select_triads(all_triads, m)
        mode = "none" if m == 0 else cfg.triad_mode
        if cfg.legacy:
            innov = simulation.generate_innovation(innov_rng, cfg.nodes, cfg.time_steps, cfg.P)
            dyn_rng = np.random.default_rng(dyn_children[ci])
        else:
            innov = shared_innov
            dyn_rng = np.random.default_rng(dyn_children[0])  # identical across conditions
        series, triad_part = simulation.simulate(g, innov, dyn_rng, triads, mode,
                                                 cfg.strength, cfg.cap)
        if cfg.discretization == "binary":
            X, base_states = simulation.binarize(series), 2
        elif cfg.discretization == "coarse4":
            X, base_states = simulation.coarse_grain(series, 3), 4
        else:
            raise ValueError(f"unknown discretization {cfg.discretization!r}")
        te = te_mod.te_matrix(X, k=cfg.history_k, base=base_states)
        structure = metrics.GroundTruthStructure.build(g, triads)

        cond = dict(base)
        cond.update({"n_triads": m, "triad_participation": 3 * m / cfg.nodes,
                     "condition_mode": mode,
                     "triad_message_share": float(triad_part.sum() / max(series.sum(), 1))})
        cond.update(metrics.activity_diagnostics(series, g, cfg.in_degree, cfg.Qmax, cfg.cap))
        if cfg.triad_diagnostics and m > 0:
            cond.update(metrics.summarize_triads(
                metrics.triad_diagnostics(X, te, triads, structure, cfg.history_k)))

        def add(method, threshold, net, raw=None):
            rec = dict(cond)
            rec.update({"method": method, "threshold": threshold})
            rec.update(_network_record(cfg, structure, true_scores, net, raw, true_scores_in))
            records.append(rec)

        add("te", f"z{cfg.z:g}", te_mod.threshold_zscore(te, cfg.z, include_diagonal=cfg.legacy), te)
        for z in cfg.z_sweep:
            if z != cfg.z:
                add("te", f"z{z:g}", te_mod.threshold_zscore(te, z, include_diagonal=cfg.legacy), te)
        if cfg.topk:
            add("te", "topk_gt", te_mod.threshold_topk(te, gt_edges), te)
        if cfg.fdr_method == "analytic":
            p = te_mod.analytic_pvalue_matrix(te, X, cfg.history_k, base_states)
        elif cfg.fdr_method == "surrogate":
            sig_rng = np.random.default_rng([seed, ci, 7])
            p = te_mod.surrogate_pvalues(X, te, cfg.n_surrogates, cfg.history_k, base_states, sig_rng)
        elif cfg.fdr_method != "none":
            raise ValueError(f"unknown fdr_method {cfg.fdr_method!r}")
        if cfg.fdr_method != "none":
            add("te", f"fdr{cfg.fdr_alpha:g}_{cfg.fdr_method}",
                te_mod.threshold_significance(te, p, cfg.fdr_alpha), te)
        if cfg.multivariate:
            mte, _ = te_mod.multivariate_te_network(
                X, k=cfg.history_k, max_sources=cfg.mte_max_sources, n_perm=cfg.mte_n_perm,
                base=base_states, rng=np.random.default_rng([seed, ci, 13]), test=cfg.mte_test)
            add("mte", cfg.mte_test, mte)

        if cfg.baselines:
            lc = baselines.lagged_correlation_scores(X)
            add("lagcorr", f"z{cfg.z:g}", te_mod.threshold_zscore(lc, cfg.z), lc)
            for name, scores in (("volume", baselines.message_volume_scores(series)),
                                 ("random", baselines.random_scores(cfg.nodes, np.random.default_rng([seed, ci, 11])))):
                rec = dict(cond)
                rec.update({"method": name, "threshold": "none",
                            "spearman": metrics.rank_correlation(true_scores, scores)})
                records.append(rec)

        if cfg.keep_matrices:
            artifacts["conditions"][m] = {"series": series, "te": te}
    return records, artifacts
