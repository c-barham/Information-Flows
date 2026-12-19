import numpy as np
import pandas as pd

from sim_v4.pipeline import TrialConfig, run_trial


def _small(**kw):
    base = dict(nodes=30, time_steps=600, in_degree=2, P=0.3, Qmax=0.6,
                triad_counts=(0, 3, 6), z_sweep=(1.5, 2.5), fdr_method="surrogate",
                n_surrogates=5)
    base.update(kw)
    return TrialConfig(**base)


def test_trial_records_and_determinism():
    recs_a, art = run_trial(_small(), seed=123)
    recs_b, _ = run_trial(_small(), seed=123)
    a, b = pd.DataFrame(recs_a), pd.DataFrame(recs_b)
    pd.testing.assert_frame_equal(a, b)
    methods = set(zip(a["method"], a["threshold"]))
    assert {("te", "z2"), ("te", "z1.5"), ("te", "z2.5"), ("te", "topk_gt"), ("te", "fdr0.05_surrogate"),
            ("lagcorr", "z2"), ("volume", "none"), ("random", "none")} <= methods
    assert set(a["n_triads"]) == {0, 3, 6}
    te_rows = a[(a.method == "te") & (a.threshold == "z2")]
    assert te_rows["spearman"].between(-1, 1).all() or te_rows["spearman"].isna().any()
    assert (te_rows["tp"] + te_rows["fn"] == te_rows["gt_edges"]).all()
    topk = a[(a.method == "te") & (a.threshold == "topk_gt")]
    assert (topk["n_edges"] == topk["gt_edges"]).all()
    with_triads = te_rows[te_rows.n_triads > 0]
    assert with_triads["triad_mean_te_c0"].notna().all()
    assert (te_rows[te_rows.n_triads == 0]["triad_message_share"] == 0).all()


def test_different_seeds_differ():
    a = pd.DataFrame(run_trial(_small(fdr_method="none"), seed=1)[0])
    b = pd.DataFrame(run_trial(_small(fdr_method="none"), seed=2)[0])
    assert not np.allclose(a["mean_messages"], b["mean_messages"])


def test_innovation_shared_across_conditions():
    cfg = _small(fdr_method="none", keep_matrices=True, triad_counts=(0, 6))
    _, art = run_trial(cfg, seed=5)
    s0 = art["conditions"][0]["series"]
    s6 = art["conditions"][6]["series"]
    # the root (node 0) only receives innovation unless it is a triad target
    if 0 not in art["triads"][0][:6]:
        np.testing.assert_array_equal(s0[0], s6[0])


def test_legacy_mode_runs():
    recs, _ = run_trial(_small(legacy=True, fdr_method="none", z_sweep=()), seed=9)
    df = pd.DataFrame(recs)
    assert df["legacy"].all()


def test_xor_and_synergy_modes_run():
    for mode in ("xor", "synergy"):
        recs, _ = run_trial(_small(triad_mode=mode, fdr_method="none"), seed=4)
        df = pd.DataFrame(recs)
        assert set(df["condition_mode"]) == {"none", mode}


def test_analytic_fdr_and_coarse_grained_variant():
    recs, _ = run_trial(_small(fdr_method="analytic", discretization="coarse4", history_k=2,
                               multivariate=True), seed=6)
    df = pd.DataFrame(recs)
    assert {("te", "fdr0.05_analytic"), ("mte", "analytic")} <= set(zip(df.method, df.threshold))
    assert (df["discretization"] == "coarse4").all()
