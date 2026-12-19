# sim_v4 — revised simulation and analysis pipeline

This is the code for the JCSS revision. `sim_v3/social_media_data_sim_v3.py` produced the submitted results and stays unchanged.

## Setup
From the repository root, install the dependencies with `pip install -r requirements.txt`. The list is numpy, scipy, pandas, numba, networkx, matplotlib, seaborn, pyinform and pytest. Run all commands from the repository root.

```
python -m pytest sim_v4/tests -q
python -m sim_v4.regression_check --trials 20 --time-steps 4000
```

## Running the experiments
```
python -m sim_v4.run_experiments smoke --workers 12        # about 1.5 min end to end
python -m sim_v4.run_experiments E0 E1 E2 E3b E3c E3d E3e --workers 30
python -m sim_v4.make_outputs                               # figures, tables, numbers.tex
python -m sim_v4.make_outputs --source smoke                # layout check on the smoke run
```

| Experiment | What it covers (reviewer comment) | Cost (CPU-hours, estimated) |
|---|---|---|
| E0 | Main grid with geometric-mean triads: rank correlation, edge P/R/F1, AUROC, false-positive types, baselines, a z-threshold sweep, top-\|E_GT\| edges, and in-edge Katz (M1, M3, M4) | ~2.7 |
| E1 | Synergistic (interaction-only) and plain XOR triads on the main grid (M2) | ~5 |
| E2 | Pairwise vs. greedy multivariate TE (analytic test), subset grid (M2) | ~2–3 |
| E3b | BH-FDR edge selection with analytic p-values (M3) | <1 |
| E3c | Series length T = 1k–16k (M3) | ~3 |
| E3d | Counts coarse-grained to 0/1/2/3+ messages, and history k = 2 (M3) | <1 |
| E3e | Triad strength fixed at 0.5, decoupled from Qmax (M3) | ~1 |

- **Results:** each cell is written to `output_v4/<EXP>/parts/` as soon as it finishes, so re-running resumes an interrupted job. `records.csv.gz` holds one row per trial × triad condition × method × threshold.
- **Pairing:** seeds depend only on (in-degree, P, Qmax, trial), so the experiments are paired with one another.
- **Outputs:** `make_outputs.py` writes `output_v4/figures`, `output_v4/tables` (CSV, plus LaTeX tabulars for Tables 1–3) and `output_v4/numbers.tex`, a file of macros for `\input` in Overleaf. `example_figure.py` (Figure 7) and `diagram_figures.py` (Figures 1 and 6) complete the figure set.
- **Figure format:** each figure is written as EPS, PDF and PNG (600 dpi preview). Figures are drawn at the journal's final size (119 mm wide, at most 195 mm high; 160 mm for the wide supplementary heatmaps) with 8 pt Arial, embedded TrueType fonts, lowercase panel labels, and hatching or line styles in addition to colour. Copies under the journal's names (`Fig1`, `Fig6`–`Fig18`, `FigS1a`–`FigS8f`) go to `output_v4/figures/manuscript/`.

### Two design notes
- **Significance testing uses analytic p-values.** Under the null, 2·n·ln2·TE is asymptotically χ²-distributed. With 9,900 candidate edges, BH-FDR needs p-values near 5×10⁻⁶, which no feasible number of surrogates can resolve. Surrogate testing is still available (`fdr_method="surrogate"`, `mte_test="permutation"`). A unit test checks that the analytic test's false-positive rate is about 5% at α = 0.05.
- **Plain XOR is synergistic only when contributors are active about half the time.** At low activity it behaves like OR, which each contributor alone can predict. The `synergy` rule keeps the pairwise dependence at zero for any activity rate (see `simulation.simulate`).

## Provenance of the submitted results
The `output/test_heatmaps_18_DAG{d}_v{n}` folders hold the v3 runs. Only the CSV results of the `_v2` runs, which are the submitted figures, are included in this repository. Legacy-mode reruns of the control condition match the folders as follows:

| folder suffix | time steps |
|---|---|
| `_v0` | 1000 |
| `_v1` | 2000 |
| `_v2` | 4000 (the submitted figures) |
| `_v3` | 8000 |

At T = 4000 the legacy rerun gives 0.929, 0.758 and 0.239, against the submitted 0.925, 0.756 and 0.244. These are the control values at P = 0.7, Qmax = 0.9 for in-degrees 1, 2 and 3.

## Settings (as in v3 unless noted)
- **Network:** N = 100 agents. Ground-truth edge weights are U[0.01, Qmax). A high-influence path has weight 0.9.
- **Propagation:** each incoming message is forwarded with probability w. At most 100 messages per parent per step are considered.
- **Triads:**
  - `geomean`: ⌊√(max(c₁, 0.1) · max(c₂, 0.1))⌋ checks with success probability s.
  - `xor`: one check with probability s when exactly one contributor was active.
  - s = Qmax unless `triad_strength` is set.
- **TE:** plug-in estimator on binarized series (active vs. inactive), target history k = 1, source history l = 1, log base 2. `te[i, j]` = T_{i→j}, which is also the edge i → j of the TE network.
- **Threshold:** mean + 2·SD of the off-diagonal TE values. v3 included the diagonal; `legacy=True` restores that.
- **Katz centrality:** x = (I − αA)⁻¹β·1 with A[i, j] = weight of i → j (out-edges), α = 0.1, β = 1, on the weighted network.
- **Pairing (new):** within a trial, all triad conditions share the graph, the nested triads and the innovation draws. `legacy=True` draws them independently, as v3 did.
