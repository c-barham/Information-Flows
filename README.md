# Information Flows: simulation code for "A Simulation-Based Response to Critiques of Transfer Entropy"

This repository contains the simulation and analysis code for the paper by C. Barham, A. Mantzaris and I. Garibay, under revision at the *Journal of Computational Social Science*.

In the simulation, agents on random directed acyclic influence networks exchange messages in a Bass-type diffusion process. Some agents also take part in triadic (higher-order) interactions. The code reconstructs transfer entropy (TE) networks from the simulated activity and compares them with the known ground truth.

## Contents

| Path | What it is |
|---|---|
| `sim_v4/` | The revised pipeline used for the revision (simulation, TE estimators, baselines, metrics, experiment driver, figure and table generation, and unit tests). See [`sim_v4/README.md`](sim_v4/README.md). |
| `output_v4/` | Outputs of the revision experiments: per-trial records (`<EXP>/records.csv.gz`), run manifests, figures, tables, and `numbers.tex` (the LaTeX macros for every number in the paper). |
| `sim_v3/` | `social_media_data_sim_v3.py`, the script that produced the results in the originally submitted manuscript, kept unchanged, with its environment files. |
| `output/test_heatmaps_18_DAG{1,2,3}_v2/` | The CSV results of the original v3 runs behind the submitted figures (T = 4000). |
| `legacy/` | Earlier development versions of the simulation (v0–v2), kept for completeness. They are not used by the revision. |

## Installation

Python 3.12 is used:

```
pip install -r requirements.txt
```

Run all commands from the repository root.

## Reproducing the results

```
python -m pytest sim_v4/tests -q                                # unit tests
python -m sim_v4.run_experiments E0 E1 E2 E3b E3c E3d E3e --workers 30
python -m sim_v4.make_outputs                                   # figures, tables, numbers.tex
python -m sim_v4.example_figure                                 # Figure 7
python -m sim_v4.diagram_figures                                # Figures 1 and 6 (network diagrams)
python -m sim_v4.regression_check --trials 20 --time-steps 4000 # legacy mode vs. submitted v3 results
```

- **Without rerunning the experiments:** `make_outputs` regenerates every figure and table from the committed records.
- **Runtime:** the full experiment run takes roughly 15–20 CPU-hours.
- **Seeds:** all random numbers derive from recorded seeds, so reruns reproduce the records exactly.

## Provenance

The original code was published at `https://github.com/mahrab/Investigating-the-robustness-of-Transfer-Entropy-through-Synthetic-Data`. That repository can no longer be maintained, because access to its account was lost.
- `sim_v3/social_media_data_sim_v3.py` is byte-identical to the file in that repository's commit `9994c38` (2024-05-07).
- This repository starts a new history and does not carry over the old commits.

## Citation

See [`CITATION.cff`](CITATION.cff). The archived release has a Zenodo DOI.

## License

See [`LICENSE`](LICENSE).
