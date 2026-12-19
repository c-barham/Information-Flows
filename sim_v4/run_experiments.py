"""Grid driver for the revision experiments.

Usage::

    python -m sim_v4.run_experiments smoke            # quick end-to-end check
    python -m sim_v4.run_experiments E0 --workers 8   # main grid
    python -m sim_v4.run_experiments E0 E1 E3c --workers 8
    python -m sim_v4.run_experiments E0 --combine-only

Each (variant, in-degree, P, Qmax) cell is one task that runs all its trials and writes
``output_v4/<EXP>/parts/<cell>.csv.gz``. Finished cells are skipped on re-runs, so an
interrupted run resumes where it stopped (``--overwrite`` recomputes). At the end the
parts are combined into ``output_v4/<EXP>/records.csv.gz``.

Seeds depend only on (base seed, in-degree, P, Qmax, trial), never on the variant or
experiment, so trial i of a cell has the same graph, triads and innovation draws in
every experiment. E1 (XOR) and E3d/E3e are therefore paired with E0.
"""

from __future__ import annotations

import os

# one BLAS thread per worker process (set before numpy is imported)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np
import pandas as pd

from .pipeline import TrialConfig, run_trial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = os.path.join(ROOT, "output_v4")  # not "results": Windows paths are case-insensitive and Results/ exists
BASE_SEED = 20261211

P_FULL = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
Q_FULL = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
P_SUB = (0.1, 0.4, 0.7)
Q_SUB = (0.3, 0.6, 0.9)
D_ALL = (1, 2, 3)

FULL = dict(P=P_FULL, Q=Q_FULL, d=D_ALL)
SUBSET = dict(P=P_SUB, Q=Q_SUB, d=D_ALL)

# Each experiment: grid, trials, shared TrialConfig overrides, and named variants
# (each a dict of further overrides). See the revision plan for the purpose of each.
EXPERIMENTS = {
    "E0": dict(desc="Main grid, monotone (geometric-mean) triads, all metrics and baselines",
               grid=FULL, trials=50,
               base=dict(triad_mode="geomean", z_sweep=(1.0, 1.5, 2.5, 3.0)),
               variants={"main": {}}),
    "E1": dict(desc="Main grid with synergistic triads (interaction-only rule) and plain XOR",
               grid=FULL, trials=50,
               base=dict(),
               variants={"synergy": dict(triad_mode="synergy"), "xor": dict(triad_mode="xor")}),
    "E2": dict(desc="Pairwise vs greedy multivariate TE on a subset",
               grid=SUBSET, trials=20,
               base=dict(triad_counts=(0, 20), multivariate=True, mte_test="analytic"),
               variants={m: dict(triad_mode=m) for m in ("geomean", "synergy", "xor")}),
    "E3b": dict(desc="Significance-based (analytic BH-FDR) edge selection vs fixed z threshold",
                grid=FULL, trials=20,
                base=dict(triad_counts=(0, 20), fdr_method="analytic", baselines=False,
                          triad_diagnostics=False),
                variants={"main": {}}),
    "E3c": dict(desc="Series length sensitivity",
                grid=FULL, trials=30,
                base=dict(triad_counts=(0, 20), baselines=False, triad_diagnostics=False, topk=True),
                variants={f"T{T}": dict(time_steps=T) for T in (1000, 2000, 4000, 8000, 16000)}),
    "E3d": dict(desc="Discretization and history length",
                grid=FULL, trials=20,
                base=dict(triad_counts=(0, 20), baselines=False, triad_diagnostics=False),
                variants={"binary_k2": dict(discretization="binary", history_k=2),
                          "coarse4_k1": dict(discretization="coarse4", history_k=1),
                          "coarse4_k2": dict(discretization="coarse4", history_k=2)}),
    "E3e": dict(desc="Triad strength fixed at 0.5 (decoupled from Qmax)",
                grid=FULL, trials=20,
                base=dict(triad_counts=(0, 20), triad_strength=0.5, baselines=False),
                variants={"s0.5": {}}),
    "smoke": dict(desc="End-to-end smoke test of every feature",
                  grid=dict(P=(0.1, 0.7), Q=(0.3, 0.9), d=(1, 3)), trials=2,
                  base=dict(z_sweep=(1.5, 2.5), fdr_method="analytic", multivariate=True),
                  variants={m: dict(triad_mode=m) for m in ("geomean", "synergy", "xor")}),
}


def trial_seed(d, P, Q, trial, base_seed=BASE_SEED):
    """Deterministic 32-bit seed for one trial of one cell (independent of variant)."""
    ss = np.random.SeedSequence([base_seed, d, round(P * 100), round(Q * 100), trial])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def cell_name(variant, d, P, Q):
    return f"{variant}_d{d}_P{P:.1f}_Q{Q:.1f}"


def run_cell(exp_name, variant, d, P, Q, trials, overrides, part_path, base_seed):
    t0 = time.time()
    cfg = TrialConfig(in_degree=d, P=P, Qmax=Q, **overrides)
    cfg.extra = {"experiment": exp_name, "variant": variant}
    rows = []
    for i in range(trials):
        seed = trial_seed(d, P, Q, i, base_seed)
        recs, _ = run_trial(cfg, seed)
        for r in recs:
            r["trial"] = i
        rows.extend(recs)
    df = pd.DataFrame(rows)
    tmp = part_path + ".tmp"
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, part_path)
    return part_path, time.time() - t0


def combine(exp_dir):
    parts_dir = os.path.join(exp_dir, "parts")
    files = sorted(f for f in os.listdir(parts_dir) if f.endswith(".csv.gz"))
    if not files:
        print(f"no parts in {parts_dir}")
        return None
    df = pd.concat([pd.read_csv(os.path.join(parts_dir, f)) for f in files], ignore_index=True)
    out = os.path.join(exp_dir, "records.csv.gz")
    df.to_csv(out, index=False, compression="gzip")
    print(f"combined {len(files)} parts, {len(df)} rows -> {_rel(out)}")
    return out


def _rel(path):
    """Path relative to the repository root, so outputs carry no machine-specific paths."""
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:  # different drive on Windows
        return os.path.basename(path)


def write_manifest(exp_name, spec, exp_dir, args):
    import numba
    import scipy
    manifest = {
        "experiment": exp_name, "description": spec["desc"],
        "grid": spec["grid"], "trials": spec["trials"], "base": {k: list(v) if isinstance(v, tuple) else v
                                                                 for k, v in spec["base"].items()},
        "variants": spec["variants"], "base_seed": args.base_seed,
        "defaults": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(TrialConfig()).items()},
        "command": " ".join([_rel(sys.argv[0])] + sys.argv[1:]), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version, "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "numba": numba.__version__},
    }
    with open(os.path.join(exp_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)


def run_experiment(exp_name, args):
    spec = EXPERIMENTS[exp_name]
    exp_dir = os.path.join(args.out, exp_name)
    parts_dir = os.path.join(exp_dir, "parts")
    os.makedirs(parts_dir, exist_ok=True)
    if args.combine_only:
        return combine(exp_dir)
    write_manifest(exp_name, spec, exp_dir, args)
    trials = args.trials or spec["trials"]

    tasks = []
    for variant, vover in spec["variants"].items():
        overrides = {**spec["base"], **vover}
        for d in spec["grid"]["d"]:
            for P in spec["grid"]["P"]:
                for Q in spec["grid"]["Q"]:
                    path = os.path.join(parts_dir, cell_name(variant, d, P, Q) + ".csv.gz")
                    if os.path.exists(path) and not args.overwrite:
                        continue
                    tasks.append((exp_name, variant, d, P, Q, trials, overrides, path, args.base_seed))
    total = len(tasks)
    print(f"[{exp_name}] {spec['desc']}: {total} cells to run, {trials} trials each, "
          f"{args.workers} worker(s)")
    t0 = time.time()
    done = 0
    if args.workers <= 1:
        for task in tasks:
            _, sec = run_cell(*task)
            done += 1
            _progress(exp_name, done, total, t0, sec)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_cell, *task) for task in tasks]
            for fut in as_completed(futures):
                _, sec = fut.result()
                done += 1
                _progress(exp_name, done, total, t0, sec)
    return combine(exp_dir)


def _progress(exp, done, total, t0, sec):
    elapsed = time.time() - t0
    eta = elapsed / done * (total - done)
    print(f"[{exp}] {done}/{total} cells (last {sec:.1f}s), elapsed {elapsed / 60:.1f} min, "
          f"ETA {eta / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="+", choices=sorted(EXPERIMENTS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--trials", type=int, default=None, help="override the experiment's trial count")
    ap.add_argument("--out", default=OUT_ROOT)
    ap.add_argument("--base-seed", type=int, default=BASE_SEED)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--combine-only", action="store_true")
    args = ap.parse_args()
    for exp in args.experiments:
        run_experiment(exp, args)


if __name__ == "__main__":
    main()
