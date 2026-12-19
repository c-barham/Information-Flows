"""Regenerate the Figure 6/7 example: a 10-agent ground truth and its TE network.

The ground-truth topology is the in-degree-1 tree drawn in Figure 6 of the submitted
manuscript (0->1, 0->4, 1->2, 1->3, 1->6, 2->8, 3->5, 5->9, 6->7). Edge weights are drawn
as in Algorithm 1 (U[0.01, Qmax], then a random root-to-leaf walk set to 0.9). The
network is simulated without triads, a TE network is built with the main pipeline
(binarized activity, k = l = 1, mean + 2 SD of the off-diagonal TE values), and every
edge is classified as correct, missed, or false positive by type (Section 3.6 taxonomy).

To show that one example is not cherry-picked, the same network is also simulated
``--repeats`` times with independent seeds. The script reports how often each
false-positive edge appears and the mean precision and recall.

Usage::

    python -m sim_v4.example_figure                      # defaults below
    python -m sim_v4.example_figure --P 0.2 --Qmax 0.6 --seed 7 --repeats 200

Outputs:
    output_v4/figures/fig7_example.{png,pdf}
    output_v4/tables/fig7_example_edges.csv    edges of the shown example, with status
    output_v4/tables/fig7_example_repeats.csv  per-edge detection frequency over repeats
    output_v4/tables/fig7_example_caption.txt  numbers for the Figure 7 caption
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, deque

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from .make_outputs import AXIS, FIG, FP_CATS, FP_LABELS, INK, INK2, SERIES, TAB  # noqa: E402
from .metrics import GroundTruthStructure, edge_confusion  # noqa: E402
from .simulation import binarize, generate_innovation, simulate  # noqa: E402
from .te import te_matrix, threshold_topk, threshold_zscore  # noqa: E402

# Topology and layout of manuscript Figure 6.
FIG6_EDGES = [(0, 1), (0, 4), (1, 2), (1, 3), (1, 6), (2, 8), (3, 5), (5, 9), (6, 7)]
FIG6_POS = {1: (0.0, 0.0), 0: (1.0, 0.0), 4: (2.0, 0.0), 2: (-1.0, 0.0), 8: (-2.0, 0.0),
            6: (0.0, 1.0), 7: (-0.8, 1.6), 3: (0.0, -1.0), 5: (-0.8, -1.6), 9: (-1.8, -1.6)}
N = 10
CAT_COLOR = {c: SERIES[i] for i, c in enumerate(FP_CATS)}   # same colours as Fig. 11


def example_weights(rng, Qmax, path_weight=0.9):
    """Figure 6 topology with Algorithm 1 weights and a random strong root-to-leaf path."""
    g = np.zeros((N, N))
    for i, j in FIG6_EDGES:
        g[i, j] = rng.uniform(0.01, Qmax)
    pos, path = 0, deque([0])
    while g[pos].sum() > 0:
        child = rng.permutation(g[pos].nonzero()[0])[0]
        g[pos, child] = path_weight
        pos = child
        path.append(child)
    return g, list(path)


def reconstruct(weights, P, T, rng, z=2.0):
    """Returns the TE matrix, the mean + z SD network and the top-|E_GT| network."""
    innovation = generate_innovation(rng, N, T, P)
    series, _ = simulate(weights, innovation, rng)
    X = binarize(series)
    te = te_matrix(X)
    pred = threshold_zscore(te, z) > 0
    topk = threshold_topk(te, int((np.asarray(weights) > 0).sum())) > 0
    return te, pred, topk


def classify_edges(weights, te, pred):
    s = GroundTruthStructure.build(weights)
    rows = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            g, p = bool(s.gt[i, j]), bool(pred[i, j])
            if not (g or p):
                continue
            status = "correct" if g and p else ("missed" if g else s.classify(i, j))
            rows.append({"source": i, "target": j, "gt_weight": float(weights[i, j]),
                         "te_bits": float(te[i, j]), "status": status})
    return pd.DataFrame(rows)


def _arrow(ax, p, q, color, lw, ls="-", rad=0.0, z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=lw, ls=ls,
                                 color=color, shrinkA=10, shrinkB=10,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


def _nodes(ax):
    for n, (x, y) in FIG6_POS.items():
        ax.scatter([x], [y], s=260, c="white", edgecolors=INK, linewidths=1.0, zorder=3)
        ax.text(x, y, str(n), ha="center", va="center", fontsize=8, color=INK, zorder=4)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.0, 2.0)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_reconstruction(ax, edges):
    shown = {(r.source, r.target) for r in edges.itertuples() if r.status != "missed"}
    used = set()
    for r in edges.itertuples():
        i, j = r.source, r.target
        rad = 0.25 if (j, i) in shown else 0.0   # separate i->j from j->i
        if r.status == "correct":
            _arrow(ax, FIG6_POS[i], FIG6_POS[j], INK, 1.2, rad=rad)
        elif r.status == "missed":
            _arrow(ax, FIG6_POS[i], FIG6_POS[j], AXIS, 1.0, ls=(0, (2, 2)), rad=rad, z=1)
        else:
            # false positives are drawn curved so they do not pass through other nodes
            _arrow(ax, FIG6_POS[i], FIG6_POS[j], CAT_COLOR[r.status], 1.6, rad=rad or -0.3)
        used.add(r.status)
    _nodes(ax)
    return used


def draw(path, panels, out_name):
    """``panels``: list of (title, edges DataFrame) for the reconstructions."""
    fig, axes = plt.subplots(1, 1 + len(panels), figsize=(3.4 * (1 + len(panels)), 3.0),
                             constrained_layout=True)
    strong = set(zip(path[:-1], path[1:]))
    for i, j in FIG6_EDGES:
        _arrow(axes[0], FIG6_POS[i], FIG6_POS[j], INK, 2.0 if (i, j) in strong else 1.0)
    _nodes(axes[0])
    axes[0].set_title("A   Ground truth (thick: strong path)", loc="left")
    used = set()
    for k, (ax, (title, edges)) in enumerate(zip(axes[1:], panels)):
        used |= _draw_reconstruction(ax, edges)
        ax.set_title(f"{'BCDEFG'[k]}   {title}", loc="left")

    handles = [Line2D([], [], color=INK, lw=1.2, label="Correct edge")]
    if "missed" in used:
        handles.append(Line2D([], [], color=AXIS, lw=1.0, ls=(0, (2, 2)), label="Missed edge"))
    handles += [Line2D([], [], color=CAT_COLOR[c], lw=1.6, label=f"False positive: {FP_LABELS[c]}")
                for c in FP_CATS if c in used]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.10),
               ncol=min(4, len(handles)), fontsize=7)
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{out_name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def _describe(edges):
    fps = edges[~edges.status.isin(["correct", "missed"])]
    missed = edges[edges.status == "missed"]
    fp_txt = "; ".join(f"{r.source}->{r.target} ({FP_LABELS[r.status]})" for r in fps.itertuples())
    miss_txt = ", ".join(f"{r.source}->{r.target} (w={r.gt_weight:.2f})" for r in missed.itertuples())
    return fp_txt or "none", miss_txt or "none"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--P", type=float, default=0.2)
    ap.add_argument("--Qmax", type=float, default=0.6)
    ap.add_argument("--T", type=int, default=4000)
    ap.add_argument("--z", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--repeats", type=int, default=200)
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    weights, path = example_weights(rng, a.Qmax)
    te, pred, topk = reconstruct(weights, a.P, a.T, rng, a.z)
    rules = {"z": ("TE network, mean + 2 SD (main rule)", pred),
             "topk": (f"TE network, top {len(FIG6_EDGES)} edges (oracle density)", topk)}
    edges = {k: classify_edges(weights, te, p) for k, (_, p) in rules.items()}
    draw(path, [(rules[k][0], edges[k]) for k in rules], "fig7_example")

    # Repeats: same weights, independent innovation and propagation draws.
    stats = {k: {"fp": Counter(), "prec": [], "rec": [], "det": np.zeros((N, N))} for k in rules}
    for child in np.random.SeedSequence((a.seed, 1)).spawn(a.repeats):
        te_r, pred_r, topk_r = reconstruct(weights, a.P, a.T, np.random.default_rng(child), a.z)
        for k, p in (("z", pred_r), ("topk", topk_r)):
            st = stats[k]
            st["det"] += p
            c = edge_confusion(weights, p)
            st["prec"].append(c["precision"])
            st["rec"].append(c["recall"])
            for row in classify_edges(weights, te_r, p).itertuples():
                if row.status not in ("correct", "missed"):
                    st["fp"][(row.source, row.target, row.status)] += 1

    s = GroundTruthStructure.build(weights)
    rep = []
    for k in rules:
        for i in range(N):
            for j in range(N):
                if i != j and stats[k]["det"][i, j] > 0:
                    rep.append({"rule": k, "source": i, "target": j,
                                "type": "ground truth" if s.gt[i, j] else s.classify(i, j),
                                "gt_weight": float(weights[i, j]),
                                "detection_rate": stats[k]["det"][i, j] / a.repeats})
    rep = pd.DataFrame(rep).sort_values(["rule", "type", "detection_rate"],
                                        ascending=[True, True, False])

    os.makedirs(TAB, exist_ok=True)
    pd.concat([e.assign(rule=k) for k, e in edges.items()]).to_csv(
        os.path.join(TAB, "fig7_example_edges.csv"), index=False)
    rep.to_csv(os.path.join(TAB, "fig7_example_repeats.csv"), index=False)

    lines = [f"Parameters: P={a.P}, Qmax={a.Qmax}, T={a.T}, z={a.z}, seed={a.seed}",
             f"Strong path: {' -> '.join(map(str, path))}",
             "Edge weights: " + ", ".join(f"{i}->{j}={weights[i, j]:.2f}" for i, j in FIG6_EDGES)]
    for k, (title, p) in rules.items():
        c = edge_confusion(weights, p)
        fp_txt, miss_txt = _describe(edges[k])
        st = stats[k]
        lines += [
            "",
            f"[{title}]",
            f"Shown example: {c['n_edges']} TE edges; {c['tp']} correct, {c['fp']} false positive, "
            f"{c['fn']} missed (precision {c['precision']:.2f}, recall {c['recall']:.2f}).",
            f"False positives: {fp_txt}",
            f"Missed: {miss_txt}",
            f"Over {a.repeats} repeat simulations: mean precision {np.nanmean(st['prec']):.2f}, "
            f"mean recall {np.nanmean(st['rec']):.2f}.",
            "Most frequent false positives: " + ("; ".join(
                f"{i}->{j} ({FP_LABELS[cat]}, {n / a.repeats:.0%})"
                for (i, j, cat), n in st["fp"].most_common(5)) or "none"),
        ]
    with open(os.path.join(TAB, "fig7_example_caption.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

