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
    output_v4/figures/fig7_example.{eps,pdf,png}  (and manuscript/Fig7.*)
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

from .make_outputs import FP_CATS, FP_LABELS, INK, INK2, SERIES, TAB, W_FULL, panel, save  # noqa: E402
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


# Line styles in addition to colour (accessibility): one dash pattern per false-positive type.
CAT_DASH = {c: d for c, d in zip(FP_CATS, [(0, (4, 1.5)), (0, (4, 1.2, 1, 1.2)), (0, (1.2, 1.2)),
                                           (0, (5, 1, 1, 1, 1, 1)), (0, (6, 1.5, 1.5, 1.5)),
                                           (0, (2.5, 1)), (0, (7, 1.2))])}
MISSED_DASH = (0, (1, 2))
NODE_S = 130          # marker area (pt^2): ~4 mm circles at 119 mm width
SHRINK = 6.5          # arrow ends stop at the circle edge (pt)


def _control(p, q, rad):
    """Control point of matplotlib's arc3 connection (equal-aspect axes)."""
    (x1, y1), (x2, y2) = p, q
    return np.array([(x1 + x2) / 2 + rad * (y2 - y1), (y1 + y2) / 2 - rad * (x2 - x1)])


def _arrow(ax, p, q, color, lw, ls="-", rad=0.0, z=2, shrink=SHRINK, head=7):
    """Arrow from p to q; for dashed lines the head is drawn solid on top of the shaft."""
    conn = f"arc3,rad={rad}"
    if ls == "-":
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw,
                                     color=color, shrinkA=shrink, shrinkB=shrink,
                                     connectionstyle=conn, zorder=z))
        return
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-", lw=lw, ls=ls, color=color,
                                 shrinkA=shrink, shrinkB=shrink + 1.5, connectionstyle=conn,
                                 zorder=z))
    q = np.asarray(q, float)
    t = q - _control(p, q, rad)                 # tangent at the arrow's end
    start = q - 0.3 * t / np.linalg.norm(t)
    ax.add_patch(FancyArrowPatch(tuple(start), tuple(q), arrowstyle="-|>", mutation_scale=head,
                                 lw=lw, color=color, shrinkA=0, shrinkB=shrink, zorder=z))


def _clear_rad(p, q, pos, options=(-0.3, 0.3, -0.2, 0.2, -0.12, 0.12, -0.45, 0.45)):
    """The arc bend that keeps the curve furthest from the other nodes."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    others = np.array([v for v in pos.values()
                       if not (np.allclose(v, p) or np.allclose(v, q))])
    ts = np.linspace(0.1, 0.9, 33)[:, None]

    def clearance(rad):
        c = _control(p, q, rad)
        curve = (1 - ts) ** 2 * p + 2 * (1 - ts) * ts * c + ts ** 2 * q
        return np.min(np.linalg.norm(curve[:, None, :] - others[None], axis=2))
    return max(options, key=clearance)


def _nodes(ax, pos=FIG6_POS, xlim=(-2.4, 2.4), ylim=(-1.9, 1.9), s=NODE_S, lw=0.8):
    for n, (x, y) in pos.items():
        ax.scatter([x], [y], s=s, c="white", edgecolors=INK, linewidths=lw, zorder=3)
        ax.text(x, y, str(n), ha="center", va="center", color=INK, zorder=4)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_reconstruction(ax, edges):
    shown = {(r.source, r.target) for r in edges.itertuples() if r.status != "missed"}
    used = set()
    for r in edges.itertuples():
        i, j = r.source, r.target
        rad = 0.25 if (j, i) in shown else 0.0   # separate i->j from j->i
        if r.status == "correct":
            _arrow(ax, FIG6_POS[i], FIG6_POS[j], INK, 0.9, rad=rad)
        elif r.status == "missed":
            _arrow(ax, FIG6_POS[i], FIG6_POS[j], INK2, 0.8, ls=MISSED_DASH, rad=rad, z=1)
        else:
            # false positives are drawn curved so they do not pass through other nodes
            _arrow(ax, FIG6_POS[i], FIG6_POS[j], CAT_COLOR[r.status], 1.3, ls=CAT_DASH[r.status],
                   rad=rad or _clear_rad(FIG6_POS[i], FIG6_POS[j], FIG6_POS))
        used.add(r.status)
    _nodes(ax)
    return used


def draw(path, panels, out_name):
    """``panels``: list of (title, edges DataFrame) for the reconstructions (at most 2).

    2 x 2 grid at the journal width: (a) ground truth, (b) and (c) reconstructions, and
    the legend in the fourth cell.
    """
    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 3.75), constrained_layout=True)
    axes = axes.flat
    strong = set(zip(path[:-1], path[1:]))
    for i, j in FIG6_EDGES:
        _arrow(axes[0], FIG6_POS[i], FIG6_POS[j], INK, 1.8 if (i, j) in strong else 0.8)
    _nodes(axes[0])
    axes[0].set_title(f"{panel(0)} Ground truth", loc="left")
    used = set()
    for k, (title, edges) in enumerate(panels):
        used |= _draw_reconstruction(axes[1 + k], edges)
        axes[1 + k].set_title(f"{panel(1 + k)} {title}", loc="left")

    handles = [Line2D([], [], color=INK, lw=1.8, label="Strong path (ground truth)"),
               Line2D([], [], color=INK, lw=0.9, label="Correct edge")]
    if "missed" in used:
        handles.append(Line2D([], [], color=INK2, lw=0.8, ls=MISSED_DASH, label="Missed edge"))
    handles += [Line2D([], [], color=CAT_COLOR[c], lw=1.3, ls=CAT_DASH[c],
                       label=f"False positive: {FP_LABELS[c].lower() if c != 'triad_direct' else FP_LABELS[c]}")
                for c in FP_CATS if c in used]
    leg_ax = axes[3]
    leg_ax.axis("off")
    leg_ax.legend(handles=handles, loc="center left", handlelength=2.6, borderaxespad=0)
    save(fig, out_name)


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
    short = {"z": "TE, mean + 2 SD", "topk": f"TE, top {len(FIG6_EDGES)} edges"}
    edges = {k: classify_edges(weights, te, p) for k, (_, p) in rules.items()}
    draw(path, [(short[k], edges[k]) for k in rules], "fig7_example")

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

