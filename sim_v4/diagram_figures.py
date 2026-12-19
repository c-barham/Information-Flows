"""Vector redraws of the network diagrams in Figures 1 and 6 (black-and-white line art).

Figure 1 shows example ground-truth networks with in-degree 1, 2 and 3; Figure 6 is the
in-degree-1 network used for the worked example of Figure 7. Node positions and edges
are transcribed from the submitted figures. Lettering is 8 pt Arial and lines are at
least 0.8 pt, drawn at final size (Figure 1: 119 mm wide; Figure 6: 63 mm wide).

Usage::

    python -m sim_v4.diagram_figures

Outputs:
    output_v4/figures/manuscript/Fig1.{eps,pdf,png}
    output_v4/figures/manuscript/Fig6.{eps,pdf,png}
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .example_figure import FIG6_EDGES, _arrow  # noqa: E402
from .make_outputs import FIG, H_MAX, INK, MM, W_FULL, panel  # noqa: E402

# Pixel positions (x right, y down) transcribed from the submitted Figure 1.
PANEL_A = {7: (155, 40), 6: (265, 130), 8: (40, 237), 2: (152, 237), 1: (265, 237),
           0: (377, 237), 4: (490, 237), 3: (265, 340), 9: (40, 430), 5: (152, 430)}
PANEL_B = {7: (712, 40), 2: (825, 130), 8: (598, 237), 6: (712, 237), 1: (825, 237),
           0: (937, 237), 4: (1050, 237), 3: (825, 340), 9: (598, 430), 5: (712, 430)}
PANEL_C = {4: (1245, 72), 2: (1485, 72), 7: (1718, 72), 1: (1160, 230), 0: (1810, 230),
           6: (1245, 405), 3: (1485, 405), 5: (1718, 405)}
EDGES_B = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 5), (1, 6), (2, 6), (2, 7),
           (3, 4), (3, 5), (5, 8), (5, 9), (6, 7), (6, 8), (8, 9)]
EDGES_C = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 7), (1, 2), (1, 3), (1, 4), (1, 5),
           (1, 6), (2, 3), (2, 4), (2, 6), (2, 7), (3, 5), (3, 6), (6, 7)]

NODE_S = 130     # ~4 mm circles
LW = 0.8         # line width (pt); the journal minimum is 0.3 pt
MARGIN = 2.5     # mm


def _draw(ax, pos, edges):
    for i, j in edges:
        _arrow(ax, pos[i], pos[j], INK, LW, shrink=6.5, head=7)
    for n, (x, y) in pos.items():
        ax.scatter([x], [y], s=NODE_S, c="white", edgecolors=INK, linewidths=LW, zorder=3)
        ax.text(x, y, str(n), ha="center", va="center", color=INK, zorder=4)


def _to_mm(pos, x0, y_bottom, scale, stretch, offset):
    """Pixels -> mm (y up). ``stretch`` spaces the rows further apart than the original."""
    return {n: (offset[0] + (x - x0) * scale, offset[1] + (y_bottom - y) * scale * stretch)
            for n, (x, y) in pos.items()}


def _save(fig, name):
    out = os.path.join(FIG, "manuscript", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    w, h = fig.get_size_inches()
    assert w <= W_FULL + 1e-6 and h <= H_MAX, (name, w / MM, h / MM)
    for ext in ("eps", "pdf", "png"):
        fig.savefig(f"{out}.{ext}")       # no tight bbox: the canvas is the final size
    plt.close(fig)
    print(f"  {name}: {w / MM:.0f} x {h / MM:.0f} mm")


def _canvas(width_mm, height_mm):
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def figure1():
    width = W_FULL / MM
    scale = (width - 2 * MARGIN) / (1810 - 40)
    stretch = 1.35
    height = 43.0
    fig, ax = _canvas(width, height)
    for k, (pos, edges, x_label) in enumerate([(PANEL_A, FIG6_EDGES, 0), (PANEL_B, EDGES_B, 560),
                                               (PANEL_C, EDGES_C, 1125)]):
        _draw(ax, _to_mm(pos, 40, 430, scale, stretch, (MARGIN, MARGIN)), edges)
        ax.text(MARGIN + (x_label - 40) * scale if k else 0.5, height - 0.8, panel(k),
                ha="left", va="top")
    _save(fig, "Fig1")


def figure6():
    width = 63.0
    scale = (width - 2 * MARGIN) / (490 - 40)
    height = (430 - 40) * scale + 2 * MARGIN
    fig, ax = _canvas(width, height)
    _draw(ax, _to_mm(PANEL_A, 40, 430, scale, 1.0, (MARGIN, MARGIN)), FIG6_EDGES)
    _save(fig, "Fig6")


def main():
    figure1()
    figure6()


if __name__ == "__main__":
    main()
