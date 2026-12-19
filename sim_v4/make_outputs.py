"""Figures, tables and LaTeX number macros from ``output_v4/<EXP>/records.csv.gz``.

Usage::

    python -m sim_v4.make_outputs            # everything available
    python -m sim_v4.make_outputs --only E0 E3c
    python -m sim_v4.make_outputs --source smoke   # treat the smoke run as E0/E1/E2 (layout check)

Writes ``output_v4/figures/*.eps|pdf|png``, ``output_v4/tables/*.csv|tex`` and
``output_v4/numbers.tex``. Figures used in the manuscript are also written under their
manuscript names to ``output_v4/figures/manuscript/`` (``Fig8.eps`` etc.).

Figures follow the journal's artwork guidelines: drawn at final size (119 mm wide, at most
195 mm high; supplementary figures up to 160 mm wide), 8 pt Arial lettering, embedded
TrueType fonts (Type 42), lowercase panel letters, hatching in addition to colour, and
EPS (preferred vector format) plus PDF and 600 dpi PNG. Every number quoted in the manuscript should come from these
files (``\\input{numbers.tex}`` in Overleaf), so table captions and text cannot drift
from the results again (reviewer minor comments 1-3).

Conventions: a "cell" is one (in-degree, triad level, P, Qmax) combination; cell values
are means over trials. "Fraction of cells >= r" counts cells whose mean Spearman
correlation is at least r (cells with an undefined mean count as failures).
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

from .te import benjamini_hochberg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output_v4")
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")

# ----------------------------------------------------------------------------- style
# Reference palette from the dataviz guidance (light mode; print figures).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
       "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_red_blue", ["#a8282a", "#ec4647", "#f5b3b3", "#efefef", "#9dc8f7", "#338ced", "#0f4a96"])
D_COLORS = {1: SERIES[0], 2: SERIES[1], 3: SERIES[2]}   # first three slots validate all-pairs
D_MARKERS = {1: "o", 2: "s", 3: "^"}

plt.rcParams.update({
    # Lettering: Arial, one size (8 pt) at final size, per the journal's artwork guidelines.
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "figure.titlesize": 8,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "hatch.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 4.5,
    # Embedded TrueType (Type 42) fonts in PDF and EPS; 600 dpi for the PNG previews.
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 100,
})

MM = 1 / 25.4
W_FULL = 119 * MM      # journal figure width (small-format journals: 119 mm)
W_SUPP = 160 * MM      # supplementary figures (A4 text width in Online Resource 1)
H_MAX = 195 * MM       # maximum figure height
HATCHES = ["", "////", "\\\\\\\\", "xxxx", "....", "----", "oo", "++"]
LETTERS = "abcdefghijkl"


def panel(i):
    """Lowercase panel label, e.g. '(a)'."""
    return f"({LETTERS[i]})"


# Manuscript file names (journal convention "Fig" + number). Supplementary figures are
# numbered separately (S1, S2, ...), with lowercase letters for parts shown as subfigures.
MANUSCRIPT_NAMES = {
    "fig7_example": "Fig7", "E0_spearman_d1": "Fig8", "E0_spearman_d2": "Fig9",
    "E0_spearman_d3": "Fig10", "E0_fp_taxonomy": "Fig11", "E0_baselines": "Fig12",
    "triads_diagnostics": "Fig13", "E2_pairwise_vs_multivariate": "Fig14",
    "E0_criticality": "Fig15", "E0_threshold_sensitivity": "Fig16",
    "E3c_series_length": "Fig17", "E3e_triad_effect": "Fig18",
    "E0_spearman_katzin_d1": "FigS1a", "E0_spearman_katzin_d2": "FigS1b",
    "E0_spearman_katzin_d3": "FigS1c",
    "E0_edge_metrics_d1": "FigS2a", "E0_edge_metrics_d2": "FigS2b", "E0_edge_metrics_d3": "FigS2c",
    "E0_auroc_d1": "FigS3a", "E0_auroc_d2": "FigS3b", "E0_auroc_d3": "FigS3c",
    "E1_synergy_spearman_d1": "FigS4a", "E1_synergy_spearman_d2": "FigS4b",
    "E1_synergy_spearman_d3": "FigS4c", "E1_synergy_fp_taxonomy": "FigS4d",
    "E1_xor_spearman_d1": "FigS5a", "E1_xor_spearman_d2": "FigS5b",
    "E1_xor_spearman_d3": "FigS5c", "E1_xor_fp_taxonomy": "FigS5d",
    "E0_saturation": "FigS6", "E3d_discretization": "FigS7",
    "E1_synergy_edge_metrics_d1": "FigS8a", "E1_synergy_edge_metrics_d2": "FigS8b",
    "E1_synergy_edge_metrics_d3": "FigS8c", "E1_xor_edge_metrics_d1": "FigS8d",
    "E1_xor_edge_metrics_d2": "FigS8e", "E1_xor_edge_metrics_d3": "FigS8f",
}
SUPP_WIDE = {"E0_edge_metrics_d1", "E0_edge_metrics_d2", "E0_edge_metrics_d3",
             "E1_synergy_edge_metrics_d1", "E1_synergy_edge_metrics_d2", "E1_synergy_edge_metrics_d3",
             "E1_xor_edge_metrics_d1", "E1_xor_edge_metrics_d2", "E1_xor_edge_metrics_d3"}

TE_MAIN = dict(method="te", threshold="z2")
CELL_KEYS = ["in_degree", "n_triads", "P", "Qmax"]
FP_CATS = ["triad_direct", "reverse", "transitive", "triad_mediated", "reverse_transitive",
           "sibling", "other"]
FP_LABELS = {"triad_direct": "Contributor → target", "reverse": "Reversed edge",
             "transitive": "Transitive (GT path ≥ 2)", "triad_mediated": "Via a triad",
             "reverse_transitive": "Reverse transitive", "sibling": "Siblings (shared parent)",
             "other": "Other"}
MECH_LABELS = {"geomean": "Geometric mean", "synergy": "Synergistic", "xor": "Plain XOR"}
MACROS: dict[str, str] = {}
WRITTEN: list[str] = []


# ----------------------------------------------------------------------------- helpers
def load(exp, source=None):
    name = source or exp
    path = os.path.join(OUT, name, "records.csv.gz")
    parts = os.path.join(OUT, name, "parts")
    if not os.path.exists(path) and os.path.isdir(parts):
        files = [os.path.join(parts, f) for f in os.listdir(parts) if f.endswith(".csv.gz")]
        if files:
            return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def sel(df, **kw):
    mask = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        mask &= (df[k] == v).to_numpy()
    return df[mask]


def cell_means(df, value, keys=CELL_KEYS):
    return df.groupby(keys, dropna=False)[value].mean().reset_index()


def pivot(cm, value, **kw):
    sub = sel(cm, **kw)
    pv = sub.pivot(index="P", columns="Qmax", values=value)
    return pv.sort_index(ascending=False).sort_index(axis=1)


def pct_label(m, nodes=100):
    return f"{int(round(300 * m / nodes))}%"


def frac_ge(values, thr):
    v = np.asarray(values, dtype=float)
    return float(np.mean(np.nan_to_num(v, nan=-np.inf) >= thr)) if v.size else float("nan")


def save(fig, name, max_width=None):
    """Write EPS, PDF and PNG; also under the manuscript name if the figure has one.

    Warns if the figure is larger than the journal's maximum size (119 mm x 195 mm, or the
    supplement width for the wide supplementary heatmaps).
    """
    max_width = max_width or (W_SUPP if name in SUPP_WIDE else W_FULL)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    if bb.width > max_width + 1 * MM or bb.height > H_MAX + 1 * MM:
        print(f"  WARNING: {name} is {bb.width / MM:.0f} x {bb.height / MM:.0f} mm "
              f"(max {max_width / MM:.0f} x {H_MAX / MM:.0f} mm)")
    targets = [os.path.join(FIG, name)]
    if name in MANUSCRIPT_NAMES:
        targets.append(os.path.join(FIG, "manuscript", MANUSCRIPT_NAMES[name]))
    for base in targets:
        os.makedirs(os.path.dirname(base), exist_ok=True)
        for ext in ("eps", "pdf", "png"):
            fig.savefig(f"{base}.{ext}", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    WRITTEN.append(os.path.join(FIG, f"{name}.pdf"))


def save_table(df, name, latex=True, float_fmt="{:.2f}"):
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False)
    WRITTEN.append(os.path.join(TAB, f"{name}.csv"))
    if latex:
        with open(os.path.join(TAB, f"{name}.tex"), "w", encoding="utf-8") as f:
            f.write(to_latex(df, float_fmt))


_LATEX_SUBS = [("%", r"\%"), ("_", r"\_"), (">=", r"$\geq$"), ("≥", r"$\geq$"),
               ("→", r"$\rightarrow$"), ("−", "-"), ("|", r"$|$")]


def to_latex(df, float_fmt="{:.2f}"):
    cols = list(df.columns)
    spec = "|" + "|".join("l" if i == 0 else "c" for i in range(len(cols))) + "|"

    def esc(s):
        s = str(s)
        for a, b in _LATEX_SUBS:
            s = s.replace(a, b)
        return s
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\hline", " & ".join(esc(c) for c in cols) + r" \\", r"\hline"]
    for _, row in df.iterrows():
        cells = [float_fmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v)
                 else ("--" if isinstance(v, (float, np.floating)) else esc(v)) for v in row]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", ""]
    return "\n".join(lines)


_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def macro(name, value, fmt="{:.2f}"):
    """Register \\name{value}; digits in the name are spelled out (LaTeX-safe)."""
    safe = "".join(_DIGITS[int(c)] if c.isdigit() else c for c in name if c.isalnum())
    MACROS[safe] = fmt.format(value) if isinstance(value, (int, float, np.floating, np.integer)) else str(value)


def write_macros():
    """Merge this run's macros into numbers.tex (macros from other experiments are kept)."""
    import re
    path = os.path.join(OUT, "numbers.tex")
    merged = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
                if m:
                    merged[m.group(1)] = m.group(2)
    merged.update(MACROS)
    with open(path, "w", encoding="utf-8") as f:
        f.write("% Generated by sim_v4/make_outputs.py -- do not edit by hand.\n")
        for k in sorted(merged):
            f.write(f"\\newcommand{{\\{k}}}{{{merged[k]}}}\n")
    WRITTEN.append(path)


def _luminance(rgb):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _short(v):
    """Two decimals without the leading zero ('.93', '−.22') so values fit the cells."""
    s = f"{v:.2f}"
    if s.startswith("-"):
        s = "−" + s[1:]
    return s.replace("0.", ".", 1) if s.lstrip("−").startswith("0.") else s


def _annotate(ax, pv, cmap, norm):
    """Cell values in black or white, whichever has the higher contrast (>= 4.5:1)."""
    arr = pv.to_numpy(dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if np.isnan(v):
                continue
            colour = INK if _luminance(cmap(norm(v))) > 0.20 else "white"
            ax.text(j + 0.5, i + 0.5, _short(v), ha="center", va="center", color=colour)


def heatmap_panels(pivots, titles, name, cbar_label, cmap=SEQ_CMAP, vmin=0.0, vmax=1.0,
                   diverging=False, ncols=None, width=None, cell_aspect=1.0):
    """P x Qmax heatmaps on a grid, drawn at final size with a shared colour bar below.

    Cell values are printed (8 pt) when cells are at least 6 mm wide; otherwise the colour
    bar carries the scale and the exact values are in the tables. ``cell_aspect`` is the
    height:width ratio of a cell (1 = square); flatter cells let wide grids keep 6 mm cells
    within the journal's maximum figure height.
    """
    width = width or (W_SUPP if name in SUPP_WIDE else W_FULL)
    n = len(pivots)
    ncols = ncols or min(n, 2)
    nrows = int(np.ceil(n / ncols))
    panel_w = (width - 0.45) / ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(width, nrows * (panel_w * cell_aspect + 0.28) + 0.75),
                             squeeze=False, constrained_layout=True)
    if diverging:
        lim = max(1e-9, max(np.nanmax(np.abs(pv.to_numpy())) for pv in pivots))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
        cmap = DIV_CMAP
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    n_cells = max(pv.shape[1] for pv in pivots)
    annotate = panel_w / n_cells / MM >= 6.0
    for k, (ax, pv, title) in enumerate(zip(axes.flat, pivots, titles)):
        r, c = divmod(k, ncols)
        sns.heatmap(pv, ax=ax, cmap=cmap, norm=norm, annot=False, cbar=False,
                    linewidths=0.6, linecolor="white", square=cell_aspect == 1.0)
        if cell_aspect != 1.0:
            ax.set_aspect(cell_aspect)
        if annotate:
            _annotate(ax, pv, cmap, norm)
        ax.set_title(title, loc="left")
        if k + ncols >= n:     # nothing below this panel: label the x axis
            ax.set_xlabel(r"$Q_{max}$")
            labs = [f"{float(t.get_text()):.1f}" for t in ax.get_xticklabels()]
            if not annotate:   # narrow cells: every other label, so they do not touch
                labs = [s if i % 2 == 0 else "" for i, s in enumerate(labs)]
            ax.set_xticklabels(labs, rotation=0)
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])
        if c == 0:
            ax.set_ylabel("P")
            ax.set_yticklabels([f"{float(t.get_text()):.1f}" for t in ax.get_yticklabels()], rotation=0)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        ax.tick_params(length=0)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, location="bottom",
                      shrink=0.6, aspect=40)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)    # keep the gradient vector (no embedded bitmap)
    cb.solids.set_edgecolor("face")
    save(fig, name)


def _bar_axes(ax, ylabel, ylim=None):
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    if ylim:
        ax.set_ylim(*ylim)


def _hatch(bars, pattern):
    """Hatching in addition to colour (accessibility), drawn in dark ink over white edges."""
    for b in bars:
        b.set_hatch(pattern)
        b.set_hatchcolor(INK)


def grouped_bars(ax, groups, series, values, errors=None, colors=None, width=0.8):
    """values[s][g]; groups on the x axis, one bar per series within a group."""
    k = len(series)
    w = width / k
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        bars = ax.bar(x - width / 2 + w * (i + 0.5), values[i], w * 0.9,
                      yerr=None if errors is None else errors[i], color=(colors or SERIES)[i],
                      edgecolor="white", linewidth=0.4, label=s,
                      error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK2})
        _hatch(bars, HATCHES[i % len(HATCHES)])
    ax.set_xticks(x)
    ax.set_xticklabels(groups)


def legend_below(fig, ax=None, ncol=3, handles=None, labels=None):
    """Figure legend under the panels, inside the figure (constrained layout)."""
    if handles is None:
        handles, labels = (ax or fig.axes[0]).get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol, handlelength=1.6,
               columnspacing=1.2, handletextpad=0.5)


# ----------------------------------------------------------------------------- main grid
def main_heatmaps(df, exp, tag="", value="spearman", label="Spearman correlation (Katz ranks)",
                  name_value="spearman", **filt):
    rows = sel(df, **(filt or TE_MAIN))
    cm = cell_means(rows, value)
    for d in sorted(cm.in_degree.unique()):
        levels = sorted(cm[cm.in_degree == d].n_triads.unique())
        pivots = [pivot(cm, value, in_degree=d, n_triads=m) for m in levels]
        titles = [f"{panel(i)} {pct_label(m)} triad participation" for i, m in enumerate(levels)]
        heatmap_panels(pivots, titles, f"{exp}{tag}_{name_value}_d{d}", label,
                       vmin=min(0, np.nanmin(cm[value])))
    return cm


def threshold_table(cm, exp, tag="", value="spearman", thresholds=(0.7, 0.8, 0.9), macro_prefix=None):
    """Tables 1-3: fraction of cells with mean Spearman >= r, per in-degree and triad level."""
    out = []
    for d in sorted(cm.in_degree.unique()):
        for m in sorted(cm[cm.in_degree == d].n_triads.unique()):
            v = sel(cm, in_degree=d, n_triads=m)[value]
            row = {"in-degree": int(d), "triad participation": pct_label(m)}
            for r in thresholds:
                f = frac_ge(v, r)
                row[f"r_s >= {r}"] = f
                if macro_prefix:
                    macro(f"{macro_prefix}FracD{d}T{pct_label(m)[:-1]}R{int(r * 100)}", f)
            row["mean r_s"] = float(np.nanmean(v))
            if macro_prefix:
                macro(f"{macro_prefix}MeanD{d}T{pct_label(m)[:-1]}", row["mean r_s"])
            out.append(row)
    t = pd.DataFrame(out)
    save_table(t, f"{exp}{tag}_threshold_fractions")
    for d in t["in-degree"].unique():  # one LaTeX table per in-degree (manuscript Tables 1-3)
        save_table(t[t["in-degree"] == d].drop(columns="in-degree"), f"{exp}{tag}_table_d{d}")
    return t


def paired_tests(df, exp, tag=""):
    """Paired Wilcoxon tests of triad vs no-triad Spearman per cell (trials paired by seed)."""
    rows = sel(df, **TE_MAIN)
    out = []
    for (d, P, Q), g in rows.groupby(["in_degree", "P", "Qmax"]):
        base = g[g.n_triads == 0].set_index("trial")["spearman"]
        for m in sorted(g.n_triads.unique()):
            if m == 0:
                continue
            other = g[g.n_triads == m].set_index("trial")["spearman"]
            diff = (other - base).dropna()
            p = float("nan")
            if len(diff) > 5 and np.any(diff != 0):
                p = float(wilcoxon(diff).pvalue)
            out.append({"in_degree": d, "P": P, "Qmax": Q, "n_triads": m,
                        "median_diff": float(diff.median()) if len(diff) else float("nan"),
                        "mean_diff": float(diff.mean()) if len(diff) else float("nan"), "p": p})
    t = pd.DataFrame(out)
    if t.empty:
        return t
    ok = t.p.notna()
    t["significant_bh05"] = False
    t.loc[ok, "significant_bh05"] = benjamini_hochberg(t.loc[ok, "p"].to_numpy(), 0.05)
    save_table(t, f"{exp}{tag}_paired_tests", latex=False)
    summ = (t.assign(worse=t.significant_bh05 & (t.median_diff < 0))
              .groupby(["in_degree", "n_triads"]).agg(cells=("p", "size"), worse=("worse", "sum"),
                                                       mean_diff=("mean_diff", "mean")).reset_index())
    summ["triad participation"] = summ.n_triads.map(pct_label)
    save_table(summ[["in_degree", "triad participation", "cells", "worse", "mean_diff"]],
               f"{exp}{tag}_paired_tests_summary")
    for _, r in summ.iterrows():
        macro(f"{exp}{tag}WorseCellsD{int(r.in_degree)}T{pct_label(r.n_triads)[:-1]}", int(r.worse), "{:d}")
    return t


# ----------------------------------------------------------------------------- edges / FPs
def edge_metric_heatmaps(df, exp):
    rows = sel(df, **TE_MAIN)
    metrics_ = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    cms = {m: cell_means(rows, m) for m, _ in metrics_}
    for d in sorted(rows.in_degree.unique()):
        levels = sorted(rows[rows.in_degree == d].n_triads.unique())
        # rows: triad participation; columns: precision, recall, F1 (cells wide enough for values)
        pivots, titles = [], []
        for lev in levels:
            for m, lab in metrics_:
                pivots.append(pivot(cms[m], m, in_degree=d, n_triads=lev))
                titles.append(f"{panel(len(titles))} {lab}, {pct_label(lev)}")
        heatmap_panels(pivots, titles, f"{exp}_edge_metrics_d{d}",
                       "Edge-level score (mean + 2 SD networks)", ncols=len(metrics_),
                       cell_aspect=0.7)
    summary = rows.groupby(["in_degree", "n_triads"])[["precision", "recall", "f1", "n_edges", "gt_edges"]].mean().reset_index()
    summary.insert(1, "triad participation", summary.pop("n_triads").map(pct_label))
    save_table(summary, f"{exp}_edge_metrics_summary")
    for _, r in summary.iterrows():
        for m in ("precision", "recall", "f1"):
            macro(f"{exp}{m.capitalize()}D{int(r.in_degree)}T{r['triad participation'][:-1]}", r[m])


def fp_taxonomy_figure(df, exp):
    rows = sel(df, **TE_MAIN)
    cols = [f"fp_{c}" for c in FP_CATS]
    by_cell = rows.groupby(CELL_KEYS)[cols + ["tp", "triad_detection_rate"]].mean().reset_index()
    agg = by_cell.groupby(["in_degree", "n_triads"])[cols + ["tp", "triad_detection_rate"]].mean().reset_index()
    t = agg.copy()
    t.insert(1, "triad participation", t.pop("n_triads").map(pct_label))
    save_table(t.rename(columns={c: FP_LABELS[c[3:]] for c in cols}), f"{exp}_fp_taxonomy", float_fmt="{:.1f}")
    for _, r in agg.iterrows():
        tag = f"D{int(r.in_degree)}T{pct_label(r.n_triads)[:-1]}"
        macro(f"{exp}FpTriadDirect{tag}", r.fp_triad_direct, "{:.1f}")
        macro(f"{exp}FpTotal{tag}", r[cols].sum(), "{:.1f}")
        if not np.isnan(r.triad_detection_rate):
            macro(f"{exp}TriadDetect{tag}", r.triad_detection_rate)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(W_FULL, 4.9), constrained_layout=True,
                                   gridspec_kw={"height_ratios": [1.15, 1]})
    labels, x, pos = [], [], 0
    for d in sorted(agg.in_degree.unique()):
        for m in sorted(agg[agg.in_degree == d].n_triads.unique()):
            labels.append(pct_label(m)[:-1])
            x.append(pos)
            pos += 1
        pos += 0.6
    bottom = np.zeros(len(agg))
    for i, c in enumerate(cols):
        bars = ax1.bar(x, agg[c].to_numpy(), 0.8, bottom=bottom, color=SERIES[i], edgecolor="white",
                       linewidth=0.4, label=FP_LABELS[c[3:]])
        _hatch(bars, HATCHES[i])
        bottom += agg[c].to_numpy()
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    for d in sorted(agg.in_degree.unique()):
        xs = [xx for xx, (_, r) in zip(x, agg.iterrows()) if r.in_degree == d]
        ax1.text(np.mean(xs), -0.2, f"In-degree {d}", transform=ax1.get_xaxis_transform(),
                 ha="center", va="top", color=INK2)
    _bar_axes(ax1, "False positives per network")
    ax1.set_title("(a) By in-degree and triad participation (%)", loc="left")

    sub = by_cell[(by_cell.in_degree == by_cell.in_degree.max()) & (by_cell.n_triads == 0)]
    byq = sub.groupby("Qmax")[cols].mean()
    bottom = np.zeros(len(byq))
    for i, c in enumerate(cols):
        bars = ax2.bar(np.arange(len(byq)), byq[c].to_numpy(), 0.7, bottom=bottom, color=SERIES[i],
                       edgecolor="white", linewidth=0.4)
        _hatch(bars, HATCHES[i])
        bottom += byq[c].to_numpy()
    ax2.set_xticks(np.arange(len(byq)))
    ax2.set_xticklabels([f"{q:.1f}" for q in byq.index])
    ax2.set_xlabel(r"$Q_{max}$")
    _bar_axes(ax2, "False positives per network")
    ax2.set_title(f"(b) In-degree {int(by_cell.in_degree.max())}, no triads, by " + r"$Q_{max}$", loc="left")
    legend_below(fig, ax1, ncol=2)
    save(fig, f"{exp}_fp_taxonomy")


# ----------------------------------------------------------------------------- baselines
METHOD_ORDER = [("te", "z2", "Transfer entropy"), ("mte", "analytic", "Multivariate TE"),
                ("lagcorr", "z2", "Lagged correlation"), ("volume", "none", "Message volume"),
                ("random", "none", "Random")]


def baselines_figure(df, exp):
    present = [(m, t, lab) for m, t, lab in METHOD_ORDER if len(sel(df, method=m, threshold=t))]
    table, cell_tabs = [], {}
    for m, t, lab in present:
        cm = cell_means(sel(df, method=m, threshold=t), "spearman")
        cell_tabs[lab] = cm
        for (d, lev), g in cm.groupby(["in_degree", "n_triads"]):
            row = {"method": lab, "in-degree": int(d), "triad participation": pct_label(lev),
                   "mean r_s": float(np.nanmean(g.spearman)), "frac cells r_s >= 0.8": frac_ge(g.spearman, 0.8)}
            if m in ("te", "mte", "lagcorr"):
                e = sel(df, method=m, threshold=t, in_degree=d, n_triads=lev)
                row.update({"precision": e.precision.mean(), "recall": e.recall.mean(), "f1": e.f1.mean()})
            table.append(row)
            macro(f"{exp}{lab.replace(' ', '')}MeanD{int(d)}T{pct_label(lev)[:-1]}", row["mean r_s"])
    save_table(pd.DataFrame(table), f"{exp}_baselines")

    levels = sorted(df.n_triads.unique())
    degrees = sorted(df.in_degree.unique())
    ncols = 2
    nrows = int(np.ceil(len(levels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(W_FULL, 2.0 * nrows + 0.6),
                             sharey=True, constrained_layout=True, squeeze=False)
    for k, (ax, lev) in enumerate(zip(axes.flat, levels)):
        vals, errs = [], []
        for lab in cell_tabs:
            cm = cell_tabs[lab]
            vals.append([np.nanmean(sel(cm, in_degree=d, n_triads=lev).spearman) for d in degrees])
            errs.append([np.nanstd(sel(cm, in_degree=d, n_triads=lev).spearman) for d in degrees])
        grouped_bars(ax, [f"{d}" for d in degrees], list(cell_tabs), vals, errs)
        ax.axhline(0, color=AXIS, linewidth=0.6)
        ax.set_xlabel("In-degree")
        ax.set_title(f"{panel(k)} {pct_label(lev)} triad participation", loc="left")
        _bar_axes(ax, "Mean Spearman correlation" if k % ncols == 0 else "", (-0.6, 1.1))
    for ax in list(axes.flat)[len(levels):]:
        ax.axis("off")
    legend_below(fig, axes[0][0], ncol=2 if len(cell_tabs) == 4 else 3)
    save(fig, f"{exp}_baselines")


# ----------------------------------------------------------------------------- Major 3
def criticality_figures(df, exp):
    rows = sel(df, n_triads=0, **TE_MAIN)
    cm = rows.groupby(["in_degree", "P", "Qmax"])[["spearman", "R_theory", "R_realized",
                                                    "frac_nodes_saturated", "mean_active_frac",
                                                    "auroc"]].mean().reset_index()
    save_table(cm, f"{exp}_criticality_cells", latex=False)
    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 2.55), sharey=True, constrained_layout=True)
    for d in sorted(cm.in_degree.unique()):
        g = cm[cm.in_degree == d]
        kw = dict(color=D_COLORS.get(d, INK2), marker=D_MARKERS.get(d, "o"), s=16,
                  edgecolor="white", linewidth=0.4, label=f"In-degree {d}")
        axes[0].scatter(g.R_theory, g.spearman, **kw)
        axes[1].scatter(g.frac_nodes_saturated, g.spearman, **kw)
    axes[0].axvline(1.0, color=INK2, linewidth=0.8, linestyle="--")
    axes[0].text(1.03, 0.03, "R = 1", transform=axes[0].get_xaxis_transform(), color=INK2)
    axes[0].set_xlabel("Branching ratio R")
    axes[1].set_xlabel("Fraction of saturated agents")
    axes[0].set_ylabel("Spearman correlation")
    axes[0].set_title("(a) vs. branching ratio", loc="left")
    axes[1].set_title("(b) vs. saturation", loc="left")
    for ax in axes:
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    legend_below(fig, axes[0], ncol=3)
    save(fig, f"{exp}_criticality")
    rho_R = spearmanr(cm.R_theory, cm.spearman).statistic
    rho_S = spearmanr(cm.frac_nodes_saturated, cm.spearman).statistic
    macro(f"{exp}RhoBranchingVsRs", rho_R)
    macro(f"{exp}RhoSaturationVsRs", rho_S)
    hi = cm[cm.R_theory >= 1.0]
    lo = cm[cm.R_theory < 0.8]
    macro(f"{exp}MeanRsSupercritical", float(hi.spearman.mean()) if len(hi) else float("nan"))
    macro(f"{exp}MeanRsSubcritical", float(lo.spearman.mean()) if len(lo) else float("nan"))

    pivots, titles = [], []
    for i, d in enumerate(sorted(cm.in_degree.unique())):
        pivots.append(cm[cm.in_degree == d].pivot(index="P", columns="Qmax", values="frac_nodes_saturated")
                      .sort_index(ascending=False))
        titles.append(f"{panel(i)} In-degree {d}")
    heatmap_panels(pivots, titles, f"{exp}_saturation",
                   "Fraction of agents active in > 95% of steps (no triads)")


def threshold_sensitivity(df, exp, fdr_df=None):
    rules = [("z1", "mean + 1 SD"), ("z1.5", "+1.5 SD"), ("z2", "+2 SD"), ("z2.5", "+2.5 SD"),
             ("z3", "+3 SD"), ("topk_gt", "top |E_GT|")]
    rules = [(r, lab) for r, lab in rules if len(sel(df, method="te", threshold=r))]
    levels = [lev for lev in (0, 20) if lev in set(df.n_triads)]
    rows, out = [], []
    for r, lab in rules:
        cm = cell_means(sel(df, method="te", threshold=r), "spearman")
        e = sel(df, method="te", threshold=r).groupby(["in_degree", "n_triads"])[
            ["n_edges", "gt_edges", "precision", "recall", "f1"]].mean().reset_index()
        for _, er in e.iterrows():
            g = sel(cm, in_degree=er.in_degree, n_triads=er.n_triads)
            out.append({"rule": lab, "in-degree": int(er.in_degree),
                        "triad participation": pct_label(er.n_triads),
                        "frac cells r_s >= 0.8": frac_ge(g.spearman, 0.8), "mean r_s": g.spearman.mean(),
                        "edges kept": er.n_edges, "GT edges": er.gt_edges,
                        "precision": er.precision, "recall": er.recall, "f1": er.f1})
    if fdr_df is not None:
        fdr_rows = fdr_df[(fdr_df.method == "te") & fdr_df.threshold.str.startswith("fdr")]
        if len(fdr_rows):
            cm = cell_means(fdr_rows, "spearman")
            e = fdr_rows.groupby(["in_degree", "n_triads"])[["n_edges", "gt_edges", "precision", "recall", "f1"]].mean().reset_index()
            for _, er in e.iterrows():
                g = sel(cm, in_degree=er.in_degree, n_triads=er.n_triads)
                out.append({"rule": "BH-FDR 0.05", "in-degree": int(er.in_degree),
                            "triad participation": pct_label(er.n_triads),
                            "frac cells r_s >= 0.8": frac_ge(g.spearman, 0.8), "mean r_s": g.spearman.mean(),
                            "edges kept": er.n_edges, "GT edges": er.gt_edges,
                            "precision": er.precision, "recall": er.recall, "f1": er.f1})
            rules = rules + [("fdr", "BH-FDR 0.05")]
    t = pd.DataFrame(out)
    save_table(t, f"{exp}_threshold_sensitivity")

    fig, axes = plt.subplots(1, len(levels), figsize=(W_FULL, 2.75), sharey=True,
                             constrained_layout=True, squeeze=False)
    labs = [lab for _, lab in rules]
    for i, (ax, lev) in enumerate(zip(axes[0], levels)):
        for d in sorted(t["in-degree"].unique()):
            g = t[(t["in-degree"] == d) & (t["triad participation"] == pct_label(lev))].set_index("rule")
            y = [g.loc[lab, "frac cells r_s >= 0.8"] if lab in g.index else np.nan for lab in labs]
            ax.plot(range(len(labs)), y, color=D_COLORS.get(d), marker=D_MARKERS.get(d),
                    label=f"In-degree {d}")
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels([r"top $|E_{GT}|$" if s == "top |E_GT|" else s for s in labs],
                           rotation=40, ha="right", rotation_mode="anchor")
        ax.set_title(f"{panel(i)} {'No' if lev == 0 else pct_label(lev)} triads", loc="left")
        _bar_axes(ax, r"Fraction of cells with $r_s \geq 0.8$" if i == 0 else "", (0, 1.02))
    legend_below(fig, axes[0][0], ncol=3)
    save(fig, f"{exp}_threshold_sensitivity")

    cm = cell_means(sel(df, **TE_MAIN), "auroc")
    for d in sorted(cm.in_degree.unique()):
        levs = sorted(cm[cm.in_degree == d].n_triads.unique())
        heatmap_panels([pivot(cm, "auroc", in_degree=d, n_triads=m) for m in levs],
                       [f"{panel(i)} {pct_label(m)} triad participation" for i, m in enumerate(levs)],
                       f"{exp}_auroc_d{d}", f"AUROC of raw TE, in-degree {d}", vmin=0.5, vmax=1.0)


def series_length_figure(df, exp):
    rows = sel(df, **TE_MAIN)
    cm = rows.groupby(["time_steps", "in_degree", "n_triads", "P", "Qmax"]).spearman.mean().reset_index()
    out = []
    for (T, d, m), g in cm.groupby(["time_steps", "in_degree", "n_triads"]):
        worst = sel(g, P=0.7, Qmax=0.9).spearman
        out.append({"T": int(T), "in-degree": int(d), "triad participation": pct_label(m),
                    "mean r_s": g.spearman.mean(), "frac cells r_s >= 0.8": frac_ge(g.spearman, 0.8),
                    "r_s at P=0.7, Qmax=0.9": float(worst.iloc[0]) if len(worst) else np.nan})
        macro(f"{exp}MeanT{int(T)}D{int(d)}T{pct_label(m)[:-1]}", g.spearman.mean())
        if len(worst):
            macro(f"{exp}WorstCellT{int(T)}D{int(d)}T{pct_label(m)[:-1]}", float(worst.iloc[0]))
    t = pd.DataFrame(out)
    save_table(t, f"{exp}_series_length")
    panels = [("mean r_s", 0, "No triads"), ("mean r_s", 20, "60% triads"),
              ("r_s at P=0.7, Qmax=0.9", 0, "Hardest cell")]
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.3), sharey=True, constrained_layout=True)
    for i, (ax, (col, lev, title)) in enumerate(zip(axes, panels)):
        for d in sorted(t["in-degree"].unique()):
            g = t[(t["in-degree"] == d) & (t["triad participation"] == pct_label(lev))].sort_values("T")
            ax.plot(g["T"], g[col], color=D_COLORS.get(d), marker=D_MARKERS.get(d),
                    label=f"In-degree {d}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(t["T"].unique()))
        ax.set_xticklabels([f"{T // 1000}k" for T in sorted(t["T"].unique())])
        ax.minorticks_off()
        ax.set_xlabel("Time steps T")
        ax.set_title(f"{panel(i)} {title}", loc="left")
        _bar_axes(ax, "Spearman correlation" if i == 0 else "", (0, 1.0))
    legend_below(fig, axes[0], ncol=3)
    save(fig, f"{exp}_series_length")


def discretization_figure(e3d, e0, exp="E3d"):
    trials = int(e3d.trial.max()) + 1
    base = sel(e0[e0.trial < trials], **TE_MAIN)
    base = base[base.n_triads.isin(set(e3d.n_triads))].assign(variant="binary_k1")
    rows = pd.concat([base, sel(e3d, **TE_MAIN)], ignore_index=True)
    names = {"binary_k1": "Binary, k=1 (main)", "binary_k2": "Binary, k=2",
             "coarse4_k1": "0/1/2/3+ messages, k=1", "coarse4_k2": "0/1/2/3+ messages, k=2"}
    cm = rows.groupby(["variant", "in_degree", "n_triads", "P", "Qmax"])[["spearman", "R_theory"]].mean().reset_index()
    out = []
    for (v, d, m), g in cm.groupby(["variant", "in_degree", "n_triads"]):
        near = g[g.R_theory >= 0.9]
        out.append({"variant": names.get(v, v), "in-degree": int(d), "triad participation": pct_label(m),
                    "mean r_s": g.spearman.mean(), "frac cells r_s >= 0.8": frac_ge(g.spearman, 0.8),
                    "mean r_s (R >= 0.9)": near.spearman.mean() if len(near) else np.nan})
    t = pd.DataFrame(out)
    save_table(t, f"{exp}_discretization")
    order = [v for v in names if v in set(cm.variant)]
    degrees = sorted(cm.in_degree.unique())
    panels = [("mean r_s", "0%", "No triads"), ("mean r_s (R >= 0.9)", "0%", r"$R \geq 0.9$, no triads"),
              ("mean r_s", "60%", "60% triads")]
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.45), sharey=True, constrained_layout=True)
    for i, (ax, (col, lev, title)) in enumerate(zip(axes, panels)):
        vals = [[t[(t.variant == names[v]) & (t["in-degree"] == d) & (t["triad participation"] == lev)][col].mean()
                 for d in degrees] for v in order]
        grouped_bars(ax, [str(d) for d in degrees], [names[v] for v in order], vals)
        ax.set_xlabel("In-degree")
        ax.set_title(f"{panel(i)} {title}", loc="left")
        _bar_axes(ax, "Mean Spearman correlation" if i == 0 else "", (0, 1.0))
    legend_below(fig, axes[0], ncol=2)
    save(fig, f"{exp}_discretization")


def decoupled_strength_figure(e3e, e0, exp="E3e"):
    trials = int(e3e.trial.max()) + 1
    level = 20
    def effect(df):
        cm = cell_means(sel(df, **TE_MAIN), "spearman")
        a = sel(cm, n_triads=level).set_index(["in_degree", "P", "Qmax"]).spearman
        b = sel(cm, n_triads=0).set_index(["in_degree", "P", "Qmax"]).spearman
        return (a - b).rename("effect").reset_index()
    eff_c = effect(e0[e0.trial < trials])
    eff_f = effect(e3e)
    # rows: in-degree; columns: strength tied to Qmax, strength fixed at 0.5
    pivots, titles = [], []
    for d in sorted(eff_c.in_degree.unique()):
        for name, eff in ((r"strength = $Q_{max}$", eff_c), ("strength = 0.5", eff_f)):
            pivots.append(eff[eff.in_degree == d].pivot(index="P", columns="Qmax", values="effect").sort_index(ascending=False))
            titles.append(f"{panel(len(titles))} d = {d}, {name}")
    heatmap_panels(pivots, titles, f"{exp}_triad_effect",
                   "Change in Spearman correlation (60% triads − no triads)",
                   diverging=True, ncols=2, cell_aspect=0.75)
    t = pd.concat([eff_c.assign(strength="Qmax"), eff_f.assign(strength="0.5")])
    save_table(t, f"{exp}_triad_effect_cells", latex=False)
    summ = t.groupby(["strength", "in_degree"]).effect.agg(["mean", "min"]).reset_index()
    save_table(summ, f"{exp}_triad_effect_summary")


# ----------------------------------------------------------------------------- Major 2
def triad_diagnostics(frames, exp="triads", level=20):
    """frames: {mechanism label: DataFrame}. Uses TE rows at the given triad level."""
    keys = ["triad_mean_te_c0", "triad_mean_te_c1", "triad_mean_pairwise_te", "triad_mean_pairwise_pct",
            "triad_mean_cte_c0_given_c1", "triad_mean_te_joint", "triad_mean_synergy_minus_redundancy",
            "triad_detection_rate", "fp_triad_direct", "triad_message_share"]
    out = []
    for mech, df in frames.items():
        rows = sel(df, n_triads=level, **TE_MAIN)
        if rows.empty or "triad_mean_pairwise_te" not in rows:
            continue
        g = rows.groupby("in_degree")[keys].mean().reset_index()
        g.insert(0, "mechanism", mech)
        out.append(g)
        for _, r in g.iterrows():
            tag = f"{mech.replace(' ', '').replace('-', '')}D{int(r.in_degree)}"
            macro(f"PairTe{tag}", r.triad_mean_pairwise_te, "{:.4f}")
            macro(f"PairPct{tag}", r.triad_mean_pairwise_pct)
            macro(f"Synergy{tag}", r.triad_mean_synergy_minus_redundancy, "{:.4f}")
            macro(f"TriadDetect{tag}", r.triad_detection_rate)
    if not out:
        return
    t = pd.concat(out, ignore_index=True)
    save_table(t.rename(columns=lambda c: c.replace("triad_mean_", "")), f"{exp}_diagnostics", float_fmt="{:.3f}")

    mechs = list(t.mechanism.unique())
    degrees = sorted(t.in_degree.unique())
    panels = [("triad_mean_pairwise_pct", "Pairwise TE percentile", (0, 1.0)),
              ("triad_detection_rate", "Fraction kept as edges", (0, 1.0)),
              ("triad_mean_synergy_minus_redundancy", "Synergy − redundancy (bits)", None)]
    fig, axes = plt.subplots(1, 3, figsize=(W_FULL, 2.45), constrained_layout=True)
    for i, (ax, (col, lab, ylim)) in enumerate(zip(axes, panels)):
        vals = [[t[(t.mechanism == m) & (t.in_degree == d)][col].mean() for d in degrees] for m in mechs]
        grouped_bars(ax, [str(d) for d in degrees], mechs, vals)
        ax.axhline(0, color=AXIS, linewidth=0.6)
        ax.set_xlabel("In-degree")
        ax.set_title(panel(i), loc="left")
        _bar_axes(ax, lab, ylim)
    legend_below(fig, axes[0], ncol=3)
    save(fig, f"{exp}_diagnostics")


def multivariate_comparison(e2, exp="E2"):
    rows = e2[((e2.method == "te") & (e2.threshold == "z2")) | (e2.method == "mte")]
    rows = rows.assign(Method=np.where(rows.method == "te", "Pairwise TE", "Multivariate TE"))
    g = rows.groupby(["variant", "Method", "in_degree", "n_triads"])[
        ["spearman", "precision", "recall", "f1", "fp_triad_direct", "triad_detection_rate"]].mean().reset_index()
    g.insert(3, "triad participation", g.pop("n_triads").map(pct_label))
    save_table(g, f"{exp}_pairwise_vs_multivariate")
    for _, r in g.iterrows():
        tag = f"{r.variant}{r.Method.split()[0]}D{int(r.in_degree)}T{r['triad participation'][:-1]}"
        macro(f"{exp}Fone{tag}", r.f1)
        macro(f"{exp}Rs{tag}", r.spearman)

    variants = list(g.variant.unique())
    degrees = sorted(g.in_degree.unique())
    fig, axes = plt.subplots(2, len(variants), figsize=(W_FULL, 4.3), sharey="row",
                             constrained_layout=True, squeeze=False)
    for j, v in enumerate(variants):
        for i, (col, lab) in enumerate((("spearman", "Spearman correlation"), ("f1", "Edge F1"))):
            ax = axes[i][j]
            vals = [[g[(g.variant == v) & (g.Method == meth) & (g.in_degree == d) &
                       (g["triad participation"] == "60%")][col].mean() for d in degrees]
                    for meth in ("Pairwise TE", "Multivariate TE")]
            grouped_bars(ax, [str(d) for d in degrees], ["Pairwise TE", "Multivariate TE"], vals)
            ax.set_xlabel("In-degree")
            ax.set_title(f"{panel(i * len(variants) + j)} {MECH_LABELS.get(v, v)}", loc="left")
            _bar_axes(ax, lab if j == 0 else "", (0, 1.0))
    legend_below(fig, axes[0][0], ncol=2)
    save(fig, f"{exp}_pairwise_vs_multivariate")


# ----------------------------------------------------------------------------- driver
def run(only=None, source=None):
    want = lambda e: only is None or e in only  # noqa: E731
    e0 = load("E0", source) if want("E0") or want("E3d") or want("E3e") else None
    if source is not None and e0 is not None and "geomean" in set(e0.get("triad_mode", [])):
        e0 = e0[e0.triad_mode == "geomean"]  # layout check: geometric-mean rows play E0
    if e0 is not None and want("E0"):
        print("E0: main grid")
        cm = main_heatmaps(e0, "E0")
        threshold_table(cm, "E0", macro_prefix="Ezero")
        cm_in = main_heatmaps(e0, "E0", value="spearman_katz_in", name_value="spearman_katzin",
                              label="Spearman correlation (in-edge Katz)")
        threshold_table(cm_in, "E0", tag="_katzin", value="spearman_katz_in")
        paired_tests(e0, "E0")
        edge_metric_heatmaps(e0, "E0")
        fp_taxonomy_figure(e0, "E0")
        baselines_figure(e0, "E0")
        criticality_figures(e0, "E0")
        threshold_sensitivity(e0, "E0", load("E3b") if source is None else e0)
    e1 = load("E1", source) if want("E1") else None
    if source is not None and e1 is not None:
        e1 = e1[e1.triad_mode.isin(["synergy", "xor"])].assign(variant=lambda x: x.triad_mode)
    if e1 is not None:
        for v in sorted(e1.variant.unique()):
            print(f"E1: {v}")
            d = e1[e1.variant == v]
            cm = main_heatmaps(d, "E1", tag=f"_{v}")
            threshold_table(cm, "E1", tag=f"_{v}", macro_prefix=f"Eone{v.capitalize()}")
            paired_tests(d, "E1", tag=f"_{v}")
            edge_metric_heatmaps(d, f"E1_{v}")
            fp_taxonomy_figure(d, f"E1_{v}")
    if want("triads") or want("E0") or want("E1"):
        frames = {}
        if e0 is not None:
            frames["Geometric mean"] = e0
        if e1 is not None:
            for v, lab in (("synergy", "Synergistic"), ("xor", "Plain XOR")):
                if v in set(e1.variant):
                    frames[lab] = e1[e1.variant == v]
        if frames:
            print("Triad diagnostics")
            triad_diagnostics(frames)
    e2 = load("E2", source) if want("E2") else None
    if e2 is not None:
        print("E2: multivariate TE")
        multivariate_comparison(e2)
    e3c = load("E3c") if want("E3c") and source is None else None
    if e3c is not None:
        print("E3c: series length")
        series_length_figure(e3c, "E3c")
    e3d = load("E3d") if want("E3d") and source is None else None
    if e3d is not None and e0 is not None:
        print("E3d: discretization")
        discretization_figure(e3d, e0)
    e3e = load("E3e") if want("E3e") and source is None else None
    if e3e is not None and e0 is not None:
        print("E3e: decoupled triad strength")
        decoupled_strength_figure(e3e, e0)
    write_macros()
    print(f"\nWrote {len(WRITTEN)} files under {OUT}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None,
                    help="subset of E0 E1 E2 E3c E3d E3e triads")
    ap.add_argument("--source", default=None,
                    help="read this experiment folder in place of E0/E1/E2 (e.g. smoke) to check layouts")
    args = ap.parse_args()
    run(args.only, args.source)


if __name__ == "__main__":
    main()
