"""Figures for docs/WHITEPAPER.md, drawn from a finished `d2k ocx24-surfaces` run.

    pip install matplotlib
    d2k ocx24-surfaces                       # writes results/ocx24_surfaces/
    python docs/figures/make_figures.py      # writes docs/figures/*.png

Every number plotted is read from results/ocx24_surfaces/*.csv; paired
differences use the study's own bootstrap (system-level, 2000 resamples, seed 0).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from d2k_loop.ocx24_surface_study import paired_delta  # noqa: E402

RES = ROOT / "results" / "ocx24_surfaces"
OUT = Path(__file__).resolve().parent

# Reference palette (validated default slots, light surface)
BLUE, ORANGE = "#257de0", "#f47230"      # categorical slots 1 and 2
DEEMPH = "#9c9c9c"                       # de-emphasized marks
INK, INK2 = "#191919", "#666666"          # primary and secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"
NOISE_FLOOR_MAE_V = 0.046                # from the M1 replicate analysis (results/ocx24)

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
})


def ref_line(ax, x=None, y=None, label="", **kw):
    """Dashed reference line in the secondary ink, ending in its name and number."""
    style = dict(color=INK2, linewidth=1.1, linestyle=(0, (6, 4)), zorder=1)
    if x is not None:
        ax.axvline(x, **style)
        at_top = kw.get("at", "top") == "top"
        ax.annotate(label, (x, 1.0 if at_top else 0.0), xycoords=("data", "axes fraction"),
                    xytext=(4, -2 if at_top else 2), textcoords="offset points",
                    va="top" if at_top else "bottom", ha="left", color=INK2, fontsize=9)
    else:
        ax.axhline(y, **style)
        ax.annotate(label, (1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 4),
                    textcoords="offset points", va="bottom", ha="right", color=INK2, fontsize=9)


def fig_aggregates(metrics: pd.DataFrame) -> None:
    """Published vs corrected Wulff/Boltzmann aggregates, HER linear model, LOCO R²."""
    m = metrics[(metrics.reaction == "HER") & (metrics.cv == "loco") & (metrics.model == "linear")]
    r2 = m.set_index("features").r2
    rows = [("Wulff", "ads_wulff", "fixed_wulff"),
            ("Boltzmann", "ads_boltz", "fixed_boltz"),
            ("Wulff + elemental", "ads_wulff+elemental", "fixed_wulff+elemental"),
            ("Boltzmann + elemental", "ads_boltz+elemental", "fixed_boltz+elemental")]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ys = np.arange(len(rows))[::-1]
    for y, (_, pub, fix) in zip(ys, rows, strict=True):
        ax.plot([r2[pub], r2[fix]], [y, y], color=AXIS, linewidth=2, zorder=2,
                solid_capstyle="round")
    ax.scatter([r2[p] for _, p, _ in rows], ys, s=60, color=ORANGE, edgecolor="white",
               linewidth=1.5, zorder=3, label="Published values (fallback bug)")
    ax.scatter([r2[f] for _, _, f in rows], ys, s=60, color=BLUE, edgecolor="white",
               linewidth=1.5, zorder=3, label="Corrected (mean fallback)")
    top_pub, top_fix = r2[rows[0][1]], r2[rows[0][2]]
    for v in (top_pub, top_fix):
        ax.annotate(f"{v:.2f}", (v, ys[0]), xytext=(0, -9), textcoords="offset points",
                    ha="center", va="top", color=INK, fontsize=9)
    ref_line(ax, x=r2["ads_mean"], at="bottom",
             label=f"Mean aggregate\n(unaffected), {r2['ads_mean']:.2f}")
    ax.set_yticks(ys, [r for r, _, _ in rows])
    ax.set_xlim(0.1, 0.76)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("HER cathode potential, leave-one-system-out R² (linear model)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=2, fontsize=9,
              handletextpad=0.3, columnspacing=1.5)
    fig.savefig(OUT / "fig_aggregates.png")
    plt.close(fig)


def fig_paired(preds: pd.DataFrame) -> None:
    """Paired MAE differences with system-bootstrap 95% intervals (forest plot)."""
    comps = [
        ("Primary test (pre-registered):\nelemental + surf vs elemental, ridge",
         ("elemental+surf", "ridge"), ("elemental", "ridge"), True),
        ("elemental + surf (ridge) vs best model\nwithout adsorption energies (elemental GP)",
         ("elemental+surf", "ridge"), ("elemental", "gp"), False),
        ("elemental + surf vs elemental,\nrandom forest", ("elemental+surf", "rf"),
         ("elemental", "rf"), False),
        ("elemental + surf vs elemental,\nGaussian process", ("elemental+surf", "gp"),
         ("elemental", "gp"), False),
        ("paper's model (H, OH mean, linear)\nvs elemental GP", ("ads_mean", "linear"),
         ("elemental", "gp"), False),
        ("surf at XRF composition vs at\nnearest computed composition, ridge",
         ("elemental+surf@xrf", "ridge"), ("elemental+surf", "ridge"), False),
    ]
    vals = [(lab, *paired_delta(preds, "HER", "voltage_she", a, b), hi)
            for lab, a, b, hi in comps]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ys = np.arange(len(vals))[::-1]
    for y, (_, d, lo, hi, primary) in zip(ys, vals, strict=True):
        c = BLUE if primary else DEEMPH
        ax.plot([lo * 1e3, hi * 1e3], [y, y], color=c, linewidth=2, solid_capstyle="round",
                zorder=2)
        ax.scatter([d * 1e3], [y], s=64, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        if primary:
            ax.annotate(f"{d * 1e3:.1f} mV  [{lo * 1e3:.1f}, {hi * 1e3:.1f}]", (d * 1e3, y),
                        xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ref_line(ax, x=0.0, label="No difference, 0")
    ax.set_yticks(ys, [v[0] for v in vals], fontsize=9)
    ax.set_xlabel("Difference in mean absolute error, mV (negative: first model better)")
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(vals) - 0.3)
    fig.savefig(OUT / "fig_paired_deltas.png")
    plt.close(fig)


def fig_learning_curve(curve: pd.DataFrame) -> None:
    """MAE vs number of training systems, ridge and GP, with the subset range."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    series = [("elemental", ORANGE, "Elemental features only"),
              ("elemental+surf", BLUE, "Elemental + adsorption-energy features")]
    for ax, model, title in zip(axes, ("ridge", "gp"), ("Ridge regression", "Gaussian process"),
                                strict=True):
        sub = curve[curve.model == model]
        for feat, color, label in series:
            g = sub[sub.features == feat].groupby("n_systems").mae
            x = g.mean().index.to_numpy()
            ax.fill_between(x, g.min() * 1e3, g.max() * 1e3, color=color, alpha=0.10,
                            linewidth=0)
            ax.plot(x, g.mean() * 1e3, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=label,
                    solid_capstyle="round")
        ref_line(ax, y=NOISE_FLOOR_MAE_V * 1e3, label="Noise floor (perfect model), 46 mV")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xticks([10, 20, 30, 44])
        ax.set_xlabel("Chemical systems in training")
    axes[0].set_ylabel("Mean absolute error, mV")
    axes[0].set_ylim(30, 190)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.07, -0.08), ncol=2,
               fontsize=9)
    fig.text(0.07, -0.13, "Line: mean over 20 random subsets of training systems; band: range "
             "over the subsets. Leave-one-system-out, HER.", color=INK2, fontsize=8.5)
    fig.savefig(OUT / "fig_learning_curve.png")
    plt.close(fig)


def fig_parity(preds: pd.DataFrame) -> None:
    """Out-of-fold predictions vs measurements for the primary model."""
    p = preds[(preds.reaction == "HER") & (preds.cv == "loco")
              & (preds.features == "elemental+surf") & (preds.model == "ridge")]
    slope = np.polyfit(p.y, p.pred, 1)[0]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    lo, hi = -1.75, -0.9
    ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1.1, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate("Perfect prediction", (-0.95, -0.95), xytext=(-6, 4), textcoords="offset points",
                ha="right", va="bottom", color=INK2, fontsize=9)
    ax.scatter(p.y, p.pred, s=28, color=BLUE, edgecolor="white", linewidth=1.0, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Measured cathode potential, V vs SHE")
    ax.set_ylabel("Predicted (held-out system), V vs SHE")
    ax.text(0.97, 0.03, f"Slope of predicted on measured: {slope:.2f}\n"
            "The most active samples (right) are under-rated", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=9, color=INK)
    fig.savefig(OUT / "fig_parity.png")
    plt.close(fig)


def main() -> None:
    metrics = pd.read_csv(RES / "metrics.csv")
    preds = pd.read_csv(RES / "predictions.csv")
    curve = pd.read_csv(RES / "learning_curve.csv")
    fig_aggregates(metrics)
    fig_paired(preds)
    fig_learning_curve(curve)
    fig_parity(preds)
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("fig_*.png"))))


if __name__ == "__main__":
    main()
