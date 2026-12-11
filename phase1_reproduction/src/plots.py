"""Figures for the Phase 1 report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID = "#000000", "#000000", "#e4e3df"
CASE_COLORS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]

plt.rcParams.update({
    # figures are drawn at their printed width (16 cm = 6.3 in) so font sizes are true point sizes
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 11, "axes.titlesize": 11.5,
    "axes.labelsize": 11, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 11,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.8,
})


def case_title(cid):
    st, tg = cid.split("_", 1)
    return f"{C.TARGET_LABELS[tg]}, {C.STATION_LABELS[st]}"


def forward_selection_plot(fs, path):
    """fs: dict case_id -> DataFrame(step, added, cv_r2, cv_rmse)."""
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 8.2))
    axes = axes.ravel()
    for ax, (cid, h), col, tag in zip(axes, fs.items(), CASE_COLORS, "abcd"):
        ax.plot(h["step"], h["cv_r2"], "-o", color=col, ms=5)
        ax.axvline(C.N_BEST, color=INK2, lw=0.9, ls="--")
        ax.set_xticks(h["step"])
        ax.set_xticklabels(h["added"], rotation=60, ha="right", fontsize=10.5)
        ax.set_title(f"({tag}) {case_title(cid)}")
        ax.set_ylabel("Cross-validated R$^2$")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def rf_vs_mlr_plot(df, path):
    """df columns: case_id, model, r2, rmse (test set, 5 best predictors)."""
    cases = list(dict.fromkeys(df["case_id"]))
    x = np.arange(len(cases))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.8))
    for ax, metric, lab in zip(axes, ["rmse", "r2"], ["(a) Test RMSE (mg/L)", "(b) Test R$^2$"]):
        for i, (model, col) in enumerate([("MLR", ORANGE), ("RF", BLUE)]):
            v = [df[(df.case_id == c) & (df.model == model)][metric].iloc[0] for c in cases]
            bars = ax.bar(x + (i - 0.5) * w, v, w * 0.95, color=col, label=model)
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{val:.3g}",
                        ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([case_title(c).replace(", ", "\n") for c in cases], fontsize=9.5)
        ax.set_title(lab, loc="left")
        if metric == "rmse":
            ax.set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def frequency_plot(freq, knees, path):
    """freq: dict case_id -> DataFrame from sampling.frequency_experiment."""
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 7.6))
    axes = axes.ravel()
    for ax, (cid, r), col, tag in zip(axes, freq.items(), CASE_COLORS, "abcd"):
        ax.plot(r["freq_hz"] * 1e3, r["test_rmse"], "-o", color=col, ms=4)
        k = knees.get(cid)
        if k:
            ax.axvline(k["knee_freq_hz"] * 1e3, color=INK2, ls="--", lw=0.9)
            ax.text(k["knee_freq_hz"] * 1e3 * 0.85, 0.96, f"knee at {k['osf_interval_h']:g} h",
                    transform=ax.get_xaxis_transform(), ha="right", va="top",
                    fontsize=10.5, color=INK)
        ax.set_title(f"({tag}) {case_title(cid)}")
        ax.set_xscale("log")
        ax.set_xlabel("Sampling frequency (mHz)")
        ax.set_ylabel("Test RMSE (mg/L)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def timeseries_plot(cid, test, target, preds, labels, path):
    """Observed vs predicted on the unseen test set for 4 training frequencies."""
    fig, axes = plt.subplots(len(preds), 1, figsize=(6.3, 2.2 * len(preds)), sharex=True)
    obs = test[target].sort_index()
    order = np.argsort(test.index.to_numpy())
    for ax, (iv, p), lab, tag in zip(axes, preds.items(), labels, "abcd"):
        ps = pd.Series(np.asarray(p)[order], index=obs.index)
        # daily means of the test points keep the plot readable
        ax.plot(obs.resample("D").mean(), color=INK2, lw=1.0, label="Observed")
        ax.plot(ps.resample("D").mean(), color=BLUE, lw=1.0, label="Predicted")
        ax.set_title(f"({tag}) trained on {lab} data", loc="left")
        ax.set_ylabel(C.TARGET_UNITS[target])
    loc = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    axes[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(case_title(cid) + ", test set (daily mean of test points)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def workflow_plot(path):
    """Black-and-white diagram of the pipeline that run_all.py runs for each case."""
    steps = [("USGS raw data", "2 stations, 15 min"), ("Cleaning", "outliers, gap filling"),
             ("Time features", "week, month sin/cos"), ("Monthly split", "80 % work, 20 % test"),
             ("Grid search", "216 combos, 5 folds"), ("Tree count", "1 to 200 trees"),
             ("Forward selection", "RF and MLR, by R2"), ("Test evaluation", "RF vs MLR, 5 best"),
             ("Down-sampling", "40 intervals"), ("Retrain RF", "RMSE on test set"),
             ("Kneedle", "knee of RMSE curve"), ("Optimal frequency", "one per case")]
    ncol, nrow = 3, 4
    fig, ax = plt.subplots(figsize=(6.3, 6.4))
    ax.set_xlim(0, ncol)
    ax.set_ylim(0, nrow)
    ax.axis("off")
    w, h = 0.82, 0.52
    pos = []
    for k in range(len(steps)):
        r, c = divmod(k, ncol)
        pos.append((c + 0.5, nrow - r - 0.5))
    for k, ((name, sub), (x, y)) in enumerate(zip(steps, pos)):
        last = k == len(steps) - 1
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fill=False, ec="black",
                                   lw=1.8 if last else 1.0))
        ax.text(x, y + 0.08, name, ha="center", va="center", fontsize=11, fontweight="bold",
                color="black")
        ax.text(x, y - 0.12, sub, ha="center", va="center", fontsize=9.5, color="black")
    arrow = dict(arrowstyle="->", color="black", lw=1.0)
    for k in range(len(steps) - 1):
        (x0, y0), (x1, y1) = pos[k], pos[k + 1]
        if y0 == y1:
            ax.annotate("", xy=(x1 - w / 2, y1), xytext=(x0 + w / 2, y0), arrowprops=arrow)
        else:  # wrap from the end of one row to the start of the next
            ym = (y0 + y1) / 2
            ax.plot([x0, x0], [y0 - h / 2, ym], color="black", lw=1.0)
            ax.plot([x0, x1], [ym, ym], color="black", lw=1.0)
            ax.annotate("", xy=(x1, y1 + h / 2), xytext=(x1, ym), arrowprops=arrow)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
