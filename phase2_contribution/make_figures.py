"""Figures for the Phase 2 paper, drawn from the CSV files in results/.

    python make_figures.py      # after run_phase2.py

Every figure is drawn at its printed size: one column of the two-column paper is
8.7 cm (3.42 in) wide, so the font sizes below are the sizes on paper.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from src import config as C

RES, FIG = C.RESULTS_DIR, C.FIG_DIR
W = 3.42
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8c8c8c"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 8.5, "axes.titlesize": 8.5,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
    "ytick.color": "black", "axes.edgecolor": "black", "axes.grid": True,
    "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.4,
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})
CASES = ["dunns_NO3_N", "shelby_NO3_N", "dunns_OPO4_P", "shelby_OPO4_P"]
SHORT = {"dunns_NO3_N": "NO$_3$-N\nDunns", "shelby_NO3_N": "NO$_3$-N\nShelby",
         "dunns_OPO4_P": "OPO$_4$-P\nDunns", "shelby_OPO4_P": "OPO$_4$-P\nShelby"}
LONG = {"dunns_NO3_N": "NO$_3$-N, Dunns Bridge", "shelby_NO3_N": "NO$_3$-N, Shelby",
        "dunns_OPO4_P": "OPO$_4$-P, Dunns Bridge", "shelby_OPO4_P": "OPO$_4$-P, Shelby"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def fig_e1():
    ev = pd.read_csv(RES / "e1_evaluation.csv")
    rf = ev[ev.model == "RF, paper predictors"].groupby(["case_id", "split"]).r2.agg(["mean", "std"])
    nn = ev[ev.model.str.startswith("Nearest")].groupby(["case_id", "split"]).r2.mean()
    fig, ax = plt.subplots(figsize=(W, 2.6))
    x = np.arange(len(CASES))
    wid = 0.26
    for i, (sp, col, lab) in enumerate([("random", BLUE, "Random rows (paper)"),
                                        ("blocked", ORANGE, "Blocked weeks"),
                                        ("chrono", GREEN, "Chronological")]):
        m = [rf.loc[(c, sp), "mean"] for c in CASES]
        s = [0 if np.isnan(rf.loc[(c, sp), "std"]) else rf.loc[(c, sp), "std"] for c in CASES]
        ax.bar(x + (i - 1) * wid, m, wid * 0.92, color=col, label=lab, yerr=s,
               error_kw=dict(lw=0.7, capsize=1.5))
    for i, sp in [(0, "random"), (1, "blocked")]:
        ax.scatter(x + (i - 1) * wid, [nn.loc[(c, sp)] for c in CASES], marker="_", s=90,
                   color="black", lw=1.4, zorder=5,
                   label="No-sensor nearest-row baseline" if i == 0 else None)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CASES])
    ax.set_ylabel("Test R$^2$ (RF, 5 predictors)")
    lo = min(-0.2, np.floor(min(rf["mean"].min(), nn.min()) * 5) / 5)
    ax.set_ylim(max(lo, -1.8), 1.05)
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
    save(fig, "e1_splits.png")


def fig_e2_curves():
    cur = pd.read_csv(RES / "e2_curves.csv")
    osf = pd.read_csv(RES / "e2_osf.csv")
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True)
    for ax, cid in zip(axes, ["dunns_NO3_N", "shelby_NO3_N"]):
        for sp, col, lab in [("random", BLUE, "Random rows (paper)"), ("blocked", ORANGE, "Blocked weeks")]:
            g = cur[(cur.case_id == cid) & (cur.split == sp)].groupby("interval_min").test_rmse
            iv = g.mean().index.to_numpy() / 60
            ax.fill_between(iv, g.min(), g.max(), color=col, alpha=0.2, lw=0)
            ax.plot(iv, g.mean(), color=col, label=lab)
            o = osf[(osf.case_id == cid) & (osf.split == sp) & (osf.finest_min == 15)].set_index("rule")
            for rule, mk in [("kneedle", "v"), ("gain", "o")]:
                v = o.loc[rule, "mean_curve"]
                if np.isfinite(v):
                    y = np.interp(v / 60, iv, g.mean().to_numpy())
                    ax.plot(v / 60, y, mk, color="black", ms=4.5, mfc=col if mk == "o" else "white",
                            zorder=6)
        ax.set_xscale("log")
        ax.set_title(LONG[cid], loc="left")
        ax.set_ylabel("Test RMSE (mgN/L)")
    axes[-1].set_xlabel("Training sampling interval (h, log scale)")
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="v", ls="", color="black", mfc="white", ms=4.5),
          plt.Line2D([], [], marker="o", ls="", color="black", mfc=GREY, ms=4.5)]
    l += ["Kneedle OSF (paper)", "Gain rule OSF (proposed)"]
    axes[0].legend(h, l, loc="upper left", ncol=1)
    save(fig, "e2_curves.png")


def fig_e2_range():
    osf = pd.read_csv(RES / "e2_osf.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
    for ax, cid in zip(axes, ["dunns_NO3_N", "shelby_NO3_N"]):
        o = osf[(osf.case_id == cid) & (osf.split == "blocked")]
        for rule, col, mk, lab in [("kneedle", BLUE, "v", "Kneedle (paper)"),
                                   ("tolerance", GREEN, "s", "Tolerance rule"),
                                   ("gain", ORANGE, "o", "Gain rule (proposed)")]:
            r = o[o.rule == rule].sort_values("finest_min")
            ax.plot(r.finest_min / 60, r.mean_curve / 60, marker=mk, color=col, ms=4, label=lab)
        ax.plot([0.2, 5], [0.2, 5], color=GREY, lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4])
        ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([1, 10, 100, 1000])
        ax.set_yticklabels(["1", "10", "100", "1000"])
        ax.set_ylim(0.4, 2000)
        ax.set_title(LONG[cid], loc="left")
        ax.set_xlabel("Finest interval tested (h)")
    axes[0].set_ylabel("Estimated OSF (h)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98), fontsize=7,
               handlelength=1.5, columnspacing=0.8)
    save(fig, "e2_range.png")


def fig_e3():
    e3 = pd.read_csv(RES / "e3_transfer.csv")
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.8), sharex=True)
    for ax, (t, src, tgt) in zip(axes.ravel(), [("NO3_N", "dunns", "shelby"), ("NO3_N", "shelby", "dunns"),
                                                ("OPO4_P", "dunns", "shelby"), ("OPO4_P", "shelby", "dunns")]):
        d = e3[(e3.case == t) & (e3.source == src)]
        for st, col, lab in [("Grab samples only", GREY, "Grab samples only"),
                             ("Transfer + grab samples", ORANGE, "Transfer pooled with grabs"),
                             ("Transfer + offset from grabs", GREEN, "Transfer + offset from grabs")]:
            g = d[d.setting == st].groupby("grab_days").r2
            ax.plot(g.mean().index, g.mean(), "o-", color=col, ms=3, label=lab)
            ax.fill_between(g.mean().index, g.min(), g.max(), color=col, alpha=0.2, lw=0)
        loc = d[d.setting.str.startswith("Local")].r2.iloc[0]
        zs = d[d.setting == "Transfer, standardised sensors"].r2.iloc[0]
        zr = d[d.setting == "Transfer, raw sensors"].r2.iloc[0]
        ax.axhline(loc, color="black", lw=0.9, label="Local model, all data")
        ax.axhline(zs, color=BLUE, lw=0.9, ls="--", label="Transfer, no grabs (standardised)")
        ax.axhline(zr, color=BLUE, lw=0.9, ls=":", label="Transfer, no grabs (raw)")
        ax.set_ylim(-1.5, 1)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 7, 14, 30])
        ax.set_xticklabels(["1", "3", "7", "14", "30"])
        lab_t = "NO$_3$-N" if t == "NO3_N" else "OPO$_4$-P"
        ax.set_title(f"{lab_t}, {C.STATION_LABELS[src].split()[0]} to {C.STATION_LABELS[tgt].split()[0]}",
                     loc="left", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Grab-sample interval (days)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Test R$^2$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    save(fig, "e3_transfer.png")


def fig_e4():
    rem = pd.read_csv(RES / "e4_removal.csv")
    fig, ax = plt.subplots(figsize=(W, 2.4))
    for m, col, mk, lab in [("if_target", BLUE, "v", "Isolation Forest on target (paper)"),
                            ("if_multivariate", GREEN, "s", "Multivariate Isolation Forest"),
                            ("hampel", ORANGE, "o", "Hampel spike filter (proposed)")]:
        r = rem[(rem.method == m) & rem.case_id.str.contains("NO3")].groupby("flow_decile").removed_frac.mean()
        ax.plot(r.index, 100 * r, marker=mk, color=col, ms=4, label=lab)
    ax.set_xlabel("Discharge decile (1 = lowest flow, 10 = highest)")
    ax.set_ylabel("NO$_3$-N values removed (%)")
    ax.set_xticks(range(1, 11))
    ax.legend(loc="upper left")
    save(fig, "e4_removal.png")


def fig_e5():
    e5 = pd.read_csv(RES / "e5_models.csv")
    models = [
        ("RF, paper (5 pred)", BLUE, "RF (paper)"),
        ("MLR, paper (5 pred)", GREY, "MLR (paper)"),
        ("RF + hydro", ORANGE, "RF + hydro"),
        ("HistGBR + hydro", GREEN, "HistGBR + hydro"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.0), sharex=True)
    x = np.arange(len(CASES))
    wid = 0.20
    for ax, sp, title in zip(axes, ["blocked", "chrono"], ["Week-blocked test R$^2$", "Chronological test R$^2$"]):
        g = e5[e5.split == sp].groupby(["case_id", "model"]).r2.agg(["mean", "std"])
        for i, (m, col, lab) in enumerate(models):
            vals = [g.loc[(c, m), "mean"] for c in CASES]
            errs = [0 if np.isnan(g.loc[(c, m), "std"]) else g.loc[(c, m), "std"] for c in CASES]
            ax.bar(x + (i - 1.5) * wid, vals, wid * 0.9, color=col, label=lab,
                   yerr=errs if sp == "blocked" else None, error_kw=dict(lw=0.6, capsize=1.2))
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Test R$^2$")
        ax.set_ylim(-1.6, 1.0)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([SHORT[c] for c in CASES])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98), fontsize=7)
    save(fig, "e5_models.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for f in [fig_e1, fig_e2_curves, fig_e2_range, fig_e3, fig_e4, fig_e5]:
        f()
        print("drew", f.__name__)
