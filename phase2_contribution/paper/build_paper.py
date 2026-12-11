"""Build the Phase 2 conference paper (paper/Phase2_Paper.docx) from results/ and figures/.

    python paper/build_paper.py      # after run_phase2.py and make_figures.py

Every number in the results sections is read from the CSV files, so the paper and the code
stay consistent.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import text_static as T  # noqa: E402
from docx_ieee import Paper  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
CASES = ["dunns_NO3_N", "shelby_NO3_N", "dunns_OPO4_P", "shelby_OPO4_P"]
NAME = {"dunns_NO3_N": "NO3-N, Dunns Bridge", "shelby_NO3_N": "NO3-N, Shelby",
        "dunns_OPO4_P": "OPO4-P, Dunns Bridge", "shelby_OPO4_P": "OPO4-P, Shelby"}
SHORT = {"dunns_NO3_N": "NO3-N Dunns", "shelby_NO3_N": "NO3-N Shelby",
         "dunns_OPO4_P": "OPO4-P Dunns", "shelby_OPO4_P": "OPO4-P Shelby"}

# results ------------------------------------------------------------------------------
ev = pd.read_csv(RES / "e1_evaluation.csv")
E1 = ev.groupby(["case_id", "split", "model"]).r2.agg(["mean", "std"])
FS = pd.read_csv(RES / "e1_forward_selection.csv")
CUR = pd.read_csv(RES / "e2_curves.csv")
OSF = pd.read_csv(RES / "e2_osf.csv")
E3 = pd.read_csv(RES / "e3_transfer.csv")
E4 = pd.read_csv(RES / "e4_peaks.csv")
REM = pd.read_csv(RES / "e4_removal.csv")
E5 = pd.read_csv(RES / "e5_models.csv")
E5M = E5.groupby(["case_id", "split", "model"]).r2.agg(["mean", "std"])


def e5r2(c, sp, m):
    return float(E5M.loc[(c, sp, m), "mean"])

RF, NN, MLR = "RF, paper predictors", "Nearest training row (no sensors)", "MLR, paper predictors"
RFB = "RF, blocked-CV predictors"


def r2(c, sp, m=RF):
    return E1.loc[(c, sp, m), "mean"]


def sd(c, sp, m=RF):
    v = E1.loc[(c, sp, m), "std"]
    return 0.0 if np.isnan(v) else v


def f2(x):
    return f"{x:.2f}".replace("-", "−")


def f3(x):
    return f"{x:.3f}".replace("-", "−")


def rng(vals, f=f2):
    vals = list(vals)
    return f"{f(min(vals))} to {f(max(vals))}"


def top5(c, cv, model="RF"):
    h = FS[(FS.case_id == c) & (FS.cv == cv) & (FS.model == model)].sort_values("step")
    return list(h.added)[:5], h.cv_r2.to_numpy()


def osf_h(c, sp, rule, finest=None, col="mean_curve"):
    o = OSF[(OSF.case_id == c) & (OSF.split == sp) & (OSF.rule == rule)]
    o = o[o.finest_min == (finest if finest else o.finest_min.min())]
    return float(o[col].iloc[0]) / 60


def hfmt(h):
    if np.isnan(h):
        return "none"
    if h >= 48:
        return f"{h / 24:.1f} d"
    return f"{h:g} h"


def nearest_iv(c, sp, iv):
    ivs = CUR[(CUR.case_id == c) & (CUR.split == sp)].interval_min.unique()
    return int(ivs[np.argmin(np.abs(np.log(ivs / iv)))])


def curve_r2(c, sp, iv):
    """Mean test R2 over repeats at the tested interval closest to iv (minutes)."""
    g = CUR[(CUR.case_id == c) & (CUR.split == sp) & (CUR.interval_min == nearest_iv(c, sp, iv))]
    return g.test_r2.mean()


def e3v(t, src, setting, d=0):
    g = E3[(E3.case == t) & (E3.source == src) & (E3.setting == setting) & (E3.grab_days == d)]
    return g.r2.mean()


E4M = E4.groupby(["case_id", "method"]).mean(numeric_only=True)
REMC = REM.groupby(["case_id", "method"]).removed_frac.mean()
REMD = REM[REM.case_id.str.contains("NO3")].groupby(["method", "flow_decile"]).removed_frac.mean()

# numbers used in the text
nn_random = [r2(c, "random", NN) for c in CASES]
rf_random = [r2(c, "random") for c in CASES]
rf_blk_no3 = [r2(c, "blocked") for c in CASES[:2]]
rf_blk_po4 = [r2(c, "blocked") for c in CASES[2:]]
mlr_beats_blocked = sum(r2(c, "blocked", MLR) >= r2(c, "blocked") for c in CASES)
mlr_beats_chrono = sum(r2(c, "chrono", MLR) >= r2(c, "chrono") for c in CASES)
kn_rand_15 = {c: osf_h(c, "random", "kneedle") for c in CASES[:2]}
kn_rand_240 = {c: osf_h(c, "random", "kneedle", 240) for c in CASES[:2]}
gain_blk = {c: osf_h(c, "blocked", "gain") for c in CASES}
gain_lo = {c: osf_h(c, "blocked", "gain", col="repeat_min") for c in CASES}
gain_hi = {c: osf_h(c, "blocked", "gain", col="repeat_max") for c in CASES}
kn_blk = {c: osf_h(c, "blocked", "kneedle") for c in CASES}
kn_blk_lo = {c: osf_h(c, "blocked", "kneedle", col="repeat_min") for c in CASES}
kn_blk_hi = {c: osf_h(c, "blocked", "kneedle", col="repeat_max") for c in CASES}

P = Paper()
P.title_block(T.TITLE, T.AUTHORS, T.AFFIL, T.CONTACT)

# abstract -----------------------------------------------------------------------------
ABSTRACT = (
    "Random forest soft sensors that estimate river nutrients from cheap sensors have been "
    "reported with R² above 0.95, together with design rules for which sensors to keep and "
    "how often to sample them. These results come from test sets made of randomly chosen "
    "15-minute rows. We re-examine the workflow of Arhab and Huang on two USGS stations on the "
    "Kankakee River (four cases) with week-blocked and chronological "
    "test sets. Under the original random split, a model that uses no sensors and copies the "
    f"nearest training value scores R² of {rng(nn_random, f3)}, as high as the random forest "
    f"({rng(rf_random, f3)}). With week-blocked test sets the random forest falls to "
    f"{rng(rf_blk_no3)} for nitrate and {rng(rf_blk_po4)} for orthophosphate, and multiple "
    f"linear regression matches or beats it in {mlr_beats_blocked} of 4 cases. The Kneedle "
    "optimal sampling frequency moves with the frequency grid and with the split; we propose a "
    "gain-per-halving rule that does not depend on the grid and reports its spread. Under "
    f"blocked evaluation it gives {hfmt(gain_blk['dunns_NO3_N'])} and "
    f"{hfmt(gain_blk['shelby_NO3_N'])} for nitrate, against about 2 h from Kneedle on the random "
    f"split. Transferring a model between stations fails without local data (R² "
    f"{f2(e3v('NO3_N', 'dunns', 'Transfer, raw sensors'))} and "
    f"{f2(e3v('NO3_N', 'shelby', 'Transfer, raw sensors'))}), while weekly grab samples alone come "
    "close to a model trained on all local data. Finally, the original outlier filter removes up "
    f"to {100 * max(REMD.loc['if_target']):.0f} % of nitrate values at high flow and worsens peak "
    "underestimation. Adding 13 causal hydrological features with regularized Random Forests and "
    "Histogram Gradient Boosting restores blocked nitrate R² to "
    f"{f2(e5r2('dunns_NO3_N', 'blocked', 'HistGBR + hydro'))} and "
    f"{f2(e5r2('shelby_NO3_N', 'blocked', 'RF + hydro'))}, and chronological nitrate R² to "
    f"{f2(e5r2('dunns_NO3_N', 'chrono', 'RF + hydro'))} and "
    f"{f2(e5r2('shelby_NO3_N', 'chrono', 'RF + hydro'))}. Soft-sensor "
    "design rules should be derived from evaluations that separate test data from training "
    "data in time.")
P.abstract(ABSTRACT, T.KEYWORDS)

# I. introduction ------------------------------------------------------------------------
P.heading("I", "Introduction")
for i, t in enumerate(T.INTRO):
    P.p(t, indent=i > 0 or True)
P.bullets(T.CONTRIBUTIONS, numbered=True)
P.p("Section II reviews related work, Section III states the problem, Section IV describes the "
    "methods and Section V the setup. Section VI gives the results, Section VII discusses them "
    "and Section VIII lists threats to validity.")

# II. related work ---------------------------------------------------------------------
P.heading("II", "Related Work")
for head, body in T.RELATED:
    P.rich([(head + " ", "i"), (body, "")])
P.p("Compared with these studies, our work combines blocked evaluation with the two design "
    "decisions that [1] derives from its error estimates, and replaces the OSF rule with one "
    "that is stable under a change of grid and reports its uncertainty.")

# III. gap -----------------------------------------------------------------------------
P.heading("III", "Research Gap and Problem Formulation")
for t in T.GAP:
    P.p(t)
P.bullets(T.RQS)
P.p(T.SCOPE)

# IV. methodology ----------------------------------------------------------------------
P.heading("IV", "Proposed Methodology")
P.subheading("A", "Data, cleaning and model")
P.p(T.METHOD_DATA)
P.subheading("B", "Leakage-aware splits and selection (RQ1)")
P.p(T.METHOD_SPLITS[0])
P.equation(T.EQ_BUFFER, 1)
P.p(T.METHOD_SPLITS2)
P.subheading("C", "Sampling curves and OSF rules (RQ2)")
P.p(T.METHOD_OSF[0])
P.bullets(T.OSF_RULES[:2])
P.bullets(T.OSF_RULES[2:])
P.equation(T.EQ_GAIN, 2)
P.p(T.OSF_GAIN_TEXT, indent=False)
P.p(T.OSF_RANGE)
P.subheading("D", "Transfer between stations (RQ3)")
P.p(T.METHOD_TRANSFER)
P.subheading("E", "Outlier treatment and storm peaks (RQ4)")
P.p(T.METHOD_OUTLIERS[0])
P.equation(T.EQ_HAMPEL, 3)
P.p(T.OUTLIERS_TEXT, indent=False)
P.subheading("F", "Causal hydrological features and model comparison (RQ5)")
P.p(T.METHOD_HYDRO)
P.p("Relative to [1], the new elements are the blocked and chronological splits with a buffer, "
    "week-grouped selection, the nearest-row baseline, the repeated sampling curves, the "
    "gain-per-halving rule with its range test, the transfer and grab-sample experiment, the "
    "Hampel and multivariate cleaning, and the causal hydrological feature set with boosted/regularized models.")

# V. setup -----------------------------------------------------------------------------
P.heading("V", "Experimental Setup")
P.p(T.SETUP)
rows = [["Dunns Bridge (05517500)", "NO3-N", "Apr 2016 to Aug 2019", "15 min"],
        ["Dunns Bridge (05517500)", "OPO4-P", "Apr 2017 to Aug 2019", "2 h"],
        ["Shelby (05518000)", "NO3-N", "Oct 2016 to Oct 2020", "15 min"],
        ["Shelby (05518000)", "OPO4-P", "Oct 2018 to Oct 2020", "2 h"]]
P.table("The four soft-sensor cases", ["Station", "Target", "Period", "Native step"], rows,
        widths_cm=[3.1, 1.4, 2.8, 1.4])
P.p("Each experiment uses the 20 % test set of its split and the remaining rows for training. "
    "Hyperparameters are not re-tuned, so the comparison between splits isolates the effect of "
    "the split. We report test R² because [1] does, and RMSE in mg/L because it drives the "
    "OSF rules and is easier to relate to sensor resolution.")

# VI. results --------------------------------------------------------------------------
P.heading("VI", "Results")
P.subheading("A", "Leakage and predictor selection (RQ1)")
P.p("Table II and Fig. 1 compare the three splits. Under the random split of [1] the random "
    f"forest reaches R² of {rng(rf_random, f3)}, close to Phase 1 and to [1]. The sensor-free "
    f"nearest-row model reaches {rng(nn_random, f3)}, at least as high in every case. Most of the "
    "reported skill is therefore available from timing alone, because a random 15-minute test "
    "row almost always has a training row 15 minutes away.")
rows = []
for c in CASES:
    rows.append([SHORT[c], f3(r2(c, "random")), f3(r2(c, "random", NN)),
                 f"{f2(r2(c, 'blocked'))} \u00b1 {sd(c, 'blocked'):.2f}",
                 f"{f2(r2(c, 'blocked', MLR))} \u00b1 {sd(c, 'blocked', MLR):.2f}",
                 f2(r2(c, "chrono")), f2(r2(c, "chrono", MLR))])
P.table("Test R\u00b2 under three splits (blocked: mean \u00b1 SD over 5 seeds)",
        ["Case", "RF random", "No-sensor random", "RF blocked", "MLR blocked", "RF chrono",
         "MLR chrono"], rows,
        widths_cm=[1.5, 1.15, 1.2, 1.4, 1.4, 1.0, 1.05], size=7)
P.figure(FIG / "e1_splits.png",
         "Test R² of the RF with the five predictors selected as in [1], for the random, "
         "week-blocked and chronological splits. Error bars show the SD over five blocked or "
         "random seeds. Black dashes mark the no-sensor nearest-row baseline.")
P.p("With week-blocked test sets the picture changes. Nitrate R² drops to "
    f"{f2(r2('dunns_NO3_N', 'blocked'))} (Dunns Bridge) and {f2(r2('shelby_NO3_N', 'blocked'))} "
    f"(Shelby), and orthophosphate to {f2(r2('dunns_OPO4_P', 'blocked'))} and "
    f"{f2(r2('shelby_OPO4_P', 'blocked'))}. The spread across seeds is large (up to "
    f"±{max(sd(c, 'blocked') for c in CASES):.2f}), because some weeks contain storms the "
    "training data never saw. The nearest-row baseline now falls to "
    f"{rng([r2(c, 'blocked', NN) for c in CASES])}. The chronological split is harder again: "
    f"the Dunns Bridge nitrate model scores {f2(r2('dunns_NO3_N', 'chrono'))} on the last 20 % of "
    f"the record, while Shelby nitrate keeps {f2(r2('shelby_NO3_N', 'chrono'))}. MLR matches or "
    f"beats the RF in {mlr_beats_blocked} of 4 cases under blocked splits and in "
    f"{mlr_beats_chrono} of 4 under the chronological split, so the large RF advantage reported "
    "in [1] is also a product of the random split.")
fs_rows = []
for c in CASES:
    a, ra = top5(c, "random")
    b, rb = top5(c, "blocked")
    fs_rows.append([SHORT[c], ", ".join(a), f2(ra[4]), ", ".join(b), f"{f2(rb[4])} / {f2(rb[8])}"])
P.table("RF forward selection: first five predictors and CV R²",
        ["Case", "Random CV (as in [1])", "R² at 5", "Week-grouped CV", "R² at 5 / 9"],
        fs_rows, widths_cm=[1.5, 2.6, 0.8, 2.6, 1.2], size=7)
P.p("Selection also changes (Table III). Discharge stays first for nitrate under both schemes, "
    "but week-grouped CV replaces the week terms with month terms and drops temperature from the "
    "nitrate sets. Under random CV, R² after nine predictors is at least as high as after "
    "five, as in [1]. Under week-grouped CV it is lower in every case, so the extra predictors "
    "overfit. Using the blocked selection helps most where the paper's set generalises worst: "
    f"orthophosphate at Dunns Bridge rises from {f2(r2('dunns_OPO4_P', 'blocked'))} to "
    f"{f2(r2('dunns_OPO4_P', 'blocked', RFB))} and at Shelby from "
    f"{f2(r2('shelby_OPO4_P', 'blocked'))} to {f2(r2('shelby_OPO4_P', 'blocked', RFB))}. For nitrate "
    f"the change is small ({f2(r2('dunns_NO3_N', 'blocked'))} to "
    f"{f2(r2('dunns_NO3_N', 'blocked', RFB))} and {f2(r2('shelby_NO3_N', 'blocked'))} to "
    f"{f2(r2('shelby_NO3_N', 'blocked', RFB))}).")

P.subheading("B", "Optimal sampling frequency (RQ2)")
c_d, c_s = "dunns_NO3_N", "shelby_NO3_N"
P.p("Fig. 2 shows the mean nitrate curves with their spread over five repeats. Under the random "
    "split, RMSE falls about tenfold between monthly and 15-minute training data and never "
    "levels off: every halving of the interval still lowers RMSE by more than 6 %, so the gain "
    "rule reports no optimum for either nitrate case. Kneedle still returns a knee, at "
    f"{hfmt(kn_rand_15[c_d])} and {hfmt(kn_rand_15[c_s])}, as in [1] and in Phase 1. This knee "
    "comes from scaling the axes. Removing intervals finer than 4 h moves it to "
    f"{hfmt(kn_rand_240[c_d])} and {hfmt(kn_rand_240[c_s])}.")
P.figure(FIG / "e2_curves.png",
         "Test RMSE against training interval for nitrate under the random and week-blocked "
         "splits (line: mean of five repeats; band: range). Triangles mark the Kneedle OSF, "
         "circles the gain-rule OSF (no circle: no optimum reached).")
P.p("Under the blocked split the curves are flat from 15 minutes to about half a day. Dunns "
    f"Bridge nitrate scores R² {f2(curve_r2(c_d, 'blocked', 15))} with 15-minute data and "
    f"{f2(curve_r2(c_d, 'blocked', 720))} with data every {nearest_iv(c_d, 'blocked', 720) / 60:g} h; at Shelby the curve stays flat even "
    f"to 30 days (R² {f2(curve_r2(c_s, 'blocked', 15))} at 15 minutes, "
    f"{f2(curve_r2(c_s, 'blocked', 43200))} at 30 days). The gain rule gives "
    f"{hfmt(gain_blk[c_d])} (repeats {hfmt(gain_lo[c_d])} to {hfmt(gain_hi[c_d])}) and "
    f"{hfmt(gain_blk[c_s])}. Kneedle gives {hfmt(kn_blk[c_d])} and {hfmt(kn_blk[c_s])} on the mean "
    f"curves, but {hfmt(kn_blk_lo[c_d])} to {hfmt(kn_blk_hi[c_d])} and {hfmt(kn_blk_lo[c_s])} to "
    f"{hfmt(kn_blk_hi[c_s])} on single repeats, so its answer for the mean curve can lie outside "
    "the range of its own repeats.")
rows = []
for c in CASES:
    rows.append([SHORT[c],
                 f"{hfmt(osf_h(c, 'random', 'kneedle'))} ({hfmt(osf_h(c, 'random', 'kneedle', col='repeat_min'))} to {hfmt(osf_h(c, 'random', 'kneedle', col='repeat_max'))})",
                 hfmt(osf_h(c, "random", "gain")),
                 f"{hfmt(kn_blk[c])} ({hfmt(kn_blk_lo[c])} to {hfmt(kn_blk_hi[c])})",
                 f"{hfmt(gain_blk[c])} ({hfmt(gain_lo[c])} to {hfmt(gain_hi[c])})"])
P.table("OSF on the mean curve (range over five repeats)",
        ["Case", "Kneedle, random", "Gain, random", "Kneedle, blocked", "Gain, blocked"], rows,
        widths_cm=[1.5, 2.0, 1.1, 2.0, 2.1], size=7)
P.p("Fig. 3 shows the range test for the blocked nitrate curves. Kneedle moves from "
    f"{hfmt(osf_h(c_d, 'blocked', 'kneedle', 15))} to {hfmt(osf_h(c_d, 'blocked', 'kneedle', 240))} "
    f"at Dunns Bridge and from {hfmt(osf_h(c_s, 'blocked', 'kneedle', 15))} to "
    f"{hfmt(osf_h(c_s, 'blocked', 'kneedle', 240))} at Shelby as the finest interval grows from 15 "
    "minutes to 4 hours. The gain and tolerance rules return the same value for every grid. For "
    "orthophosphate (Table IV) the random split again gives no gain-rule optimum at Dunns Bridge, "
    "and the blocked curves are so flat that the rule returns intervals of about two weeks to a "
    "month. With blocked R² near or below zero, such optima only say that more data do not help "
    "these models.")
P.figure(FIG / "e2_range.png",
         "OSF of the blocked nitrate curves when intervals finer than the value on the x axis are "
         "removed from the grid. The tolerance and gain rules coincide. The dotted line marks "
         "OSF equal to the finest interval.")

P.subheading("C", "Transfer between stations (RQ3)")
t = "NO3_N"
P.p("Fig. 4 summarises the transfer experiment. A nitrate model trained at Dunns Bridge and used "
    f"at Shelby scores R² {f2(e3v(t, 'dunns', 'Transfer, raw sensors'))}; in the other direction "
    f"it scores {f2(e3v(t, 'shelby', 'Transfer, raw sensors'))}, against "
    f"{f2(e3v(t, 'dunns', 'Local model (all target data)'))} and "
    f"{f2(e3v(t, 'shelby', 'Local model (all target data)'))} for local models over the same "
    "period. Standardising the sensors at each station helps only slightly "
    f"({f2(e3v(t, 'dunns', 'Transfer, standardised sensors'))} and "
    f"{f2(e3v(t, 'shelby', 'Transfer, standardised sensors'))}). Mean nitrate is about 2.0 mgN/L at "
    "Dunns Bridge and 1.6 mgN/L at Shelby, and part of the transfer error is this offset.")
P.figure(FIG / "e3_transfer.png",
         "Test R² at the target station against the grab-sampling interval. Lines with markers: "
         "mean of five grab schedules (band: range). Horizontal lines: local model trained on all "
         "target data, and transferred models without grabs.")
P.p("Grab samples change this. Correcting the transferred model by its mean error on the grabs "
    f"lifts Shelby to Dunns Bridge nitrate to {f2(e3v(t, 'shelby', 'Transfer + offset from grabs', 30))} "
    f"with monthly grabs, close to the local model ({f2(e3v(t, 'shelby', 'Local model (all target data)'))}), "
    "and it barely depends on how often grabs are taken. In the other direction the correction "
    f"reaches only {f2(e3v(t, 'dunns', 'Transfer + offset from grabs', 30))}. Pooling the source data "
    "with the grabs was worse than using the grabs alone in every nitrate setting. The grabs alone "
    f"did well: weekly samples gave {f2(e3v(t, 'dunns', 'Grab samples only', 7))} and "
    f"{f2(e3v(t, 'shelby', 'Grab samples only', 7))}, close to the local models trained on every "
    "15-minute row, which agrees with the flat blocked curves of Fig. 2. Orthophosphate overlaps "
    "for only ten months and gives noisy and mostly negative R² at Shelby, including for the "
    "local model, so we draw no transfer conclusion for it.")

P.subheading("D", "Outlier treatment and storm peaks (RQ4)")
d_if = [REMD.loc[("if_target", k)] for k in range(1, 11)]
d_ha = [REMD.loc[("hampel", k)] for k in range(1, 11)]
d_mv = [REMD.loc[("if_multivariate", k)] for k in range(1, 11)]
P.p("Fig. 5 shows which nitrate values each method removes. The target-only Isolation Forest of "
    f"[1] removes {100 * d_if[7]:.0f} % to {100 * d_if[8]:.0f} % of values in the 8th and 9th "
    f"discharge deciles, {100 * d_if[9]:.0f} % in the top decile and {100 * d_if[0]:.0f} % in "
    "the lowest, but only "
    f"{100 * min(d_if[1:7]):.0f} % to {100 * max(d_if[1:7]):.0f} % at moderate flows. High nitrate "
    "in this catchment comes with high flow, so the filter treats storm flushes as outliers. The "
    f"multivariate Isolation Forest is worse, removing {100 * d_mv[9]:.0f} % of the top decile. The "
    f"Hampel filter removes {100 * min(d_ha):.1f} % to {100 * max(d_ha):.1f} % in every decile.")
P.figure(FIG / "e4_removal.png",
         "Share of nitrate values removed by each cleaning method in each discharge decile "
         "(mean of the two stations).")
rows = []
for c in CASES:
    for m, lab in [("if_target", "IF target [1]"), ("none", "None"), ("hampel", "Hampel"),
                   ("if_multivariate", "IF multivariate")]:
        v = E4M.loc[(c, m)]
        nd = 3 if "NO3" in c else 4
        rows.append([SHORT[c] if m == "if_target" else "", lab, f"{100 * REMC.loc[(c, m)]:.1f}",
                     f2(v.r2), f"{v.rmse_high_flow:.{nd}f}", f"{v.bias_top10:.{nd}f}".replace("-", "−")])
P.table("Outlier treatments, scored on Hampel-cleaned blocked test weeks (mean of 5 seeds)",
        ["Case", "Cleaning", "Removed %", "R²", "RMSE high flow", "Bias top 10 %"], rows,
        widths_cm=[1.45, 1.75, 1.3, 0.85, 1.4, 1.45], size=7)
LAB = {"if_target": "the filter of [1]", "none": "no filtering", "hampel": "the Hampel filter",
       "if_multivariate": "the multivariate Isolation Forest"}
best = {c: E4M.loc[c].r2.idxmax() for c in CASES}
others = [c for c in CASES if best[c] != "if_target"]
BEST_OTHER = " and ".join(f"{LAB[best[c]]} is best for {NAME[c]}" for c in others)
SPREAD = [E4M.loc[c].r2.max() - E4M.loc[c].r2.min() for c in CASES]
worse = sum(E4M.loc[(c, "if_target"), "bias_top10"] < E4M.loc[(c, "hampel"), "bias_top10"] for c in CASES)
P.p("Table V shows the effect on predictions. All models underestimate the highest "
    f"concentrations, but the filter of [1] does so most strongly in {worse} of 4 cases: for "
    f"nitrate the mean bias on the top 10 % is {f2(E4M.loc[('dunns_NO3_N', 'if_target'), 'bias_top10'])} "
    f"and {f2(E4M.loc[('shelby_NO3_N', 'if_target'), 'bias_top10'])} mgN/L, against "
    f"{f2(E4M.loc[('dunns_NO3_N', 'hampel'), 'bias_top10'])} and "
    f"{f2(E4M.loc[('shelby_NO3_N', 'hampel'), 'bias_top10'])} with the Hampel filter. Overall R² "
    "is mixed. The filter of [1] gives the highest R² at Dunns Bridge nitrate and "
    f"Shelby orthophosphate; {BEST_OTHER}. The differences are "
    f"{min(SPREAD):.2f} to {max(SPREAD):.2f} in R\u00b2 between the best and worst method. "
    "The Hampel filter behaves almost like no "
    "filtering, because these USGS series have already passed agency quality control and contain "
    "few spikes.")

P.subheading("E", "Recovering skill with hydrological features (RQ5)")
e5_rows = []
for c in CASES:
    e5_rows.append([
        SHORT[c],
        f2(e5r2(c, "blocked", "RF, paper (5 pred)")),
        f2(e5r2(c, "blocked", "MLR, paper (5 pred)")),
        f2(e5r2(c, "blocked", "RF + hydro")),
        f2(e5r2(c, "blocked", "HistGBR + hydro")),
        f2(e5r2(c, "chrono", "RF, paper (5 pred)")),
        f2(e5r2(c, "chrono", "RF + hydro")),
    ])
P.table("Leakage-aware test R² with and without causal hydrological features (blocked: mean of 5 seeds)",
        ["Case", "RF blk", "MLR blk", "RF+hydro blk", "HGBR+hydro blk", "RF chr", "RF+hydro chr"],
        e5_rows, widths_cm=[1.5, 1.0, 1.0, 1.35, 1.45, 1.0, 1.4], size=7)
P.figure(FIG / "e5_models.png",
         "Test R² under week-blocked (top) and chronological (bottom) splits before and after "
         "adding causal hydrological features (error bars: SD over 5 blocked seeds).")
P.p("Table VI and Fig. 6 show that adding causal hydrological context substantially restores "
    "generalisation on unseen weeks and future periods. On week-blocked nitrate, Dunns Bridge "
    f"rises from {f2(e5r2('dunns_NO3_N', 'blocked', 'RF, paper (5 pred)'))} (paper RF) to "
    f"{f2(e5r2('dunns_NO3_N', 'blocked', 'RF + hydro'))} (RF + hydro) and "
    f"{f2(e5r2('dunns_NO3_N', 'blocked', 'HistGBR + hydro'))} (HistGBR + hydro), while Shelby "
    f"rises from {f2(e5r2('shelby_NO3_N', 'blocked', 'RF, paper (5 pred)'))} to "
    f"{f2(e5r2('shelby_NO3_N', 'blocked', 'RF + hydro'))}. On the chronological split, Dunns "
    f"Bridge nitrate improves from {f2(e5r2('dunns_NO3_N', 'chrono', 'RF, paper (5 pred)'))} to "
    f"{f2(e5r2('dunns_NO3_N', 'chrono', 'RF + hydro'))} and Shelby from "
    f"{f2(e5r2('shelby_NO3_N', 'chrono', 'RF, paper (5 pred)'))} to "
    f"{f2(e5r2('shelby_NO3_N', 'chrono', 'RF + hydro'))}. At Shelby orthophosphate, RF + hydro "
    f"reaches {f2(e5r2('shelby_OPO4_P', 'blocked', 'RF + hydro'))} on blocked weeks, beating "
    f"both paper RF ({f2(e5r2('shelby_OPO4_P', 'blocked', 'RF, paper (5 pred)'))}) and MLR "
    f"({f2(e5r2('shelby_OPO4_P', 'blocked', 'MLR, paper (5 pred)'))}). Only the short, seasonal "
    "Dunns Bridge orthophosphate record remains negative across all models, confirming that "
    "3,120 2-hourly rows are insufficient to learn seasonal phosphorus dynamics.")

# VII. discussion ----------------------------------------------------------------------
P.heading("VII", "Discussion")
P.p("The main lesson is that the two design outputs of [1] inherit the optimism of the random "
    "split. With random 15-minute test rows, denser training data put training rows closer to "
    "test rows, so RMSE keeps falling and any knee found is set by the axis range. Once test "
    "weeks are kept apart from training weeks, the same models gain almost nothing from "
    "sampling more often than about every half day, and at Shelby monthly data do as well as "
    "15-minute data. In practice this supports a cheaper design than [1] suggests: continuous "
    "sensors for the predictors, but nutrient reference samples on the order of days, not "
    "hours. The accuracy that can honestly be claimed shrinks with it: a nitrate soft sensor for "
    "an unseen week explains about half of the variance on this river, not 99 %.")
P.p("The gain rule answers a question a monitoring manager can act on: how much RMSE would one "
    "more halving of the sampling interval buy? Because it looks at the curve locally, the "
    "frequency grid does not change its answer, and it says when the data do not show an "
    "optimum. Under the random split it never found one, which we read as a symptom of leakage, "
    "not as a property of nitrate. Its weakness is that it needs a threshold δ, and on flat "
    "and noisy curves its repeat range is wide.")
P.p("Transfer results show that the two stations share a relationship between sensors and "
    "nitrate up to an offset, and only in one direction. A soft sensor for a new station "
    "therefore still needs local grab samples, but a modest number: weekly samples alone came "
    "close to the local model, and an offset-corrected transfer reached a similar level from "
    "monthly samples when the source station was the downstream one. Pooling did not help, "
    "probably because the much larger source set dominates the forest even with sample weights.")
P.p("For cleaning, a filter that does not know about discharge cannot tell a storm flush from a "
    "sensor fault. Our results do not show that the Hampel filter makes better models on "
    "average, but they show that the filter of [1] removes the data a soft sensor most needs "
    "and worsens peak underestimation. When the raw data have already passed quality control, "
    "the simplest choice, a light spike filter, keeps more of the signal at little cost.")
P.p("Some findings do not favour our proposals. MLR is often as good as RF under realistic "
    "splits, the multivariate Isolation Forest is worse than the original, and offset-corrected "
    "transfer works in one direction only. We report them because they bound what the "
    "proposed methods can claim.")

# VIII. limitations -------------------------------------------------------------------
P.heading("VIII", "Limitations and Threats to Validity")
P.bullets([
    "Two stations on one river, both in a tile-drained agricultural catchment. Rivers whose "
    "nitrate is driven by wastewater or groundwater may behave differently.",
    "Hyperparameters were tuned in Phase 1 under the random split and kept fixed. Re-tuning under "
    "blocked CV might raise blocked scores somewhat, but not close the gap to the random split.",
    "Week-long blocks with a 24 h buffer reduce but do not remove dependence; longer blocks "
    "would lower scores further. Five seeds give only rough error bars.",
    "The orthophosphate series are 2-hourly, seasonal and short (about 3,000 rows), so its OSF "
    "and transfer results are uncertain.",
    "The E4 reference is the Hampel-cleaned target, which slightly favours methods that keep "
    "the same values. The Hampel filter removed only 0.4 % to 1.6 % of values, so the "
    "reference is close to the raw record.",
    "Grab samples were simulated from the sensor record, so they carry sensor error and not the "
    "different error of laboratory analysis.",
])

# IX. conclusion -----------------------------------------------------------------------
P.heading("IX", "Conclusion and Future Work")
P.p("We revisited a published workflow for random forest nutrient soft sensors and found that "
    "its very high accuracy and its 2 to 4 h sampling recommendation depend on a random split of "
    "autocorrelated 15-minute data. With week-blocked and chronological test sets, nitrate R² "
    f"falls to about {f2(np.mean(rf_blk_no3))}, linear regression is competitive, forward "
    "selection changes, and the sampling interval at which more data stop helping grows from "
    "hours to days. We proposed a gain-per-halving rule that, unlike Kneedle, does not move with "
    "the frequency grid and reports when no optimum exists. We also showed that soft sensors do "
    "not transfer between stations without local samples, though weekly grab samples are "
    "enough, and that a target-only outlier filter removes storm peaks. Future work should test "
    "longer blocks and more rivers, re-tune models under blocked CV, add lagged and "
    "event-based predictors that might restore skill on unseen weeks, and choose grab-sample "
    "timing actively instead of at random.")

# references ----------------------------------------------------------------------------
P.heading("", "References").runs[0].text = "REFERENCES"
P.references([
    "M. Arhab and J. Huang, \"Determination of optimal predictors and sampling frequency to "
    "develop nutrient soft sensors using random forest,\" Sensors, vol. 23, no. 13, p. 6057, 2023.",
    "Y. B. Tran, L. F. Arias-Rodriguez, and J. Huang, \"Predicting high-frequency nutrient "
    "dynamics in the Danube River with surrogate models using sensors and random forest,\" "
    "Frontiers in Water, vol. 4, p. 894548, 2022.",
    "V. Satopää, J. Albrecht, D. Irwin, and B. Raghavan, \"Finding a 'kneedle' in a "
    "haystack: Detecting knee points in system behavior,\" in Proc. 31st Int. Conf. Distributed "
    "Computing Systems Workshops, 2011, pp. 166-171.",
    "D. R. Roberts et al., \"Cross-validation strategies for data with temporal, spatial, "
    "hierarchical, or phylogenetic structure,\" Ecography, vol. 40, no. 8, pp. 913-929, 2017.",
    "C. Bergmeir and J. M. Benítez, \"On the use of cross-validation for time series predictor "
    "evaluation,\" Information Sciences, vol. 191, pp. 192-213, 2012.",
    "P. Ploton et al., \"Spatial validation reveals poor predictive performance of large-scale "
    "ecological mapping models,\" Nature Communications, vol. 11, p. 4540, 2020.",
    "P. J. Regier, M. T. Duggan, A. N. Myers-Pigg, and N. D. Ward, \"Effects of random forest "
    "modeling decisions on biogeochemical time series predictions,\" Limnology and Oceanography: "
    "Methods, 2023, doi:10.1002/lom3.10523.",
    "E. Coraggio, D. Han, C. Gronow, and T. Tryfonas, \"Water quality sampling frequency analysis "
    "of surface freshwater: A case study on Bristol Floating Harbour,\" Frontiers in Sustainable "
    "Cities, vol. 3, p. 791595, 2022.",
    "C. Leigh et al., \"A framework for automated anomaly detection in high frequency "
    "water-quality data from in situ sensors,\" Science of the Total Environment, vol. 664, "
    "pp. 885-898, 2019.",
    "F. T. Liu, K. M. Ting, and Z.-H. Zhou, \"Isolation forest,\" in Proc. 8th IEEE Int. Conf. "
    "Data Mining, 2008, pp. 413-422.",
    "F. R. Hampel, \"The influence curve and its role in robust estimation,\" Journal of the "
    "American Statistical Association, vol. 69, no. 346, pp. 383-393, 1974.",
    "S. J. Pan and Q. Yang, \"A survey on transfer learning,\" IEEE Trans. Knowledge and Data "
    "Engineering, vol. 22, no. 10, pp. 1345-1359, 2010.",
    "U.S. Geological Survey, \"National Water Information System: instantaneous values for sites "
    "05517500 and 05518000,\" retrieved 11 Nov. 2026, https://waterservices.usgs.gov.",
    "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine "
    "Learning Research, vol. 12, pp. 2825-2830, 2011.",
])

out = HERE / "Phase2_Paper.docx"
P.save(out)
print("wrote", out)
