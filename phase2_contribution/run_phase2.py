"""Phase 2 experiments (E1 to E5). Results go to results/, one CSV per experiment.

    python run_phase2.py            # all experiments (about 25 minutes on 2 CPU cores)
    python run_phase2.py --exp e1   # one experiment (e1 must run before e2 and e4)

E1  leakage: random vs blocked-week vs chronological splits, forward selection under each.
E2  optimal sampling frequency: repeated curves, three OSF rules, range sensitivity.
E3  transfer between the two stations, with grab samples at the target station.
E4  outlier treatment and accuracy on storm peaks.
E5  causal hydrological features with RF, HistGBR and Ridge under leakage-aware splits.
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import config as C
from src import features as FEAT
from src import modeling as M
from src import osf as O
from src import outliers as OUT
from src import preprocess as PP
from src import splits as SP

RES = C.RESULTS_DIR
LOGF = None


def log(msg):
    print(msg, flush=True)
    LOGF.write(msg + "\n")
    LOGF.flush()


def rf(target, seed=C.SEED):
    m = M.make_rf(C.RF_PARAMS, C.N_TREES[target])
    m.set_params(random_state=seed)
    return m


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if len(y) < 2:
        return {"r2": np.nan, "rmse": np.nan}
    return {"r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "rmse": float(np.sqrt(((y - p) ** 2).mean()))}


def fit_predict(model, train, test, preds, target, weight=None):
    model.fit(train[preds].to_numpy(), train[target].to_numpy(), sample_weight=weight)
    return model.predict(test[preds].to_numpy())


# E1: leakage --------------------------------------------------------------------------
def e1():
    fs_rows, ev_rows = [], []
    for case in C.CASES:
        cid, t = C.case_id(case), case["target"]
        log(f"== E1 {cid}")
        df, _ = PP.prepare_case(case, log=lambda m: None)

        # forward selection under the paper's CV and under blocked CV (seed 42 splits)
        tr_r, _ = SP.make_split("random", df)
        tr_b, _ = SP.make_split("blocked", df)
        cv, groups = SP.blocked_cv(tr_b)
        runs = [("random", "RF", tr_r, lambda: rf(t), None, None),
                ("blocked", "RF", tr_b, lambda: rf(t), cv, groups),
                ("random", "MLR", tr_r, M.mlr, None, None),
                ("blocked", "MLR", tr_b, M.mlr, cv, groups)]
        best = {}
        for cvname, model, tr, factory, cvo, grp in runs:
            log(f"  forward selection, {model}, {cvname} CV")
            h = M.forward_selection(tr, t, factory, log=lambda m: None, cv=cvo, groups=grp)
            for r in h:
                fs_rows.append({"case_id": cid, "cv": cvname, "model": model, **r})
            best[(cvname, model)] = [r["added"] for r in h][:C.N_BEST]
            log(f"    {[r['added'] for r in h]}  R2@5={h[4]['cv_r2']:.3f}")

        # test evaluation, repeated over split seeds (chronological has one split)
        for split in ["random", "blocked", "chrono"]:
            for seed in (C.SPLIT_SEEDS if split != "chrono" else [C.SEED]):
                tr, te = SP.make_split(split, df, seed)
                y = te[t].to_numpy()
                models = {
                    "RF, paper predictors": (rf(t), best[("random", "RF")]),
                    "RF, blocked-CV predictors": (rf(t), best[("blocked", "RF")]),
                    "RF, all 9": (rf(t), C.PREDICTORS),
                    "MLR, paper predictors": (M.mlr(), best[("random", "MLR")]),
                }
                for name, (mdl, preds) in models.items():
                    ev_rows.append({"case_id": cid, "split": split, "seed": seed, "model": name,
                                    "n_train": len(tr), "n_test": len(te),
                                    **metrics(y, fit_predict(mdl, tr, te, preds, t))})
                ev_rows.append({"case_id": cid, "split": split, "seed": seed,
                                "model": "Nearest training row (no sensors)",
                                "n_train": len(tr), "n_test": len(te),
                                **metrics(y, SP.nearest_row_baseline(tr, te, t))})
            sub = pd.DataFrame(ev_rows)
            sub = sub[(sub.case_id == cid) & (sub.split == split)]
            log(f"  {split:8s} " + "  ".join(
                f"{m.split(',')[0][:3]}:{g.r2.mean():.3f}" for m, g in sub.groupby("model")))
    pd.DataFrame(fs_rows).to_csv(RES / "e1_forward_selection.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(RES / "e1_evaluation.csv", index=False)


def best_predictors(cid, cvname):
    fs = pd.read_csv(RES / "e1_forward_selection.csv")
    h = fs[(fs.case_id == cid) & (fs.cv == cvname) & (fs.model == "RF")].sort_values("step")
    return list(h.added)[:C.N_BEST]


# E2: optimal sampling frequency ---------------------------------------------------------
def e2():
    curves, summ = [], []
    for case in C.CASES:
        cid, t, base = C.case_id(case), case["target"], case["base_min"]
        df, _ = PP.prepare_case(case, log=lambda m: None)
        for split in ["random", "blocked"]:
            log(f"== E2 {cid} {split}")
            tr, te = SP.make_split(split, df)
            c = O.sampling_curves(tr, te, best_predictors(cid, split), t, base,
                                  C.N_TREES[t], log=log)
            c["case_id"], c["split"] = cid, split
            curves.append(c)
            for finest in [f for f in [15, 30, 60, 120, 240] if f >= base]:
                s = O.summarise(c, finest)
                for rule, v in s.items():
                    summ.append({"case_id": cid, "split": split, "finest_min": finest,
                                 "rule": rule, **v})
            full = O.summarise(c)
            log("    " + "  ".join(f"{k}: {v['mean_curve'] / 60:.2f} h "
                                   f"[{v['repeat_min'] / 60:.2f}, {v['repeat_max'] / 60:.2f}]"
                                   for k, v in full.items()))
    pd.concat(curves).to_csv(RES / "e2_curves.csv", index=False)
    pd.DataFrame(summ).to_csv(RES / "e2_osf.csv", index=False)


# E3: transfer between stations ----------------------------------------------------------
OVERLAP = {"NO3_N": ("2016-10-19", "2019-08-06"), "OPO4_P": ("2018-10-19", "2019-08-06")}


def standardise(df, ref):
    out = df.copy()
    for c in C.SENSOR_PREDICTORS:
        out[c] = (df[c] - ref[c].mean()) / ref[c].std()
    return out


def e3():
    rows = []
    for t in ["NO3_N", "OPO4_P"]:
        start, end = OVERLAP[t]
        data = {}
        for st in ["dunns", "shelby"]:
            case = dict(next(c for c in C.CASES if c["station"] == st and c["target"] == t),
                        start=start, end=end)
            data[st], _ = PP.prepare_case(case, log=lambda m: None)
        for src, tgt in [("dunns", "shelby"), ("shelby", "dunns")]:
            log(f"== E3 {t} {src} -> {tgt}")
            weeks = np.unique(SP.week_id(data[tgt].index))
            W = set(np.random.RandomState(C.SEED).choice(weeks, int(round(0.2 * len(weeks))),
                                                          replace=False))
            tgt_tr, tgt_te = SP.blocked_week(data[tgt], test_weeks=W)
            src_tr, _ = SP.blocked_week(data[src], test_weeks=W)
            # station standardisation uses each station's sensor data only (no target values)
            src_s, tr_s, te_s = (standardise(src_tr, data[src]), standardise(tgt_tr, data[tgt]),
                                 standardise(tgt_te, data[tgt]))
            y = tgt_te[t].to_numpy()
            P = C.PREDICTORS
            base = {"case": t, "source": src, "target": tgt, "n_test": len(tgt_te)}
            rows.append({**base, "setting": "Local model (all target data)", "grab_days": 0,
                         "repeat": 0, **metrics(y, fit_predict(rf(t), tgt_tr, tgt_te, P, t))})
            rows.append({**base, "setting": "Transfer, raw sensors", "grab_days": 0, "repeat": 0,
                         **metrics(y, fit_predict(rf(t), src_tr, tgt_te, P, t))})
            rows.append({**base, "setting": "Transfer, standardised sensors", "grab_days": 0,
                         "repeat": 0, **metrics(y, fit_predict(rf(t), src_s, te_s, P, t))})
            src_model = rf(t).fit(src_s[P].to_numpy(), src_s[t].to_numpy())
            src_pred_te = src_model.predict(te_s[P].to_numpy())
            for d in C.GRAB_DAYS:
                for r in range(C.OSF_REPEATS):
                    rng = np.random.RandomState(200 + r)
                    key = ((tr_s.index - SP.ORIGIN) // pd.Timedelta(days=d)).to_numpy()
                    pick = (pd.Series(rng.permutation(len(tr_s)), index=tr_s.index)
                            .groupby(key).idxmin().to_numpy())
                    grabs = tr_s.loc[pick]
                    rows.append({**base, "setting": "Grab samples only", "grab_days": d,
                                 "repeat": r, "n_grabs": len(grabs),
                                 **metrics(y, fit_predict(rf(t, C.SEED + r), grabs, te_s, P, t))})
                    # offset correction: shift the transferred model by its mean error on the grabs
                    offset = float((grabs[t] - src_model.predict(grabs[P].to_numpy())).mean())
                    rows.append({**base, "setting": "Transfer + offset from grabs", "grab_days": d,
                                 "repeat": r, "n_grabs": len(grabs),
                                 **metrics(y, src_pred_te + offset)})
                    pooled = pd.concat([src_s, grabs])
                    w = np.r_[np.ones(len(src_s)), np.full(len(grabs), len(src_s) / len(grabs))]
                    rows.append({**base, "setting": "Transfer + grab samples", "grab_days": d,
                                 "repeat": r, "n_grabs": len(grabs),
                                 **metrics(y, fit_predict(rf(t, C.SEED + r), pooled, te_s, P, t,
                                                          weight=w))})
            sub = pd.DataFrame(rows)
            sub = sub[(sub.case == t) & (sub.source == src)]
            log("    " + "  ".join(f"{k[:22]}:{g.r2.mean():.3f}"
                                   for k, g in sub[sub.grab_days.isin([0, 7])].groupby("setting")))
    pd.DataFrame(rows).to_csv(RES / "e3_transfer.csv", index=False)


# E4: outliers and storm peaks -----------------------------------------------------------
def e4():
    rows, removal = [], []
    for case in C.CASES:
        cid, t = C.case_id(case), case["target"]
        log(f"== E4 {cid}")
        preds = best_predictors(cid, "blocked")
        frames = {m: OUT.prepare(case, m) for m in OUT.METHODS}
        raw = PP.load_station(case["station"]).loc[case["start"]:case["end"]]
        q90 = raw.Flow.quantile(0.9)
        # removal by flow decile (diagnostic)
        y0 = raw[t].where(raw[t] > 0)
        dec = pd.qcut(raw.Flow, 10, labels=False)
        for m in OUT.METHODS:
            kept = OUT.clean_target(raw[C.SENSOR_PREDICTORS + [t]], case, m)
            for d in range(10):
                sel = (dec == d) & y0.notna()
                removal.append({"case_id": cid, "method": m, "flow_decile": d + 1,
                                "removed_frac": float((kept[sel].isna()).mean())})
        weeks = np.unique(SP.week_id(frames["none"].index))
        for seed in C.SPLIT_SEEDS:
            W = set(np.random.RandomState(seed).choice(weeks, int(round(0.2 * len(weeks))),
                                                        replace=False))
            for m, df in frames.items():
                tr, te = SP.blocked_week(df, test_weeks=W)
                tr = tr[tr[t].notna()]
                te = te[te.ref.notna()]
                p = fit_predict(rf(t), tr, te, preds, t)
                y = te.ref.to_numpy()
                hi_flow = (te.Flow >= q90).to_numpy()
                top = y >= np.quantile(y, 0.9)
                rows.append({"case_id": cid, "method": m, "seed": seed, "n_train": len(tr),
                             **metrics(y, p),
                             "rmse_high_flow": metrics(y[hi_flow], p[hi_flow])["rmse"],
                             "rmse_top10": metrics(y[top], p[top])["rmse"],
                             "bias_top10": float((p[top] - y[top]).mean())})
        sub = pd.DataFrame(rows)
        sub = sub[sub.case_id == cid].groupby("method")[["r2", "rmse_high_flow", "bias_top10"]].mean()
        log(sub.round(4).to_string())
    pd.DataFrame(rows).to_csv(RES / "e4_peaks.csv", index=False)
    pd.DataFrame(removal).to_csv(RES / "e4_removal.csv", index=False)


# E5: hydrological features and model comparison under leakage-aware splits ------------
def e5():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fs = pd.read_csv(RES / "e1_forward_selection.csv")
    rows = []
    for case in C.CASES:
        cid, t = C.case_id(case), case["target"]
        log(f"== E5 {cid}")
        df, all_preds = FEAT.prepare_case_hydro(case, log=log)

        h_rf = fs[(fs.case_id == cid) & (fs.cv == "random") & (fs.model == "RF")].sort_values("step")
        h_mlr = fs[(fs.case_id == cid) & (fs.cv == "random") & (fs.model == "MLR")].sort_values("step")
        rf5 = list(h_rf.added)[:C.N_BEST]
        mlr5 = list(h_mlr.added)[:C.N_BEST]

        for split in ["blocked", "chrono"]:
            for seed in (C.SPLIT_SEEDS if split != "chrono" else [C.SEED]):
                tr, te = SP.make_split(split, df, seed)
                y = te[t].to_numpy()
                models = {
                    "RF, paper (5 pred)": (rf(t), rf5),
                    "MLR, paper (5 pred)": (M.mlr(), mlr5),
                    "RF + hydro": (M.make_rf(dict(C.RF_PARAMS, min_samples_leaf=12), C.N_TREES[t]), all_preds),
                    "HistGBR (9 pred)": (HistGradientBoostingRegressor(
                        max_iter=200, max_depth=6, learning_rate=0.05,
                        min_samples_leaf=20, l2_regularization=1.0, random_state=C.SEED), C.PREDICTORS),
                    "HistGBR + hydro": (HistGradientBoostingRegressor(
                        max_iter=200, max_depth=6, learning_rate=0.05,
                        min_samples_leaf=20, l2_regularization=1.0, random_state=C.SEED), all_preds),
                    "Ridge + hydro": (make_pipeline(
                        StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))), all_preds),
                }
                for name, (mdl, preds) in models.items():
                    mdl.fit(tr[preds].to_numpy(), tr[t].to_numpy())
                    pred = mdl.predict(te[preds].to_numpy())
                    rows.append({"case_id": cid, "split": split, "seed": seed, "model": name,
                                 "n_train": len(tr), "n_test": len(te), **metrics(y, pred)})
            sub = pd.DataFrame(rows)
            sub = sub[(sub.case_id == cid) & (sub.split == split)]
            log(f"  {split:8s} " + " | ".join(
                f"{m}:{g.r2.mean():.3f}" for m, g in sub.groupby("model")))
    pd.DataFrame(rows).to_csv(RES / "e5_models.csv", index=False)


def main():
    global LOGF
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="*", default=["e1", "e2", "e3", "e4", "e5"])
    ap.add_argument("--smoke", action="store_true",
                    help="quick check on 5 months of data; writes to results_smoke/")
    args = ap.parse_args()
    global RES
    if args.smoke:
        RES = C.ROOT / "results_smoke"
        C.RESULTS_DIR = RES
        for c in C.CASES:
            c["end"] = str((pd.Timestamp(c["start"]) + pd.Timedelta(days=150)).date())
        OVERLAP.update({"NO3_N": ("2016-10-19", "2017-03-01"), "OPO4_P": ("2019-04-01", "2019-08-06")})
        C.SPLIT_SEEDS[:] = [42, 1]
        C.OSF_REPEATS = 2
    RES.mkdir(exist_ok=True)
    LOGF = open(RES / "run_log.txt", "a")
    log(f"\n##### {time.strftime('%Y-%m-%d %H:%M:%S')} experiments={args.exp}")
    for e in args.exp:
        t0 = time.time()
        globals()[e]()
        log(f"-- {e} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
