"""Run the full Phase 1 reproduction of Arhab & Huang (2023).

    python run_all.py                    # all 4 cases, full settings
    python run_all.py --cases shelby_NO3_N # a single case
    python run_all.py --fast             # quick smoke run (subsampled tuning, small grid)

Per-case outputs go to results/<case>/ ; summary tables to results/ ; figures to figures/.
Finished cases are skipped unless --force is given.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src import config as C
from src import modeling as M
from src import plots as P
from src import preprocess as PP
from src import sampling as S


def run_case(case, args, log):
    cid = C.case_id(case)
    out = C.RESULTS_DIR / cid
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists() and not args.force:
        log(f"== {cid}: already done, skipping (use --force to rerun)")
        return json.loads((out / "summary.json").read_text())
    t0 = time.time()
    tgt = case["target"]
    log(f"== {cid}")

    # 1. preprocessing and split
    df, prep_stats = PP.prepare_case(case, log=log)
    work, test = PP.split_monthly(df)
    log(f"  working={len(work)}  test={len(test)}")
    df.describe().T.to_csv(out / "descriptive_stats.csv")

    # 2. hyper-parameter tuning on all 9 predictors
    tune = work.sample(n=min(len(work), args.tune_sample), random_state=C.SEED) \
        if args.tune_sample else work
    grid = dict(C.PARAM_GRID)
    if args.fast:
        grid.update(max_depth=[20], min_samples_split=[6], min_samples_leaf=[6, 20])
    params, tune_r2, n_comb = M.tune_hyperparameters(
        tune[C.PREDICTORS].to_numpy(), tune[tgt].to_numpy(), grid, log)

    # 3. number of trees
    n_trees, tree_curve = M.select_n_trees(work[C.PREDICTORS].to_numpy(),
                                           work[tgt].to_numpy(), params, log)
    pd.DataFrame(tree_curve).to_csv(out / "tree_curve.csv", index=False)

    # 4. forward selection: RF and MLR
    fs_trees = args.fs_trees or n_trees
    log(f"  forward selection RF ({fs_trees} trees)")
    fs_rf = pd.DataFrame(M.forward_selection(work, tgt, lambda: M.make_rf(params, fs_trees),
                                             log=log))
    fs_rf.to_csv(out / "forward_selection_rf.csv", index=False)
    log("  forward selection MLR")
    fs_mlr = pd.DataFrame(M.forward_selection(work, tgt, M.mlr, log=log))
    fs_mlr.to_csv(out / "forward_selection_mlr.csv", index=False)
    best_rf = fs_rf["added"].tolist()[:C.N_BEST]
    best_mlr = fs_mlr["added"].tolist()[:C.N_BEST]

    # 5. unseen-test evaluation
    rf5, _ = M.fit_and_test(M.make_rf(params, n_trees), work, test, best_rf, tgt)
    mlr5, _ = M.fit_and_test(M.mlr(), work, test, best_mlr, tgt)
    rf9, _ = M.fit_and_test(M.make_rf(params, n_trees), work, test, C.PREDICTORS, tgt)
    mlr9, _ = M.fit_and_test(M.mlr(), work, test, C.PREDICTORS, tgt)
    log(f"  test RF5 R2={rf5['r2']:.4f} RMSE={rf5['rmse']:.4g} | MLR5 R2={mlr5['r2']:.4f} "
        f"RMSE={mlr5['rmse']:.4g} | RF9 R2={rf9['r2']:.4f}")

    # 6. sampling-frequency experiment + Kneedle
    log("  sampling-frequency experiment (40 frequencies)")
    base = case['base_min']
    freq, _ = S.frequency_experiment(work, test, best_rf, tgt, params, n_trees, base, log)
    freq.to_csv(out / "sampling_frequency.csv", index=False)
    knee = S.find_knee(freq)
    log(f"  knee: {knee}")

    # 7. observed vs predicted for monthly / daily / OSF / 15-min
    ivs = [C.MAX_INTERVAL_MIN, 24 * 60, int(knee["osf_interval_min"]) if knee else 120, base]
    labs = ["monthly", "daily", f"optimal ({ivs[2] / 60:g} h)",
            "15-min" if base == 15 else f"{base // 60}-h (native)"]
    preds, ts_metrics = {}, []
    for iv, lab in zip(ivs, labs):
        m, p = M.fit_and_test(M.make_rf(params, n_trees), S.downsample(work, iv, base), test,
                              best_rf, tgt)
        preds[iv] = p
        ts_metrics.append({"training_data": lab, "interval_min": iv, **m})
    pd.DataFrame(ts_metrics).to_csv(out / "four_frequency_test.csv", index=False)
    P.timeseries_plot(cid, test, tgt, preds, labs, C.FIG_DIR / f"timeseries_{cid}.png")

    summary = dict(case=case, prep=prep_stats, n_work=len(work), n_test=len(test),
                   grid_combinations=n_comb, best_params=params, tune_cv_r2=tune_r2,
                   n_trees=n_trees, best5_rf=best_rf, best5_mlr=best_mlr,
                   test_rf5=rf5, test_mlr5=mlr5, test_rf9=rf9, test_mlr9=mlr9,
                   knee=knee, four_freq=ts_metrics, runtime_s=time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"  done in {(time.time() - t0) / 60:.1f} min")
    return summary


def make_tables_and_figures(summaries):
    fs, freqs, knees, rows, osf = {}, {}, {}, [], []
    for s in summaries:
        cid = C.case_id(s["case"])
        d = C.RESULTS_DIR / cid
        fs[cid] = pd.read_csv(d / "forward_selection_rf.csv")
        freqs[cid] = pd.read_csv(d / "sampling_frequency.csv")
        knees[cid] = s["knee"]
        for model, key in [("RF", "test_rf5"), ("MLR", "test_mlr5")]:
            rows.append({"case_id": cid, "model": model, **s[key]})
        k = s["knee"] or {}
        fq = pd.read_csv(d / "four_frequency_test.csv")
        r2_15 = fq.iloc[3]["r2"]
        r2_osf = fq.iloc[2]["r2"]
        osf.append({"case_id": cid, "osf_h": k.get("osf_interval_h"),
                    "rmse_at_osf": k.get("osf_test_rmse"), "r2_at_osf": r2_osf,
                    "r2_native": r2_15, "r2_loss_pct": 100 * (r2_15 - r2_osf) / r2_15,
                    "rmse_monthly": freqs[cid]["test_rmse"].iloc[0],
                    "rmse_native": freqs[cid]["test_rmse"].iloc[-1]})
    # Table 3 equivalent
    t3 = []
    for cid, h in fs.items():
        for _, r in h.iterrows():
            t3.append({"case_id": cid, "step": r.step, "added": r.added,
                       "cv_r2": r.cv_r2, "cv_rmse": r.cv_rmse})
    pd.DataFrame(t3).to_csv(C.RESULTS_DIR / "table3_forward_selection.csv", index=False)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "rf_vs_mlr_test.csv", index=False)
    pd.DataFrame(osf).to_csv(C.RESULTS_DIR / "optimal_sampling_frequency.csv", index=False)
    P.forward_selection_plot(fs, C.FIG_DIR / "forward_selection.png")
    P.rf_vs_mlr_plot(pd.DataFrame(rows), C.FIG_DIR / "rf_vs_mlr.png")
    P.frequency_plot(freqs, knees, C.FIG_DIR / "rmse_vs_frequency.png")
    P.workflow_plot(C.FIG_DIR / "workflow.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", help="case ids, e.g. shelby_NO3_N dunns_OPO4_P")
    ap.add_argument("--fast", action="store_true", help="small grid + subsampled tuning")
    ap.add_argument("--tune-sample", type=int, default=0,
                    help="rows used for grid search (0 = full working set)")
    ap.add_argument("--fs-trees", type=int, default=0,
                    help="trees used during forward selection (0 = tuned value)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.fast:
        args.tune_sample = args.tune_sample or 5000
        args.fs_trees = args.fs_trees or 10

    C.RESULTS_DIR.mkdir(exist_ok=True)
    C.FIG_DIR.mkdir(exist_ok=True)
    logf = open(C.RESULTS_DIR / "run_log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"\n##### run started {time.strftime('%Y-%m-%d %H:%M:%S')} args={vars(args)}")
    np.random.seed(C.SEED)
    cases = [c for c in C.CASES if not args.cases or C.case_id(c) in args.cases]
    summaries = [run_case(c, args, log) for c in cases]
    make_tables_and_figures(summaries)
    log("all done")


if __name__ == "__main__":
    main()
