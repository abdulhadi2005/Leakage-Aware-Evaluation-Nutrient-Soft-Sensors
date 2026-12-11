"""Data cleaning, feature engineering and train/test split (paper Section 2.3)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config as C


def load_station(station):
    """Load the merged 15-min table produced by load_usgs.py."""
    path = C.PROC_DIR / f"{station}_15min.csv"
    df = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    return df.sort_index()


def remove_outliers(series, contamination, seed=C.SEED):
    """Isolation Forest on the target values; flagged outliers become NaN."""
    s = series.copy()
    valid = s.dropna()
    iso = IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1)
    flags = iso.fit_predict(valid.to_numpy().reshape(-1, 1))
    s.loc[valid.index[flags == -1]] = np.nan
    return s, int((flags == -1).sum())


def interpolate_short_gaps(df, cols, limit=C.INTERP_LIMIT):
    """Linear interpolation of NaN runs with length <= limit; longer runs stay NaN."""
    out = df.copy()
    for c in cols:
        s = out[c]
        isna = s.isna()
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("sum")
        fillable = isna & (run_len <= limit)
        interp = s.interpolate(method="linear", limit_area="inside")
        out.loc[fillable, c] = interp[fillable]
    return out


def add_time_features(df):
    """Cyclical encodings of week-of-year and month (Hempel et al. 2020)."""
    out = df.copy()
    week = out.index.isocalendar().week.astype(int).to_numpy()
    month = out.index.month.to_numpy()
    out["week_sin"] = np.sin(2 * np.pi * week / 52.0)
    out["week_cos"] = np.cos(2 * np.pi * week / 52.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    return out


def prepare_case(case, raw=None, log=print):
    """Return the cleaned modelling frame (predictors + target) for one case."""
    target = case["target"]
    df = load_station(case["station"]) if raw is None else raw
    df = df.loc[case["start"]:case["end"], C.SENSOR_PREDICTORS + [target]].copy()
    stats = {"rows_in_period": len(df), "target_nan_raw": int(df[target].isna().sum())}

    # 1) outliers in the target -> NaN
    df[target], n_out = remove_outliers(df[target], case["contamination"])
    stats["target_outliers_removed"] = n_out

    # 2) interpolate predictor gaps of <= 30 consecutive 15-min values (7.5 h).
    #    Done on the regular 15-min grid *before* dropping target rows, so that
    #    "30 consecutive" means the same physical gap for the 2-hourly OPO4-P
    #    target as for 15-min NO3-N (the paper drops target rows first; with a
    #    15-min target both orders are almost identical).
    df = interpolate_short_gaps(df, C.SENSOR_PREDICTORS)

    # 3) drop rows without a target value, then rows with remaining predictor gaps
    df = df[df[target].notna()]
    stats["rows_with_target"] = len(df)
    df = df.dropna()
    stats["rows_final"] = len(df)

    df = add_time_features(df)
    log(f"  [{C.case_id(case)}] " + ", ".join(f"{k}={v}" for k, v in stats.items()))
    return df[C.PREDICTORS + [target]], stats


def split_monthly(df, frac=C.TEST_FRAC_PER_MONTH, seed=C.SEED):
    """Hold out a random 20 % of the observations of every calendar month."""
    rng = np.random.RandomState(seed)
    ym = df.index.to_period("M")
    test_mask = np.zeros(len(df), dtype=bool)
    for _, idx in pd.Series(np.arange(len(df))).groupby(ym.to_numpy()):
        idx = idx.to_numpy()
        n = int(round(frac * len(idx)))
        test_mask[rng.choice(idx, size=n, replace=False)] = True
    return df[~test_mask].copy(), df[test_mask].copy()
