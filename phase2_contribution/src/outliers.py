"""Outlier treatments for the target series (experiment E4).

if_target       the paper's method: Isolation Forest on the target values alone.
none            no outlier removal (only non-positive concentrations are dropped).
hampel          proposed: a Hampel spike filter. A value is removed only if it lies more
                than K_HAMPEL robust standard deviations from the rolling median of its
                neighbours (the spread is never taken below the sensor resolution), so
                short sensor spikes go and sustained storm peaks stay.
if_multivariate Isolation Forest on the target together with DO, temperature, EC, pH and
                discharge, so a high concentration during high flow is judged in context.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config as C
from .preprocess import add_time_features, interpolate_short_gaps, load_station

HAMPEL_HALF = 6   # neighbours on each side (13-sample window: 3 h of 15-min data)
K_HAMPEL = 4.0
# Reporting resolution of the sensors (mg/L). Slowly varying series often have a rolling
# MAD of zero, so the robust spread is floored at one resolution step.
RESOLUTION = {"NO3_N": 0.01, "OPO4_P": 0.001}


def hampel_flags(s, resolution, half=HAMPEL_HALF, k=K_HAMPEL):
    v = s.dropna()
    med = v.rolling(2 * half + 1, center=True, min_periods=half + 1).median()
    mad = (v - med).abs().rolling(2 * half + 1, center=True, min_periods=half + 1).median()
    spread = np.maximum(1.4826 * mad, resolution)
    flag = (v - med).abs() > k * spread
    return flag.reindex(s.index, fill_value=False)


def if_flags(frame, contamination, seed=C.SEED):
    z = (frame - frame.mean()) / frame.std()
    iso = IsolationForest(contamination=contamination, random_state=seed, n_jobs=-1)
    return pd.Series(iso.fit_predict(z.to_numpy()) == -1, index=frame.index)


def clean_target(df, case, method):
    """Return the target series with flagged values set to NaN."""
    t = case["target"]
    y = df[t].where(df[t] > 0)
    if method == "none":
        return y
    if method == "hampel":
        return y.where(~hampel_flags(y, RESOLUTION[t]))
    if method == "if_target":
        v = y.dropna()
        f = if_flags(v.to_frame(), case["contamination"])
        return y.where(~f.reindex(y.index, fill_value=False))
    if method == "if_multivariate":
        cols = [t] + C.SENSOR_PREDICTORS
        sub = df.loc[y.notna(), cols].assign(**{t: y[y.notna()]}).dropna()
        f = if_flags(sub, case["contamination"])
        return y.where(~f.reindex(y.index, fill_value=False))
    raise ValueError(method)


METHODS = ["if_target", "none", "hampel", "if_multivariate"]


def prepare(case, method="if_target", start=None, end=None):
    """Same pipeline as the paper (Phase 1 preprocess.prepare_case) with a choice of outlier rule.

    Also returns the Hampel-cleaned target for every kept row, which E4 uses as the common
    reference on the test set."""
    t = case["target"]
    raw = load_station(case["station"])
    df = raw.loc[start or case["start"]:end or case["end"], C.SENSOR_PREDICTORS + [t]].copy()
    ref = clean_target(df, case, "hampel")
    df[t] = clean_target(df, case, method)
    df = interpolate_short_gaps(df, C.SENSOR_PREDICTORS)
    df = df[df[t].notna() | ref.notna()]  # keep rows any reference can score
    df = df.dropna(subset=C.SENSOR_PREDICTORS)
    df = add_time_features(df)
    df["ref"] = ref.reindex(df.index)
    return df[C.PREDICTORS + [t, "ref"]]
