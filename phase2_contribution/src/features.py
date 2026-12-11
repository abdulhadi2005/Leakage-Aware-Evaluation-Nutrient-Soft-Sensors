"""Causal hydrological and temporal sensor features for Phase 2 (Experiment E5).

All features are computed on the regular 15-minute sensor grid using strictly
backward-looking (causal) windows and differences, so no future or target
information leaks into any row.
"""
import numpy as np
import pandas as pd

from . import config as C
from . import preprocess as PP

HYDRO_FEATURES = [
    "log_Flow",
    "dFlow_3h",
    "dFlow_12h",
    "dFlow_24h",
    "Flow_ratio_24h",
    "Flow_ratio_7d",
    "Flow_roll_mean_24h",
    "Flow_roll_std_24h",
    "dEC_6h",
    "EC_roll_mean_24h",
    "dTemp_6h",
    "Temp_roll_mean_7d",
    "dDO_6h",
]


def prepare_case_hydro(case, log=print):
    """Prepare a case with the original 9 predictors plus causal hydrological features."""
    target = case["target"]
    df = PP.load_station(case["station"])
    df = df.loc[case["start"]:case["end"], C.SENSOR_PREDICTORS + [target]].copy()

    df[target], _ = PP.remove_outliers(df[target], case["contamination"])
    df = PP.interpolate_short_gaps(df, C.SENSOR_PREDICTORS)

    # Compute causal hydrological features on the regular 15-min grid (4 steps = 1 h)
    flow = df["Flow"].clip(lower=0)
    df["log_Flow"] = np.log1p(flow)
    df["dFlow_3h"] = df["Flow"] - df["Flow"].shift(12)
    df["dFlow_12h"] = df["Flow"] - df["Flow"].shift(48)
    df["dFlow_24h"] = df["Flow"] - df["Flow"].shift(96)

    flow_24h = df["Flow"].rolling(96, min_periods=24).mean()
    flow_7d = df["Flow"].rolling(96 * 7, min_periods=96).mean()
    df["Flow_roll_mean_24h"] = flow_24h
    df["Flow_roll_std_24h"] = df["Flow"].rolling(96, min_periods=24).std()
    df["Flow_ratio_24h"] = df["Flow"] / (flow_24h.abs() + 1e-3)
    df["Flow_ratio_7d"] = df["Flow"] / (flow_7d.abs() + 1e-3)

    df["dEC_6h"] = df["EC"] - df["EC"].shift(24)
    df["EC_roll_mean_24h"] = df["EC"].rolling(96, min_periods=24).mean()
    df["dTemp_6h"] = df["Temp"] - df["Temp"].shift(24)
    df["Temp_roll_mean_7d"] = df["Temp"].rolling(96 * 7, min_periods=96).mean()
    df["dDO_6h"] = df["DO"] - df["DO"].shift(24)

    df = df[df[target].notna()]
    df = df.dropna()
    df = PP.add_time_features(df)

    all_preds = C.PREDICTORS + HYDRO_FEATURES
    log(f"  [{C.case_id(case)} hydro] rows_final={len(df)}, n_features={len(all_preds)}")
    return df[all_preds + [target]], all_preds
