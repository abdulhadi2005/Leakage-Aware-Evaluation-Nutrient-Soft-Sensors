"""Optimal sampling frequency via down-sampling + Kneedle (paper Sections 2.6, 3.3)."""
import numpy as np
import pandas as pd
from kneed import KneeLocator

from . import config as C
from .modeling import fit_and_test, make_rf


def interval_grid(n=C.N_FREQUENCIES, base=C.BASE_STEP_MIN, max_min=C.MAX_INTERVAL_MIN):
    """n distinct sampling intervals (multiples of 15 min), log-spaced from
    the native resolution to 30 days. Assumption: the paper does not list its 40 frequencies."""
    kmax = max_min // base
    m = n
    while True:
        ks = np.unique(np.round(np.geomspace(1, kmax, m)).astype(int))
        if len(ks) >= n:
            break
        m += 1
    # keep both end points and n-2 interior points evenly spread in log space
    if len(ks) > n:
        idx = np.unique(np.round(np.linspace(0, len(ks) - 1, n)).astype(int))
        ks = ks[idx]
    return ks * base  # minutes


def downsample(df, interval_min, base_min=C.BASE_STEP_MIN, offset_min=0.0):
    """Keep the first available observation in every interval-long time bin
    (e.g. hourly = 1 of every 4 quarter-hour records). offset_min shifts the bin
    edges, so repeated runs see different subsets of the same data."""
    if interval_min <= base_min:
        return df
    t0 = df.index.min().floor("D") - pd.Timedelta(minutes=float(offset_min))
    key = ((df.index - t0) // pd.Timedelta(minutes=int(interval_min))).to_numpy()
    return df.groupby(key, sort=True).head(1)


def frequency_experiment(work, test, predictors, target, params, n_trees,
                         base_min=C.BASE_STEP_MIN, log=print):
    rows, preds = [], {}
    for iv in interval_grid(base=base_min):
        sub = downsample(work, iv, base_min)
        m, p = fit_and_test(make_rf(params, n_trees), sub, test, predictors, target)
        rows.append({"interval_min": int(iv), "interval_h": iv / 60.0,
                     "freq_hz": 1.0 / (iv * 60.0), "n_train": len(sub),
                     "test_r2": m["r2"], "test_rmse": m["rmse"]})
        preds[int(iv)] = p
    res = pd.DataFrame(rows).sort_values("freq_hz").reset_index(drop=True)
    return res, preds


def find_knee(res):
    """Kneedle (Satopaa et al. 2011) on RMSE vs sampling frequency (Hz).

    online=True makes kneed return the point of maximum normalised difference
    (= maximum curvature) instead of stopping at the first local maximum, which
    noise at the monthly end of the curve otherwise triggers.
    """
    kl = KneeLocator(res["freq_hz"].to_numpy(), res["test_rmse"].to_numpy(),
                     curve="convex", direction="decreasing", S=1.0,
                     interp_method="interp1d", online=True)
    if kl.knee is None:
        return None
    knee_hz = float(kl.knee)
    row = res.iloc[(res["freq_hz"] - knee_hz).abs().argmin()]
    return {"knee_freq_hz": knee_hz, "osf_interval_min": float(row["interval_min"]),
            "osf_interval_h": float(row["interval_h"]),
            "osf_test_rmse": float(row["test_rmse"]), "osf_test_r2": float(row["test_r2"])}
