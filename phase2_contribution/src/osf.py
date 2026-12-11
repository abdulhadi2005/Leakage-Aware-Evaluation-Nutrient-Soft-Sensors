"""Optimal sampling frequency (OSF) rules and repeated sampling curves (experiment E2).

Three rules turn a curve of test RMSE against training interval into one OSF:

kneedle   the paper's rule: Kneedle on RMSE against frequency in Hz (range dependent).
tolerance the coarsest interval whose RMSE is within TOL_EPS of the best RMSE tested.
gain      proposed rule: the coarsest interval at which halving the interval, and every
          further halving down to the finest tested, improves RMSE by less than
          GAIN_DELTA. It only looks at the curve locally, so adding coarser intervals to
          the grid cannot move it. If even the finest halving still gains more than
          GAIN_DELTA, the OSF is reported as "not reached" (finer than the data allow).

The tolerance and gain rules run on an isotonic (monotone) fit of the curve, so single
noisy points cannot create a false optimum.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import config as C
from .modeling import fit_and_test, make_rf
from .sampling import downsample, find_knee, interval_grid


def sampling_curves(work, test, predictors, target, base_min, n_trees,
                    repeats=C.OSF_REPEATS, log=print):
    """Test RMSE for 40 intervals, repeated with different bin offsets and RF seeds."""
    rows = []
    grid = interval_grid(base=base_min)
    for r in range(repeats):
        rng = np.random.RandomState(100 + r)
        for iv in grid:
            off = 0.0 if r == 0 else float(rng.uniform(0, iv))
            sub = downsample(work, iv, base_min, offset_min=off)
            model = make_rf(C.RF_PARAMS, n_trees)
            model.set_params(random_state=C.SEED + r)
            m, _ = fit_and_test(model, sub, test, predictors, target)
            rows.append({"repeat": r, "interval_min": int(iv), "n_train": len(sub),
                         "test_r2": m["r2"], "test_rmse": m["rmse"]})
        log(f"      repeat {r}: RMSE {rows[-len(grid)]['test_rmse']:.4g} (finest) "
            f"to {rows[-1]['test_rmse']:.4g} (coarsest)")
    return pd.DataFrame(rows)


def _monotone(iv, rmse):
    """Isotonic fit: RMSE may only rise as the interval gets longer."""
    order = np.argsort(iv)
    x, y = np.log2(np.asarray(iv, float)[order]), np.asarray(rmse, float)[order]
    return x, IsotonicRegression(increasing=True).fit_transform(x, y)


def osf_kneedle(iv, rmse):
    res = pd.DataFrame({"interval_min": iv, "test_rmse": rmse, "test_r2": np.nan})
    res["interval_h"] = res.interval_min / 60
    res["freq_hz"] = 1 / (res.interval_min * 60)
    res = res.sort_values("freq_hz").reset_index(drop=True)
    k = find_knee(res)
    return k["osf_interval_min"] if k else np.nan


def osf_tolerance(iv, rmse, eps=C.TOL_EPS):
    x, y = _monotone(iv, rmse)
    ok = y <= (1 + eps) * y.min()
    return float(2 ** x[ok].max())


def gain_per_halving(iv, rmse):
    """Relative RMSE improvement when an interval is halved, on the monotone curve."""
    x, y = _monotone(iv, rmse)
    xs = x[x - 1 >= x.min() - 1e-9]  # intervals whose half is still on the grid
    g = (np.interp(xs, x, y) - np.interp(xs - 1, x, y)) / np.interp(xs, x, y)
    return 2 ** xs, g


def osf_gain(iv, rmse, delta=C.GAIN_DELTA):
    """Returns the OSF in minutes, or NaN when the curve has not flattened by the finest interval."""
    ivs, g = gain_per_halving(iv, rmse)
    if g[0] >= delta:
        return np.nan  # halving the finest interval tested still pays off
    ok = np.cumprod(g < delta).astype(bool)  # true until the first halving that still pays
    return float(ivs[ok].max())


RULES = {"kneedle": osf_kneedle, "tolerance": osf_tolerance, "gain": osf_gain}


def summarise(curves, finest=None):
    """OSF of every rule for the mean curve and for each repeat (optionally truncating the grid)."""
    c = curves if finest is None else curves[curves.interval_min >= finest]
    mean = c.groupby("interval_min").test_rmse.mean()
    out = {}
    for name, rule in RULES.items():
        per = [rule(g.interval_min.to_numpy(), g.test_rmse.to_numpy())
               for _, g in c.groupby("repeat")]
        out[name] = {"mean_curve": rule(mean.index.to_numpy(), mean.to_numpy()),
                     "repeat_min": float(np.nanmin(per)) if np.isfinite(per).any() else np.nan,
                     "repeat_max": float(np.nanmax(per)) if np.isfinite(per).any() else np.nan,
                     "n_not_reached": int(np.isnan(per).sum())}
    return out
