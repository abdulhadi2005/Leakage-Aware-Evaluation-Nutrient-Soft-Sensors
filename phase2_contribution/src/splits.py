"""Train/test split strategies and the matching cross-validation (experiment E1).

random_month  the paper's split: a random 20 % of rows from every calendar month.
blocked_week  20 % of whole calendar weeks go to the test set; training rows closer
              than BUFFER_H to any test row are dropped.
chronological the last 20 % of the record is the test set, with the same buffer.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from . import config as C
from .preprocess import split_monthly

ORIGIN = pd.Timestamp("2016-01-04")  # a Monday; week ids are shared by both stations


def week_id(index):
    return ((index - ORIGIN) // pd.Timedelta(days=C.BLOCK_DAYS)).to_numpy()


def _drop_near(train, test, hours=C.BUFFER_H):
    """Remove training rows within `hours` of the nearest test row."""
    t_test = test.index.to_numpy()
    t_train = train.index.to_numpy()
    pos = np.searchsorted(t_test, t_train)
    before = t_test[np.clip(pos - 1, 0, len(t_test) - 1)]
    after = t_test[np.clip(pos, 0, len(t_test) - 1)]
    gap = np.minimum(np.abs(t_train - before), np.abs(after - t_train))
    return train[gap > np.timedelta64(int(hours * 60), "m")]


def random_month(df, seed=C.SEED):
    return split_monthly(df, seed=seed)


def blocked_week(df, seed=C.SEED, frac=0.20, test_weeks=None):
    """Hold out a random 20 % of the calendar weeks present in df.

    test_weeks: an explicit set of week ids (used to hold out the same weeks at
    both stations in the transfer experiment)."""
    wk = week_id(df.index)
    if test_weeks is None:
        weeks = np.unique(wk)
        rng = np.random.RandomState(seed)
        test_weeks = set(rng.choice(weeks, size=int(round(frac * len(weeks))), replace=False))
    is_test = np.isin(wk, list(test_weeks))
    test = df[is_test]
    train = _drop_near(df[~is_test], test)
    return train.copy(), test.copy()


def chronological(df, frac=0.20):
    cut = df.index[int(len(df) * (1 - frac))]
    test = df[df.index >= cut]
    train = df[df.index < cut - pd.Timedelta(hours=C.BUFFER_H)]
    return train.copy(), test.copy()


def make_split(name, df, seed=C.SEED):
    if name == "random":
        return random_month(df, seed)
    if name == "blocked":
        return blocked_week(df, seed)
    if name == "chrono":
        return chronological(df)
    raise ValueError(name)


def blocked_cv(train):
    """5-fold CV that keeps whole weeks together (used with the blocked and chronological splits)."""
    return GroupKFold(n_splits=5), week_id(train.index)


def nearest_row_baseline(train, test, target):
    """Predict each test value with the target of the closest training row in time.
    Uses no sensor at all, so its score measures how much a split rewards interpolation."""
    t_train = train.index.to_numpy()
    y_train = train[target].to_numpy()
    t_test = test.index.to_numpy()
    pos = np.searchsorted(t_train, t_test)
    lo = np.clip(pos - 1, 0, len(t_train) - 1)
    hi = np.clip(pos, 0, len(t_train) - 1)
    pick = np.where(np.abs(t_test - t_train[lo]) <= np.abs(t_train[hi] - t_test), lo, hi)
    return y_train[pick]
