"""Random-forest tuning, tree-count selection, forward predictor selection and
MLR baseline (paper Sections 2.4, 2.5, 3.1, 3.2)."""
import time

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, ShuffleSplit, cross_validate

from . import config as C


def cv_splitter(seed=C.SEED):
    return ShuffleSplit(n_splits=C.CV_SPLITS, test_size=C.CV_TEST_SIZE, random_state=seed)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def make_rf(params, n_estimators):
    p = {k: v for k, v in params.items() if k != "n_estimators"}
    return RandomForestRegressor(n_estimators=n_estimators, random_state=C.SEED,
                                 n_jobs=-1, **p)


def cv_score(model, X, y, cv=None, groups=None):
    """Mean R2 and RMSE over the CV folds (default: the paper's 5 ShuffleSplit runs)."""
    res = cross_validate(model, X, y, cv=cv if cv is not None else cv_splitter(),
                         groups=groups,
                         scoring=("r2", "neg_root_mean_squared_error"), n_jobs=1)
    return float(res["test_r2"].mean()), float(-res["test_neg_root_mean_squared_error"].mean())


# Tuning
def tune_hyperparameters(X, y, grid=C.PARAM_GRID, log=print):
    t0 = time.time()
    gs = GridSearchCV(RandomForestRegressor(random_state=C.SEED, n_jobs=1), grid,
                      cv=cv_splitter(), scoring="r2", n_jobs=-1, refit=False)
    gs.fit(X, y)
    best = dict(gs.best_params_)
    n_comb = len(gs.cv_results_["params"])
    log(f"    grid search: {n_comb} combinations x {C.CV_SPLITS} folds = "
        f"{n_comb * C.CV_SPLITS} fits in {time.time() - t0:.0f}s; best={best}, "
        f"CV R2={gs.best_score_:.4f}")
    best.pop("n_estimators", None)
    return best, float(gs.best_score_), n_comb


def select_n_trees(X, y, params, log=print):
    """Largest tree count whose CV RMSE improves on the previous count by > 5 %."""
    curve, chosen, prev = [], C.TREE_CANDIDATES[0], None
    for n in C.TREE_CANDIDATES:
        r2, e = cv_score(make_rf(params, n), X, y)
        curve.append({"n_estimators": n, "cv_r2": r2, "cv_rmse": e})
        if prev is not None and (prev - e) / prev > C.TREE_IMPROVEMENT:
            chosen = n
        prev = e
    log(f"    tree count: " + ", ".join(f"{c['n_estimators']}:{c['cv_rmse']:.4g}" for c in curve)
        + f" -> {chosen}")
    return chosen, curve


# Selection
def forward_selection(df, target, model_factory, candidates=C.PREDICTORS, log=print,
                      cv=None, groups=None):
    """Stepwise forward selection maximising mean CV R2 (paper Section 2.5).

    cv and groups select the cross-validation scheme; the default is the paper's.
    """
    selected, remaining, history = [], list(candidates), []
    y = df[target].to_numpy()
    while remaining:
        scores = {}
        for p in remaining:
            X = df[selected + [p]].to_numpy()
            scores[p] = cv_score(model_factory(), X, y, cv=cv, groups=groups)
        best = max(scores, key=lambda k: scores[k][0])
        selected.append(best)
        remaining.remove(best)
        history.append({"step": len(selected), "added": best,
                        "cv_r2": scores[best][0], "cv_rmse": scores[best][1]})
        log(f"    step {len(selected)}: +{best:<9s} R2={scores[best][0]:.4f} "
            f"RMSE={scores[best][1]:.4g}")
    return history


def fit_and_test(model, train, test, predictors, target):
    model.fit(train[predictors].to_numpy(), train[target].to_numpy())
    pred = model.predict(test[predictors].to_numpy())
    y = test[target].to_numpy()
    return {"r2": float(r2_score(y, pred)), "rmse": rmse(y, pred)}, pred


def mlr():
    return LinearRegression()
