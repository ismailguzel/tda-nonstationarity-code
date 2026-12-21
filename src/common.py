"""Shared feature sets, fold preprocessing and classifiers.

Block ablations use TSFresh-771 + WS-24. The C3 and C4 contrasts use WS-48.
Logistic regression applies one signed-log transformation to each selected input.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LETTERS = ["S", "V", "T", "R", "M", "Q", "P", "C"]
NAME = {"stochastic_trend": "S", "volatility": "V", "trend": "T", "trend_shift": "R",
        "mean_shift": "M", "variance_shift": "Q", "point_anomaly": "P", "collective_anomaly": "C"}
SEED = 42
GRID = np.logspace(-3, 3, 10)
# Balanced logistic regression with the Newton-Cholesky solver.
LR_TOL, LR_MAX_ITER = 1e-8, 1000
BLOCKS = {
    "B1": lambda n: n.startswith("pwin_H0__") and "__entropy__" not in n,   # Rips H0, amplitude
    "B2": lambda n: n.startswith("pwin_H0__entropy__"),                       # Rips H0, entropy
    "B3": lambda n: n.startswith("pwin_H1__"),                                # Rips H1
    "B4": lambda n: n.startswith("win_sub_H0__"),                             # windowed sublevel H0
    "B5": lambda n: n.startswith("topo__sub_H0__"),                           # whole-series sublevel H0
}


def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def labels(cls: np.ndarray) -> np.ndarray:
    return np.array([[int(l in ({NAME[p] for p in c.split("+")} if c != "stationary" else set())) for l in LETTERS]
                     for c in cls])


def levels(cls: np.ndarray) -> np.ndarray:
    return np.array([0 if c == "stationary" else c.count("+") + 1 for c in cls])


class Data:
    """All six parts of one dataset, rows in the order of the submitted pipeline (parts
    sorted, series_id order within a part), so that the 5-fold split equals the old one."""

    def __init__(self, features: Path):
        self.root = Path(features)
        self.parts = sorted(p.name for p in self.root.iterdir() if (p / "labels.parquet").exists())
        L = pd.concat([pd.read_parquet(self.root / p / "labels.parquet").assign(part=p) for p in self.parts])
        self.part = L["part"].to_numpy(); self.series_id = L.index.to_numpy()
        self.cls = L["primary_category"].to_numpy()
        self.Y = labels(self.cls); self.lev = levels(self.cls)
        self._files = {}

    def file(self, name: str) -> pd.DataFrame:
        if name not in self._files:
            F = pd.concat([pd.read_parquet(self.root / p / f"{name}.parquet") for p in self.parts])
            assert (F.index.to_numpy() == self.series_id).all()
            self._files[name] = F
        return self._files[name]

    def folds(self, k: int = 5) -> np.ndarray:
        from sklearn.model_selection import StratifiedKFold
        f = np.full(len(self.cls), -1)
        for i, (_, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=SEED).split(self.cls, self.cls)):
            f[te] = i
        return f

    def component(self, c: str) -> tuple[np.ndarray, list[str], str]:
        """(matrix, column names, family) of one component."""
        if c == "TSFresh-771":
            cols = (REPO / "configs/tsfresh771_columns.txt").read_text().splitlines()
            return self.file("tsfresh_raw")[cols].to_numpy(float), cols, "tsfresh"
        if c == "TDA-90":
            F = self.file("tda90_raw"); return F.to_numpy(float), list(F.columns), "tda"
        if c in BLOCKS or (c.startswith("TDA-90-") and c[7:] in BLOCKS):
            F = self.file("tda90_raw")
            keep = [n for n in F.columns if (BLOCKS[c](n) if c in BLOCKS else not BLOCKS[c[7:]](n))]
            return F[keep].to_numpy(float), keep, "tda"
        if c == "catch22":
            F = self.file("catch22"); return F.to_numpy(float), list(F.columns), "other"
        if c in ("WS-24", "WS-48"):
            F = self.file("ws48"); F = F.iloc[:, :24] if c == "WS-24" else F
            return F.to_numpy(float), list(F.columns), "other"
        raise KeyError(c)

    def feature_set(self, name: str):
        """Columns of a set: X, names, family per column."""
        parts = [self.component(c) for c in name.split("+")]
        X = np.hstack([p[0] for p in parts])
        names = [n for p in parts for n in p[1]]
        fam = np.array([p[2] for p in parts for _ in p[1]])
        assert len(set(names)) == len(names), "duplicate columns"
        return X, names, fam


def fold_impute(Xtr: np.ndarray, Xte: np.ndarray, cols: np.ndarray):
    """tsfresh's impute rule on the given columns, statistics from the training rows only."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for j in np.where(cols)[0]:
        v = Xtr[:, j]; fin = v[np.isfinite(v)]
        med, hi, lo = (float(np.median(fin)), float(fin.max()), float(fin.min())) if len(fin) else (0.0, 0.0, 0.0)
        for A in (Xtr, Xte):
            a = A[:, j]
            a[np.isnan(a)] = med; a[np.isposinf(a)] = hi; a[np.isneginf(a)] = lo
    assert np.isfinite(Xtr).all() and np.isfinite(Xte).all()
    return Xtr, Xte


def inner_splits(cls_tr: np.ndarray):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(cls_tr, cls_tr))


def make_model(model: str):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from sklearn.linear_model import LogisticRegression
    if model == "lr":
        return make_pipeline(FunctionTransformer(signed_log), StandardScaler(),
                             LogisticRegression(C=1.0, class_weight="balanced", solver="newton-cholesky",
                                                tol=LR_TOL, max_iter=LR_MAX_ITER))
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
    raise KeyError(model)


def fit_detector(model: str, Xtr, ytr, Xte, cls_tr, n_jobs: int = 1):
    """Fit one detector; returns (pred, prob, info). For lr, C is tuned by inner CV."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    info = {}
    wlog = warnings.catch_warnings(record=True); caught = wlog.__enter__()
    warnings.simplefilter("always", ConvergenceWarning)
    if model == "lr":
        from sklearn.model_selection import GridSearchCV
        gs = GridSearchCV(make_model("lr"), {"logisticregression__C": GRID}, scoring="neg_log_loss",
                          cv=inner_splits(cls_tr), refit=True, n_jobs=1)
        gs.fit(Xtr, ytr)
        m = gs.best_estimator_
        info = {"C": float(gs.best_params_["logisticregression__C"]),
                "inner_logloss": [float(-v) for v in gs.cv_results_["mean_test_score"]]}
    else:
        m = make_model(model).fit(Xtr, ytr)
    wlog.__exit__(None, None, None)
    info["convergence_warnings"] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    if model == "lr":
        info["coef"] = m[-1].coef_.ravel().tolist(); info["n_iter"] = int(m[-1].n_iter_[0])
    return m.predict(Xte), m.predict_proba(Xte)[:, 1], info


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))
