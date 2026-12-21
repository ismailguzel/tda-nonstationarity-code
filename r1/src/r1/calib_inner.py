"""
Addendum v11, part E, step 1: inner out-of-fold probabilities on one outer training fold.

One unit = dataset x set x model x outer fold. The training fold of the outer split (Data.folds,
seed 42) is split by inner_splits (3 folds, stratified by class, seed 42: the split that tunes
C); each detector is refitted on two inner parts and predicts the third. Pipeline of addendum v8:
fold_impute inside the inner training part; HGB as make_model; LR as make_model with the C that
the outer unit chose for that detector (results/r1/<ds>/units/<set>__lr__f<fold>/info.json).
Writes results/r1/<ds>/calib/<set>__<model>__f<fold>/{inner_oof.parquet, info.json, DONE}.

    python src/r1/calib_inner.py --dataset d42u --set TSFresh-771 --model hgb --fold 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LETTERS, REPO, Data, fold_impute, inner_splits, make_model, write_json  # noqa: E402


def fit_predict(model, C, Xa, ya, Xb):
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        m = make_model(model)
        if model == "lr":
            m.set_params(logisticregression__C=C)
        m.fit(Xa, ya)
    nw = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    it = int(m[-1].n_iter_[0]) if model == "lr" else None
    return m.predict_proba(Xb)[:, 1], nw, it


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--model", required=True, choices=["lr", "hgb"]); ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args()
    t0 = time.time()
    out = REPO / "results/r1" / a.dataset / "calib" / f"{a.set}__{a.model}__f{a.fold}"
    if (out / "DONE").exists():
        print(f"done already: {out}"); return
    out.mkdir(parents=True, exist_ok=True)
    ncpu = len(os.sched_getaffinity(0))
    if a.model == "hgb":
        os.environ.setdefault("OMP_NUM_THREADS", str(max(1, ncpu // len(LETTERS))))
    D = Data(REPO / "data" / a.dataset / "features")
    folds = D.folds(); tr = np.where(folds != a.fold)[0]
    X, _, fam = D.feature_set(a.set)
    Cs = {c: None for c in LETTERS}
    if a.model == "lr":
        info_out = json.loads((REPO / "results/r1" / a.dataset / "units" / f"{a.set}__lr__f{a.fold}" / "info.json").read_text())
        assert int(info_out["fold"]) == a.fold and info_out["set"] == a.set
        Cs = {c: float(info_out["detectors"][c]["C"]) for c in LETTERS}
    cls_tr = D.cls[tr]
    P = np.full((len(tr), len(LETTERS)), np.nan); k_of = np.full(len(tr), -1)
    info = {"dataset": a.dataset, "set": a.set, "model": a.model, "fold": a.fold, "C": Cs, "inner": []}
    for k, (ia, ib) in enumerate(inner_splits(cls_tr)):
        Xa, Xb = fold_impute(X[tr[ia]], X[tr[ib]], fam == "tsfresh")
        res = Parallel(n_jobs=min(len(LETTERS), ncpu))(
            delayed(fit_predict)(a.model, Cs[c], Xa, D.Y[tr[ia], j], Xb) for j, c in enumerate(LETTERS))
        for j, (p, nw, it) in enumerate(res):
            P[ib, j] = p
        k_of[ib] = k
        info["inner"].append({"k": k, "n_train": int(len(ia)), "n_test": int(len(ib)),
                              "convergence_warnings": int(sum(r[1] for r in res)),
                              "max_n_iter": max((r[2] for r in res if r[2] is not None), default=None)})
    assert np.isfinite(P).all() and (k_of >= 0).all()
    df = pd.DataFrame({"part": D.part[tr], "series_id": D.series_id[tr], "class": D.cls[tr], "level": D.lev[tr], "inner_fold": k_of})
    for j, c in enumerate(LETTERS):
        df[c] = P[:, j]
    df.to_parquet(out / "inner_oof.parquet", index=False)
    info["seconds"] = time.time() - t0
    write_json(out / "info.json", info)
    (out / "DONE").write_text("")
    print(f"{a.dataset} {a.set} {a.model} fold {a.fold}: {len(tr)} training series, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
