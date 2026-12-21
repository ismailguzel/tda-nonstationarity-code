"""
Addendum v13, analysis T: the classical tests of the paper's reference comparison on a BeTiSe
dataset, with the test code of experiments/exploratory/stat_tests.py (function `one`, the
sup-LM null simulation and the decision rules unchanged).

Series order, labels, levels and the 5 folds come from src/r1/common.py Data (StratifiedKFold by
class, shuffle, seed 42: the folds of the detectors), so every comparison is paired by fold and
series. Each series is standardised with its own mean and standard deviation (ddof 0), as in
stat_tests.py. Outputs in results/r1/tests_sp/<ds>/: folds_tests.csv (columns as
results/paper/tests/folds_tests.csv), decisions.parquet (columns as
results/paper/tests/decisions.parquet), critical_values.json, stats.txt.

    python src/r1/ctests.py d42sp
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LETTERS, REPO, Data  # noqa: E402
sys.path.insert(0, str(REPO / "experiments" / "exploratory"))
import stat_tests as stt  # noqa: E402


def main(ds: str) -> None:
    t0 = time.time()
    out = REPO / "results/r1/tests_sp" / ds; out.mkdir(parents=True, exist_ok=True)
    D = Data(REPO / f"data/{ds}/features")
    raws = []
    for p in D.parts:
        R = pd.read_parquet(REPO / f"data/{ds}/raw/{p}.parquet", columns=["series_id", "time", "data"]).sort_values(["series_id", "time"])
        g = {k: v.to_numpy(float) for k, v in R.groupby("series_id")["data"]}
        ids = D.series_id[D.part == p]
        raws.append(np.stack([g[i] for i in ids]))
    Z = np.vstack(raws)
    assert Z.shape == (len(D.cls), stt.N)
    sd = Z.std(1, keepdims=True)
    Z = (Z - Z.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)
    cls, Y, lev, folds = D.cls, D.Y, D.lev, D.folds()
    print(f"{ds}: {len(cls)} series; loaded in {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(stt.SEED)
    null = np.array([stt.sup_lm_slope(rng.standard_normal(stt.N)) for _ in range(5000)])
    crit_R = float(np.quantile(null, 1 - stt.ALPHA))
    print(f"sup-LM 5% critical value {crit_R:.3f} ({time.time() - t0:.0f}s)", flush=True)

    res = Parallel(n_jobs=len(os.sched_getaffinity(0)), batch_size=64)(delayed(stt.one)(z) for z in Z)
    T = pd.DataFrame(res)
    T["R_p"] = [(null >= s).mean() for s in T.R_stat]
    print(f"tests done ({time.time() - t0:.0f}s)", flush=True)

    A = stt.ALPHA
    dec = {"S": T.S_p >= A, "S_ct": T.S_ct_p >= A, "V": T.V_p < A, "T": T.T_p < A,
           "R": T.R_stat > crit_R, "M": T.M_p < A, "Q": T.Q_p < A, "P": T.P_p < A}
    score = {"S": T.S_p, "S_ct": T.S_ct_p, "V": T.V_stat, "T": T.T_stat, "R": T.R_stat,
             "M": T.M_stat, "Q": T.Q_stat, "P": T.P_stat}
    O = pd.DataFrame({"series_id": D.series_id, "part": D.part, "primary_category": cls, "level": lev})
    for k in dec:
        O[f"{k}_dec"] = dec[k].to_numpy().astype(int)
    O = pd.concat([O, T.reset_index(drop=True)], axis=1)
    O["fold"] = folds
    rows = []
    for f in range(5):
        te = np.where(folds == f)[0]
        for k in dec:
            j = LETTERS.index(k[0])
            for lv in sorted(set(lev[te])):
                m = te[lev[te] == lv]; y = Y[m, j]
                if len(set(y)) == 2:
                    rows.append(dict(set="Statistical tests" if k != "S_ct" else "Statistical tests (ADF with trend)",
                                     model="5% level", level=int(lv), char=k[0], fold=f,
                                     bal_acc=balanced_accuracy_score(y, dec[k].to_numpy()[m]),
                                     auc=roc_auc_score(y, score[k].to_numpy()[m])))
    F = pd.DataFrame(rows)
    F.to_csv(out / "folds_tests.csv", index=False)
    O.to_parquet(out / "decisions.parquet", index=False)
    (out / "critical_values.json").write_text(json.dumps({"R_sup_lm_5pct": crit_R, "null_reps": len(null),
                                                         "nw_lags": stt.NW_LAGS, "ar_order": stt.P_AR}, indent=1))
    seven = [f"{c}_dec" for c in "SVTRMQP"]
    st = O[O.level == 0]
    L = [f"=== {ds}: classical tests (addendum v13 T), one fixed specification per cause, 5% level; {len(O)} series",
         f"    sup-LM 5% critical value {crit_R:.3f}; total time {time.time() - t0:.0f}s", "",
         "Balanced accuracy, mean over folds (rows: cause; columns: level)",
         F[F.set == "Statistical tests"].groupby(["char", "level"]).bal_acc.mean().unstack().round(3).to_string(), "",
         "ADF with constant and trend (S):",
         F[F.set != "Statistical tests"].groupby(["char", "level"]).bal_acc.mean().unstack().round(3).to_string(), "",
         "AUC, mean over folds", F[F.set == "Statistical tests"].groupby(["char", "level"]).auc.mean().unstack().round(3).to_string(), "",
         f"Stationary series (level 0, n = {len(st)}): flagged by none of the seven tests {(st[seven].sum(1) == 0).mean():.3f}",
         "Share flagged by each test, by level: " , O.groupby("level")[seven].mean().round(3).to_string()]
    (out / "stats.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
