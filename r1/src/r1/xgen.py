"""
Revision pipeline (addendum v8, section 3): the GutenTAG transfer check of addendum v7,
rerun with the corrected pipeline. Detectors are fitted once on all 36 000 series of D42
and applied, unchanged, to the GutenTAG series (data/external/xgen/{series,labels}), as in
experiments/checks/xgen_2026-11-15.py. Changes are only those of the corrected pipeline:

    features   src/r1/featurize.py (TSFresh raw, TDA-90 raw), on the GutenTAG series
    TSFresh    TSFresh-771; non-finite values imputed with statistics of the D42 training rows
    lr         signed-log once, standardised, C by 3-fold inner CV on D42 (newton-cholesky)
    hgb        unchanged
The classical tests do not depend on the pipeline and are read from
results/paper/xgen/tests.csv (same series ids). Outputs: results/r1/xgen/.
Addendum v10: R1_TRAIN=d42sp fits on data/d42sp/features and writes results/r1/xgen_d42sp/.

    python src/r1/xgen.py
"""
from __future__ import annotations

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
from common import LETTERS, REPO, Data, fit_detector, fold_impute  # noqa: E402
from featurize import tsfresh_raw  # noqa: E402
from topology import tda90_raw, tda90_names  # noqa: E402

TRAIN = os.environ.get("R1_TRAIN", "d42sp")
IN = REPO / "data/external/xgen"
OUT = REPO / "results/r1/xgen" if TRAIN == "d42" else REPO / f"results/r1/xgen_{TRAIN}"
SETS = ["TSFresh-771", "TSFresh-771+TDA-90"]
MODELS = ["lr", "hgb"]
ALPHA = 0.05
TESTS = {"S": ("S_p", "ge"), "V": ("V_p", "lt"), "T": ("T_p", "lt"), "M": ("M_p", "lt"), "Q": ("Q_p", "lt"), "P": ("P_p", "lt")}


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z ** 2 / n; c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def rate(dec):
    k, n = int(dec.sum()), len(dec)
    lo, hi = wilson(k, n)
    return f"{k:3d}/{n:3d} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else "  0/  0"


def ba(d, y):
    se, sp = d[y == 1], ~d[y == 0]
    return ((se.mean() + sp.mean()) / 2 if len(se) and len(sp) else np.nan), se, sp


def main() -> None:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    ncpu = len(os.sched_getaffinity(0))
    meta = pd.read_csv(IN / "labels.csv")
    Zdf = pd.read_parquet(IN / "series.parquet")
    assert list(Zdf.index) == list(meta["id"])
    Z = Zdf.to_numpy(float); n = len(Z)
    meta.to_csv(OUT / "windows.csv", index=False)

    # features of the GutenTAG series
    ts = pd.DataFrame({"series_id": np.repeat(np.arange(n), Z.shape[1]), "time": np.tile(np.arange(Z.shape[1]), n), "data": Z.ravel()})
    F = tsfresh_raw(ts, n_jobs=ncpu)
    assert (F.index.to_numpy() == np.arange(n)).all()
    T = np.array(Parallel(n_jobs=ncpu, batch_size=16)(delayed(tda90_raw)(x) for x in Z))
    cols771 = (REPO / "configs/r1/tsfresh771_columns.txt").read_text().splitlines()
    G = {"TSFresh-771": F[cols771].to_numpy(float), "TDA-90": T}
    pd.DataFrame(G["TSFresh-771"], index=meta["id"], columns=cols771).to_parquet(OUT / "features_tsfresh771_raw.parquet")
    pd.DataFrame(T, index=meta["id"], columns=tda90_names()).to_parquet(OUT / "features_tda90_raw.parquet")
    print(f"{n} GutenTAG series; features ({time.time() - t0:.0f}s)", flush=True)

    D = Data(REPO / f"data/{TRAIN}/features")
    P = meta[["id"]].copy(); info = []
    for s in SETS:
        Xtr, _, fam = D.feature_set(s)
        Xte = np.hstack([G[c] for c in s.split("+")])
        Xtr, Xte = fold_impute(Xtr, Xte, fam == "tsfresh")
        for m in MODELS:
            t = time.time()
            res = Parallel(n_jobs=len(LETTERS))(
                delayed(fit_detector)(m, Xtr, D.Y[:, j], Xte, D.cls) for j in range(len(LETTERS)))
            for j, (_, prob, inf) in enumerate(res):
                P[f"{s}|{m}|{LETTERS[j]}"] = prob
                info.append({"set": s, "model": m, "char": LETTERS[j], "C": inf.get("C"), "n_iter": inf.get("n_iter"),
                             "convergence_warnings": inf.get("convergence_warnings")})
            print(f"fitted {s} {m} ({time.time() - t:.0f}s)", flush=True)
    P.to_csv(OUT / "probabilities.csv", index=False)
    pd.DataFrame(info).to_csv(OUT / "fits.csv", index=False)

    rescore(len(D.cls), t0)


def rescore(n_train=36000, t0=None) -> None:
    """Report on arms A and C with the labels of the submitted check after its label correction
    (results/paper/xgen/labels_used.csv: a trend reversal is R, not T) and its classical tests."""
    labels = pd.read_csv(REPO / "results/paper/xgen/labels_used.csv")
    tests = pd.read_csv(REPO / "results/paper/xgen/tests.csv")
    assert list(tests["id"]) == list(labels["id"])
    P = pd.read_csv(OUT / "probabilities.csv").set_index("id").loc[labels["id"]].reset_index()
    report(labels, P, tests, n_train, t0 or time.time())


def report(meta, P, tests, n_train, t0) -> None:
    Dd = {c: (P[c].to_numpy() > 0.5) for c in P.columns if c != "id"}
    for ch, (col, how) in TESTS.items():
        Dd[f"test|{ch}"] = tests[col].to_numpy() >= ALPHA if how == "ge" else tests[col].to_numpy() < ALPHA
    combos = [f"{s}|{m}" for s in SETS for m in MODELS] + ["test"]
    arm, base, inj = (meta[k].to_numpy() for k in ("arm", "base", "injection"))
    A = arm == "A"
    L = [f"=== GutenTAG transfer, revision pipeline; {len(meta)} series; detectors fitted on {n_train} {TRAIN.upper()} series",
         "    decision: probability > 0.5 (tests: single fixed specification at the 5% level); Wilson 95% intervals", "",
         f"X1  Arm A (defined labels): {int(A.sum())} series; R on LT base only"]
    for ch in LETTERS:
        m = A & (base == "LT") if ch == "R" else A
        y = meta[ch].to_numpy(float)[m]
        L.append(f"  {ch}  positives {int((y == 1).sum())}, negatives {int((y == 0).sum())}")
        for cm in combos:
            k = f"{cm}|{ch}"
            if k in Dd:
                b, se, sp = ba(Dd[k][m], y)
                L.append(f"    {cm:<26} sensitivity {rate(se)}   specificity {rate(sp)}   BA {b:.3f}")
    L += ["", "X2  Arm A: share flagged per base and injection (TSFresh-771+TDA-90 | hgb; test row below)",
          f"    {'cell':<16} n   " + "  ".join(f"{x:>5}" for x in LETTERS)]
    for bb in ["WN", "RW", "LT"]:
        for ii in ["none", "M", "Q", "P", "C", "Cplat", "R"]:
            m = A & (base == bb) & (inj == ii)
            if m.any():
                L.append(f"    {bb + ' ' + ii:<16} {int(m.sum()):3d} " + "  ".join(f"{Dd[f'TSFresh-771+TDA-90|hgb|{x}'][m].mean():5.2f}" for x in LETTERS))
                L.append(f"    {'  test':<16}     " + "  ".join(f"{Dd[f'test|{x}'][m].mean():5.2f}" if f"test|{x}" in Dd else "    -" for x in LETTERS))
    L += ["", "X3  Arm A: balanced accuracy, TSFresh-771+TDA-90 minus TSFresh-771 (descriptive, no test)"]
    for m_ in MODELS:
        row = []
        for ch in LETTERS:
            m = A & (base == "LT") if ch == "R" else A
            y = meta[ch].to_numpy(float)[m]
            d = ba(Dd[f"TSFresh-771+TDA-90|{m_}|{ch}"][m], y)[0] - ba(Dd[f"TSFresh-771|{m_}|{ch}"][m], y)[0]
            row.append(f"{ch} {d:+.3f}" if np.isfinite(d) else f"{ch}   n/a")
        L.append(f"  {m_}: " + "  ".join(row))
    L += ["", f"total time {time.time() - t0:.0f}s"]
    (OUT / "stats.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    rescore() if "--rescore" in sys.argv else main()
