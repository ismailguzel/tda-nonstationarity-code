"""
Addendum v9 (exploratory): detectors fitted once on all 36 000 series of D42 with the revision
pipeline (as src/r1/xgen.py) are applied unchanged to the series of src/r1/gen_transfer.py
(data/external/r1transfer/{series.parquet,labels.csv}); the classical tests of the paper are
applied to the same series. Outputs: results/r1/transfer/.
Addendum v10: R1_TRAIN=d42u fits on data/d42u/features and writes results/r1/transfer_d42u/.

    python src/r1/transfer.py            # features, fits, tests, report
    python src/r1/transfer.py --report   # report only, from the saved probabilities and tests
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
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import LETTERS, REPO, Data, fit_detector, fold_impute  # noqa: E402
from featurize import tsfresh_raw  # noqa: E402
from topology import tda90_raw  # noqa: E402
from xgen import TRAIN, ba, rate  # noqa: E402
sys.path.insert(0, str(REPO / "experiments" / "exploratory"))
import stat_tests  # noqa: E402

IN = REPO / "data/external/r1transfer"
OUT = REPO / "results/r1/transfer" if TRAIN == "d42" else REPO / f"results/r1/transfer_{TRAIN}"
SETS = ["TSFresh-771", "TSFresh-771+TDA-90"]
MODELS = ["lr", "hgb"]
ALPHA = 0.05
TESTS = {"S": ("S_p", "ge"), "V": ("V_p", "lt"), "T": ("T_p", "lt"), "M": ("M_p", "lt"), "Q": ("Q_p", "lt"), "P": ("P_p", "lt")}
BINS = [(0.15, 0.41, "0.15-0.41"), (0.41, 0.59, "0.41-0.59"), (0.59, 0.85, "0.59-0.85")]


def run() -> None:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    ncpu = len(os.sched_getaffinity(0))
    meta = pd.read_csv(IN / "labels.csv")
    Zdf = pd.read_parquet(IN / "series.parquet")
    assert list(Zdf.index) == list(meta["id"])
    Z = Zdf.to_numpy(float); n = len(Z)
    ts = pd.DataFrame({"series_id": np.repeat(np.arange(n), Z.shape[1]), "time": np.tile(np.arange(Z.shape[1]), n), "data": Z.ravel()})
    F = tsfresh_raw(ts, n_jobs=ncpu)
    assert (F.index.to_numpy() == np.arange(n)).all()
    T = np.array(Parallel(n_jobs=ncpu, batch_size=16)(delayed(tda90_raw)(x) for x in Z))
    cols771 = (REPO / "configs/r1/tsfresh771_columns.txt").read_text().splitlines()
    G = {"TSFresh-771": F[cols771].to_numpy(float), "TDA-90": T}
    print(f"{n} series; features ({time.time() - t0:.0f}s)", flush=True)

    D = Data(REPO / f"data/{TRAIN}/features")
    P = meta[["id"]].copy(); info = []
    for s in SETS:
        Xtr, _, fam = D.feature_set(s)
        Xte = np.hstack([G[c] for c in s.split("+")])
        Xtr, Xte = fold_impute(Xtr, Xte, fam == "tsfresh")
        for m in MODELS:
            t = time.time()
            res = Parallel(n_jobs=len(LETTERS))(delayed(fit_detector)(m, Xtr, D.Y[:, j], Xte, D.cls) for j in range(len(LETTERS)))
            for j, (_, prob, inf) in enumerate(res):
                P[f"{s}|{m}|{LETTERS[j]}"] = prob
                info.append({"set": s, "model": m, "char": LETTERS[j], "C": inf.get("C"), "n_iter": inf.get("n_iter"),
                             "convergence_warnings": inf.get("convergence_warnings")})
            print(f"fitted {s} {m} ({time.time() - t:.0f}s)", flush=True)
    P.to_csv(OUT / "probabilities.csv", index=False)
    pd.DataFrame(info).to_csv(OUT / "fits.csv", index=False)

    Zs = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
    tests = pd.DataFrame(Parallel(n_jobs=ncpu)(delayed(stat_tests.one)(z) for z in Zs))
    tests.insert(0, "id", meta["id"].to_numpy())
    tests.to_csv(OUT / "tests.csv", index=False)
    print(f"tests ({time.time() - t0:.0f}s)", flush=True)
    report()


def decisions(P: pd.DataFrame, tests: pd.DataFrame) -> dict:
    D = {c: (P[c].to_numpy() > 0.5) for c in P.columns if c != "id"}
    for ch, (col, how) in TESTS.items():
        D[f"test|{ch}"] = tests[col].to_numpy() >= ALPHA if how == "ge" else tests[col].to_numpy() < ALPHA
    return D


def report() -> None:
    meta = pd.read_csv(IN / "labels.csv")
    P = pd.read_csv(OUT / "probabilities.csv"); tests = pd.read_csv(OUT / "tests.csv")
    assert list(P["id"]) == list(meta["id"]) == list(tests["id"])
    fits = pd.read_csv(OUT / "fits.csv")
    D = decisions(P, tests)
    combos = [f"{s}|{m}" for s in SETS for m in MODELS] + ["test"]
    arm, base, inj = (meta[k].to_numpy() for k in ("arm", "base", "injection"))
    pos = meta["pos"].to_numpy(float) / 500
    L = [f"=== Addendum v9 transfer test (exploratory); {len(meta)} series; detectors fitted on 36000 {TRAIN.upper()} series",
         "    decision: probability > 0.5; tests: one fixed specification per cause at the 5% level; Wilson 95% intervals",
         f"    LR fits: {int(fits.convergence_warnings.fillna(0).sum())} ConvergenceWarnings, max n_iter {int(fits.n_iter.max())}", ""]

    # ---- arm V
    V = arm == "V"
    L.append(f"V0  Generator check, arm V: share of series where the ARCH-LM test (V_p < 0.05) rejects")
    for k in ("none", "Q", "SV", "MS"):
        m = V & (inj == k)
        L.append(f"    {k:5s} {rate(D['test|V'][m])}")
    L += ["", "V1  Arm V: V and Q detectors (sensitivity on positives, specificity on negatives)"]
    for cm in combos:
        if f"{cm}|V" not in D:
            continue
        L.append(f"  {cm}")
        for k, lab in (("SV", 1), ("MS", 1), ("none", 0), ("Q", 0)):
            m = V & (inj == k)
            d = D[f"{cm}|V"][m]
            L.append(f"    V on {k:5s} " + (f"sensitivity {rate(d)}" if lab else f"specificity {rate(~d)}"))
        if f"{cm}|Q" in D:
            for k, lab in (("Q", 1), ("none", 0), ("SV", 0), ("MS", 0)):
                m = V & (inj == k)
                d = D[f"{cm}|Q"][m]
                L.append(f"    Q on {k:5s} " + (f"sensitivity {rate(d)}" if lab else f"specificity {rate(~d)}"))
    L += ["", "V2  Arm V: share flagged per base and kind, every detector (TSFresh-771+TDA-90 | hgb; test row below)",
          f"    {'cell':<14} n   " + "  ".join(f"{x:>5}" for x in LETTERS)]
    for bb in ("AR", "ARMA"):
        for k in ("none", "Q", "SV", "MS"):
            m = V & (base == bb) & (inj == k)
            L.append(f"    {bb + ' ' + k:<14} {int(m.sum()):3d} " + "  ".join(f"{D[f'TSFresh-771+TDA-90|hgb|{x}'][m].mean():5.2f}" for x in LETTERS))
            L.append(f"    {'  test':<14}     " + "  ".join(f"{D[f'test|{x}'][m].mean():5.2f}" if f"test|{x}" in D else "    -" for x in LETTERS))
    L += ["", "V3  Arm V: balanced accuracy of the V detector (SV and MS positive; none and Q negative), TSFresh-771+TDA-90 minus TSFresh-771 (descriptive)"]
    y = meta["V"].to_numpy(float)[V]
    for m_ in MODELS:
        b1 = ba(D[f"TSFresh-771+TDA-90|{m_}|V"][V], y)[0]; b0 = ba(D[f"TSFresh-771|{m_}|V"][V], y)[0]
        L.append(f"  {m_}: TSFresh-771 {b0:.3f}  TSFresh-771+TDA-90 {b1:.3f}  difference {b1 - b0:+.3f}")
    bt = ba(D["test|V"][V], y)[0]
    L.append(f"  test (ARCH-LM): {bt:.3f}")

    # ---- arm P
    A = arm == "P"
    L += ["", "P0  Generator check, arm P: events per position bin (fraction of the length)"]
    for lo, hi, name in BINS:
        mm = A & (inj != "none") & (pos >= lo) & ((pos < hi) if hi < 0.85 else (pos <= hi))
        L.append(f"    {name}: {int(mm.sum())}")
    L += ["", "P1  Arm P: per cause, sensitivity (by position bin of the event) and specificity; R on LT base only"]
    for ch in LETTERS:
        m = A & (base == "LT") if ch == "R" else A
        y = meta[ch].to_numpy(float)
        L.append(f"  {ch}  positives {int((y[m] == 1).sum())}, negatives {int((y[m] == 0).sum())}")
        for cm in combos:
            k = f"{cm}|{ch}"
            if k not in D:
                continue
            b, se, sp = ba(D[k][m], y[m])
            line = f"    {cm:<24} BA {b:.3f}  specificity {rate(sp)}  sensitivity {rate(se)}"
            L.append(line)
            if (y[m] == 1).any() and ch not in ("S", "T"):
                parts = []
                for lo, hi, name in BINS:
                    mm = m & (y == 1) & (pos >= lo) & ((pos < hi) if hi < 0.85 else (pos <= hi))
                    parts.append(f"{name}: {rate(D[k][mm])}")
                L.append("        sensitivity by event position  " + " | ".join(parts))
    L += ["", "P2  Arm P: share flagged per base and injection (TSFresh-771+TDA-90 | hgb; test row below)",
          f"    {'cell':<16} n   " + "  ".join(f"{x:>5}" for x in LETTERS)]
    for bb in ("WN", "RW", "LT"):
        for ii in ("none", "M", "Q", "P", "C", "Cplat", "R"):
            m = A & (base == bb) & (inj == ii)
            if m.any():
                L.append(f"    {bb + ' ' + ii:<16} {int(m.sum()):3d} " + "  ".join(f"{D[f'TSFresh-771+TDA-90|hgb|{x}'][m].mean():5.2f}" for x in LETTERS))
                L.append(f"    {'  test':<16}     " + "  ".join(f"{D[f'test|{x}'][m].mean():5.2f}" if f"test|{x}" in D else "    -" for x in LETTERS))
    L += ["", "P3  Arm P: balanced accuracy, TSFresh-771+TDA-90 minus TSFresh-771 (descriptive)"]
    for m_ in MODELS:
        row = []
        for ch in LETTERS:
            m = A & (base == "LT") if ch == "R" else A
            y = meta[ch].to_numpy(float)[m]
            d = ba(D[f"TSFresh-771+TDA-90|{m_}|{ch}"][m], y)[0] - ba(D[f"TSFresh-771|{m_}|{ch}"][m], y)[0]
            row.append(f"{ch} {d:+.3f}" if np.isfinite(d) else f"{ch}   n/a")
        L.append(f"  {m_}: " + "  ".join(row))
    (OUT / "stats.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    report() if "--report" in sys.argv else run()
