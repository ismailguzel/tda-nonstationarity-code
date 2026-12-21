"""
Addendum v10, part B (exploratory): event position in BeTiSe.

Detectors are fitted once on all 36 000 series of d42sp (events in the middle) for TSFresh-771,
TDA-90 and TSFresh-771 + TDA-90 under LR and HGB (pipeline of addendum v8: fold_impute with
training statistics, fit_detector), and applied unchanged to possp2031/{beginning,middle,end},
three datasets that differ only in the location of the single events (gate P0).

Balanced accuracy per detector, level and location (series of that level, as in unit.py);
position change Δ = BA(location) − BA(middle); differences of Δ between sets. 95% intervals:
paired bootstrap over series, stratified by class within each level, 2 000 resamples
(numpy default_rng(2031)); the same resample is used for every location, set and model.

    python src/position.py            # fits, probabilities, report
    python src/position.py --report   # report only
Outputs: results/position_sp/{predictions.parquet, fits.csv, stats.txt, deltas.csv}.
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

TRAIN = os.environ.get("TRAIN_SAMPLE", "d42sp")             # addendum v13: d42sp
POS = os.environ.get("POSITION_SAMPLE", "possp2031")                # addendum v13: possp2031
LOCS = ["beginning", "middle", "end"]
SETS = ["TSFresh-771", "TDA-90", "TSFresh-771+TDA-90"]
MODELS = ["lr", "hgb"]
POSITIONAL = ["R", "M", "Q", "P", "C"]
OUT = REPO / "results" / os.environ.get("POSITION_RESULTS", "position_sp")   # addendum v13: position_sp
B, SEED = 2000, 2031


def run() -> None:
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    D = Data(REPO / f"data/{TRAIN}/features")
    T = {loc: Data(REPO / f"data/{POS}/{loc}/features") for loc in LOCS}
    for loc in LOCS:
        assert (T[loc].cls == T["middle"].cls).all() and (T[loc].series_id == T["middle"].series_id).all()
        assert (T[loc].part == T["middle"].part).all()
    n = len(T["middle"].cls)
    P = pd.concat([pd.DataFrame({"loc": loc, "part": T[loc].part, "series_id": T[loc].series_id,
                                 "class": T[loc].cls, "level": T[loc].lev}) for loc in LOCS], ignore_index=True)
    info = []
    for s in SETS:
        Xtr, _, fam = D.feature_set(s)
        Xte = np.vstack([T[loc].feature_set(s)[0] for loc in LOCS])
        Xtr, Xte = fold_impute(Xtr, Xte, fam == "tsfresh")
        for m in MODELS:
            t = time.time()
            res = Parallel(n_jobs=len(LETTERS))(delayed(fit_detector)(m, Xtr, D.Y[:, j], Xte, D.cls) for j in range(len(LETTERS)))
            for j, (pred, prob, inf) in enumerate(res):
                P[f"{s}|{m}|{LETTERS[j]}|pred"] = pred.astype(np.int8)
                P[f"{s}|{m}|{LETTERS[j]}|prob"] = prob
                info.append({"set": s, "model": m, "char": LETTERS[j], "C": inf.get("C"), "n_iter": inf.get("n_iter"),
                             "convergence_warnings": inf.get("convergence_warnings")})
            print(f"fitted {s} {m} ({time.time() - t:.0f}s)", flush=True)
    assert len(P) == 3 * n
    P.to_parquet(OUT / "predictions.parquet", index=False)
    pd.DataFrame(info).to_csv(OUT / "fits.csv", index=False)
    print(f"fits done ({time.time() - t0:.0f}s)", flush=True)
    report()


def bootstrap_weights(cls: np.ndarray, rng) -> np.ndarray:
    """B x n multinomial counts, resampling series with replacement within each class."""
    W = np.zeros((B, len(cls)), np.float32)
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for b in range(B):
            np.add.at(W[b], idx[draws[b]], 1)
    return W


def ba_w(W: np.ndarray, y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Balanced accuracy under weights W (rows = resamples; a row of ones = the sample itself)."""
    tp = W @ (y * pred); pos = W @ y
    tn = W @ ((1 - y) * (1 - pred)); neg = W @ (1 - y)
    return 0.5 * (tp / pos + tn / neg)


def report() -> None:
    P = pd.read_parquet(OUT / "predictions.parquet")
    fits = pd.read_csv(OUT / "fits.csv")
    from common import labels
    rng = np.random.default_rng(SEED)
    mid = P[P["loc"] == "middle"].reset_index(drop=True)
    Y = labels(mid["class"].to_numpy()).astype(np.float32)
    lw = fits[fits.model == "lr"]
    L = [f"=== Addendum v10 B: event position; detectors fitted on {TRAIN} (36 000 series, events in the middle)",
         f"    test: {POS}/{{beginning,middle,end}}, {len(mid)} series each; decision as unit.py (predict); "
         f"95% paired bootstrap intervals ({B} resamples, stratified by class within level)",
         f"    LR fits: {int(lw.convergence_warnings.sum())} ConvergenceWarnings, max n_iter {int(lw.n_iter.max())}"]
    rows = []
    for k in (1, 2, 3, 4):
        lv = (mid["level"] == k).to_numpy()
        W = np.vstack([np.ones((1, lv.sum()), np.float32), bootstrap_weights(mid["class"].to_numpy()[lv], rng)])
        for s in SETS:
            for m in MODELS:
                ba = {}
                for loc in LOCS:
                    Q = P[P["loc"] == loc].reset_index(drop=True)
                    assert (Q["series_id"].to_numpy() == mid["series_id"].to_numpy()).all()
                    for j, ch in enumerate(LETTERS):
                        y = Y[lv, j]
                        if 0 < y.sum() < len(y):
                            ba[(loc, ch)] = ba_w(W, y, Q.loc[lv, f"{s}|{m}|{ch}|pred"].to_numpy(np.float32))
                chars = [ch for ch in LETTERS if ("middle", ch) in ba]
                for loc in LOCS:
                    ba[(loc, "mean8")] = np.mean([ba[(loc, ch)] for ch in chars], axis=0)
                for ch in chars + ["mean8"]:
                    for loc in LOCS:
                        rows.append({"level": k, "set": s, "model": m, "char": ch, "loc": loc, "ba": float(ba[(loc, ch)][0]),
                                     "delta": float(ba[(loc, ch)][0] - ba[("middle", ch)][0]),
                                     "_boot": ba[(loc, ch)][1:] - ba[("middle", ch)][1:]})
    R = pd.DataFrame(rows)

    def ci(v):
        return np.quantile(v, [0.025, 0.975])
    L += ["", "B1  Balanced accuracy by location (level 4; mean8 = mean of the eight detectors)"]
    for m in MODELS:
        L.append(f"  {m}")
        L.append(f"    {'set':<22} {'char':<6} {'beginning':>9} {'middle':>9} {'end':>9}")
        for s in SETS:
            for ch in POSITIONAL + ["mean8"]:
                r = R[(R.level == 4) & (R.set == s) & (R.model == m) & (R.char == ch)].set_index("loc")
                L.append(f"    {s:<22} {ch:<6} " + " ".join(f"{r.loc[l, 'ba']:9.3f}" for l in LOCS))
    L += ["", "B2  Position change Δ = BA(location) − BA(middle), with 95% interval, per level"]
    out = []
    for k in (1, 2, 3, 4):
        L.append(f"  level {k}")
        for m in MODELS:
            for ch in POSITIONAL + ["mean8"]:
                for loc in ("beginning", "end"):
                    cells = []
                    for s in SETS:
                        r = R[(R.level == k) & (R.set == s) & (R.model == m) & (R.char == ch) & (R["loc"] == loc)]
                        if len(r):
                            d, b = r.iloc[0]["delta"], r.iloc[0]["_boot"]; lo, hi = ci(b)
                            cells.append(f"{s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                            out.append({"level": k, "model": m, "char": ch, "loc": loc, "set": s, "delta": d, "lo": lo, "hi": hi})
                    if cells:
                        L.append(f"    {m:<3} {ch:<5} {loc:<9}  " + "   ".join(cells))
    L += ["", "B3  Difference of position changes vs TSFresh-771: Δ(set) − Δ(TSFresh-771), with 95% interval"]
    for k in (1, 2, 3, 4):
        L.append(f"  level {k}")
        for m in MODELS:
            for ch in POSITIONAL + ["mean8"]:
                for loc in ("beginning", "end"):
                    base = R[(R.level == k) & (R.set == "TSFresh-771") & (R.model == m) & (R.char == ch) & (R["loc"] == loc)]
                    if not len(base):
                        continue
                    cells = []
                    for s in ("TDA-90", "TSFresh-771+TDA-90"):
                        r = R[(R.level == k) & (R.set == s) & (R.model == m) & (R.char == ch) & (R["loc"] == loc)]
                        d = r.iloc[0]["delta"] - base.iloc[0]["delta"]; lo, hi = ci(r.iloc[0]["_boot"] - base.iloc[0]["_boot"])
                        cells.append(f"{s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                        out.append({"level": k, "model": m, "char": ch, "loc": loc, "set": f"{s} minus TSFresh-771",
                                    "delta": d, "lo": lo, "hi": hi})
                    L.append(f"    {m:<3} {ch:<5} {loc:<9}  " + "   ".join(cells))
    pd.DataFrame(out).to_csv(OUT / "deltas.csv", index=False)
    R.drop(columns="_boot").to_csv(OUT / "ba.csv", index=False)
    (OUT / "stats.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    report() if "--report" in sys.argv else run()
