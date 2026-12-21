"""
Addendum v11, part E, step 2: training-fold calibration and matched-recall thresholds
(reviewer item 4), from the outer out-of-fold probabilities (results/r1/<ds>/oof.parquet) and
the inner out-of-fold probabilities of src/r1/calib_inner.py. Nothing is refitted here.

Rules per detector (fitted on the inner probabilities of the outer training fold only):
  R0      p > 0.5
  R1i     isotonic regression, calibrated p > 0.5     R1s  Platt scaling, calibrated p > 0.5
  R2      threshold = q-quantile of the inner probabilities of the negatives, one q for the eight
          detectors: the largest q in 0.500..0.999 whose inner micro-recall >= that of R0
  R3_q    the same thresholds for q = 0.90, 0.95, 0.99
  -c      the constrained rule (eq. 1) applied to the raw (R0-c) or calibrated (R1i-c, R1s-c) probabilities
Metrics as src/r1/setlevel.py, plus micro-recall; pooled over outer folds and per outer fold;
Nadeau-Bengio differences to R0 over the five outer folds (descriptive).

    python src/r1/calib.py d42u      -> results/r1/<ds>/calib/{calib.txt, pooled.csv, perfold.csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from summary_checks import corrected_test, level_mask
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LETTERS, REPO, labels  # noqa: E402

ds = sys.argv[1]
run = REPO / "results/r1" / ds
O = pd.read_parquet(run / "oof.parquet")
Yall = labels(O["class"].to_numpy())
valid = np.unique(Yall, axis=0)
SETS = ["TSFresh-771", "TDA-90", "TSFresh-771+TDA-90"]; MODELS = ["lr", "hgb"]
QGRID = np.round(np.arange(0.500, 0.9995, 0.001), 3); QFIX = [0.90, 0.95, 0.99]
K = 5; EPS = 1e-6


def ece(p, y):
    b = np.minimum((p * 10).astype(int), 9)
    return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())


def constrained(P):
    P = np.clip(P, EPS, 1 - EPS)
    return valid[(np.log(P) @ valid.T + np.log(1 - P) @ (1 - valid).T).argmax(1)]


def thresholds(Pin, Yin, q):
    return np.array([np.quantile(Pin[Yin[:, j] == 0, j], q) for j in range(Pin.shape[1])])


def micro_recall(D, Y):
    return (D * Y).sum() / Y.sum() if Y.sum() else np.nan


def metrics(t, d, p=None):
    used = (t.sum(0) + d.sum(0)) > 0
    r = dict(n=len(t), exact=(d == t).all(1).mean(), hamming=(d == t).mean(),
             micro_f1=f1_score(t, d, average="micro", zero_division=0) if t.sum() + d.sum() else np.nan,
             macro_f1=f1_score(t[:, used], d[:, used], average="macro", zero_division=0) if used.any() else np.nan,
             micro_recall=micro_recall(d, t), any_cause=d.any(1).mean())
    if p is not None:
        r.update(brier=((p - t) ** 2).mean(), ece=ece(p.ravel(), t.ravel()))
    return r


pooled_rows, fold_rows, qinfo = [], [], []
for s in SETS:
    for m in MODELS:
        dec = {}; prob = {}; idx_all = []
        for f in range(K):
            inner = pd.read_parquet(run / "calib" / f"{s}__{m}__f{f}" / "inner_oof.parquet")
            Pin = inner[LETTERS].to_numpy(float); Yin = labels(inner["class"].to_numpy())
            te = np.where(O["fold"].to_numpy() == f)[0]
            assert not set(zip(inner.part, inner.series_id)) & set(zip(O.part.iloc[te], O.series_id.iloc[te]))
            assert len(inner) + len(te) == len(O)
            Pte = O.iloc[te][[f"{s}|{m}|{c}" for c in LETTERS]].to_numpy(float)
            Pi = np.column_stack([IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(Pin[:, j], Yin[:, j]).predict(Pte[:, j])
                                  for j in range(8)])
            lg = lambda v: np.log(np.clip(v, EPS, 1 - EPS) / (1 - np.clip(v, EPS, 1 - EPS)))
            Ps = np.column_stack([LogisticRegression(C=1e10, max_iter=1000).fit(lg(Pin[:, [j]]), Yin[:, j]).predict_proba(lg(Pte[:, [j]]))[:, 1]
                                  for j in range(8)])
            r0_in = micro_recall((Pin > 0.5).astype(int), Yin)
            rec_q = np.array([micro_recall((Pin > thresholds(Pin, Yin, q)).astype(int), Yin) for q in QGRID])
            ok = np.where(rec_q >= r0_in)[0]
            assert len(ok), (s, m, f)
            q2 = QGRID[ok.max()]
            qinfo.append(dict(set=s, model=m, fold=f, q=q2, inner_recall_R0=r0_in, inner_recall_R2=rec_q[ok.max()]))
            D = {"R0": (Pte > 0.5).astype(int), "R0-c": constrained(Pte),
                 "R1i": (Pi > 0.5).astype(int), "R1i-c": constrained(Pi),
                 "R1s": (Ps > 0.5).astype(int), "R1s-c": constrained(Ps),
                 "R2": (Pte > thresholds(Pin, Yin, q2)).astype(int)}
            for q in QFIX:
                D[f"R3_{q:.2f}"] = (Pte > thresholds(Pin, Yin, q)).astype(int)
            PR = {"R0": Pte, "R0-c": Pte, "R1i": Pi, "R1i-c": Pi, "R1s": Ps, "R1s-c": Ps}
            Yte = Yall[te]; lev = O["level"].to_numpy()[te]
            for rule, d in D.items():
                dec.setdefault(rule, []).append(d)
                if rule in PR:
                    prob.setdefault(rule, []).append(PR[rule])
                for k in list(range(5)) + ["1-4", "all"]:
                    sel = level_mask(lev, k)
                    fold_rows.append(dict(set=s, model=m, rule=rule, level=k, fold=f,
                                          **metrics(Yte[sel], d[sel], PR[rule][sel] if rule in PR else None)))
            idx_all.append(te)
        te = np.concatenate(idx_all); Yte = Yall[te]; lev = O["level"].to_numpy()[te]
        for rule in dec:
            d = np.vstack(dec[rule]); p = np.vstack(prob[rule]) if rule in prob else None
            for k in list(range(5)) + ["1-4", "all"]:
                sel = level_mask(lev, k)
                pooled_rows.append(dict(set=s, model=m, rule=rule, level=k, **metrics(Yte[sel], d[sel], p[sel] if p is not None else None)))
        print(f"{s} {m} done", flush=True)

T = pd.DataFrame(pooled_rows); Fd = pd.DataFrame(fold_rows); Q = pd.DataFrame(qinfo)
out = run / "calib"
T.to_csv(out / "pooled.csv", index=False); Fd.to_csv(out / "perfold.csv", index=False); Q.to_csv(out / "q_R2.csv", index=False)


def nb(d):
    return corrected_test(d, K)


pd.set_option("display.width", 250)
L = [f"=== {ds}: addendum v11 E, training-fold calibration and matched-recall thresholds (exploratory); "
     f"{len(O)} series, outer 5 folds; level 0 any_cause = stationary false-alarm rate",
     "", "R2: chosen q per outer fold (inner micro-recall of R0 -> of R2)"]
for (s, m), g in Q.groupby(["set", "model"], sort=False):
    L.append(f"  {s:20s} {m:3s} q " + " ".join(f"{v:.3f}" for v in g.q) +
             f"   inner recall R0 {g.inner_recall_R0.mean():.3f} -> R2 {g.inner_recall_R2.mean():.3f}")
for metric in ("any_cause", "micro_recall", "exact", "micro_f1", "macro_f1", "hamming", "brier", "ece"):
    L += [f"\n{metric} (pooled over outer folds)",
          T.pivot_table(index=["set", "model", "rule"], columns="level", values=metric, sort=False).round(3).to_string()]
L += ["", "Differences to R0 over the five outer folds, Nadeau-Bengio SE and p (descriptive):",
      "  stationary false alarm (level 0) | micro-recall (levels 1-4) | exact match (levels 1-4)"]
for s in SETS:
    for m in MODELS:
        for rule in [r for r in Fd.rule.unique() if r != "R0"]:
            cells = []
            for lvl, met in ((0, "any_cause"), ("1-4", "micro_recall"), ("1-4", "exact")):
                a = Fd[(Fd.set == s) & (Fd.model == m) & (Fd.rule == rule) & (Fd.level == lvl)].sort_values("fold")[met].to_numpy()
                b = Fd[(Fd.set == s) & (Fd.model == m) & (Fd.rule == "R0") & (Fd.level == lvl)].sort_values("fold")[met].to_numpy()
                d, se, p = nb(a - b); cells.append(f"{d:+.3f} ({se:.3f}) p={p:.3f}")
            L.append(f"  {s:20s} {m:3s} {rule:7s} " + " | ".join(cells))
(out / "calib.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
