"""
Revision pipeline (addendum v8, section 8): the set-level table (reviewer item 4),
exploratory, from the out-of-fold probabilities in results/r1/<dataset>/oof.parquet.
Nothing is refitted.

For TSFresh-771, TDA-90 and TSFresh-771 + TDA-90 under lr and hgb, per level 0-4 and per rule
    direct        a cause is reported when its probability exceeds 0.5
    constrained   the most probable of the combinations that exist in the design (eq. 1):
                  argmax over valid sets of sum_j log p_j (present) + log(1 - p_j) (absent)
the columns: exact match; Hamming accuracy (share of the eight decisions right); micro and
macro F1 over the eight labels (macro over labels with at least one true or reported case
in that level); share of the series reported with at least one cause (at level 0: the
stationary false-alarm rate); Brier score and expected calibration error (ten equal-width
bins) of the eight probabilities, pooled. Same logic as src/diagnose.py of the submitted
pipeline, with F1 and per-level calibration added.

    python src/r1/setlevel.py d42
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LETTERS, REPO, labels  # noqa: E402

ds = sys.argv[1]
run = REPO / "results/r1" / ds
O = pd.read_parquet(run / "oof.parquet")
Y = labels(O["class"].to_numpy()); lev = O["level"].to_numpy()
valid = np.unique(Y, axis=0)
SETS = ["TSFresh-771", "TDA-90", "TSFresh-771+TDA-90"]


def ece(p, y):
    b = np.minimum((p * 10).astype(int), 9)
    return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())


rows = []
for s in SETS:
    for m in ("lr", "hgb"):
        P = np.clip(O[[f"{s}|{m}|{l}" for l in LETTERS]].to_numpy(float), 1e-6, 1 - 1e-6)
        rules = {"direct": (P > 0.5).astype(int)}
        rules["constrained"] = valid[(np.log(P) @ valid.T + np.log(1 - P) @ (1 - valid).T).argmax(1)]
        for rule, D in rules.items():
            for k in list(range(0, 5)) + ["all"]:
                sel = np.ones(len(lev), bool) if k == "all" else lev == k
                t, d, p = Y[sel], D[sel], P[sel]
                used = (t.sum(0) + d.sum(0)) > 0
                rows.append(dict(set=s, model=m, rule=rule, level=k, n=int(sel.sum()),
                                 exact=(d == t).all(1).mean(), hamming=(d == t).mean(),
                                 micro_f1=f1_score(t, d, average="micro", zero_division=0) if t.sum() + d.sum() else np.nan,
                                 macro_f1=f1_score(t[:, used], d[:, used], average="macro", zero_division=0) if used.any() else np.nan,
                                 any_cause=d.any(1).mean(),
                                 brier=((p - t) ** 2).mean(), ece=ece(p.ravel(), t.ravel())))
T = pd.DataFrame(rows)
(run / "tables").mkdir(exist_ok=True)
T.to_csv(run / "tables/setlevel.csv", index=False)
pd.set_option("display.width", 250)
txt = [f"=== {ds}: set-level diagnosis (exploratory), {len(O)} series, {len(valid)} valid combinations; level 0 any_cause = stationary false-alarm rate"]
for metric in ("exact", "hamming", "micro_f1", "macro_f1", "any_cause", "brier", "ece"):
    txt += [f"\n{metric}", T.pivot_table(index=["set", "model", "rule"], columns="level", values=metric, sort=False).round(3).to_string()]
(run / "setlevel.txt").write_text("\n".join(txt) + "\n")
print("\n".join(txt))
