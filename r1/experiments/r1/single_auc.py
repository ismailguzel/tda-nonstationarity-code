"""
Addendum v13, analysis I (single features): for each detector and each feature of TDA-90 and
TSFresh-771, the direction-free ROC AUC (max(AUC, 1 - AUC)) of the feature alone among the series
of level 1 and of level 4. No fitting. The ten best features per detector, set and level.

    python experiments/r1/single_auc.py d42sp   -> results/r1/interpret_sp/single_auc.{csv,txt}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/r1"))
from common import LETTERS, Data  # noqa: E402


def main(ds):
    D = Data(REPO / f"data/{ds}/features")
    rows, skipped = [], {}
    for s in ("TDA-90", "TSFresh-771"):
        X, names, _ = D.feature_set(s)
        fin = np.isfinite(X).all(0); skipped[s] = int((~fin).sum())
        for k in (1, 4):
            m = D.lev == k
            for j, c in enumerate(LETTERS):
                y = D.Y[m, j]
                if len(set(y)) < 2:
                    continue
                for i in np.where(fin)[0]:
                    x = X[m, i]
                    a = roc_auc_score(y, x) if np.ptp(x) > 0 else 0.5
                    rows.append(dict(set=s, level=k, char=c, feature=names[i], auc=max(a, 1 - a)))
    T = pd.DataFrame(rows)
    out = REPO / "results/r1/interpret_sp"; out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "single_auc.csv", index=False)
    L = [f"=== {ds}: single-feature direction-free AUC (addendum v13 I); features with a non-finite value skipped: {skipped}"]
    for c in LETTERS:
        for k in (1, 4):
            for s in ("TDA-90", "TSFresh-771"):
                g = T[(T.char == c) & (T.level == k) & (T.set == s)].nlargest(10, "auc")
                if len(g):
                    L.append(f"\n{c} level {k} {s}: " + "; ".join(f"{r.feature} {r.auc:.3f}" for r in g.itertuples()))
    (out / "single_auc.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
