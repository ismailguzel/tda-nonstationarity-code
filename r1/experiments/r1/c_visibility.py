"""
Addendum v13, analysis F (collective anomalies): for each series with a collective anomaly,
z_C = |mean of the segment - mean of the two neighbouring windows of the same length (clipped at
the series ends)| / sigma, sigma = 1.4826 x MAD of the series' first differences / sqrt(2).
C sensitivity (out-of-fold probability > 0.5) per level and in bins of z_C, Wilson 95% intervals,
for TSFresh-771, TDA-90 and TSFresh-771 + TDA-90 under LR and HGB. Descriptive.

    python experiments/r1/c_visibility.py d42sp d2027sp   -> results/r1/visibility_sp/<ds>_C.{txt,csv}
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p_visibility import MODELS, SETS, rate  # noqa: E402

BINS = [(0, 2), (2, 4), (4, np.inf)]


def zc(x, ind):
    seg = np.where(ind == 1)[0]
    a, b = seg.min(), seg.max() + 1
    assert (np.diff(seg) == 1).all(), "one contiguous segment expected"
    L = b - a
    nb = np.r_[np.arange(max(0, a - L), a), np.arange(b, min(len(x), b + L))]
    d = np.diff(x); sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    return abs(x[a:b].mean() - x[nb].mean()) / sigma, a / len(x), L


def main(ds):
    rows = []
    for f in sorted(glob.glob(str(REPO / f"data/{ds}/raw/*.parquet"))):
        r = pd.read_parquet(f, columns=["series_id", "time", "data", "primary_category", "collective_anomaly_indices"]).sort_values(["series_id", "time"])
        for sid, g in r.groupby("series_id"):
            if "collective_anomaly" not in g.primary_category.iloc[0].split("+"):
                continue
            z, start, L = zc(g.data.to_numpy(float), g.collective_anomaly_indices.to_numpy())
            rows.append(dict(part=Path(f).stem, series_id=sid, z_C=z, start=start, length=L))
    V = pd.DataFrame(rows)
    O = pd.read_parquet(REPO / f"results/r1/{ds}/oof.parquet")
    hasC = O["class"].apply(lambda c: "collective_anomaly" in c.split("+"))
    M = O[hasC].merge(V, on=["part", "series_id"], how="left", validate="one_to_one")
    assert M.z_C.notna().all() and len(M) == len(V)
    out = REPO / "results/r1/visibility_sp"; out.mkdir(parents=True, exist_ok=True)
    V.to_csv(out / f"{ds}_C.csv", index=False)
    Lines = [f"=== {ds}: visibility of collective anomalies (addendum v13 F); {len(V)} series with a collective anomaly",
             "    z_C = |segment mean - mean of the neighbouring windows| / (1.4826 MAD of first differences / sqrt 2)"]
    for k in (1, 2, 3, 4):
        mk = M[M.level == k]; neg = O[(O.level == k) & ~hasC]
        q = np.quantile(mk.z_C, [.1, .25, .5, .75, .9])
        Lines += ["", f"level {k}: {len(mk)} series with C; z_C quantiles 10/25/50/75/90%: " + " ".join(f"{v:.2f}" for v in q)
                  + "; share in bins " + " ".join(f"[{a},{b}) {((mk.z_C >= a) & (mk.z_C < b)).mean():.3f}" for a, b in BINS)]
        for s in SETS:
            for mo in MODELS:
                c = f"{s}|{mo}|C"; dec = mk[c].to_numpy() > 0.5
                Lines.append(f"  {s:20s} {mo:3s} sensitivity: all {rate(dec)} | " + " | ".join(
                    f"z_C in [{a},{b}) {rate(dec[((mk.z_C >= a) & (mk.z_C < b)).to_numpy()])}" for a, b in BINS))
                Lines.append(f"  {'':20s} {'':3s} specificity on series without C: {rate(~(neg[c].to_numpy() > 0.5))}")
    (out / f"{ds}_C.txt").write_text("\n".join(Lines) + "\n")
    print("\n".join(Lines))


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        main(ds)
