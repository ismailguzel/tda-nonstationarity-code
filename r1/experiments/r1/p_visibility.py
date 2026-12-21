"""
Addendum v12 part F: visibility of the point anomalies and P-detector sensitivity by visibility.

Per series with a point anomaly: first differences of the raw series, robust z (median and
1.4826 x MAD of that series' differences); s = the larger |z| of the two differences next to the
anomaly index, m = the largest |z| of all other differences; visible = s > m. Second measure
(amendment to v12): the anomaly is the largest absolute deviation of the series from its median.
P decision: out-of-fold probability > 0.5 (= predict in unit.py). Wilson 95% intervals.

    python experiments/r1/p_visibility.py d42sp d2027u d42s   -> results/r1/visibility/<ds>.txt and <ds>.csv
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SETS = ["TSFresh-771", "TDA-90", "TSFresh-771+TDA-90"]; MODELS = ["lr", "hgb"]
BINS = [(0, 4), (4, 8), (8, np.inf)]


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n; dd = 1 + z ** 2 / n; c = (p + z ** 2 / (2 * n)) / dd
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / dd
    return c - h, c + h


def rate(dec):
    k, n = int(np.sum(dec)), len(dec)
    if n == 0:
        return "   0/   0"
    lo, hi = wilson(k, n)
    return f"{k:4d}/{n:4d} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]"


def series_table(ds):
    rows = []
    for f in sorted(glob.glob(str(REPO / f"data/{ds}/raw/*.parquet"))):
        r = pd.read_parquet(f, columns=["series_id", "time", "data", "primary_category", "point_anomaly_indices"]).sort_values(["series_id", "time"])
        for sid, g in r.groupby("series_id"):
            cls = g.primary_category.iloc[0]
            if "point_anomaly" not in cls.split("+"):
                continue
            x = g.data.to_numpy(float); t = int(np.where(g.point_anomaly_indices.to_numpy() == 1)[0][0])
            d = np.diff(x); z = np.abs((d - np.median(d)) / (1.4826 * np.median(np.abs(d - np.median(d)))))
            near = [i for i in (t - 1, t) if 0 <= i < len(d)]
            s = z[near].max(); m = np.delete(z, near).max()
            dev = np.abs(x - np.median(x))
            rows.append(dict(part=Path(f).stem, series_id=sid, cls=cls, s=s, m=m, visible=s > m,
                             level_dominant=dev[t] > np.delete(dev, t).max()))
    return pd.DataFrame(rows)


def main(ds):
    V = series_table(ds)
    O = pd.read_parquet(REPO / f"results/r1/{ds}/oof.parquet")
    hasP = O["class"].apply(lambda c: "point_anomaly" in c.split("+"))
    M = O[hasP].merge(V, on=["part", "series_id"], how="left", validate="one_to_one")
    assert M.s.notna().all() and len(M) == len(V)
    out = REPO / "results/r1" / os.environ.get("R1_VIS_OUT", "visibility_sp"); out.mkdir(parents=True, exist_ok=True)   # v13: visibility_sp
    V.to_csv(out / f"{ds}.csv", index=False)
    L = [f"=== {ds}: visibility of point anomalies (addendum v12 F); {len(V)} series with a point anomaly",
         "    visible = anomaly's first difference (robust z) larger than every other; level = largest deviation from the median"]
    for k in (1, 2, 3, 4):
        mk = M[M.level == k]; neg = O[(O.level == k) & ~hasP]
        L += ["", f"level {k}: {len(mk)} series with P; visible {mk.visible.mean():.3f}; level-dominant {mk.level_dominant.mean():.3f}; "
                  f"median s {mk.s.median():.1f}, median m {mk.m.median():.1f}"]
        for s in SETS:
            for mo in MODELS:
                c = f"{s}|{mo}|P"; dec = mk[c].to_numpy() > 0.5
                cells = [f"visible {rate(dec[mk.visible.to_numpy()])}", f"hidden {rate(dec[~mk.visible.to_numpy()])}"]
                cells += [f"s in [{a},{b}) {rate(dec[((mk.s >= a) & (mk.s < b)).to_numpy()])}" for a, b in BINS]
                L.append(f"  {s:20s} {mo:3s} sensitivity: " + " | ".join(cells))
                L.append(f"  {'':20s} {'':3s} specificity on series without P: {rate(~(neg[c].to_numpy() > 0.5))}")
    L += ["", "By class (all levels): share visible, share level-dominant, median s"]
    for c, g in M.groupby("class"):
        L.append(f"  {c:52s} n={len(g):4d}  visible {g.visible.mean():.3f}  level-dominant {g.level_dominant.mean():.3f}  median s {g.s.median():.1f}")
    (out / f"{ds}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    for ds in sys.argv[1:]:
        main(ds)
