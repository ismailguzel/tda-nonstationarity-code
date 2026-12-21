"""Extract one partition of raw features. The first 24 WS-48 columns form WS-24.
The classifiers select TSFresh columns from configs/tsfresh771_columns.txt.

    python src/featurize.py data/d2027sp/raw/all72a.parquet --out data/d2027sp/features
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from topology import tda90_raw, tda90_names  # noqa: E402

LEAKAGE_PATTERNS = ["augmented_dickey_fuller", "dickey_fuller", "adf_test", "adf", "kpss", "kpss_test", "kwiatkowski",
                    "phillips_perron", "phillips_peron", "pp_test", "perron", "unit_root", "unitroot", "unit_root_test",
                    "stationarity_test", "stationary_test", "is_stationary", "test_stationarity", "variance_ratio_test",
                    "lo_mackinlay", "zivot_andrews", "breakpoint_test", "cointegration_test"]

WS_STATS = ["mean", "std", "mad", "iqr", "acf1", "range"]            # WS-24, per window
RG_STATS = ["dsd", "dmad", "diqr", "drange", "arsd", "armad"]          # local roughness, per window
AGGS = ["mean", "std", "range", "maxjump"]


def _mad(v: np.ndarray) -> float:
    return float(np.median(np.abs(v - np.median(v))))


def ws48(x: np.ndarray) -> np.ndarray:
    """WS-24 then the 24 roughness features, on the series z-scored with ddof 0, in the nine
    windows of TDA-90 (width n//5, step width//2), each statistic aggregated over windows by
    mean, std (ddof 0), range and largest absolute change between consecutive windows."""
    x = np.asarray(x, float)
    sd = x.std()
    z = (x - x.mean()) / (sd if sd > 0 else 1.0)
    n = len(z); w = n // 5
    A, B = [], []
    for a in range(0, n - w + 1, w // 2):
        v = z[a:a + w]; m = v.mean(); d = v - m
        den = (d * d).sum()
        acf1 = float((d[:-1] * d[1:]).sum() / den) if den > 0 else 0.0
        q75, q25 = np.percentile(v, [75, 25])
        A.append([m, v.std(), np.median(np.abs(v - np.median(v))), q75 - q25, acf1, v.max() - v.min()])
        dv = np.diff(v)
        dq75, dq25 = np.percentile(dv, [75, 25])
        X = np.column_stack([np.ones(w - 1), v[:-1]])           # AR(1) with intercept, least squares
        beta, *_ = np.linalg.lstsq(X, v[1:], rcond=None)
        r = v[1:] - X @ beta
        B.append([dv.std(), _mad(dv), dq75 - dq25, dv.max() - dv.min(), r.std(), _mad(r)])
    out = []
    for W in (np.array(A), np.array(B)):
        assert W.shape == (9, 6), W.shape
        out.append(np.concatenate([W.mean(0), W.std(0), W.max(0) - W.min(0), np.abs(np.diff(W, axis=0)).max(0)]))
    return np.concatenate(out)


def ws48_names() -> list[str]:
    return [f"ws__{s}__{a}" for a in AGGS for s in WS_STATS] + [f"ws__{s}__{a}" for a in AGGS for s in RG_STATS]


def tsfresh_raw(ts: pd.DataFrame, n_jobs: int) -> pd.DataFrame:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import EfficientFCParameters
    g = ts.groupby("series_id")["data"]
    ts = ts.assign(data=(ts["data"] - g.transform("mean")) / g.transform("std").replace(0, 1.0))
    F = extract_features(ts, column_id="series_id", column_sort="time", column_value="data",
                         default_fc_parameters=EfficientFCParameters(), disable_progressbar=True,
                         pivot=True, n_jobs=n_jobs)
    F = F.sort_index(); F.index.name = "series_id"
    return F.drop(columns=[c for c in F.columns if any(p in c.lower() for p in LEAKAGE_PATTERNS)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    raw_path = Path(args.raw); part = raw_path.stem
    out = Path(args.out) / part; out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(raw_path, columns=["series_id", "time", "data", "primary_category"]).sort_values(["series_id", "time"])
    labels = raw.groupby("series_id")["primary_category"].first()
    labels.to_frame().to_parquet(out / "labels.parquet")
    ids = labels.index.to_numpy()
    X = np.stack([g.to_numpy(float) for _, g in raw.groupby("series_id")["data"]])
    idx = pd.Index(ids, name="series_id")
    print(f"{part}: {len(ids)} series of length {X.shape[1]}", flush=True)

    t = time.time()
    T = np.array(Parallel(n_jobs=args.jobs, batch_size=64)(delayed(tda90_raw)(x) for x in X))
    pd.DataFrame(T, index=idx, columns=tda90_names()).to_parquet(out / "tda90_raw.parquet")
    print(f"  tda90_raw {T.shape[1]:4d} ({time.time() - t:.0f}s)", flush=True)

    t = time.time()
    W = np.array(Parallel(n_jobs=args.jobs, batch_size=256)(delayed(ws48)(x) for x in X))
    pd.DataFrame(W, index=idx, columns=ws48_names()).to_parquet(out / "ws48.parquet")
    print(f"  ws48      {W.shape[1]:4d} ({time.time() - t:.0f}s)", flush=True)

    t = time.time()
    from aeon.transformations.collection.feature_based import Catch22
    from aeon.transformations.collection.feature_based._catch22 import feature_names
    sd = X.std(1, keepdims=True)
    Z = (X - X.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0)
    C = np.nan_to_num(Catch22(n_jobs=args.jobs).fit_transform(Z[:, None, :]))
    pd.DataFrame(C, index=idx, columns=list(feature_names)).to_parquet(out / "catch22.parquet")
    print(f"  catch22   {C.shape[1]:4d} ({time.time() - t:.0f}s)", flush=True)

    t = time.time()
    import os
    F = tsfresh_raw(raw[["series_id", "time", "data"]], n_jobs=len(os.sched_getaffinity(0)))
    assert (F.index.to_numpy() == ids).all()
    F.to_parquet(out / "tsfresh_raw.parquet")
    nf = int((~np.isfinite(F.to_numpy(float))).sum())
    print(f"  tsfresh_raw {F.shape[1]:4d} ({time.time() - t:.0f}s); non-finite cells {nf}", flush=True)


if __name__ == "__main__":
    main()
