"""
Series of addendum v9 (exploratory transfer test). Output: data/external/r1transfer/ (git-ignored).

    python src/r1/gen_transfer.py armV        # main env: volatility-positive arm (own generator)
    python src/r1/gen_transfer.py paramsP     # main env: parameters of the off-centre GutenTAG arm
    python src/r1/gen_transfer.py gutentagP   # GutenTAG env (timeeval-gutentag 1.5.0)
    python src/r1/gen_transfer.py combine     # main env: series.parquet + labels.csv, with checks

Arm V. Bases: AR / ARMA coefficient vectors of the stationary series of D42 (betise's ar_coefs,
ma_coefs), drawn with replacement, simulated as betise does (statsmodels ArmaProcess with
ar = [1, -phi], ma = [1, theta], innovations passed through distrvs, no burn-in). Innovations:
none (N(0,1)), Q (scale x or / u*s from a break in [0.41, 0.59]), SV (stochastic volatility),
MS (two-regime Markov-switching scale, at least two switches). Seed 2028.

Arm P. Arm A of addendum v7 (experiments/checks/xgen_generate_2026-11-15.py), same base settings,
magnitude rules and labels, 100 series per cell, event position round(U[0.15, 0.85] * 500).
Seed 2029.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data/external/r1transfer"
N = 500
LETTERS = ["S", "V", "T", "R", "M", "Q", "P", "C"]
PER = 100
ARM_P = {"WN": ["none", "M", "Q", "P", "C", "Cplat"], "RW": ["none", "M", "Q", "P", "C", "Cplat"],
         "LT": ["none", "M", "Q", "P", "C", "Cplat", "R"]}


# ------------------------------------------------------------------------------- arm V
def base_pools() -> dict:
    """AR and ARMA coefficient vectors of the stationary series of D42."""
    pools = {"AR": [], "ARMA": []}
    for p in sorted((REPO / "data/d42/raw").glob("all72?.parquet")):
        r = pd.read_parquet(p, columns=["series_id", "primary_category", "sub_category", "ar_coefs", "ma_coefs"])
        g = r[r.primary_category == "stationary"].groupby("series_id").first()
        for row in g.itertuples():
            ar = json.loads(row.ar_coefs)
            if row.sub_category == "ar":
                pools["AR"].append((ar, []))
            elif row.sub_category == "arma":
                pools["ARMA"].append((ar, json.loads(row.ma_coefs)))
            else:
                raise ValueError(row.sub_category)
    assert len(pools["AR"]) == 250 and len(pools["ARMA"]) == 250, {k: len(v) for k, v in pools.items()}
    return pools


def innovations(kind: str, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    z = rng.standard_normal(N)
    if kind == "none":
        return z, {}
    if kind == "Q":
        k = int(round(rng.uniform(0.41, 0.59) * N)); u = rng.uniform(1.5, 3); s = rng.uniform(2, 5); up = bool(rng.random() < 0.5)
        f = u * s
        e = z.copy(); e[k:] *= f if up else 1 / f
        return e, {"pos": k, "factor": f, "up": up}
    if kind == "SV":
        phi = rng.uniform(0.90, 0.98); sig = rng.uniform(0.2, 0.5)
        h = np.empty(N); h[0] = rng.normal(0, sig / np.sqrt(1 - phi ** 2))
        eta = rng.standard_normal(N)
        for t in range(1, N):
            h[t] = phi * h[t - 1] + sig * eta[t]
        return np.exp(h / 2) * z, {"phi": phi, "sigma": sig}
    if kind == "MS":
        r = rng.uniform(2, 5); p = rng.uniform(0.95, 0.99)
        for redraw in range(1000):
            k = np.empty(N, int); k[0] = rng.integers(2)
            stay = rng.random(N)
            for t in range(1, N):
                k[t] = k[t - 1] if stay[t] < p else 1 - k[t - 1]
            switches = int((np.diff(k) != 0).sum())
            if switches >= 2:
                break
        else:
            raise RuntimeError("MS: no series with two switches")
        return np.where(k == 1, r, 1.0) * z, {"ratio": r, "p_stay": p, "switches": switches, "redraws": redraw,
                                               "share_high": float(k.mean())}
    raise KeyError(kind)


def armV() -> None:
    from statsmodels.tsa.arima_process import ArmaProcess
    rng = np.random.default_rng(2028)
    pools = base_pools()
    rows, X = [], []
    for base in ("AR", "ARMA"):
        for kind in ("none", "Q", "SV", "MS"):
            for i in range(PER):
                ar, ma = pools[base][rng.integers(len(pools[base]))]
                e, info = innovations(kind, rng)
                proc = ArmaProcess(np.r_[1, -np.array(ar)], np.r_[1, np.array(ma)])
                assert proc.isstationary
                y = proc.generate_sample(nsample=N, scale=1.0, distrvs=lambda size: e)
                assert y.shape == (N,) and np.isfinite(y).all() and y.std() > 0
                lab = {l: 0 for l in LETTERS}
                lab["V"] = int(kind in ("SV", "MS")); lab["Q"] = int(kind == "Q")
                rows.append(dict(id=f"V|{base}|{kind}|{i + 1}", arm="V", base=base, injection=kind,
                                 pos=info.get("pos", np.nan), params=json.dumps({"ar": ar, "ma": ma, **info}), **lab))
                X.append(y)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "labels_V.csv", index=False)
    pd.DataFrame(np.array(X), index=[r["id"] for r in rows]).rename(columns=str).to_parquet(OUT / "series_V.parquet")
    print(f"arm V: {len(rows)} series")


# ------------------------------------------------------------------------------- arm P
def paramsP() -> None:
    rng = np.random.default_rng(2029)
    P = []
    for base, injs in ARM_P.items():
        for inj in injs:
            for i in range(PER):
                P.append(dict(id=f"P|{base}|{inj}|{i + 1}", arm="P", base=base, injection=inj,
                              seed=int(rng.integers(2 ** 31 - 1)),
                              pos=int(round(rng.uniform(0.15, 0.85) * N)),
                              sign=int(rng.choice([-1, 1])),
                              uM=float(rng.uniform(1.5, 3)), sM=float(rng.uniform(1, 3)),
                              uQ=float(rng.uniform(1.5, 3)), sQ=float(rng.uniform(2, 5)), up=bool(rng.random() < 0.5),
                              uC=float(rng.uniform(1, 1.75)), sC=float(rng.uniform(1, 2)),
                              lenC=int(rng.integers(25, 45)),
                              slope=float(rng.uniform(0.01, 0.1)) * int(rng.choice([-1, 1]))))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "params_P.json").write_text(json.dumps(P, indent=0))
    print(f"arm P: {len(P)} parameter sets")


def gt_base(p: dict) -> dict:
    b = p["base"]
    if b == "WN":
        return {"kind": "polynomial", "polynomial": [0.0], "variance": 1.0}
    if b == "LT":
        return {"kind": "polynomial", "polynomial": [0.0, p["slope"]], "variance": 1.0}
    if b == "RW":
        return {"kind": "random-walk", "amplitude": 1.0, "smoothing": 0.01, "variance": 0.05}
    raise KeyError(b)


def gutentagP() -> None:
    os.environ["HOME"] = str(OUT / ".home")
    (OUT / ".home").mkdir(parents=True, exist_ok=True)
    from gutenTAG import GutenTAG
    import importlib.metadata as md

    def gen(p, anomalies):
        g = GutenTAG(seed=p["seed"])
        g.load_config_dict({"timeseries": [{"name": "x", "length": N, "base-oscillations": [gt_base(p)],
                                            "anomalies": anomalies}]})
        ts = g.generate(return_timeseries=True)[0].timeseries
        return ts.iloc[:, 0].to_numpy(float), ts["is_anomaly"].to_numpy(int)

    rows, X = [], []
    for p in json.loads((OUT / "params_P.json").read_text()):
        base, _ = gen(p, [])
        k, s, inj = p["pos"], p["sign"], p["injection"]
        sd_before = float(base[:k].std())
        b = gt_base(p)
        noise_sd = b["variance"] * (b.get("amplitude", 1.0))
        a, c0, c1 = [], k - p["lenC"] // 2, k - p["lenC"] // 2 + p["lenC"]
        loc_sd = float(base[max(0, c0 - 50):min(N, c1 + 50)].std())
        offC = s * p["uC"] * p["sC"] * loc_sd
        if inj == "M":
            a = [{"exact-position": k, "length": N - k, "kinds": [{"kind": "mean", "offset": s * p["uM"] * p["sM"] * sd_before}]}]
        elif inj == "Q":
            f = p["uQ"] * p["sQ"]
            a = [{"exact-position": k, "length": N - k, "kinds": [{"kind": "variance", "variance": noise_sd * (f if p["up"] else 1 / f)}]}]
        elif inj == "P":
            a = [{"exact-position": k, "length": 1, "kinds": [{"kind": "extremum", "min": s < 0, "local": False}]}]
        elif inj == "C":
            a = [{"exact-position": c0, "length": p["lenC"], "kinds": [{"kind": "mean", "offset": offC}]}]
        elif inj == "Cplat":
            a = [{"exact-position": c0, "length": p["lenC"], "kinds": [{"kind": "platform", "value": float(base[c0:c1].mean() + offC)}]}]
        elif inj == "R":
            k = N - ((N - k) // 5) * 5          # GutenTAG 1.5.0 trend anomaly: length must be a multiple of 5
            a = [{"exact-position": k, "length": N - k,
                  "kinds": [{"kind": "trend", "oscillation": {"kind": "polynomial", "polynomial": [0.0, -2 * p["slope"]]}}]}]
        x, lab = gen(p, [dict(d, channel=0) for d in a]) if a else (base, np.zeros(N, int))
        first = c0 if inj in ("C", "Cplat") else k
        if inj != "none":
            assert np.allclose(x[:first - 1], base[:first - 1]), (p["id"], "base differs before the injection")
            assert lab.sum() > 0, (p["id"], "no anomaly label")
        y = {l: 0 for l in LETTERS}
        y["S"] = int(p["base"] == "RW")
        y["T"] = int(p["base"] == "LT" and inj != "R")      # a trend reversal is R, not T (addendum v7 correction)
        if inj in ("M", "Q", "P", "R"):
            y[inj] = 1
        if inj in ("C", "Cplat"):
            y["C"] = 1
        rows.append(dict(id=p["id"], arm="P", base=p["base"], injection=inj,
                         pos=(k if inj != "none" else np.nan),
                         params=json.dumps({kk: p[kk] for kk in p if kk not in ("id", "arm", "base", "injection")}),
                         generator=f"GutenTAG {md.version('timeeval-gutentag')}", **y))
        X.append(x)
    pd.DataFrame(rows).to_csv(OUT / "labels_P.csv", index=False)
    pd.DataFrame(np.array(X), index=[r["id"] for r in rows]).rename(columns=str).to_parquet(OUT / "series_P.parquet")
    print(f"arm P: {len(rows)} series")


# ------------------------------------------------------------------------------- combine
def combine() -> None:
    LV, LP = pd.read_csv(OUT / "labels_V.csv"), pd.read_csv(OUT / "labels_P.csv")
    ZV, ZP = pd.read_parquet(OUT / "series_V.parquet"), pd.read_parquet(OUT / "series_P.parquet")
    L = pd.concat([LV.assign(generator="own (numpy, statsmodels ArmaProcess)"), LP], ignore_index=True)
    Z = pd.concat([ZV, ZP])
    assert list(Z.index) == list(L["id"]) and Z.shape[1] == N and np.isfinite(Z.to_numpy()).all()
    assert (Z.std(axis=1) > 0).all()
    pp = LP["pos"].dropna() / N
    assert ((pp >= 0.15) & (pp <= 0.85)).all(), "arm P: event outside [0.15, 0.85]"
    ms = [json.loads(s) for s in LV.loc[LV.injection == "MS", "params"]]
    assert all(m["switches"] >= 2 for m in ms)
    L.to_csv(OUT / "labels.csv", index=False)
    Z.to_parquet(OUT / "series.parquet")
    print(L.groupby(["arm", "base", "injection"]).size().to_string())
    print("arm P positions per bin:", pd.cut(pp, [0.15, 0.41, 0.59, 0.85], include_lowest=True).value_counts().sort_index().to_dict())
    print("arm V MS redraws (max):", max(m["redraws"] for m in ms), " switches (min/median):",
          min(m["switches"] for m in ms), int(np.median([m["switches"] for m in ms])))


if __name__ == "__main__":
    {"armV": armV, "paramsP": paramsP, "gutentagP": gutentagP, "combine": combine}[sys.argv[1]]()
