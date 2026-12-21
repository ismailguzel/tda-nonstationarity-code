"""
Revision pipeline (addendum v8), step 4: merge the units of one dataset.

Checks that every unit of slurm/tasks_r1.tsv for the dataset is DONE, then writes in
results/r1/<dataset>/:
    folds.csv        every unit's folds.csv
    oof.parquet      one row per series (part, series_id, class, level, fold), one column per
                     set|model|letter
    units.csv        set, model, fold, seconds, host, chosen C per detector (lr), TDA share of
                     the union top-100 per detector (budget)

    python src/r1/collect.py d42
"""
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ds = sys.argv[1]
root = REPO / "results/r1" / ds
import os
TASKS = os.environ.get("TASKS", "slurm/tasks_validation.tsv" if ds == "d726041sp" else "slurm/tasks_sp.tsv")      # addendum v10: TASKS=slurm/tasks_r1u.tsv for d42sp, d2027u
T = pd.read_csv(REPO / TASKS, sep="\t", header=None, names=["ds", "set", "model", "fold"])
T = T[T.ds == ds]
assert len(T), f"no units of {ds} in {TASKS}"
missing, folds, oofs, meta = [], [], {}, []
for u in T.itertuples():
    d = root / "units" / f"{u.set.replace(' ', '_')}__{u.model}__f{u.fold}"
    if not (d / "DONE").exists():
        missing.append(d.name); continue
    folds.append(pd.read_csv(d / "folds.csv"))
    o = pd.read_parquet(d / "oof.parquet").set_index(["part", "series_id"])
    oofs.setdefault((u.set, u.model), []).append(o)
    info = json.loads((d / "info.json").read_text())
    row = {"set": u.set, "model": u.model, "fold": u.fold, "seconds": info["seconds"], "host": info["host"],
           "commit": info["commit"]}
    for c, v in info["detectors"].items():
        if "C" in v: row[f"C_{c}"] = v["C"]
        if "tda_share" in v: row[f"tda_share_{c}"] = v["tda_share"]
        if "convergence_warnings" in v: row[f"convwarn_{c}"] = v["convergence_warnings"]
        if "n_iter" in v: row[f"n_iter_{c}"] = v["n_iter"]
    meta.append(row)
if missing:
    print(f"{len(missing)} of {len(T)} units missing, e.g. {missing[:5]}"); sys.exit(1)
pd.concat(folds).to_csv(root / "folds.csv", index=False)
base, cols = None, []
for (s, m), parts in oofs.items():
    o = pd.concat(parts).sort_index()
    assert o.index.is_unique and len(o) == len(parts[0]) * 0 + sum(len(p) for p in parts)
    if base is None:
        base = o[["class", "level", "fold"]]
    else:
        assert o[["class", "level", "fold"]].reindex(base.index).equals(base), (s, m)
    cols.append(o.drop(columns=["class", "level", "fold"]).reindex(base.index))
O = pd.concat([base] + cols, axis=1).reset_index()
O.to_parquet(root / "oof.parquet", index=False)
pd.DataFrame(meta).to_csv(root / "units.csv", index=False)
print(f"{ds}: {len(T)} units; folds.csv {sum(len(f) for f in folds)} rows; oof {O.shape}")
