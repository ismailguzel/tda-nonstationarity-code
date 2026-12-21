"""Largest alpha + beta among the GARCH series of a sample (appendix A of the paper).

    python experiments/r1/garch_check.py d2027sp   ->  results/r1/<sample>/tables/garch_alpha_beta.txt
"""
import glob
import sys
from pathlib import Path

import pandas as pd

ds = sys.argv[1]
cols = ["series_id", "volatility_type", "volatility_alpha", "volatility_beta"]
d = pd.concat([pd.read_parquet(f, columns=cols).drop_duplicates("series_id")
               for f in sorted(glob.glob(f"data/{ds}/raw/all72*.parquet"))])  # ids restart in each part
g = d[d.volatility_type.astype(str).str.lower() == "garch"].copy()
g["s"] = g.volatility_alpha.astype(float) + g.volatility_beta.astype(float)
out = Path(f"results/r1/{ds}/tables/garch_alpha_beta.txt")
out.write_text(f"{ds}: GARCH series {len(g)}; largest alpha + beta {g.s.max():.5f}; "
               f"share with alpha + beta >= 1: {(g.s >= 1).mean():.4f}\n")
print(out.read_text(), end="")
