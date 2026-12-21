"""
Revision pipeline (addendum v8), step 5: every registered test of one dataset, from
results/r1/<dataset>/folds.csv (src/r1/collect.py). Writes stats.txt and tables/*.csv there.

Mean of the eight detectors per level and fold; Nadeau-Bengio corrected SE and two-sided p
(t, k - 1 df, variance inflated by 1/k + n_test/n_train). Balanced accuracy primary, AUC
secondary. Per-detector tests are reported unadjusted (as registered) and Holm-adjusted
within each table and classifier. The confirmatory tests C1-C6 (section 6 of the addendum)
are Holm-adjusted over their twelve tests.

    python src/r1/stats.py d42
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from summary_checks import corrected_test
from statsmodels.stats.multitest import multipletests

REPO = Path(__file__).resolve().parents[2]
LETTERS = ["S", "V", "T", "R", "M", "Q", "P", "C"]
TS, TDA = "TSFresh-771", "TDA-90"
ds = sys.argv[1]
run = REPO / "results/r1" / ds
F = pd.read_csv(run / "folds.csv")
K = F.fold.nunique(); R = 1 / (K - 1)
M8 = F[F.level.between(1, 4)].groupby(["set", "model", "level", "fold"])[["bal_acc", "auc"]].mean()
PD = F.set_index(["set", "model", "level", "char", "fold"])[["bal_acc", "auc"]]
MODELS = ["lr", "hgb"]
lines, tables = [f"=== {ds}: {K} folds; Nadeau-Bengio corrected SE; two-sided p (* < 0.05, ** < 0.01)"], {}


def nb(d):
    return corrected_test(d, K)


def star(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def v(s, m, lv, metric):
    return M8[metric].xs((s, m, lv), level=["set", "model", "level"]).sort_index().to_numpy()


def has(s, m):
    return (s, m) in set(map(tuple, F[["set", "model"]].drop_duplicates().to_numpy()))


def diff(a, b, what, metric):
    """a, b = (set, model). what: ('L', lv) level difference; 'drop' (L4-L1)a - (L4-L1)b."""
    if what == "drop":
        return (v(*a, 4, metric) - v(*a, 1, metric)) - (v(*b, 4, metric) - v(*b, 1, metric))
    return v(*a, what[1], metric) - v(*b, what[1], metric)


def ddiff(a, b, c, lv=4, metric="bal_acc"):
    x = PD[metric]
    return (x.xs((*a, lv, c), level=["set", "model", "level", "char"]).sort_index()
            - x.xs((*b, lv, c), level=["set", "model", "level", "char"]).sort_index()).to_numpy()


# ---- T1: mean of the eight detectors per level ----------------------------------------
for metric in ("bal_acc", "auc"):
    rows = []
    for (s, m) in F[["set", "model"]].drop_duplicates().itertuples(index=False):
        row = {"set": s, "model": m}
        for lv in (1, 2, 3, 4):
            f = v(s, m, lv, metric); row[f"L{lv}"] = f.mean(); row[f"SE{lv}"] = f.std(ddof=1) * np.sqrt(1 / K + R)
        dr = v(s, m, 4, metric) - v(s, m, 1, metric); row["drop"] = dr.mean(); row["SEdrop"] = dr.std(ddof=1) * np.sqrt(1 / K + R)
        rows.append(row)
    T = pd.DataFrame(rows); tables[f"T1_mean_of_eight_{metric}"] = T
    lines += [f"\nT1  mean of the eight detectors per level ({metric})", T.round(3).to_string(index=False)]

# ---- registered contrasts ----------------------------------------------------------------
def H(name, a, b, what, note=""):
    out = []
    for m in MODELS:
        A = (a, "ridge") if a == "MiniRocket" else (a, m); B = (b, "ridge") if b == "MiniRocket" else (b, m)
        if not (has(*A) and has(*B)):
            continue
        for metric in ("bal_acc", "auc"):
            est, se, p = nb(diff(A, B, what, metric))
            out.append(dict(hyp=name, model=m, metric=metric, contrast=f"{A[0]} - {B[0]}",
                            what="drop L4-L1" if what == "drop" else f"L{what[1]}", est=est, se=se, p=p, note=note))
    return out


rows = []
rows += H("H1 (primary)", TDA, TS, "drop")
rows += H("H2", TDA, TS, ("L", 4))
for o in ("catch22", "MiniRocket"):
    rows += H("H3", TDA, o, "drop") + H("H3", TDA, o, ("L", 4))
rows += H("H5 (primary)", f"{TS}+{TDA}", TS, ("L", 4))
for m in MODELS:          # H6: gain at L4 minus gain at L1
    for metric in ("bal_acc", "auc"):
        g = lambda lv: v(f"{TS}+{TDA}", m, lv, metric) - v(TS, m, lv, metric)
        est, se, p = nb(g(4) - g(1))
        rows.append(dict(hyp="H6", model=m, metric=metric, contrast=f"gain of {TDA} over {TS}", what="gain L4 - gain L1", est=est, se=se, p=p, note=""))
rows += H("H7", f"{TS}+{TDA}", f"{TS}+catch22", ("L", 4))
rows += H("H9 (primary)", "union top-100", "TSFresh top-100", ("L", 4))
rows += H("H10", "union top-100", "TSFresh top-100", "drop")
for ws, tag in (("WS-24", ""), ("WS-48", "'")):
    pri = " (primary)" if tag else " (primary in addendum v4)"
    rows += H(f"H12{tag}{pri}", f"{TS}+{ws}+{TDA}", f"{TS}+{ws}", ("L", 4))
    rows += H(f"H13{tag}", f"{TS}+{TDA}", f"{TS}+{ws}", ("L", 4))
    rows += H(f"H14{tag}", TDA, ws, ("L", 1)) + H(f"H14{tag}", TDA, ws, ("L", 4)) + H(f"H14{tag}", TDA, ws, "drop")
Hy = pd.DataFrame(rows); tables["hypotheses"] = Hy
show = Hy.assign(result=[f"{e:+.3f} ({s:.3f}) p={p:.3f}{star(p)}" for e, s, p in zip(Hy.est, Hy.se, Hy.p)])
lines += ["\nRegistered contrasts (est = a - b; drop difference > 0 = a degrades less)",
          show[["hyp", "model", "metric", "contrast", "what", "result"]].to_string(index=False)]

# ---- per-detector tables (H4, H8, H15, H15'), unadjusted and Holm ------------------------
def per_detector(name, pairs):
    out = []
    for m in MODELS:
        block = []
        for a, b in pairs:
            A = (a, "ridge") if a == "MiniRocket" else (a, m); B = (b, "ridge") if b == "MiniRocket" else (b, m)
            if not (has(*A) and has(*B)):
                continue
            for c in LETTERS:
                est, se, p = nb(ddiff(A, B, c))
                block.append(dict(table=name, model=m, contrast=f"{A[0]} - {B[0]}", char=c, est=est, se=se, p=p))
        if block:
            ph = multipletests([r["p"] for r in block], method="holm")[1]
            for r, q in zip(block, ph):
                r["p_holm"] = q
            out += block
    return out


PDT = pd.DataFrame(
    per_detector("H4", [(TDA, TS), (TDA, "catch22"), (TDA, "MiniRocket")])
    + per_detector("H8", [(f"{TS}+{TDA}", TS), (f"{TS}+catch22", TS)])
    + per_detector("H15", [(f"{TS}+WS-24+{TDA}", f"{TS}+WS-24")])
    + per_detector("H15'", [(f"{TS}+WS-48+{TDA}", f"{TS}+WS-48")]))
tables["per_detector_level4"] = PDT
for (t, m), g in PDT.groupby(["table", "model"], sort=False):
    w = g.assign(r=[f"{e:+.3f} p={p:.3f}{star(p)} holm={q:.3f}{star(q)}" for e, p, q in zip(g.est, g.p, g.p_holm)]).pivot(index="contrast", columns="char", values="r")[LETTERS]
    lines += [f"\n{t}  per detector, level 4, balanced accuracy, {m} (n tests in Holm family = {len(g)})", w.to_string()]

# ---- H11: TDA share of the union top-100 -------------------------------------------------
U = pd.read_csv(run / "units.csv")
sh = U[(U.set == "union top-100")]
if len(sh):
    H11 = sh.groupby("model")[[f"tda_share_{c}" for c in LETTERS]].mean()
    H11.columns = LETTERS; tables["H11_tda_share_union_top100"] = H11.reset_index()
    lines += ["\nH11  share of TDA-90 features in each detector's union top-100 (mean over folds)", H11.round(2).to_string()]

# ---- block ablation (descriptive) ---------------------------------------------------------
# Every base and model for which units exist: addendum v13 runs base TSFresh-771 + WS-24 under
# HGB and LR (the pilot ran TSFresh-771 + WS-48 under HGB).
for ws in ("WS-24", "WS-48"):
    base, full = f"{TS}+{ws}", f"{TS}+{ws}+{TDA}"
    for m in MODELS:
        rows = []
        for b in ["B1", "B2", "B3", "B4", "B5"]:
            for kind, a, r0 in (("add", f"{base}+{b}", base), ("leave out", f"{full}-{b}", full)):
                if not (has(a, m) and has(r0, m)):
                    continue
                row = {"block": b, "kind": kind}
                for lv in (1, 4):
                    e, s_, p = nb(diff((a, m), (r0, m), ("L", lv), "bal_acc")); row[f"mean8 L{lv}"] = f"{e:+.3f} ({s_:.3f}) p={p:.3f}{star(p)}"
                for lv in (1, 4):
                    for c in LETTERS:
                        e, s_, p = nb(ddiff((a, m), (r0, m), c, lv)); row[f"{c} L{lv}"] = f"{e:+.3f} ({s_:.3f}) p={p:.3f}{star(p)}"
                rows.append(row)
        if rows:
            A = pd.DataFrame(rows); tables[f"ablation_{m}_{ws}"] = A
            lines += [f"\nBlock ablation ({m}, balanced accuracy, descriptive): add = base + block - base; leave out = base + TDA-90 - block - (base + TDA-90); base = {base}",
                      A[["block", "kind", "mean8 L1", "mean8 L4", "V L4", "M L4"]].to_string(index=False),
                      "  per detector, level 4:", A[["block", "kind"] + [f"{c} L4" for c in LETTERS]].to_string(index=False),
                      "  per detector, level 1:", A[["block", "kind"] + [f"{c} L1" for c in LETTERS]].to_string(index=False)]

# ---- confirmatory tests C1-C6 (Holm over twelve) ------------------------------------------
rows = []
for m in MODELS:
    spec = [("C1 = H5", (f"{TS}+{TDA}", m), (TS, m), None), ("C2 = H9", ("union top-100", m), ("TSFresh top-100", m), None),
            ("C3 = H12'", (f"{TS}+WS-48+{TDA}", m), (f"{TS}+WS-48", m), None), ("C4 = H13'", (f"{TS}+{TDA}", m), (f"{TS}+WS-48", m), None),
            ("C5 (V)", (f"{TS}+{TDA}", m), (TS, m), "V"), ("C6 (M)", (f"{TS}+{TDA}", m), (TS, m), "M")]
    for name, a, b, c in spec:
        if not (has(*a) and has(*b)):
            continue
        e, s, p = nb(diff(a, b, ("L", 4), "bal_acc") if c is None else ddiff(a, b, c))
        rows.append(dict(test=name, model=m, contrast=f"{a[0]} - {b[0]}" + (f" [{c}]" if c else ""), est=e, se=s, p=p))
if rows:
    C = pd.DataFrame(rows); C["p_holm"] = multipletests(C.p, method="holm")[1]; tables["confirmatory_C1_C6"] = C
    lines += [f"\nConfirmatory tests C1-C6, level 4, balanced accuracy (Holm over {len(C)}; confirmatory only on the dataset that the plan names)",
              C.assign(r=[f"{e:+.3f} ({s:.3f}) p={p:.4f}{star(p)} holm={q:.4f}{star(q)}" for e, s, p, q in zip(C.est, C.se, C.p, C.p_holm)])[["test", "model", "contrast", "r"]].to_string(index=False)]

tdir = run / "tables"; tdir.mkdir(exist_ok=True)
for n, t in tables.items():
    t.to_csv(tdir / f"{n}.csv", index=False)
(run / "stats.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
