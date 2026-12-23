"""
Build the manuscript tables and figures using saved results and main-sample metadata.

Reads  configs/*.json and results/ (fold scores, tables, summaries of the main study).
Writes figures/*.pdf (with a .png preview) and tables/*.tex.

Samples: MAIN = d2027sp (all main tables), REP = d726041sp (independent replication),
DEV = d42sp (sample on which the classical tests, the event-position test and the external
checks were fitted). Every value is read from a result file or recomputed from folds.csv;
recomputed tests are checked against the committed summary tables they reproduce.

    python figures/build.py            # everything
    python figures/build.py tab_levels tab_ws
"""
from __future__ import annotations

import glob
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from summary_checks import corrected_test  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
MAIN, REP, DEV = "d2027sp", "d726041sp", "d42sp"
LETTERS = ["S", "V", "T", "R", "M", "Q", "P", "C"]
NAME = {"stochastic_trend": "S", "volatility": "V", "trend": "T", "trend_shift": "R",
        "mean_shift": "M", "variance_shift": "Q", "point_anomaly": "P", "collective_anomaly": "C"}
CLF = {"lr": "LR", "hgb": "HGB", "ridge": "ridge"}
TS, TDA = "TSFresh-771", "TDA-90"
K = 5


# ------------------------------------------------------------------------ formatting ---
def star(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    return "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else ""


def fs(v: float, signed: bool = True) -> str:
    """Three decimals; a signed value that rounds to zero is written 0.000 without a sign."""
    if signed and round(v, 3) == 0:
        return "0.000"
    s = f"{v:+.3f}" if signed else f"{v:.3f}"
    return s.replace("-", "$-$") if signed else s


def fse(se: float) -> str:
    return r"$<$0.001" if round(se, 3) == 0 else f"{se:.3f}"


def fp(p: float) -> str:
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def cell(t) -> str:
    """(est, se, p) -> '+0.012 (0.003)**'."""
    v, se, p = t
    return f"{fs(v)} ({fse(se)})" + star(p)


def lab(s: str) -> str:
    return s.replace("+", " + ")


def write(name: str, lines: list[str], wide: bool = False) -> None:
    txt = "\n".join(lines) + "\n"
    if wide:
        txt = txt.replace(r"\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}", 1)
        txt = txt.replace(r"\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    (TAB / f"{name}.tex").write_text(txt)
    print(f"  -> tables/{name}.tex")


# ------------------------------------------------------------------------- fold data ---
@lru_cache(None)
def folds(ds: str) -> pd.DataFrame:
    return pd.read_csv(RES / ds / "folds.csv")


@lru_cache(None)
def m8(ds: str, metric: str) -> pd.Series:
    """Mean of the eight detectors per set, model, level and fold (levels 1-4)."""
    D = folds(ds)
    D = D[D.level.between(1, 4)]
    assert (D.groupby(["set", "model", "level", "fold"]).char.nunique() == 8).all()
    return D.groupby(["set", "model", "level", "fold"])[metric].mean()


def vec(ds, s, m, lv, metric="bal_acc", char=None) -> np.ndarray:
    if char is None:
        x = m8(ds, metric).xs((s, m, lv), level=["set", "model", "level"]).sort_index()
    else:
        D = folds(ds)
        x = D[(D.set == s) & (D.model == m) & (D.level == lv) & (D.char == char)].set_index("fold")[metric].sort_index()
    assert list(x.index) == list(range(K)), (ds, s, m, lv, char)
    return x.to_numpy()


def mean_se(ds, s, m, lv, metric="bal_acc"):
    x = vec(ds, s, m, lv, metric)
    return x.mean(), x.std(ddof=1) * np.sqrt(1 / K + 1 / (K - 1))


def test(ds, a, b, what, metric="bal_acc", char=None):
    """a, b = (set, model). what: 'L1'..'L4' (a - b at that level), 'drop' ((L4-L1)a - (L4-L1)b),
    'self drop' (L4 - L1 of a; b ignored)."""
    if what == "self drop":
        d = vec(ds, *a, 4, metric, char) - vec(ds, *a, 1, metric, char)
    elif what == "drop":
        d = (vec(ds, *a, 4, metric, char) - vec(ds, *a, 1, metric, char)) - (vec(ds, *b, 4, metric, char) - vec(ds, *b, 1, metric, char))
    else:
        lv = int(what[1])
        d = vec(ds, *a, lv, metric, char) - vec(ds, *b, lv, metric, char)
    return corrected_test(d, K)


@lru_cache(None)
def hyp_table(ds: str) -> pd.DataFrame:
    return pd.read_csv(RES / ds / "tables" / "hypotheses.csv")


def check(ds, hyp, model, metric, what, t, contrast=None) -> None:
    """Assert that a recomputed test equals the committed one in tables/hypotheses.csv."""
    H = hyp_table(ds)
    r = H[(H.hyp.str.split().str[0] == hyp) & (H.model == model) & (H.metric == metric) & (H.what == what)]
    if contrast is not None:
        r = r[r.contrast == contrast]
    assert len(r) == 1, (ds, hyp, model, metric, what, len(r))
    r = r.iloc[0]
    assert abs(r.est - t[0]) < 1e-12 and abs(r.se - t[1]) < 1e-12 and abs(r.p - t[2]) < 1e-9, (hyp, model, what, r.est, t)


# --------------------------------------------------------- Table: classes per level ---
def tab_levels() -> None:
    cfg = {}
    for f in sorted(glob.glob(str(ROOT / "configs" / "all72*-config.json"))):
        cfg.update(json.loads(Path(f).read_text())["classes"])
    rows = []
    for cls, scens in cfg.items():
        chars = set() if cls == "stationary" else {NAME[p] for p in cls.split("+")}
        rows.append(dict(level=len(chars), n=sum(s["n"] for s in scens), **{c: int(c in chars) for c in LETTERS}))
    D = pd.DataFrame(rows)
    T = D.groupby("level").agg(classes=("n", "size"), series=("n", "sum"))
    for c in LETTERS:
        T[c] = (D[c] * D["n"]).groupby(D.level).sum()
    assert T.classes.tolist() == [1, 8, 22, 26, 13, 2] and T.series.sum() == 36000
    # the composition is the same in every sample (same configs, different seeds)
    for ds in (MAIN, REP, DEV):
        n = folds(ds)
        assert n.fold.nunique() == K
    big = lambda v: f"{v:,}".replace(",", r"\,")
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Classes and series per level, and positive series per detector at each level, in every "
             r"sample. Level = number of causes; 500 series per class. The share of positive series of a detector "
             r"changes from level to level (for instance, at level~4 S is present in 5\,500 of 6\,500 series and "
             r"R and Q in 1\,000 each), so a change of accuracy across levels reflects both the number of "
             r"co-occurring causes and the composition of the level. S stochastic trend, V volatility, "
             r"T linear trend, R trend shift, M mean shift, Q variance shift, P point anomaly, C collective anomaly.}",
             r"\label{tab:levels}",
             r"\begin{tabular}{l rr " + "r" * 8 + "}", r"\toprule",
             r"& & & \multicolumn{8}{c}{Positive series per detector} \\ \cmidrule(l){4-11}",
             r"Level & Classes & Series & " + " & ".join(LETTERS) + r" \\", r"\midrule"]
    for lv, r in T.iterrows():
        lines.append(f"{lv} & {r.classes} & {big(r.series)} & " + " & ".join(big(r[c]) for c in LETTERS) + r" \\")
    tot = T.sum()
    lines += [r"\midrule", f"All & {tot.classes} & {big(tot.series)} & " + " & ".join(big(tot[c]) for c in LETTERS) + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    assert T.loc[4, "S"] == 5500 and T.loc[4, "R"] == 1000 and T.loc[4, "Q"] == 1000 and T.loc[4, "series"] == 6500
    write("table1_levels", lines)


# ------------------------------------------------- Table: feature sets alone (H1-H3) ---
ORDER_ALONE = [(TDA, "lr"), (TS, "lr"), ("catch22", "lr"), (TDA, "hgb"), (TS, "hgb"), ("catch22", "hgb"), ("MiniRocket", "ridge")]


def tab_alone() -> None:
    ds = MAIN
    ses = []
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Mean balanced accuracy of the eight detectors with one cause (L1) and with four (L4), and its "
             r"change (drop, L4 $-$ L1). The last two columns give TDA-90 minus the set of the row under the same "
             r"classifier (for MiniRocket: TDA-90 under LR and under HGB, one line each); a positive $\Delta$drop "
             r"means that TDA-90 loses less. Hypotheses H1--H3 (Table~\ref{tab:hypotheses}). Corrected standard errors "
             r"in parentheses; $^{*}p<0.05$, $^{**}p<0.01$, Nadeau--Bengio test, 5 folds. SESE Levels 2--3 and AUC: "
             r"Fig.~\ref{fig:levels} and Table~\ref{tab:levels-full}.}",
             r"\label{tab:levels-results}",
             r"\begin{tabular}{ll ccc cc}", r"\toprule",
             r"& & & & & \multicolumn{2}{c}{TDA-90 $-$ row} \\ \cmidrule(l){6-7}",
             r"Set & Classifier & L1 & L4 & Drop & $\Delta$drop & $\Delta$L4 \\", r"\midrule"]
    for i, (s, m) in enumerate(ORDER_ALONE):
        l1, se1 = mean_se(ds, s, m, 1); l4, se4 = mean_se(ds, s, m, 4); ses += [se1, se4]
        cells = [s, CLF[m], f"{l1:.3f}", f"{l4:.3f}", cell(test(ds, (s, m), None, "self drop"))]
        if i in (3, 6):
            lines.append(r"\addlinespace")
        if s == TDA:
            lines.append(" & ".join(cells + ["---", "---"]) + r" \\")
        elif s == "MiniRocket":
            for k, tm in enumerate(("lr", "hgb")):
                dd, d4 = test(ds, (TDA, tm), (s, m), "drop"), test(ds, (TDA, tm), (s, m), "L4")
                check(ds, "H3", tm, "bal_acc", "drop L4-L1", dd, "TDA-90 - MiniRocket"); check(ds, "H3", tm, "bal_acc", "L4", d4, "TDA-90 - MiniRocket")
                row = (cells if k == 0 else [""] * 5) + [cell(dd) + f" ({CLF[tm]})", cell(d4) + f" ({CLF[tm]})"]
                lines.append(" & ".join(row) + r" \\")
        else:
            dd, d4 = test(ds, (TDA, m), (s, m), "drop"), test(ds, (TDA, m), (s, m), "L4")
            if s == TS:
                check(ds, "H1", m, "bal_acc", "drop L4-L1", dd); check(ds, "H2", m, "bal_acc", "L4", d4)
            else:
                check(ds, "H3", m, "bal_acc", "drop L4-L1", dd, "TDA-90 - catch22"); check(ds, "H3", m, "bal_acc", "L4", d4, "TDA-90 - catch22")
            lines.append(" & ".join(cells + [cell(dd), cell(d4)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    lines = [l.replace("SESE", f"Corrected standard errors of L1 and L4 are at most {max(ses):.3f}.") for l in lines]
    write("table2_levels", lines, wide=True)


# ------------------------------------------------ Table: adding TDA-90 (H5-H7) -------
def tab_complement() -> None:
    ds = MAIN
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Gain in mean balanced accuracy from adding TDA-90, or catch22 as a control, to TSFresh-771, "
             r"with one cause (L1) and four (L4), and the change of the gain (L4 $-$ L1). Corrected standard errors "
             r"in parentheses; $^{*}p<0.05$, $^{**}p<0.01$, Nadeau--Bengio test, 5 folds. All levels and AUC: "
             r"Fig.~\ref{fig:levels} and Table~\ref{tab:complement-full}.}",
             r"\label{tab:complement}",
             r"\begin{tabular}{ll ccc}", r"\toprule",
             r"Classifier & Added to TSFresh-771 & L1 & L4 & L4 $-$ L1 \\", r"\midrule"]
    for m in ("lr", "hgb"):
        rows = [("TDA-90 (H5, H6)", (f"{TS}+{TDA}", m), (TS, m)), ("catch22", (f"{TS}+catch22", m), (TS, m)),
                (r"TDA-90 $-$ catch22 (H7)", (f"{TS}+{TDA}", m), (f"{TS}+catch22", m))]
        for k, (name, a, b) in enumerate(rows):
            t1, t4, tc = test(ds, a, b, "L1"), test(ds, a, b, "L4"), test(ds, a, b, "drop")
            if k == 0:
                check(ds, "H5", m, "bal_acc", "L4", t4); check(ds, "H6", m, "bal_acc", "gain L4 - gain L1", tc)
            if k == 2:
                check(ds, "H7", m, "bal_acc", "L4", t4)
            last = "" if k == 2 else cell(tc)
            lines.append(" & ".join([CLF[m] if k == 0 else "", name, cell(t1), cell(t4), last]) + r" \\")
        if m == "lr":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("table3_complement", lines)


# --------------------------------------------- Table: equal budget (H9, H10) --------
def tab_budget() -> None:
    ds = MAIN
    order = [(TS, "TSFresh-771 (771)"), (f"{TS}+{TDA}", "TSFresh-771 + TDA-90 (861)"),
             ("TSFresh top-100", "TSFresh top-100"), ("union top-100", "Union top-100")]
    ses = []
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Mean balanced accuracy at an equal budget of 100 features per detector, selected by mutual "
             r"information on the training folds, with the full sets for reference. $\Delta$: union top-100 minus "
             r"TSFresh top-100, corrected standard errors in parentheses; $^{*}p<0.05$, $^{**}p<0.01$, Nadeau--Bengio "
             r"test, 5 folds. SESE All levels and AUC: Table~\ref{tab:budget-full}.}",
             r"\label{tab:budget}",
             r"\begin{tabular}{l cc cc}", r"\toprule",
             r"& \multicolumn{2}{c}{Logistic regression} & \multicolumn{2}{c}{Gradient boosting} \\",
             r"\cmidrule(lr){2-3} \cmidrule(l){4-5}", r"Features & L1 & L4 & L1 & L4 \\", r"\midrule"]
    for s, name in order:
        vals = [mean_se(ds, s, m, l) for m in ("lr", "hgb") for l in (1, 4)]
        ses += [v[1] for v in vals]
        lines.append(" & ".join([name] + [f"{v[0]:.3f}" for v in vals]) + r" \\")
    lines.append(r"\midrule")
    a, b = "union top-100", "TSFresh top-100"
    cells = []
    for m in ("lr", "hgb"):
        for l in (1, 4):
            t = test(ds, (a, m), (b, m), f"L{l}")
            if l == 4:
                check(ds, "H9", m, "bal_acc", "L4", t)
            cells.append(cell(t))
    lines.append(" & ".join([r"$\Delta$ (H9)"] + cells) + r" \\")
    dr = {m: test(ds, (a, m), (b, m), "drop") for m in ("lr", "hgb")}
    for m in dr:
        check(ds, "H10", m, "bal_acc", "drop L4-L1", dr[m])
    lines.append(" & ".join([r"$\Delta$ L4 $-$ L1 (H10)", "", cell(dr["lr"]), "", cell(dr["hgb"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    lines = [l.replace("SESE", f"Corrected standard errors of the set means are at most {max(ses):.3f}.") for l in lines]
    write("table4_budget", lines, wide=True)


# ------------------------------------- Table: windowed control, WS-24 and WS-48 ----
def tab_ws() -> None:
    ds = MAIN
    order = ["WS-24", "WS-48", TDA, f"{TS}+WS-24", f"{TS}+WS-48", f"{TS}+{TDA}", f"{TS}+WS-24+{TDA}", f"{TS}+WS-48+{TDA}"]
    ses = []
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Windowed statistical controls: mean balanced accuracy of the eight detectors with one cause (L1) "
             r"and four (L4) for WS-24 (level dispersion on the nine TDA-90 windows) and WS-48 (WS-24 plus dispersion of "
             r"first differences and AR residuals on the same windows), alone and combined, with TDA-90 and "
             r"TSFresh-771 + TDA-90 for reference. $\Delta$: differences between sets, corrected standard errors in "
             r"parentheses; $^{*}p<0.05$, $^{**}p<0.01$, Nadeau--Bengio test, 5 folds. SESE All levels and AUC: "
             r"Table~\ref{tab:ws24-full}.}",
             r"\label{tab:ws24}", r"\begin{tabular}{l cc cc}", r"\toprule",
             r"& \multicolumn{2}{c}{Logistic regression} & \multicolumn{2}{c}{Gradient boosting} \\",
             r"\cmidrule(lr){2-3} \cmidrule(l){4-5}", r"Features & L1 & L4 & L1 & L4 \\", r"\midrule"]
    for s in order:
        vals = [mean_se(ds, s, m, l) for m in ("lr", "hgb") for l in (1, 4)]
        ses += [v[1] for v in vals]
        lines.append(" & ".join([lab(s)] + [f"{v[0]:.3f}" for v in vals]) + r" \\")
    for w, pr in (("WS-24", ""), ("WS-48", "'")):
        lines.append(r"\midrule")
        add = {(m, l): test(ds, (f"{TS}+{w}+{TDA}", m), (f"{TS}+{w}", m), f"L{l}") for m in ("lr", "hgb") for l in (1, 4)}
        rep = {m: test(ds, (f"{TS}+{TDA}", m), (f"{TS}+{w}", m), "L4") for m in ("lr", "hgb")}
        alone = {(m, l): test(ds, (TDA, m), (w, m), f"L{l}") for m in ("lr", "hgb") for l in (1, 4)}
        for m in ("lr", "hgb"):
            check(ds, f"H12{pr}", m, "bal_acc", "L4", add[(m, 4)]); check(ds, f"H13{pr}", m, "bal_acc", "L4", rep[m])
            check(ds, f"H14{pr}", m, "bal_acc", "L1", alone[(m, 1)]); check(ds, f"H14{pr}", m, "bal_acc", "L4", alone[(m, 4)])
        hp = "$'$" if pr else ""
        lines.append(rf"$\Delta$ adding TDA-90 to TSFresh-771 + {w} (H12{hp}) & " + " & ".join(cell(add[(m, l)]) for m in ("lr", "hgb") for l in (1, 4)) + r" \\")
        lines.append(rf"$\Delta$ TSFresh-771 + TDA-90 $-$ TSFresh-771 + {w} (H13{hp}) & & " + cell(rep["lr"]) + " & & " + cell(rep["hgb"]) + r" \\")
        lines.append(rf"$\Delta$ TDA-90 $-$ {w} (H14{hp}) & " + " & ".join(cell(alone[(m, l)]) for m in ("lr", "hgb") for l in (1, 4)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    lines = [l.replace("SESE", f"Corrected standard errors of the means are at most {max(ses):.3f}.") for l in lines]
    write("table_ws24", lines, wide=True)


# ------------------------------------------- Table: independent replication ---------
def tab_replication() -> None:
    R = pd.read_csv(RES / REP / "tables" / "replication.csv").set_index(["test", "model"])
    C = pd.read_csv(RES / MAIN / "tables" / "confirmatory_C1_C6.csv")
    C["key"] = C.test.str.split().str[0]
    C = C.set_index(["key", "model"])
    rows = [("C1", r"TSFresh-771 + TDA-90 $-$ TSFresh-771", (f"{TS}+{TDA}", TS, None)),
            ("C2", r"Union top-100 $-$ TSFresh top-100", ("union top-100", "TSFresh top-100", None)),
            ("C3", r"TSFresh-771 + WS-48 + TDA-90 $-$ TSFresh-771 + WS-48", (f"{TS}+WS-48+{TDA}", f"{TS}+WS-48", None)),
            ("C4", r"TSFresh-771 + TDA-90 $-$ TSFresh-771 + WS-48", (f"{TS}+{TDA}", f"{TS}+WS-48", None)),
            ("C5", r"as C1, volatility detector", (f"{TS}+{TDA}", TS, "V")),
            ("C6", r"as C1, mean-shift detector", (f"{TS}+{TDA}", TS, "M")),
            ("H12", r"TSFresh-771 + WS-24 + TDA-90 $-$ TSFresh-771 + WS-24", (f"{TS}+WS-24+{TDA}", f"{TS}+WS-24", None)),
            ("H13", r"TSFresh-771 + TDA-90 $-$ TSFresh-771 + WS-24", (f"{TS}+{TDA}", f"{TS}+WS-24", None))]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Independent replication of the core contrasts on a newly generated sample, with the protocol "
             r"fixed before the sample was generated (Section~\ref{sec:inference}). Level~4, balanced accuracy, mean of "
             r"the eight detectors (C1--C4, H12, H13) or one detector (C5, C6). $\Delta$ with its 95\% interval "
             r"($t$ with 4 degrees of freedom, Nadeau--Bengio standard error); $p$: unadjusted and, in parentheses, "
             r"Holm-adjusted over the twelve primary tests (C1--C6 under both classifiers) or over the four "
             r"secondary tests (H12, H13); $^{*}p<0.05$, $^{**}p<0.01$ after adjustment. The last two columns give the same "
             r"differences in the main sample (stars: Holm over twelve for C1--C6, unadjusted for H12 and H13).}",
             r"\label{tab:replication}",
             r"\begin{tabular}{ll cc cc cc}", r"\toprule",
             r"& & \multicolumn{2}{c}{Logistic regression} & \multicolumn{2}{c}{Gradient boosting} & \multicolumn{2}{c}{Main sample, $\Delta$} \\",
             r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(l){7-8}",
             r"Test & Contrast & $\Delta$ [95\% CI] & $p$ (Holm) & $\Delta$ [95\% CI] & $p$ (Holm) & LR & HGB \\", r"\midrule"]
    for k, (key, name, (a, b, ch)) in enumerate(rows):
        if key == "H12":
            lines.append(r"\midrule")
        cells = [key, name]
        for m in ("lr", "hgb"):
            r = R.loc[(key, m)]
            t = test(REP, (a, m), (b, m), "L4", char=ch)
            assert abs(t[0] - r.est) < 1e-12 and abs(t[1] - r.se) < 1e-12 and abs(t[2] - r.p) < 1e-9, (key, m)
            cells += [f"{fs(r.est)} [{fs(r.lo)}, {fs(r.hi)}]", f"{fp(r.p)} ({fp(r.p_holm)})" + star(r.p_holm)]
        for m in ("lr", "hgb"):
            t = test(MAIN, (a, m), (b, m), "L4", char=ch)
            if key.startswith("C"):
                c = C.loc[(key, m)]
                assert abs(c.est - t[0]) < 1e-12 and abs(c.p - t[2]) < 1e-9
                cells.append(fs(t[0]) + star(c.p_holm))
            else:
                cells.append(fs(t[0]) + star(t[2]))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("table_replication", lines, wide=True)


JOBS = {"tab_levels": tab_levels, "tab_alone": tab_alone, "tab_complement": tab_complement, "tab_budget": tab_budget,
        "tab_ws": tab_ws, "tab_replication": tab_replication}



# ------------------------------------------------ Table: block ablation (WS-24 base) --
BLOCKS = {"B1": "Rips H0 amplitude summaries (10)", "B2": "Rips H0 entropy (2)", "B3": "Rips H1 (16)",
          "B4": "windowed sublevel H0 (36)", "B5": "whole-series sublevel H0 (26)"}


def ablation(ds, m, b, kind, lv, char=None):
    base = f"{TS}+WS-24"
    if kind == "add":
        return test(ds, (f"{base}+{b}", m), (base, m), f"L{lv}", char=char)
    return test(ds, (f"{base}+{TDA}-{b}", m), (f"{base}+{TDA}", m), f"L{lv}", char=char)


def check_ablation(ds) -> None:
    """Recomputed block contrasts equal the committed ablation tables (to their 3 printed decimals)."""
    import re
    for m in ("lr", "hgb"):
        A = pd.read_csv(RES / ds / "tables" / f"ablation_{m}_WS-24.csv")
        for _, r in A.iterrows():
            for col in A.columns[2:]:
                what, lv = col.split()
                est = float(re.match(r"\s*([+\-]?\d+\.\d+)", r[col]).group(1))
                t = ablation(ds, m, r.block, r.kind, int(lv[1]), None if what == "mean8" else what)
                assert abs(t[0] - est) <= 0.0005 + 1e-12, (ds, m, r.block, r.kind, col, t[0], est)


def tab_ablation() -> None:
    ds = MAIN
    check_ablation(ds)
    cols = [("L1", None), ("L4", None), ("L4", "V"), ("L4", "M")]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Where the topological gain comes from: block ablation of TDA-90 on the base TSFresh-771 + WS-24. "
             r"Add: base + block minus base. Leave out: base + TDA-90 without the block minus base + TDA-90. Mean "
             r"balanced accuracy of the eight detectors at levels 1 and 4, and the volatility (V) and mean-shift (M) "
             r"detectors at level~4. Corrected standard errors in parentheses; $^{*}p<0.05$, $^{**}p<0.01$, "
             r"Nadeau--Bengio test, 5 folds, unadjusted (descriptive). Every detector and the second sample: "
             r"Table~\ref{tab:ablation-full}.}",
             r"\label{tab:ablation}",
             r"\begin{tabular}{ll cccc cccc}", r"\toprule",
             r"& & \multicolumn{4}{c}{Logistic regression} & \multicolumn{4}{c}{Gradient boosting} \\",
             r"\cmidrule(lr){3-6} \cmidrule(l){7-10}",
             r"Block & & Mean L1 & Mean L4 & V L4 & M L4 & Mean L1 & Mean L4 & V L4 & M L4 \\", r"\midrule"]
    for i, (b, name) in enumerate(BLOCKS.items()):
        for kind in ("add", "leave out"):
            cells = [f"{b} {name}" if kind == "add" else "", "Add" if kind == "add" else "Leave out"]
            for m in ("lr", "hgb"):
                cells += [cell(ablation(ds, m, b, kind, int(lv[1]), ch)) for lv, ch in cols]
            lines.append(" & ".join(cells) + r" \\")
        if i < len(BLOCKS) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("table_ablation", lines, wide=True)


# ------------------------------------------------- Table: set-level diagnosis --------
def tab_setlevel() -> None:
    T = pd.read_csv(RES / MAIN / "tables" / "setlevel.csv")
    T["level"] = T.level.astype(str)
    assert set(T.level) == {"0", "1", "2", "3", "4", "all"}, set(T.level)
    s = f"{TS}+{TDA}"
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Set-level diagnosis with TSFresh-771 + TDA-90 (exploratory). Direct rule: a cause is reported when "
             r"its probability exceeds 0.5. Constrained rule: the most probable of the cause combinations that exist in "
             r"the design (eq.~\ref{eq:decode}). Exact: share of series whose whole set of causes is right; Hamming: "
             r"share of the eight decisions that are right; micro-F1 over the eight labels; at level~0, the stationary "
             r"false-alarm rate (share of stationary series reported with at least one cause). Brier score and expected "
             r"calibration error (ECE, ten bins) of the eight probabilities, which are the same for both rules. "
             r"All: levels 0--5. TSFresh-771 and TDA-90 alone: Table~\ref{tab:setlevel-full}.}",
             r"\label{tab:setlevel}",
             r"\begin{tabular}{ll cc cc cc}", r"\toprule",
             r"& & \multicolumn{2}{c}{Exact} & \multicolumn{2}{c}{Hamming} & \multicolumn{2}{c}{Micro-F1} \\",
             r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(l){7-8}",
             r"Classifier & Level & Direct & Constr. & Direct & Constr. & Direct & Constr. \\", r"\midrule"]
    for m in ("hgb", "lr"):
        G = T[(T.set == s) & (T.model == m)].set_index(["rule", "level"])
        for k, lv in enumerate(["1", "2", "3", "4", "all"]):
            cells = [CLF[m] if k == 0 else "", "All" if lv == "all" else lv]
            for met in ("exact", "hamming", "micro_f1"):
                cells += [f"{G.loc[(r, lv), met]:.3f}" for r in ("direct", "constrained")]
            lines.append(" & ".join(cells) + r" \\")
        fa = [G.loc[(r, "0"), "any_cause"] for r in ("direct", "constrained")]
        assert abs(G.loc[("direct", "all"), "brier"] - G.loc[("constrained", "all"), "brier"]) < 1e-12
        lines.append(" & ".join(["", r"\multicolumn{7}{l}{Stationary false alarm: direct "
                                 + f"{fa[0]:.3f}, constrained {fa[1]:.3f}; Brier {G.loc[('direct', 'all'), 'brier']:.3f}, "
                                 + f"ECE {G.loc[('direct', 'all'), 'ece']:.3f}" + "}"]) + r" \\")
        if m == "hgb":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("table_setlevel", lines, wide=True)


# ------------------------------------------- Table: calibration and thresholds -------
RULES = [("R0", r"$p>0.5$ (as Table~\ref{tab:setlevel})"), ("R1i", "isotonic calibration, $p>0.5$"),
         ("R1s", "Platt calibration, $p>0.5$"), ("R2", "threshold matched to the recall of $p>0.5$"),
         ("R3_0.90", "threshold at 0.90 specificity"), ("R3_0.95", "threshold at 0.95 specificity"),
         ("R3_0.99", "threshold at 0.99 specificity")]


def tab_calib() -> None:
    ds = MAIN
    P = pd.read_csv(RES / ds / "calib" / "pooled.csv"); P["level"] = P.level.astype(str)
    F = pd.read_csv(RES / ds / "calib" / "perfold.csv"); F["level"] = F.level.astype(str)
    assert (P[P.level == "1-4"].n == 34500).all()
    s = f"{TS}+{TDA}"
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Calibration and thresholds fitted on the training folds only (inner out-of-fold probabilities), "
             r"TSFresh-771 + TDA-90, direct rule. Stationary false alarm at level~0; micro-recall and exact match over "
             r"levels 1--4. Specificity thresholds: the quantile of the inner probabilities of the negatives of each "
             r"detector. $\Delta$: difference to $p>0.5$, corrected standard errors in parentheses; $^{*}p<0.05$, "
             r"$^{**}p<0.01$, Nadeau--Bengio test over the five outer folds (descriptive). Brier and ECE over all "
             r"series. Every rule and set: Table~\ref{tab:setlevel-full}.}",
             r"\label{tab:calib}",
             r"\begin{tabular}{ll ccc ccc cc}", r"\toprule",
             r"& & \multicolumn{3}{c}{Value} & \multicolumn{3}{c}{$\Delta$ to $p>0.5$} & & \\",
             r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
             r"Clf. & Rule & False alarm & Recall & Exact & False alarm & Recall & Exact & Brier & ECE \\", r"\midrule"]
    for m in ("hgb", "lr"):
        G = P[(P.set == s) & (P.model == m)].set_index(["rule", "level"])
        H = F[(F.set == s) & (F.model == m)]
        def pf(rule, lv, met):
            x = H[(H.rule == rule) & (H.level == lv)].set_index("fold")[met].sort_index()
            assert list(x.index) == list(range(K)); return x.to_numpy()
        for k, (rule, name) in enumerate(RULES):
            vals = [G.loc[(rule, "0"), "any_cause"], G.loc[(rule, "1-4"), "micro_recall"], G.loc[(rule, "1-4"), "exact"]]
            cells = [CLF[m] if k == 0 else "", name] + [f"{v:.3f}" for v in vals]
            if rule == "R0":
                cells += ["---"] * 3
            else:
                for lv, met in (("0", "any_cause"), ("1-4", "micro_recall"), ("1-4", "exact")):
                    cells.append(cell(corrected_test(pf(rule, lv, met) - pf("R0", lv, met), K)))
            br, ec = G.loc[(rule, "all"), "brier"], G.loc[(rule, "all"), "ece"]
            cells += ["---" if pd.isna(br) else f"{br:.3f}", "---" if pd.isna(ec) else f"{ec:.3f}"]
            lines.append(" & ".join(cells) + r" \\")
        if m == "hgb":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("table_calib", lines, wide=True)


# ------------------------------------------------------ Table: external checks -------
def _parse_stats(path):
    """Parse the sensitivity/specificity/BA lines of xgen and transfer stats.txt by section."""
    import re
    out, sec, cause, setname = {}, None, None, None
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^([A-Z]\d)\s", line)
        if m:
            sec = m.group(1); cause = None; continue
        m = re.match(r"^  ([SVTRMQPC])  positives (\d+), negatives (\d+)", line)
        if m:
            cause = m.group(1); out[(sec, cause, "n")] = (int(m.group(2)), int(m.group(3))); continue
        m = re.match(r"^    (\S+)\s+(?:BA (\S+)\s+)?(?:sensitivity|specificity)", line)
        if m and cause and sec in ("X1", "P1"):
            setname = m.group(1)
            ba = re.search(r"BA (\S+)", line)
            sp = re.search(r"specificity\s+(\d+)/\s*(\d+) = (\S+)", line)
            if ba:
                out[(sec, cause, setname, "BA")] = float(ba.group(1))
            if sp:
                out[(sec, cause, setname, "spec")] = float(sp.group(3))
            continue
        m = re.match(r"^  (\S+\|\S+|test)$", line)
        if m and sec == "V1":
            setname = m.group(1); continue
        m = re.match(r"^    ([VQ]) on (\w+)\s+(sensitivity|specificity)\s+(\d+)/\s*(\d+) = (\S+)", line)
        if m and sec == "V1":
            out[("V1", setname, m.group(1), m.group(2), m.group(3))] = float(m.group(6)); continue
        m = re.match(r"^  (lr|hgb): TSFresh-771 (\S+)\s+TSFresh-771\+TDA-90 (\S+)\s+difference (\S+)", line)
        if m and sec == "V3":
            out[("V3", f"{TS}|{m.group(1)}")] = float(m.group(2)); out[("V3", f"{TS}+{TDA}|{m.group(1)}")] = float(m.group(3)); continue
        m = re.match(r"^  test \(ARCH-LM\): (\S+)", line)
        if m and sec == "V3":
            out[("V3", "test")] = float(m.group(1))
    return out


def tab_xgen() -> None:
    X = _parse_stats(RES / "xgen_d42sp" / "stats.txt")
    T = _parse_stats(RES / "transfer_d42sp" / "stats.txt")
    cols = [f"{TS}+{TDA}|hgb", f"{TS}+{TDA}|lr", f"{TS}|hgb", f"{TS}|lr", "test"]
    full = {"S": "S stochastic trend", "T": "T linear trend", "R": "R trend shift", "M": "M mean shift",
            "Q": "Q variance shift", "P": "P point anomaly", "C": "C collective anomaly"}
    f3 = lambda v: "---" if v is None or np.isnan(v) else f"{v:.3f}"
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Detectors applied without refitting to series from other generators (Section~\ref{sec:res-xgen}). "
             r"(a)~760 GutenTAG series with causes injected in the middle fifth: balanced accuracy, and for volatility, "
             r"which no series contains, the specificity. (b)~800 series with volatility from stochastic volatility (SV) "
             r"or Markov-switching variance (MS), with no-change and variance-break controls: sensitivity or "
             r"specificity of the V detector, and its balanced accuracy. (c)~1\,900 GutenTAG series with events placed "
             r"uniformly in [0.15, 0.85] of the length: balanced accuracy. Test: the classical test of "
             r"Table~\ref{tab:tests-def} for the cause, one fixed specification at the 5\,\% level (ARCH-LM for V); "
             r"no test was applied to the trend shifts of these series, and collective anomalies have no standard test.}",
             r"\label{tab:xgen}",
             r"\begin{tabular}{l r ccccc}", r"\toprule",
             r"& & \multicolumn{2}{c}{TSFresh-771 + TDA-90} & \multicolumn{2}{c}{TSFresh-771} & \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Cause & With/without & HGB & LR & HGB & LR & Test \\", r"\midrule",
             r"\multicolumn{7}{l}{\emph{(a) GutenTAG, middle fifth}} \\"]
    for c in "STRMQPC":
        n = X[("X1", c, "n")]
        lines.append(" & ".join([full[c], f"{n[0]}/{n[1]}"] + [f3(X.get(("X1", c, k, "BA"))) for k in cols]) + r" \\")
    n = X[("X1", "V", "n")]
    lines.append(" & ".join(["V volatility (specificity)", f"{n[0]}/{n[1]}"] + [f3(X.get(("X1", "V", k, "spec"))) for k in cols]) + r" \\")
    lines += [r"\addlinespace", r"\multicolumn{7}{l}{\emph{(b) Volatility-positive transfer, V detector}} \\"]
    for kind, src, label in (("SV", "sensitivity", "Sensitivity, SV"), ("MS", "sensitivity", "Sensitivity, MS"),
                             ("none", "specificity", "Specificity, no change"), ("Q", "specificity", "Specificity, variance break")):
        lines.append(" & ".join([label, "200"] + [f3(T.get(("V1", k, "V", kind, src))) for k in cols]) + r" \\")
    lines.append(" & ".join(["Balanced accuracy", "400/400"] + [f3(T.get(("V3", k))) for k in cols]) + r" \\")
    lines += [r"\addlinespace", r"\multicolumn{7}{l}{\emph{(c) GutenTAG, events in [0.15, 0.85]}} \\"]
    for c in "RMQPC":
        n = T[("P1", c, "n")]
        lines.append(" & ".join([full[c], f"{n[0]}/{n[1]}"] + [f3(T.get(("P1", c, k, "BA"))) for k in cols]) + r" \\")
    n = T[("P1", "V", "n")]
    lines.append(" & ".join(["V volatility (specificity)", f"{n[0]}/{n[1]}"] + [f3(T.get(("P1", "V", k, "spec"))) for k in cols]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    assert X[("X1", "Q", "test", "BA")] == 0.988 and T[("V3", "test")] == 0.703
    write("table_xgen", lines, wide=True)


JOBS.update({"tab_ablation": tab_ablation, "tab_setlevel": tab_setlevel, "tab_calib": tab_calib, "tab_xgen": tab_xgen})


# =================================================================== figures ==========
sys.path.insert(0, str(FIG))
import plotting  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

COLOR = dict(plotting.COLOR)
COLOR.update({TS: plotting.COLOR["TSFresh-771"], f"{TS}+{TDA}": plotting.COLOR["TDA-90"], f"{TS}+catch22": plotting.COLOR["catch22"]})
NAMEM = {"lr": "Logistic regression", "hgb": "Gradient boosting"}


def fig_levels() -> None:
    """Mean balanced accuracy of the eight detectors per level (a, b) and gain over TSFresh-771 from
    adding TDA-90 or the catch22 control (c, d); lines: means over the five folds, points: folds."""
    plotting.style()
    M = m8(MAIN, "bal_acc").reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.2), sharey="row", gridspec_kw={"wspace": 0.55, "hspace": 0.45})
    lv = np.arange(1, 5)
    for k, model in enumerate(("lr", "hgb")):
        ax = axes[0, k]; jit = np.random.default_rng(0)
        for s, m in (("MiniRocket", "ridge"), ("catch22", model), (TS, model), (TDA, model)):
            d = M[(M.set == s) & (M.model == m)]
            focal = s == TDA
            ax.scatter(d.level + jit.uniform(-0.06, 0.06, len(d)), d.bal_acc, s=4, color=COLOR[s], alpha=0.35, lw=0, zorder=2)
            mean = d.groupby("level").bal_acc.mean().reindex(lv)
            ax.plot(lv, mean, color=COLOR[s], lw=2.0 if focal else 1.2, marker="o", ms=3.5 if focal else 2.8,
                    ls="--" if s == "MiniRocket" else "-", zorder=4 if focal else 3)
            ax.text(4.24, mean.iloc[-1], "MiniRocket (ridge)" if s == "MiniRocket" else s, color=COLOR[s], fontsize=7,
                    va="center", fontweight="bold" if focal else "normal")
        ax.set_title(f"{'ab'[k]}  {NAMEM[model]}: mean of the eight detectors", loc="left")
        ax.margins(y=0.05); plotting._separate_end_labels(ax, 0.016)
        ax = axes[1, k]; jit = np.random.default_rng(0)
        ax.axhline(0, color="0.6", lw=0.6, zorder=1)
        for a, lab_ in (("catch22", "+ catch22 (control)"), (TDA, "+ TDA-90")):
            focal = a == TDA
            g = pd.DataFrame([dict(level=l, fold=f, gain=x) for l in lv
                              for f, x in enumerate(vec(MAIN, f"{TS}+{a}", model, l) - vec(MAIN, TS, model, l))])
            ax.scatter(g.level + jit.uniform(-0.06, 0.06, len(g)), g.gain, s=4, color=COLOR[a], alpha=0.35, lw=0, zorder=2)
            mean = g.groupby("level").gain.mean().reindex(lv)
            ax.plot(lv, mean, color=COLOR[a], lw=2.0 if focal else 1.2, marker="o", ms=3.5 if focal else 2.8, zorder=4 if focal else 3)
            ax.text(4.24, mean.iloc[-1], lab_, color=COLOR[a], fontsize=7, va="center", fontweight="bold" if focal else "normal")
        ax.set_title(f"{'cd'[k]}  {NAMEM[model]}: gain over TSFresh-771", loc="left")
        ax.margins(y=0.08)
    for ax in axes.ravel():
        ax.set_xticks(lv); ax.set_xlim(0.8, 4.15)
    for ax in axes[1]:
        ax.set_xlabel("Level (number of combined causes)")
    axes[0, 0].set_ylabel("Balanced accuracy"); axes[1, 0].set_ylabel("Gain in balanced accuracy")
    plotting.save(fig, "fig3_levels_gain")


def per_cause_tests():
    """Level-4 per-detector differences of the four rows of Figure 5, with Holm over the 32 tests of
    each classifier; checked against tables/per_detector_level4.csv (H4, H8, H15)."""
    rows = [("TDA-90 alone\n$-$ TSFresh-771", (TDA,), (TS,), ("H4", "TDA-90 - TSFresh-771")),
            ("TSFresh-771 + TDA-90\n$-$ TSFresh-771", (f"{TS}+{TDA}",), (TS,), ("H8", "TSFresh-771+TDA-90 - TSFresh-771")),
            ("TDA-90 added to\nTSFresh-771 + WS-24", (f"{TS}+WS-24+{TDA}",), (f"{TS}+WS-24",), ("H15", "TSFresh-771+WS-24+TDA-90 - TSFresh-771+WS-24")),
            ("union top-100\n$-$ TSFresh top-100", ("union top-100",), ("TSFresh top-100",), None)]
    P = pd.read_csv(RES / MAIN / "tables" / "per_detector_level4.csv")
    out = []
    for m in ("lr", "hgb"):
        for name, (a,), (b,), ref in rows:
            for c in LETTERS:
                t = test(MAIN, (a, m), (b, m), "L4", char=c)
                if ref:
                    r = P[(P.table == ref[0]) & (P.model == m) & (P.contrast == ref[1]) & (P.char == c)]
                    assert len(r) == 1 and abs(r.est.iloc[0] - t[0]) < 1e-12 and abs(r.p.iloc[0] - t[2]) < 1e-9, (m, name, c)
                out.append(dict(model=m, row=name, char=c, est=t[0], se=t[1], p=t[2]))
    T = pd.DataFrame(out)
    T["p_holm32"] = np.nan
    for m in ("lr", "hgb"):
        i = T.model == m
        assert i.sum() == 32
        T.loc[i, "p_holm32"] = multipletests(T.loc[i, "p"], method="holm")[1]
    return T


def fig_per_cause() -> None:
    plotting.style()
    T = per_cause_tests()
    (RES / MAIN / "tables").mkdir(exist_ok=True)
    T.to_csv(RES / MAIN / "tables" / "fig5_per_detector_holm32.csv", index=False)
    vmax = np.ceil(T.est.abs().max() * 100) / 100
    cmap = plotting.diverging_tda_tsfresh()
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.5), gridspec_kw={"hspace": 0.32})
    for ax, m in zip(axes, ("lr", "hgb")):
        G = T[T.model == m]
        keys = list(dict.fromkeys(G.row))
        Z = np.array([[G[(G.row == k) & (G.char == c)].est.iloc[0] for c in LETTERS] for k in keys])
        im = ax.imshow(Z, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        for i, k in enumerate(keys):
            for j, c in enumerate(LETTERS):
                r = G[(G.row == k) & (G.char == c)].iloc[0]
                mark = "**" if r.p < 0.01 else "*" if r.p < 0.05 else ""
                txt = f"{r.est:+.3f}".replace("-", "\u2212") + mark
                rr, gg, bb, _ = cmap((r.est + vmax) / (2 * vmax))
                dark = 0.2126 * rr + 0.7152 * gg + 0.0722 * bb < 0.5
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color="white" if dark else "0.1",
                        fontweight="bold" if r.p_holm32 < 0.05 else "normal")
        ax.set_yticks(range(len(keys))); ax.set_yticklabels(keys, fontsize=7.5)
        ax.set_xticks(range(8))
        ax.set_xticklabels([f"{c}\n{plotting.FULL[c]}" for c in LETTERS] if m == "hgb" else LETTERS, fontsize=7.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(NAMEM[m])
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("Difference in balanced accuracy, level 4\n(blue: side with topological features ahead; orange: other side ahead)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    plotting.save(fig, "fig5_per_cause")
    for m in ("lr", "hgb"):
        G = T[(T.model == m) & (T.p_holm32 < 0.05)]
        print(f"   {m}: Holm-32 significant:", [(k.replace(chr(10), ' '), c, round(e, 3)) for k, c, e in zip(G.row, G.char, G.est)])


def fig_position() -> None:
    """Event position (detectors fitted on DEV with central events, applied to events at the
    beginning, in the middle and at the end), level 4: mean of eight and mean-shift detector."""
    plotting.style()
    B = pd.read_csv(RES / "position_sp" / "ba.csv")
    B = B[B.level == 4]
    locs = ["beginning", "middle", "end"]
    sets = [(TS, "TSFresh-771"), (TDA, "TDA-90"), (f"{TS}+{TDA}", "TSFresh-771 + TDA-90")]
    col = {TS: COLOR[TS], TDA: COLOR[TDA], f"{TS}+{TDA}": "0.15"}
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.6), sharey="row", gridspec_kw={"wspace": 0.25, "hspace": 0.5})
    M8 = B[B.char.isin(LETTERS)].groupby(["set", "model", "loc"]).ba.mean()
    for k, m in enumerate(("lr", "hgb")):
        for r, what in enumerate(("mean8", "M")):
            ax = axes[r, k]
            for s, name in sets:
                if what == "mean8":
                    y = [M8.loc[(s, m, l)] for l in locs]
                else:
                    y = [B[(B.set == s) & (B.model == m) & (B.char == "M") & (B["loc"] == l)].ba.iloc[0] for l in locs]
                ax.plot(range(3), y, color=col[s], marker="o", ms=3.5, lw=1.6 if s == TDA else 1.2,
                        ls="--" if s == f"{TS}+{TDA}" else "-", label=name)
            ax.set_xticks(range(3)); ax.set_xticklabels(["beginning\n[0.1, 0.3)", "middle\n[0.4, 0.6)", "end\n[0.7, 0.9)"])
            ax.set_title(f"{'abcd'[2 * r + k]}  " + ("Mean of the eight detectors" if what == "mean8" else "Mean-shift detector") + f", {CLF[m]}", loc="left")
            if k == 0:
                ax.set_ylabel("Balanced accuracy, level 4")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.03))
    # the mean of eight recomputed here equals the one printed in position_sp/stats.txt (3 decimals)
    txt = (RES / "position_sp" / "stats.txt").read_text()
    for s in (TS, TDA):
        for m in ("lr", "hgb"):
            v = " ".join(f"{M8.loc[(s, m, l)]:.3f}" for l in locs)
            assert v.split() == _stats_row(txt, m, s, "mean8"), (s, m, v)
    plotting.save(fig, "fig_position")


def _stats_row(txt, model, s, char):
    """Values of one row of block B1 of position_sp/stats.txt."""
    blk = txt.split("B1 ")[1].split("\nB2")[0]
    part = blk.split(f"\n  {model}\n")[1].split("\n  hgb\n")[0] if model == "lr" else blk.split("\n  hgb\n")[1]
    for line in part.splitlines():
        f = line.split()
        if len(f) == 5 and f[0] == s and f[1] == char:
            return f[2:]
    raise KeyError((model, s, char))


def fig1() -> None:
    """Draw Figure 3 from the seed-42 sample saved by experiments/select_example.py
    in figures/data/fig1_data.npz."""
    plotting.style()
    plotting.fig1()


JOBS.update({"fig_levels": fig_levels, "fig_per_cause": fig_per_cause, "fig_position": fig_position, "fig1": fig1})


# =================================================================== appendix =========
FULLN = {"S": "S stochastic trend", "V": "V volatility", "T": "T linear trend", "R": "R trend shift",
         "M": "M mean shift", "Q": "Q variance shift", "P": "P point anomaly", "C": "C collective anomaly"}


def tab_generator() -> None:
    """Generator settings of the main sample: rules (betise 0.6.0, spike-mode point anomalies) and
    the realised 5th-95th percentiles from the series metadata."""
    import betise
    J = lambda v: json.loads(v) if isinstance(v, str) and v[:1] in "[{" else None
    cols = ["series_id", "time", "primary_category", "ar_order", "ar_coefs", "trend_slope", "stochastic_type",
            "volatility_type", "anomaly_indices", "break_indices", "anomaly_magnitudes"]
    M = pd.concat([pd.read_parquet(f, columns=cols).query("time == time.min()")
                   for f in sorted(glob.glob(str(ROOT / "data" / MAIN / "raw" / "all72?.parquet")))])
    assert len(M) == 36000 and betise.__version__ == "0.6.0"
    for c in ("ar_order", "trend_slope"):
        M[c] = pd.to_numeric(M[c].astype(str).replace({"nan": None, "None": None}), errors="coerce")
    q = lambda x, k=2: (lambda a: f"${np.quantile(a, .05):.{k}f}$ to ${np.quantile(a, .95):.{k}f}$")(np.asarray([v for v in x if v == v], float))
    n = lambda x: f"{int(x):,}".replace(",", r"\,")
    ar = M[M.ar_order.notna()]
    arc = [c for v in ar.ar_coefs for c in (J(v) or [])]
    p1 = (ar.ar_order == 1).mean()
    st = M.stochastic_type.dropna().value_counts()
    vt = M.volatility_type.astype(str).str.lower().value_counts()
    lt = M[M.trend_slope.notna()].trend_slope
    pos = {br: [v / 500 for v in M.break_indices.map(lambda x: (J(x) or {}).get(br, [np.nan])[0])] for br in ("mean_shift", "variance_shift", "trend_shift")}
    pa = [v[0] / 500 for v in M.anomaly_indices.map(lambda x: (J(x) or {}).get("point_anomaly")) if isinstance(v, list)]
    ca = [d for d in M.anomaly_indices.map(lambda x: (J(x) or {}).get("collective_anomaly")) if isinstance(d, dict)]
    clen = [e - s for d in ca for s, e in zip(d["starts"], d["ends"])]
    cpos = [s / 500 for d in ca for s in d["starts"]]
    rows = [
        ("Base", r"AR($p$) or ARMA($p,q$), $p,q \in \{1,\dots,5\}$, coefficients drawn from $[-0.9, 0.9]$ and redrawn until the process is stationary (ARMA: also invertible)",
         f"AR coefficients {q(arc)}; $p=1$ in {100 * p1:.0f}\\,\\%"),
        ("S", r"random walk ($\sigma = 1$) or ARI($p$,1), $p$ and coefficients as for the base",
         f"{n(st.get('random_walk', 0))} random walk, {n(st.get('ari', 0))} ARI"),
        ("V", r"GARCH(1,1): $\omega \in [0.3, 0.6]$, $\alpha \in [0.4, 0.6]$, $\beta \in [0.2, 0.5]$, redrawn until $\alpha + \beta < 1$; "
              r"EGARCH(1,1): $\omega \in [0.1, 0.3]$, $\alpha \in [0.2, 0.4]$, $\gamma \in [-0.3, 0.3]$, $\beta \in [0.75, 0.9]$",
         f"{n(vt.get('garch', 0))} GARCH, {n(vt.get('egarch', 0))} EGARCH"),
        ("T", r"slope $|b| \in [0.01, 0.1]$ with random sign, intercept in $[-1, 1]$",
         f"$|b|$ {q(lt.abs(), 3)}; upward {100 * (lt > 0).mean():.0f}\\,\\%"),
        ("R", r"the slope of the linear trend reverses sign at one break", f"break at {q(pos['trend_shift'])} of the length"),
        ("M", r"one break; jump $= u \cdot s \cdot \mathrm{sd}$(segment before the break), $u \in [1.5, 3]$, $s \in [1, 3]$, random sign",
         f"break at {q(pos['mean_shift'])} of the length"),
        ("Q", r"one break; the residual after it is multiplied or divided by $u \cdot s$, $u \in [1.5, 3]$, $s \in [2, 5]$",
         f"break at {q(pos['variance_shift'])} of the length"),
        ("P", r"spike mode: one value set to the series mean $\pm\, u \cdot s \cdot \max_t |x_t - \bar x|$, $u \in [1.1, 1.3]$, $s \in [1, 2]$, sign random",
         f"at {q(pa)} of the length"),
        ("C", r"rectangular offset of length 5--9\,\% of the series, level $\pm\, u \cdot s \cdot$ local sd, $u \in [1, 1.75]$, $s \in [1, 2]$",
         f"length {np.quantile(clen, .05):.0f} to {np.quantile(clen, .95):.0f} points; start at {q(cpos)}"),
    ]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{Generator settings (BeTiSe~0.6.0; series of length 500; point anomalies in BeTiSe's spike mode, "
             r"the other causes at the defaults). Each scenario of each class has its own seed, derived from the sample's "
             r"master seed and the class and scenario names, so that no two classes share a seed. Rule: how each cause is "
             r"drawn. Realised: 5th--95th percentiles across the series of the main sample that have the cause, from the "
             r"series metadata. Positions are fractions of the series length. $u$ and $s$ are independent uniform draws; "
             r"sd is a standard deviation of the series at the stage the overlay is applied.}",
             r"\label{tab:generator}", r"\begin{tabular}{l >{\raggedright\arraybackslash}p{0.52\linewidth} >{\raggedright\arraybackslash}p{0.30\linewidth}}",
             r"\toprule", r"Cause & Rule & Realised \\", r"\midrule"] + [" & ".join(r) + r" \\" for r in rows] + \
            [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA6_generator", lines)


HYPS = [("H1", f"{TDA} $-$ {TS}", "drop L4-L1", "drop"), ("H2", f"{TDA} $-$ {TS}", "L4", "L4"),
        ("H3", f"{TDA} $-$ catch22", "drop L4-L1", "drop", "TDA-90 - catch22"), ("H3", f"{TDA} $-$ catch22", "L4", "L4", "TDA-90 - catch22"),
        ("H3", f"{TDA} $-$ MiniRocket", "drop L4-L1", "drop", "TDA-90 - MiniRocket"), ("H3", f"{TDA} $-$ MiniRocket", "L4", "L4", "TDA-90 - MiniRocket"),
        ("H5", f"{TS} + {TDA} $-$ {TS}", "L4", "L4"), ("H6", "gain of TDA-90, L4 $-$ L1", "gain L4 - gain L1", "drop"),
        ("H7", f"{TS} + {TDA} $-$ {TS} + catch22", "L4", "L4"), ("H9", "union top-100 $-$ TSFresh top-100", "L4", "L4"),
        ("H10", "union top-100 $-$ TSFresh top-100", "drop L4-L1", "drop"),
        ("H12", f"{TS} + WS-24 + {TDA} $-$ {TS} + WS-24", "L4", "L4"), ("H13", f"{TS} + {TDA} $-$ {TS} + WS-24", "L4", "L4"),
        ("H14", f"{TDA} $-$ WS-24", "L1", "L1"), ("H14", f"{TDA} $-$ WS-24", "L4", "L4"), ("H14", f"{TDA} $-$ WS-24", "drop L4-L1", "drop"),
        ("H12'", f"{TS} + WS-48 + {TDA} $-$ {TS} + WS-48", "L4", "L4"), ("H13'", f"{TS} + {TDA} $-$ {TS} + WS-48", "L4", "L4"),
        ("H14'", f"{TDA} $-$ WS-48", "L1", "L1"), ("H14'", f"{TDA} $-$ WS-48", "L4", "L4"), ("H14'", f"{TDA} $-$ WS-48", "drop L4-L1", "drop")]


def tab_hypotheses() -> None:
    """Every registered mean-of-eight hypothesis in the main sample (balanced accuracy and AUC) and in
    the seed-42 sample (balanced accuracy), from tables/hypotheses.csv."""
    def get(ds, h, model, metric, what, contrast=None):
        H = hyp_table(ds)
        r = H[(H.hyp.str.split().str[0] == h) & (H.model == model) & (H.metric == metric) & (H.what == what)]
        if contrast:
            r = r[r.contrast == contrast]
        assert len(r) == 1, (ds, h, model, metric, what, contrast)
        r = r.iloc[0]
        return r.est, r.se, r.p
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Outcome of every registered hypothesis on the mean of the eight detectors. L1, L4: difference at that "
             r"level; drop: difference of the changes from level~1 to level~4 (positive: the first set loses less); "
             r"for H6, the change of the gain. Corrected standard errors in parentheses; $^{*}p<0.05$, $^{**}p<0.01$, "
             r"Nadeau--Bengio test, 5 folds, unadjusted. Main sample: balanced accuracy and AUC; seed-42 sample: "
             r"balanced accuracy. Per-detector hypotheses (H4, H8, H15): Fig.~\ref{fig:per-cause}; H11: "
             r"Section~\ref{sec:res-budget}; C1--C6: Table~\ref{tab:replication}.}",
             r"\label{tab:hypotheses}",
             r"\begin{tabular}{ll l cc cc cc}", r"\toprule",
             r"& & & \multicolumn{2}{c}{Main, balanced accuracy} & \multicolumn{2}{c}{Main, AUC} & \multicolumn{2}{c}{Seed 42, balanced accuracy} \\",
             r"\cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(l){8-9}",
             r"H & Contrast & & LR & HGB & LR & HGB & LR & HGB \\", r"\midrule"]
    for row in HYPS:
        h, name, what, short = row[:4]
        con = row[4] if len(row) > 4 else None
        cells = [h.replace("'", "$'$"), name, short]
        for ds, metric in ((MAIN, "bal_acc"), (MAIN, "auc"), (DEV, "bal_acc")):
            for m in ("lr", "hgb"):
                cells.append(cell(get(ds, h, m, metric, what, con)))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA1_hypotheses", lines, wide=True)


def tab_levels_full() -> None:
    sets = [(TDA, "lr"), (TS, "lr"), ("catch22", "lr"), ("WS-24", "lr"), ("WS-48", "lr"),
            (TDA, "hgb"), (TS, "hgb"), ("catch22", "hgb"), ("WS-24", "hgb"), ("WS-48", "hgb"), ("MiniRocket", "ridge")]
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Full version of Table~\ref{tab:levels-results}: mean of the eight detectors at each level and its change "
             r"from level~1 to level~4, for every feature set alone, in balanced accuracy and AUC. Corrected standard errors "
             r"in parentheses; $^{*}p<0.05$, $^{**}p<0.01$ for the change, Nadeau--Bengio test, 5 folds.}",
             r"\label{tab:levels-full}", r"\begin{tabular}{ll ccccc}", r"\toprule",
             r"Set & Clf. & L1 & L2 & L3 & L4 & L4 $-$ L1 \\", r"\midrule"]
    for metric, title in (("bal_acc", "Balanced accuracy"), ("auc", "ROC AUC")):
        lines.append(r"\multicolumn{7}{l}{\emph{" + title + r"}} \\")
        for s, m in sets:
            vals = [mean_se(MAIN, s, m, l, metric) for l in (1, 2, 3, 4)]
            lines.append(" & ".join([s, CLF[m]] + [f"{v:.3f} ({fse(se)})" for v, se in vals]
                                    + [cell(test(MAIN, (s, m), None, "self drop", metric))]) + r" \\")
        if metric == "bal_acc":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA3_levels_full", lines, wide=True)


def tab_complement_full() -> None:
    rows = [("TSFresh-771 + TDA-90 $-$ TSFresh-771", f"{TS}+{TDA}", TS), ("TSFresh-771 + catch22 $-$ TSFresh-771", f"{TS}+catch22", TS),
            ("Union top-100 $-$ TSFresh top-100", "union top-100", "TSFresh top-100")]
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Gains per detector at level~4 (balanced accuracy and AUC) from adding TDA-90 or catch22 to TSFresh-771, "
             r"and at an equal budget of 100 features. Corrected standard errors in parentheses; $^{*}p<0.05$, $^{**}p<0.01$, "
             r"Nadeau--Bengio test, 5 folds, unadjusted (Holm-adjusted results for balanced accuracy: Fig.~\ref{fig:per-cause}). "
             r"Mean of the eight detectors at every level: Tables~\ref{tab:complement} and \ref{tab:budget}.}",
             r"\label{tab:complement-full}", r"\begin{tabular}{l l " + "c" * 8 + "}", r"\toprule",
             r"Contrast & Clf. & " + " & ".join(LETTERS) + r" \\", r"\midrule"]
    lines_b = list(lines)
    for metric, title in (("bal_acc", "Balanced accuracy"), ("auc", "ROC AUC")):
        lines.append(r"\multicolumn{10}{l}{\emph{" + title + r"}} \\")
        for name, a, b in rows:
            for m in ("lr", "hgb"):
                lines.append(" & ".join([name if m == "lr" else "", CLF[m]] + [cell(test(MAIN, (a, m), (b, m), "L4", metric, c)) for c in LETTERS]) + r" \\")
        if metric == "bal_acc":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA4_complement_full", lines, wide=True)
    # equal budget at every level, mean of eight
    L = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Full version of Table~\ref{tab:budget}: mean of the eight detectors at each level at an equal budget of "
         r"100 features, and the difference union top-100 minus TSFresh top-100. Corrected standard errors in parentheses; "
         r"$^{*}p<0.05$, $^{**}p<0.01$, Nadeau--Bengio test, 5 folds.}",
         r"\label{tab:budget-full}", r"\begin{tabular}{ll ccccc}", r"\toprule",
         r"Features & Clf. & L1 & L2 & L3 & L4 & L4 $-$ L1 \\", r"\midrule"]
    for metric, title in (("bal_acc", "Balanced accuracy"), ("auc", "ROC AUC")):
        L.append(r"\multicolumn{7}{l}{\emph{" + title + r"}} \\")
        for m in ("lr", "hgb"):
            for s in ("TSFresh top-100", "union top-100"):
                vals = [mean_se(MAIN, s, m, l, metric) for l in (1, 2, 3, 4)]
                L.append(" & ".join([s[0].upper() + s[1:], CLF[m]] + [f"{v:.3f} ({fse(se)})" for v, se in vals] + [""]) + r" \\")
            d = [test(MAIN, ("union top-100", m), ("TSFresh top-100", m), f"L{l}", metric) for l in (1, 2, 3, 4)] + \
                [test(MAIN, ("union top-100", m), ("TSFresh top-100", m), "drop", metric)]
            L.append(" & ".join([r"$\Delta$", CLF[m]] + [cell(t) for t in d]) + r" \\")
        if metric == "bal_acc":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA5_budget_full", L, wide=True)


def tab_ws_full() -> None:
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Full version of Table~\ref{tab:ws24}. Mean of the eight detectors at each level, and the gain from adding "
             r"TDA-90 to TSFresh-771 + WS-24 (H12) or to TSFresh-771 + WS-48 (H12$'$) with the change of this gain from level~1 "
             r"to level~4. Corrected standard errors in parentheses; $^{*}p<0.05$, $^{**}p<0.01$, Nadeau--Bengio test, 5 folds. "
             r"Per detector at level~4 (H15, H15$'$): Fig.~\ref{fig:per-cause} and Section~\ref{sec:res-cause}.}",
             r"\label{tab:ws24-full}", r"\begin{tabular}{ll ccccc}", r"\toprule",
             r"Clf. & Features & L1 & L2 & L3 & L4 & L4 $-$ L1 \\", r"\midrule"]
    for metric, title in (("bal_acc", "Balanced accuracy"), ("auc", "ROC AUC")):
        lines.append(r"\multicolumn{7}{l}{\emph{" + title + r"}} \\")
        for m in ("lr", "hgb"):
            for w, hp in (("WS-24", ""), ("WS-48", "$'$")):
                for i, s in enumerate([w, f"{TS}+{w}", f"{TS}+{w}+{TDA}"]):
                    vals = [mean_se(MAIN, s, m, l, metric) for l in (1, 2, 3, 4)]
                    lines.append(" & ".join([CLF[m] if (i == 0 and w == "WS-24") else "", lab(s)] + [f"{v:.3f} ({fse(se)})" for v, se in vals] + [""]) + r" \\")
                a, b = (f"{TS}+{w}+{TDA}", m), (f"{TS}+{w}", m)
                d = [test(MAIN, a, b, f"L{l}", metric) for l in (1, 2, 3, 4)] + [test(MAIN, a, b, "drop", metric)]
                lines.append(" & ".join(["", rf"$\Delta$ H12{hp}"] + [cell(t) for t in d]) + r" \\")
            lines.append(r"\addlinespace")
        if metric == "bal_acc":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA7_ws24_full", lines, wide=True)


def tab_cost() -> None:
    """Extraction: wall time per feature family summed over the six parts of the main sample
    (featurize logs, 32 cores per part); detectors: wall time of the five fold units (16 cores each)."""
    import re
    logs = []
    for f in sorted(glob.glob(str(RES / "timings" / "feat-*.out"))):
        t = Path(f).read_text()
        if t.startswith(f"{MAIN} all72"):
            logs.append(t)
    parts = {re.match(rf"{MAIN} (all72\w)", t).group(1) for t in logs}
    assert parts == {f"all72{c}" for c in "abcdef"} and len(logs) == 6, (parts, len(logs))
    ext = {"TDA-90": 0.0, "TSFresh-771": 0.0, "catch22": 0.0, "WS-48": 0.0}
    key = {"tda90_raw": "TDA-90", "tsfresh_raw": "TSFresh-771", "catch22": "catch22", "ws48": "WS-48"}
    for t in logs:
        for line in t.splitlines():
            m = re.match(r"\s*(tda90_raw|tsfresh_raw|catch22|ws48)\s+\d+\s+\((\d+)s\)", line)
            if m:
                ext[key[m.group(1)]] += float(m.group(2))
    assert all(v > 0 for v in ext.values()), ext
    fhosts = {re.search(r" host (\S+) ", t).group(1).split("-")[0] for t in logs}
    assert fhosts == {"acm"}, fhosts                       # AMD EPYC 7763 nodes (amd22)
    U = pd.read_csv(RES / MAIN / "units.csv")
    U["node"] = U.host.str.split("-").str[0]
    assert set(U.node) <= {"amr", "acm"}, set(U.node)       # amr: AMD EPYC 7H12 (amd20)
    other = U[U.node != "amr"]
    n_other, n_all = len(other), len(U)
    fit = U.groupby(["set", "model"]).seconds.sum() / 60
    order = [(TDA, "lr"), (TDA, "hgb"), (TS, "lr"), (TS, "hgb"), ("catch22", "lr"), ("catch22", "hgb"), ("MiniRocket", "ridge"),
             ("WS-24", "lr"), ("WS-24", "hgb"), ("WS-48", "lr"), ("WS-48", "hgb"),
             (f"{TS}+{TDA}", "lr"), (f"{TS}+{TDA}", "hgb"), (f"{TS}+WS-24+{TDA}", "lr"), (f"{TS}+WS-24+{TDA}", "hgb"),
             (f"{TS}+WS-48+{TDA}", "lr"), (f"{TS}+WS-48+{TDA}", "hgb"), ("union top-100", "lr"), ("union top-100", "hgb")]
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
             r"\caption{Computational cost of the main sample (36\,000 series of length 500) on a university "
             r"high-performance computing cluster. Extraction: wall "
             r"time of feature extraction per feature family, summed over the six generation parts, each part on 32 cores of "
             r"an AMD EPYC 7763 node; WS-24 is a subset of WS-48 and is extracted with it. Detectors: wall time of fitting and "
             r"scoring the eight detectors, summed over the five folds, each fold on 16 cores of an AMD EPYC 7H12 node "
             rf"({n_all - n_other} of the {n_all} fold units; the other {n_other} ran on EPYC 7763 nodes). Logistic regression "
             r"includes the inner search over $C$; the top-100 sets include the mutual-information selection. The combined sets "
             r"reuse the extracted features.}",
             r"\label{tab:cost}", r"\begin{tabular}{l l r r}", r"\toprule",
             r"Feature set & Classifier & Extraction (min) & Detectors (min) \\", r"\midrule"]
    for s, m in order:
        e = f"{ext[s] / 60:.1f}" if (s in ext and m == "lr") else ("" if s != "WS-24" else "")
        if s == "WS-48" and m == "lr":
            e = f"{ext['WS-48'] / 60:.1f}"
        lines.append(" & ".join([lab(s), CLF[m], e, f"{fit[(s, m)]:.1f}" if fit[(s, m)] >= 0.05 else r"$<$0.1"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA2_cost", lines)
    print("    extraction (s):", ext)


TESTN = {"S": "ADF", "V": "ARCH-LM", "T": "slope", "R": "sup-LM", "M": "CS$_M$", "Q": "CS$_Q$", "P": "Grubbs", "C": "---"}


def tab_tests() -> None:
    T = pd.read_csv(RES / "tests_sp" / DEV / "folds_tests.csv")
    F = pd.concat([folds(DEV), T])
    seven = list("SVTRMQP")
    cols = [("Statistical tests", "5% level", "Tests"), (TDA, "hgb", "TDA-90"), (TS, "hgb", "TSFresh-771"),
            (f"{TS}+{TDA}", "hgb", r"\shortstack{TSFresh-771\\+ TDA-90}")]

    def c1(s, m, ch, lv, metric="bal_acc"):
        d = F[(F.set == s) & (F.model == m) & (F.char == ch) & (F.level == lv)][metric]
        assert len(d) in (0, K)
        return f"{d.mean():.3f}" if len(d) else "---"

    def mean7(s, m, lv, metric):
        d = F[(F.set == s) & (F.model == m) & (F.level == lv) & F.char.isin(seven)]
        g = d.groupby("fold")[metric]
        assert (g.size() == 7).all()
        return f"{g.mean().mean():.3f}"
    stx = (RES / "tests_sp" / DEV / "stats.txt").read_text()
    import re
    none = float(re.search(r"flagged by none of the seven tests (\S+)", stx).group(1))
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Exploratory. Classical tests (one fixed specification per cause, 5\,\% level) and learned detectors "
             r"(gradient boosting) on the seed-42 sample: balanced accuracy with one cause (L1) and with four (L4), mean over "
             r"five folds. Last rows: mean of the seven causes with a test, in balanced accuracy and in AUC (tests ranked by "
             rf"their statistic). Stationary series flagged by none of the seven tests: {none:.3f}. Tests: "
             r"Section~\ref{sec:protocol-tests} and Table~\ref{tab:tests-def}.}",
             r"\label{tab:tests}", r"\begin{tabular}{l l cc cc cc cc}", r"\toprule",
             r"& & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c[2]}}}" for c in cols) + r" \\",
             r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(l){9-10}",
             r"Cause & Test & " + " & ".join(["L1 & L4"] * len(cols)) + r" \\", r"\midrule"]
    for ch in LETTERS:
        lines.append(" & ".join([FULLN[ch], TESTN[ch]] + [c1(s, m, ch, lv) for s, m, _ in cols for lv in (1, 4)]) + r" \\")
    lines.append(r"\midrule")
    for metric, lb in (("bal_acc", "Mean of seven, balanced accuracy"), ("auc", "Mean of seven, AUC")):
        lines.append(rf"\multicolumn{{2}}{{l}}{{{lb}}} & " + " & ".join(mean7(s, m, lv, metric) for s, m, _ in cols for lv in (1, 4)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("table6_tests", lines, wide=True)


def tab_tests_cross() -> None:
    D = pd.read_parquet(RES / "tests_sp" / DEV / "decisions.parquet")
    rows = [("stationary", "Stationary", None), ("stochastic_trend", "S stochastic trend", "S"), ("volatility", "V volatility", "V"),
            ("trend", "T linear trend", "T"), ("trend_shift", "R trend shift", "R"), ("mean_shift", "M mean shift", "M"),
            ("variance_shift", "Q variance shift", "Q"), ("point_anomaly", "P point anomaly", "P"),
            ("collective_anomaly", "C collective anomaly", None)]
    tests = [("S", "ADF"), ("V", "ARCH-LM"), ("T", "slope"), ("R", "sup-LM"), ("M", "CS$_M$"), ("Q", "CS$_Q$"), ("P", "Grubbs")]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Exploratory. Proportion of the 500 series in each single-cause class and in the stationary class of the "
             r"seed-42 sample flagged by each classical test at the 5\,\% level. Diagonal cells (bold): the power of a test "
             r"against its own cause; other cells: its response to causes it does not target. For ADF, a series is flagged "
             r"when the unit-root null is not rejected, so its stationary-row value is not a size. Trend-shift series contain "
             r"a linear trend by construction.}",
             r"\label{tab:tests-cross}", r"\begin{tabular}{l ccccccc}", r"\toprule",
             r"& \multicolumn{7}{c}{Test (cause it targets)} \\ \cmidrule(l){2-8}",
             r"Class & " + " & ".join(rf"\shortstack{{{lb}\\({k})}}" for k, lb in tests) + r" \\", r"\midrule"]
    for cls, lb, own in rows:
        d = D[D.primary_category == cls]
        assert len(d) == 500, (cls, len(d))
        cells = [lb]
        for k, _ in tests:
            v = f"{d[f'{k}_dec'].astype(float).mean():.2f}"
            cells.append(rf"\textbf{{{v}}}" if k == own else v)
        lines.append(" & ".join(cells) + r" \\")
        if cls == "stationary":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("table7_tests_cross", lines, wide=True)


def tab_ablation_full() -> None:
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\caption{Full version of Table~\ref{tab:ablation}: block ablation on TSFresh-771 + WS-24, mean of the eight "
             r"detectors at levels 1 and 4 and every detector at level~4, in both samples. Differences in balanced accuracy; "
             r"$^{*}p<0.05$, $^{**}p<0.01$, Nadeau--Bengio test, 5 folds, unadjusted. A difference of 0.000 without a mark can "
             r"be exactly zero in all five folds (the Q detector at level~1 is often perfect).}",
             r"\label{tab:ablation-full}", r"\begin{tabular}{lll cc " + "c" * 8 + "}", r"\toprule",
             r"Sample & Clf. & Block & Mean L1 & Mean L4 & " + " & ".join(f"{c} L4" for c in LETTERS) + r" \\", r"\midrule"]
    for ds, dsn in ((MAIN, "Main"), (DEV, "Seed 42")):
        check_ablation(ds)
        for m in ("lr", "hgb"):
            for b in BLOCKS:
                for kind in ("add", "leave out"):
                    t = [ablation(ds, m, b, kind, 1), ablation(ds, m, b, kind, 4)] + [ablation(ds, m, b, kind, 4, c) for c in LETTERS]
                    first = (b == "B1" and kind == "add")
                    lines.append(" & ".join([dsn if (first and m == "lr") else "", CLF[m] if first else "",
                                             f"{b} {'add' if kind == 'add' else 'out'}"] + [fs(x[0]) + star(x[2]) for x in t]) + r" \\")
            lines.append(r"\addlinespace")
        if ds == MAIN:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA8_ablation_full", lines, wide=True)


def tab_single_auc() -> None:
    A = pd.read_csv(RES / "interpret_sp" / "single_auc.csv")
    assert set(A.set) == {TDA, TS}
    A["dfa"] = np.maximum(A.auc, 1 - A.auc)
    esc = lambda s: s.replace("_", r"\_").replace('"', "")
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Exploratory. The single most separating feature of TDA-90 and of TSFresh-771 for each detector, by "
             r"direction-free ROC AUC ($\max(\mathrm{AUC}, 1 - \mathrm{AUC})$) among the series of level~4 of the seed-42 "
             r"sample; no model is fitted. The best single feature is not an estimate of a detector's accuracy.}",
             r"\label{tab:single-auc}", r"\begin{tabular}{l l c l c}", r"\toprule",
             r"Detector & Best TDA-90 feature & AUC & Best TSFresh-771 feature & AUC \\", r"\midrule"]
    for c in LETTERS:
        cells = [FULLN[c]]
        for s in (TDA, TS):
            g = A[(A.set == s) & (A.level == 4) & (A.char == c)]
            r = g.loc[g.dfa.idxmax()]
            cells += [r"\texttt{" + esc(r.feature) + "}", f"{r.dfa:.3f}"]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA9_single_auc", lines, wide=True)


def _wilson_line(txt, model_set, level, key):
    """Parse 'k/ n = x' for key (visible|hidden|all|specificity) of one set|model at one level."""
    import re
    blk = txt.split(f"\nlevel {level}:")[1].split("\nlevel ")[0]
    lines = blk.splitlines()
    for i, l in enumerate(lines):
        f = l.split()
        if len(f) > 2 and f[0] == model_set[0] and f[1] == model_set[1]:
            seg = l + " " + lines[i + 1]
            if key == "specificity":
                m = re.search(r"specificity on series without \w: +(\d+)/ *(\d+) = (\S+)", seg)
            else:
                m = re.search(rf"{key} +(\d+)/ *(\d+) = (\S+)", seg)
            return float(m.group(3))
    raise KeyError((model_set, level, key))


def tab_visibility() -> None:
    import re
    P = (RES / "visibility_sp" / f"{MAIN}.txt").read_text()
    C = (RES / "visibility_sp" / f"{MAIN}_C.txt").read_text()
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Exploratory. Visibility of anomalies in the main sample and the sensitivity of the TSFresh-771 + TDA-90 "
             r"detectors under gradient boosting. Point anomalies: visible when the anomaly's first difference (robust "
             r"$z$) is larger than every other; level-dominant when the anomaly is the largest deviation from the median. "
             r"Collective anomalies: $z_C$ = difference between the segment mean and the mean of the two neighbouring windows "
             r"of the same length, divided by a robust noise scale ($1.4826\,$MAD of the first differences$/\sqrt2$). "
             r"Specificity: on the series of the level without the cause.}",
             r"\label{tab:visibility}", r"\begin{tabular}{l cccc}", r"\toprule",
             r"& L1 & L2 & L3 & L4 \\", r"\midrule", r"\multicolumn{5}{l}{\emph{Point anomaly (P)}} \\"]
    ms = (f"{TS}+{TDA}", "hgb")
    vis = [float(re.search(rf"\nlevel {l}: \d+ series with P; visible (\S+); level-dominant (\S+);", P).group(1)) for l in (1, 2, 3, 4)]
    dom = [float(re.search(rf"\nlevel {l}: \d+ series with P; visible (\S+); level-dominant (\S+);", P).group(2)) for l in (1, 2, 3, 4)]
    lines.append(" & ".join(["Share visible"] + [f"{v:.3f}" for v in vis]) + r" \\")
    lines.append(" & ".join(["Share level-dominant"] + [f"{v:.3f}" for v in dom]) + r" \\")
    for key, lb in (("visible", "Sensitivity, visible"), ("hidden", "Sensitivity, not visible"), ("specificity", "Specificity")):
        lines.append(" & ".join([lb] + [f"{_wilson_line(P, ms, l, key):.3f}" for l in (1, 2, 3, 4)]) + r" \\")
    lines += [r"\addlinespace", r"\multicolumn{5}{l}{\emph{Collective anomaly (C)}} \\"]
    med = [float(re.search(rf"\nlevel {l}: \d+ series with C; z_C quantiles 10/25/50/75/90%: \S+ \S+ (\S+)", C).group(1)) for l in (1, 2, 3, 4)]
    lines.append(" & ".join(["Median $z_C$"] + [f"{v:.2f}" for v in med]) + r" \\")
    for key, lb in (("all", "Sensitivity"), (r"z_C in \[0,2\)", r"Sensitivity, $z_C < 2$"), ("specificity", "Specificity")):
        lines.append(" & ".join([lb] + [f"{_wilson_line(C, ms, l, key):.3f}" for l in (1, 2, 3, 4)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA10_visibility", lines)


def tab_setlevel_full() -> None:
    T = pd.read_csv(RES / MAIN / "tables" / "setlevel.csv"); T["level"] = T.level.astype(str)
    P = pd.read_csv(RES / MAIN / "calib" / "pooled.csv"); P["level"] = P.level.astype(str)
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Exploratory. Set-level diagnosis and calibration for every set and classifier of the main sample. "
             r"Upper part: exact match and micro-F1 at level~4, stationary false alarm (level~0), Brier and ECE (all levels), "
             r"direct and constrained rule. Lower part: false alarm, micro-recall (levels 1--4) and exact match (levels 1--4) "
             r"under the calibration and threshold rules of Table~\ref{tab:calib}.}",
             r"\label{tab:setlevel-full}", r"\begin{tabular}{ll cc cc cc cc}", r"\toprule",
             r"& & \multicolumn{2}{c}{Exact L4} & \multicolumn{2}{c}{Micro-F1 L4} & \multicolumn{2}{c}{False alarm} & & \\",
             r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}",
             r"Set & Clf. & Direct & Constr. & Direct & Constr. & Direct & Constr. & Brier & ECE \\", r"\midrule"]
    for s in (TS, TDA, f"{TS}+{TDA}"):
        for m in ("lr", "hgb"):
            G = T[(T.set == s) & (T.model == m)].set_index(["rule", "level"])
            lines.append(" & ".join([lab(s) if m == "lr" else "", CLF[m]]
                                    + [f"{G.loc[(r, '4'), 'exact']:.3f}" for r in ("direct", "constrained")]
                                    + [f"{G.loc[(r, '4'), 'micro_f1']:.3f}" for r in ("direct", "constrained")]
                                    + [f"{G.loc[(r, '0'), 'any_cause']:.3f}" for r in ("direct", "constrained")]
                                    + [f"{G.loc[('direct', 'all'), 'brier']:.3f}", f"{G.loc[('direct', 'all'), 'ece']:.3f}"]) + r" \\")
    lines += [r"\midrule", r"Set & Clf. & \multicolumn{2}{c}{Rule} & \multicolumn{2}{c}{False alarm} & \multicolumn{2}{c}{Recall L1--4} & \multicolumn{2}{c}{Exact L1--4} \\", r"\midrule"]
    for s in (TS, TDA):
        for m in ("lr", "hgb"):
            G = P[(P.set == s) & (P.model == m)].set_index(["rule", "level"])
            for k, (rule, name) in enumerate(RULES):
                nm = name.replace(r" (as Table~\ref{tab:setlevel})", "")
                lines.append(" & ".join([lab(s) if (m == "lr" and k == 0) else "", CLF[m] if k == 0 else "",
                                         rf"\multicolumn{{2}}{{l}}{{{nm}}}",
                                         rf"\multicolumn{{2}}{{c}}{{{G.loc[(rule, '0'), 'any_cause']:.3f}}}",
                                         rf"\multicolumn{{2}}{{c}}{{{G.loc[(rule, '1-4'), 'micro_recall']:.3f}}}",
                                         rf"\multicolumn{{2}}{{c}}{{{G.loc[(rule, '1-4'), 'exact']:.3f}}}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA11_setlevel_full", lines, wide=True)


def tab_position_full() -> None:
    B = pd.read_csv(RES / "position_sp" / "ba.csv"); B = B[B.level == 4]
    locs = ["beginning", "middle", "end"]
    sets = [TS, TDA, f"{TS}+{TDA}"]
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Exploratory. Event position: balanced accuracy at level~4 of detectors fitted on the seed-42 sample "
             r"(events in the middle) and applied unchanged to three versions of a new sample that differ only in where the "
             r"events lie: beginning [0.1, 0.3), middle [0.4, 0.6) or end [0.7, 0.9) of the length. Detectors S, V and T have "
             r"no positional event; their accuracy changes because the negatives contain positional events.}",
             r"\label{tab:position-full}", r"\begin{tabular}{ll " + "ccc " * 3 + "}", r"\toprule",
             r"& & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{lab(s)}}}" for s in sets) + r" \\",
             r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(l){9-11}",
             r"Clf. & Detector & " + " & ".join(["Beg. & Mid. & End"] * 3) + r" \\", r"\midrule"]
    for m in ("lr", "hgb"):
        for k, c in enumerate(LETTERS + ["mean8"]):
            cells = [CLF[m] if k == 0 else "", "Mean of eight" if c == "mean8" else FULLN[c]]
            for s in sets:
                for l in locs:
                    if c == "mean8":
                        v = B[(B.set == s) & (B.model == m) & (B["loc"] == l) & B.char.isin(LETTERS)].ba
                        assert len(v) == 8; v = v.mean()
                    else:
                        v = B[(B.set == s) & (B.model == m) & (B["loc"] == l) & (B.char == c)].ba
                        assert len(v) == 1; v = v.iloc[0]
                    cells.append(f"{v:.3f}")
            lines.append(" & ".join(cells) + r" \\")
        if m == "lr":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA12_position_full", lines, wide=True)


def tab_replication_full() -> None:
    sets = [TS, f"{TS}+{TDA}", "TSFresh top-100", "union top-100", f"{TS}+WS-24", f"{TS}+WS-24+{TDA}", f"{TS}+WS-48", f"{TS}+WS-48+{TDA}"]
    lines = [r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Independent replication sample: mean balanced accuracy of the eight detectors at each level for the "
             r"eight sets of the replication protocol. Corrected standard errors in parentheses, 5 folds. Tests: "
             r"Table~\ref{tab:replication}.}",
             r"\label{tab:replication-full}", r"\begin{tabular}{ll cccc}", r"\toprule",
             r"Set & Clf. & L1 & L2 & L3 & L4 \\", r"\midrule"]
    for m in ("lr", "hgb"):
        for k, s in enumerate(sets):
            vals = [mean_se(REP, s, m, l) for l in (1, 2, 3, 4)]
            lines.append(" & ".join([lab(s) if True else "", CLF[m]] + [f"{v:.3f} ({fse(se)})" for v, se in vals]) + r" \\")
        if m == "lr":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tableA13_replication_full", lines, wide=True)


JOBS.update({"tab_generator": tab_generator, "tab_hypotheses": tab_hypotheses, "tab_levels_full": tab_levels_full,
             "tab_complement_full": tab_complement_full, "tab_ws_full": tab_ws_full, "tab_cost": tab_cost,
             "tab_tests": tab_tests, "tab_tests_cross": tab_tests_cross, "tab_ablation_full": tab_ablation_full,
             "tab_single_auc": tab_single_auc, "tab_visibility": tab_visibility, "tab_setlevel_full": tab_setlevel_full,
             "tab_position_full": tab_position_full, "tab_replication_full": tab_replication_full})

if __name__ == "__main__":
    # The standalone level and budget summaries are optional diagnostics.
    manuscript = [name for name in JOBS if name not in {"tab_alone", "tab_budget"}]
    for name in (sys.argv[1:] or manuscript):
        print(name)
        JOBS[name]()
