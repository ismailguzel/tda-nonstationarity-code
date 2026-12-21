"""
Revision pipeline (addendum v8), step 3: ONE unit = dataset x feature set x model x fold.
The eight detectors of the unit run in parallel. A unit writes, in
results/r1/<dataset>/units/<set>__<model>__f<fold>/:
    oof.parquet   part, series_id, class, level, fold and the eight out-of-fold scores
                  (column "<set>|<model>|<letter>") of the test fold
    folds.csv     set, model, level, char, fold, bal_acc, auc (levels with both classes)
    info.json     host, seconds, commit; per detector the chosen C and inner log-loss (lr),
                  selected features (budget sets); coefficients for lr/lrc1d
    DONE          written last; a unit with DONE is skipped (restartable)

Budget sets ("TSFresh top-100", "union top-100"): for each detector, mutual information
between every feature of the pool TSFresh-771 + TDA-90 and the label, on the training fold
(scikit-learn mutual_info_classif, seed 42), on the representation of the submitted
pipeline (TSFresh imputed, TDA-90 signed-log); the k = 100 highest-ranked features of the
pool, or of TSFresh-771 only. The classifier then gets those columns on their stored scale.

    python src/r1/unit.py --dataset d42 --set TSFresh-771+TDA-90 --model lr --fold 0 [--smoke 10]
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LETTERS, REPO, SEED, Data, fit_detector, fold_impute, signed_log, write_json  # noqa: E402

BUDGET = ("TSFresh top-100", "union top-100")


def score_rows(set_name, model, fold, lev, y, pred, prob, char):
    rows = []
    for k in sorted(set(lev)):
        m = lev == k
        if len(set(y[m])) == 2:
            rows.append(dict(set=set_name, model=model, level=int(k), char=char, fold=fold,
                             bal_acc=balanced_accuracy_score(y[m], pred[m]), auc=roc_auc_score(y[m], prob[m])))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--model", required=True, choices=["lr", "hgb", "lrc1d", "ridge"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--smoke", type=int, default=None, help="test only: series per class")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.out_root) if args.out_root else REPO / "results/r1" / args.dataset / "units"
    out = root / f"{args.set.replace(' ', '_')}__{args.model}__f{args.fold}"
    if (out / "DONE").exists():
        print(f"done already: {out}"); return
    out.mkdir(parents=True, exist_ok=True)
    ncpu = len(os.sched_getaffinity(0))

    D = Data(REPO / "data" / args.dataset / "features")
    fold = D.folds()
    keep = np.arange(len(D.cls))
    if args.smoke:
        rng = np.random.default_rng(SEED)
        keep = np.sort(np.concatenate([rng.choice(np.where(D.cls == c)[0], args.smoke, replace=False)
                                       for c in np.unique(D.cls)]))
    tr = keep[fold[keep] != args.fold]; te = keep[fold[keep] == args.fold]
    Y, lev, cls = D.Y, D.lev, D.cls
    info = {"dataset": args.dataset, "set": args.set, "model": args.model, "fold": args.fold,
            "host": socket.gethostname(), "cpus": ncpu, "n_train": len(tr), "n_test": len(te),
            "commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "detectors": {}}
    results = {}

    if args.model == "ridge":                                    # MiniRocket
        assert args.set == "MiniRocket"
        from aeon.transformations.collection.convolution_based import MiniRocket
        from sklearn.linear_model import RidgeClassifierCV
        from sklearn.preprocessing import StandardScaler
        raw = pd.concat([pd.read_parquet(REPO / "data" / args.dataset / "raw" / f"{p}.parquet",
                                         columns=["series_id", "time", "data"]).assign(part=p) for p in D.parts])
        raw = raw.sort_values(["part", "series_id", "time"])
        R = np.stack([g.to_numpy(float) for _, g in raw.groupby(["part", "series_id"])["data"]]); del raw
        assert len(R) == len(cls)
        sd = R.std(1, keepdims=True)
        R = ((R - R.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1.0))[:, None, :]
        mr = MiniRocket(random_state=SEED, n_jobs=ncpu).fit(R[tr])
        Ztr = mr.transform(R[tr]); sc = StandardScaler(with_mean=False).fit(Ztr)
        Ztr, Zte = sc.transform(Ztr), sc.transform(mr.transform(R[te]))
        for j, c in enumerate(LETTERS):
            rc = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10), class_weight="balanced").fit(Ztr, Y[tr, j])
            results[c] = (rc.predict(Zte), rc.decision_function(Zte), {"alpha": float(rc.alpha_)})
    else:
        if args.set in BUDGET:
            from sklearn.feature_selection import mutual_info_classif
            X, names, fam = D.feature_set("TSFresh-771+TDA-90")
        else:
            X, names, fam = D.feature_set(args.set)
        Xtr, Xte = fold_impute(X[tr], X[te], fam == "tsfresh")
        if args.model == "lrc1d":                                # submitted configuration: TDA-90 stored signed-log
            Xtr[:, fam == "tda"] = signed_log(Xtr[:, fam == "tda"]); Xte[:, fam == "tda"] = signed_log(Xte[:, fam == "tda"])
        cols_of = {c: np.arange(X.shape[1]) for c in LETTERS}
        if args.set in BUDGET:
            P = Xtr.copy(); P[:, fam == "tda"] = signed_log(P[:, fam == "tda"])
            for j, c in enumerate(LETTERS):
                mi = mutual_info_classif(P, Y[tr, j], random_state=SEED, n_jobs=ncpu)
                order = np.argsort(mi)[::-1]
                idx = order[:100] if args.set == "union top-100" else order[fam[order] == "tsfresh"][:100]
                cols_of[c] = idx
                info["detectors"][c] = {"features": [names[i] for i in idx], "mi": [float(mi[i]) for i in idx],
                                        "tda_share": float((fam[idx] == "tda").mean())}
        inner = max(1, ncpu // len(LETTERS)) if args.model == "lr" else 1
        if args.model == "hgb":
            os.environ.setdefault("OMP_NUM_THREADS", str(max(1, ncpu // len(LETTERS))))
        res = Parallel(n_jobs=min(len(LETTERS), ncpu))(
            delayed(fit_detector)(args.model, Xtr[:, cols_of[c]], Y[tr, j], Xte[:, cols_of[c]], cls[tr], inner)
            for j, c in enumerate(LETTERS))
        for c, r in zip(LETTERS, res):
            results[c] = r

    oof = pd.DataFrame({"part": D.part[te], "series_id": D.series_id[te], "class": cls[te], "level": lev[te], "fold": args.fold})
    rows = []
    for j, c in enumerate(LETTERS):
        pred, prob, inf = results[c]
        oof[f"{args.set}|{args.model}|{c}"] = prob
        rows += score_rows(args.set, args.model, args.fold, lev[te], Y[te, j], pred, prob, c)
        info["detectors"].setdefault(c, {}).update(inf)
    oof.to_parquet(out / "oof.parquet", index=False)
    pd.DataFrame(rows).to_csv(out / "folds.csv", index=False)
    info["seconds"] = time.time() - t0
    write_json(out / "info.json", info)
    (out / "DONE").write_text(time.strftime("%F %T") + "\n")
    print(f"{args.dataset} {args.set} {args.model} fold {args.fold}: {len(te)} test series, {info['seconds']:.0f}s -> {out}")


if __name__ == "__main__":
    main()
