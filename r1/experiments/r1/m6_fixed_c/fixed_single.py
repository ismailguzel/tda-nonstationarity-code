"""C=1, single signed-log. Pass base as the last argument for non-TDA controls."""
import warnings
from sklearn.exceptions import ConvergenceWarning
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

root=Path(sys.argv[3]).resolve()
sys.path.insert(0,str(root/"src/r1"))
from common import Data, LETTERS, make_model, signed_log

def fixed(Xtr, y, Xte):
    model = make_model("lr")
    assert model[-1].C == 1.0 and model[0].func is signed_log
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(Xtr,y)
    np.testing.assert_array_equal(model[0].transform(Xte[:10]),np.sign(Xte[:10])*np.log1p(np.abs(Xte[:10])))
    return model.predict(Xte),model.predict_proba(Xte)[:,1],int(model[-1].n_iter_[0])

job=int(sys.argv[1])
assert 0<=job<10
ds=["d42sp","d2027sp"][job//5]
fold=job%5
run=root/"results/r1"/ds
dest=Path(sys.argv[2]).resolve()/f"fixed_{ds}_f{fold}.csv"
if dest.exists():
    sys.exit("Refusing to overwrite completed fold")
D=Data(root/"data"/ds/"features")
f=D.folds()
tr=np.flatnonzero(f!=fold)
te=np.flatnonzero((f==fold)&(D.lev==4))
assert len(tr)==28800 and len(te)==1300
ref=pd.read_csv(run/"units.csv").query("model=='lr' and fold==@fold").set_index("set")
oof=pd.read_parquet(run/"oof.parquet",columns=["part","series_id","fold","class","level"])
base=pd.DataFrame({"part":D.part,"series_id":D.series_id,"fold":f,"class":D.cls,"level":D.lev})
order=["part","series_id"]
pd.testing.assert_frame_equal(oof.sort_values(order).reset_index(drop=True),base.sort_values(order).reset_index(drop=True),check_dtype=False)

ts="TSFresh-771"
pairs=[("H5",ts+"+TDA-90",ts),("H9","union top-100","TSFresh top-100"),
       ("H12",ts+"+WS-24+TDA-90",ts+"+WS-24")]
rows=[]
for hyp,a,b in pairs:
    for s in ((b,) if sys.argv[4:]==["base"] else (a,)):
        X,names,fam=D.feature_set((ts+"+TDA-90" if s==a else ts) if hyp=="H9" else s)
        assert np.isfinite(X).all()
        # Raw input. The LR pipeline applies its one signed-log.
        cols={c:np.arange(len(names)) for c in LETTERS}
        if hyp=="H9":
            info=json.loads((run/"units"/f"{s.replace(' ','_')}__lr__f{fold}"/"info.json").read_text())
            assert (info["dataset"],info["set"],info["model"],info["fold"])==(ds,s,"lr",fold)
            for c in LETTERS:
                selected=info["detectors"][c]["features"]
                assert len(set(selected))==len(selected)==100
                cols[c]=np.array([names.index(v) for v in selected])
                assert abs((fam[cols[c]]=="tda").mean()-ref.at[s,"tda_share_"+c])<1e-12
        scores=Parallel(n_jobs=8)(
            delayed(fixed)(X[np.ix_(tr,cols[c])],D.Y[tr,j],
                                  X[np.ix_(te,cols[c])]) for j,c in enumerate(LETTERS))
        for j,(pred,prob,it) in enumerate(scores):
            y=D.Y[te,j]
            assert np.isfinite(prob).all()
            rows.append(dict(dataset=ds,hyp=hyp,features=s,fold=fold,char=LETTERS[j],
                             bal_acc=balanced_accuracy_score(y,pred),auc=roc_auc_score(y,prob),
                             n_iter=it,convwarn=0))
        print(ds,fold,hyp,s,flush=True)
assert len(rows)==24
pd.DataFrame(rows).to_csv(dest.with_suffix(".tmp"),index=False)
dest.with_suffix(".tmp").rename(dest)
