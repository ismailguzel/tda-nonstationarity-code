"""Independently reconstruct v13 replication scores from saved outer probabilities.

Run with the stored predictions and labels for the 80 replication tasks.
No fitting or model selection is performed.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from common import Data, LETTERS, NAME

ds = "d726041sp"
run = root/"results"/ds
table = run/"tables"
units = pd.read_csv(run/"units.csv")
keys = ["set","model","fold"]
expected = pd.read_csv(root/"configs/tasks_validation.tsv",sep="\t",names=["ds"]+keys)
assert len(units)==80 and units[keys].equals(expected[keys]) and units.commit.nunique()==1
assert units.filter(like="convwarn_").to_numpy().sum()==0
print("Tasks",len(units),"commit",units.commit.iloc[0],"LR max iterations",units.filter(like="n_iter_").max().max())
assert units[units.model=="lr"].filter(regex="^C_").shape==(40,8)
assert np.isfinite(units[units.model=="lr"].filter(regex="^C_")).all().all()

d=Data(root/"data"/ds/"features")
idx=["part","series_id"]
o=pd.read_parquet(run/"oof.parquet").set_index(idx).sort_index()
assert o.index.is_unique
base=pd.DataFrame({"part":d.part,"series_id":d.series_id,"class":d.cls,"level":d.lev,"fold":d.folds()})
pd.testing.assert_frame_equal(o[["class","level","fold"]],base.set_index(idx).sort_index(),check_dtype=False)
assert o.shape==(36000,131)
p=o.drop(columns=["class","level","fold"])
assert ((p>=0)&(p<=1)).all().all()
truth = {v:o["class"].str.split("+",regex=False).apply(lambda values: name in values).to_numpy() for name,v in NAME.items()}
assert np.array_equal(np.sum(list(truth.values()),axis=0),o.level)
score=pd.read_csv(run/"folds.csv")
assert len(score)==2720 and not score.duplicated(keys+["level","char"]).any()
l4={}
max_ba=max_auc=0.
for (k,lv,c),g in score.groupby(["fold","level","char"]):
    sel=((o.fold==k)&(o.level==lv)).to_numpy()
    actual=truth[c][sel]
    n1,n0=actual.sum(),(~actual).sum()
    assert n1>0 and n0>0 and len(g)==16
    for r in g.itertuples():
        prob=p[f"{r.set}|{r.model}|{c}"].to_numpy()[sel]
        ba=((prob[actual]>.5).mean()+(prob[~actual]<=.5).mean())/2
        auc=(rankdata(prob)[actual].sum()-n1*(n1+1)/2)/(n1*n0)
        max_ba=max(max_ba,abs(ba-r.bal_acc))
        max_auc=max(max_auc,abs(auc-r.auc))
        if lv==4:
            l4[r.set,r.model,k,c]=ba
print("OOF",len(o),"rows, max absolute BA/AUC deviations",max_ba,max_auc)
assert max_ba<1e-12 and max_auc<1e-12

def holm(values):
    a=np.array(values)
    order=np.argsort(a)
    result=np.empty(len(a))
    result[order]=np.minimum(1,np.maximum.accumulate(a[order]*np.arange(len(a),0,-1)))
    return result

ts="TSFresh-771"
both=ts+"+TDA-90"
ws=ts+"+WS-48"
ws24=ts+"+WS-24"
pairs=[("C1",both,ts,LETTERS),("C2","union top-100","TSFresh top-100",LETTERS),
       ("C3",ws+"+TDA-90",ws,LETTERS),("C4",both,ws,LETTERS),
       ("C5",both,ts,"V"),("C6",both,ts,"M"),
       ("H12",ws24+"+TDA-90",ws24,LETTERS),("H13",both,ws24,LETTERS)]
rows=[]
for name,a,b,chars in pairs:
    for model in ["lr","hgb"]:
        diffs=np.array([np.mean([l4[a,model,k,c]-l4[b,model,k,c] for c in chars]) for k in range(5)])
        est=diffs.mean()
        se=np.std(diffs,ddof=1)*np.sqrt(.45)
        assert se>0
        z=abs(est)/np.hypot(est,2*se)
        prob=(1-z)**2*(1+z/2)
        radius=t.ppf(.975,4)*se
        rows.append(dict(test=name,model=model,est=est,se=se,lo=est-radius,hi=est+radius,p=prob,
                         **{f"fold{k}":v for k,v in enumerate(diffs)}))
r=pd.DataFrame(rows)
r["family"]=["primary12"]*12+["secondary4"]*4
r["p_holm"]=np.r_[holm(r.p[:12]),holm(r.p[12:])]
r["p_holm16"]=holm(r.p)
primary=pd.read_csv(table/"confirmatory_C1_C6.csv")
primary["test"]=primary.test.str[:2]
cols=["est","se","p","p_holm"]
def ordered(df,cols):
    return df.set_index(["test","model"]).sort_index()[cols].to_numpy()
np.testing.assert_allclose(ordered(r.iloc[:12],cols),ordered(primary,cols),atol=1e-12,rtol=0)
secondary=pd.read_csv(table/"hypotheses.csv")
secondary=secondary[(secondary.metric=="bal_acc")&secondary.hyp.str.split().str[0].isin(["H12","H13"])].copy()
secondary["test"]=secondary.hyp.str.split().str[0]
np.testing.assert_allclose(ordered(r.iloc[12:],cols[:3]),ordered(secondary,cols[:3]),atol=1e-12,rtol=0)
r.to_csv(table/"replication.csv",index=False)
print(r[["test","model","est","lo","hi","p","p_holm","p_holm16"]].to_string(index=False))
print("PASS all 16 comparisons")
