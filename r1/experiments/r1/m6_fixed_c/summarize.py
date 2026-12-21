"""Pair only single-log models. Use saved v13 tuned scores, with no new tuning."""
import csv, math, statistics
from pathlib import Path
ref=Path(__file__).resolve().parents[3]/'results/r1'
here=ref/'m6_fixed_c/single'
ts='TSFresh-771'
pairs={'H5':(ts+'+TDA-90',ts),'H9':('union top-100','TSFresh top-100'),
       'H12':(ts+'+WS-24+TDA-90',ts+'+WS-24')}
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def stat(v):
    assert len(v)==5
    est=statistics.mean(v)
    se=statistics.stdev(v)*math.sqrt(.45)
    z=abs(est)/math.hypot(est,2*se) if se else 0
    p=(1-z)**2*(1+z/2) if se or not est else float('nan')
    return est,se,p
out=[]
folds=[]
for ds in ['d42sp','d2027sp']:
    main=ref/ds
    scores={(r['set'],int(r['fold']),r['char']):r for r in read(main/'folds.csv') if r['model']=='lr' and r['level']=='4'}
    fixed={}
    for f in range(5):
        fn=f'fixed_{ds}_f{f}.csv'
        old,new=read(here.parent/'base'/fn),read(here/fn)
        assert len(old)==24 and len(new)==24
        for rows,side in [(old,1),(new,0)]:
            for r in rows:
                if r['features']!=pairs[r['hyp']][side]:continue
                assert r['dataset']==ds and int(r['fold'])==f and int(r['convwarn'])==0
                k=(r['features'],f,r['char'])
                assert k not in fixed and k in scores
                fixed[k]=r
    assert len(fixed)==240
    for h,(a,b) in pairs.items():
        for metric in ('bal_acc','auc'):
            def avg(table,s,f):
                vals=[float(table[s,f,c][metric]) for c in 'SVTRMQPC']
                assert all(0<=v<=1 for v in vals)
                return statistics.mean(vals)
            vf=[]; vt=[]
            for f in range(5):
                x,y,u,v=avg(fixed,a,f),avg(fixed,b,f),avg(scores,a,f),avg(scores,b,f)
                vf.append(x-y); vt.append(u-v)
                folds.append(dict(ds=ds,hyp=h,metric=metric,fold=f,fixed_aug=x,fixed_base=y,tuned_aug=u,tuned_base=v))
            delta=[t-c for t,c in zip(vt,vf)]
            values=dict(ds=ds,hyp=h,metric=metric)
            for label,vec in [('fixed',vf),('tuned',vt),('tuned_minus_fixed',delta)]:
                e,se,p=stat(vec)
                values.update({label:e,label+'_se':se,label+'_p':p})
            base=[r for r in read(main/'tables/hypotheses.csv') if r['hyp'].split()[0]==h and r['model']=='lr' and r['metric']==metric]
            assert len(base)==1
            for k in ('est','se','p'):
                assert abs(float(base[0][k])-values['tuned'+('' if k=='est' else '_'+k)])<1e-10
            out.append(values)
for fn,rows in [('paired_folds.csv',folds),('comparison.csv',out)]:
    with (here/fn).open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=rows[0].keys()); writer.writeheader();writer.writerows(rows)
for row in out:
    print(row['ds'],row['hyp'],row['metric'],*(f"{row[k]:.6f}" for k in ['fixed','fixed_p','tuned','tuned_p','tuned_minus_fixed','tuned_minus_fixed_p']))
