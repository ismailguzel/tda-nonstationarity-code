"""Check the recorded results, rounded values and correction families without refitting."""
from pathlib import Path as P
import csv, re, hashlib
from statistics import stdev,mean
from math import sqrt
from scipy.stats import t
def read(f): return list(csv.DictReader(P('results',f).open()))
def tab(name):return P('tables/table'+name+'.tex').read_text()
def rows(name):return [[c.strip().rstrip('\\').strip() for c in l.replace('$','').split('&')] for l in tab(name).splitlines() if '&' in l]
def holm(ps):
 out={}; m=0.
 for i,(k,v) in enumerate(sorted(ps.items(),key=lambda z:z[1])):
  m=max(m,min(1,v*(len(ps)-i)));out[k]=m
 return out
R=read('d726041sp/tables/replication.csv')
assert len(R)==16
h16=holm({i:float(v['p']) for i,v in enumerate(R)})
lines=[row for row in rows('_replication') if row[0] in ['C1','C2','C3','C4','C5','C6','H12','H13']]
assert len(lines)==16
for i,v in enumerate(R):
 d=[float(v['fold'+str(j)]) for j in range(5)]
 est=mean(d);se=stdev(d)*sqrt(.45);p=2*t.sf(abs(est/se),4)
 adj=holm({j:float(u['p']) for j,u in enumerate(R) if u['family']==v['family']})[i]
 lo=est-t.ppf(.975,4)*se; hi=2*est-lo
 for k,x in dict(est=est,se=se,p=p,lo=lo,hi=hi,p_holm=adj,p_holm16=h16[i]).items():
  assert abs(x-float(v[k]))<1e-10,(i,k,x,v[k])
 line=lines[i//2+8*(v['model']=='hgb')]
 assert line[0]==v['test']
 assert line[1]!=''
 for x,w in zip([est,lo,hi,p,adj],[line[2],*line[3].strip('[]').split(', '),line[4],line[5]],strict=True):
  assert (x<.001 if w=='<0.001' else abs(x-float(w))<=.500001*10**(-len(w.split('.')[1]))),(x,w)
print('Table 7: all 16 estimates, SEs, intervals, raw p and Holm 12/4/16 match the five stored differences.')
a=[r for r in rows('A1_hypotheses') if re.match('H[0-9]',r[0])]
assert len(a)==42
for ds,metric,start,offset in [('d2027sp','bal_acc',0,3),('d42sp','bal_acc',0,5),('d2027sp','auc',21,3)]:
 for j,model in enumerate(['lr','hgb']):
  e=[w for w in read(ds+'/tables/hypotheses.csv') if w['model']==model and w['metric']==metric]
  assert len(e)==21
  for i,w in enumerate(e):
   r=a[start+i];v=r[offset+j].replace('<0.001','0.0005')
   assert w['hyp'].split()[0]==r[0]
   assert abs(float(v.split()[0])-float(w['est']))<.00050001
   assert abs(float(v.split('(')[1].split(')')[0])-float(w['se']))<.00050001
   assert v.count('*')==int(float(w['p'])<.05)+int(float(w['p'])<.01)
print('B.1: 126 estimates, standard errors and significance codes pass.')
a=[r for r in rows('A8_ablation_full') if re.match(r'B[1-5] (add|out)',r[0])]
assert len(a)==40
for i,row in enumerate(a):
 c=['lr','hgb'][i//10%2]
 src=read(['d2027sp','d42sp'][i//20]+'/tables/ablation_'+c+'_WS-24.csv')[i%10]
 for j,k in enumerate(['mean8 L1','mean8 L4']+[x+' L4' for x in 'SVTRMQPC']):
  assert float(row[j+1].split('^')[0])==float(src[k].split()[0])
  assert row[j+1].count('*')==src[k].count('*')
print('F.1: 400 estimates and significance codes pass.')
c=read('d2027sp/calib/pooled.csv')
for i,row in enumerate([r for r in rows('_calib') if len(r)==10 and r[2].startswith('0.')]):
 model=['hgb','lr'][i//7]
 rule=['R0','R1i','R1s','R2','R3_0.90','R3_0.95','R3_0.99'][i%7]
 rr={r['level']:r for r in c if r['model']==model and r['set']=='TSFresh-771+TDA-90' and r['rule']==rule}
 assert int(rr['1-4']['n'])==34500
 for j,l,k in [(2,'0','any_cause'),(3,'1-4','micro_recall'),(4,'1-4','exact'),(8,'all','brier'),(9,'all','ece')]:
  if row[j]=='---':continue
  assert abs(float(row[j])-float(rr[l][k]))<.00050001
assert i==13
print('Table 11: 14 rules and their reported absolute metrics pass, N=34500 for L1-4.')
m6=read('fixed_c/single/comparison.csv')
assert len(m6)==12

# Figure 5 uses four rows of eight tests per classifier, separate from Table 7.
figure = read('d2027sp/tables/fig5_per_detector_holm32.csv')
assert len(figure) == 64
for model in ('lr', 'hgb'):
    group = [x for x in figure if x['model'] == model]
    assert len({(x['row'], x['char']) for x in group}) == len(group) == 32
    adjusted = holm({i: float(x['p']) for i, x in enumerate(group)})
    assert all(abs(float(x['p_holm32']) - adjusted[i]) < 1e-10 for i, x in enumerate(group))
print('Figure 5: Holm correction checked for both families of 32 tests.')
