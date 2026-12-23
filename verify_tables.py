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
print('Table 5: all 16 estimates, SEs, intervals, raw p and Holm 12/4/16 match the five stored differences.')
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
blocks=[r for r in rows('A8_ablation_full') if re.match(r'B[1-5] (add|out)',r[0])]
a = [r for r in blocks if len(r) == 11]
errors = [r for r in blocks if len(r) == 7]
assert len(a) == 40 and len(errors) == 10 and len(blocks) == 50
for i,row in enumerate(a):
 c=['lr','hgb'][i//10%2]
 src=read(['d2027sp','d42sp'][i//20]+'/tables/ablation_'+c+'_WS-24.csv')[i%10]
 label = src['block'] + ' ' + src['kind'].replace('leave out', 'out')
 assert row[0] == label
 if i < 20:
  se_row = errors[i % 10]
  assert se_row[0] == label
  for j,k in enumerate(['mean8 L1', 'V L4', 'M L4']):
   assert float(se_row[1 + (i // 10) * 3 + j]) == float(src[k].split()[1].strip('()'))
 for j,k in enumerate(['mean8 L1','mean8 L4']+[x+' L4' for x in 'SVTRMQPC']):
  assert float(row[j+1].split('^')[0])==float(src[k].split()[0])
  assert row[j+1].count('*')==src[k].count('*')
print('F.1: 400 estimates and significance codes and 60 standard errors pass.')
c=read('d2027sp/calib/pooled.csv')
def check_calibration(table, rules, width):
    data = [row for row in rows(table) if len(row) == width and row[1] in rules]
    assert len(data) == 2 * len(rules), table
    for i, row in enumerate(data):
        model = ('hgb', 'lr')[i // len(rules)]
        assert row[0] == (model.upper() if i % len(rules) == 0 else ''), row
        assert row[1] == list(rules)[i % len(rules)], row
        rule = rules[row[1]]
        values = {r['level']: r for r in c if r['model'] == model
                  and r['set'] == 'TSFresh-771+TDA-90' and r['rule'] == rule}
        assert int(values['1-4']['n']) == 34500
        metrics = [(2, '0', 'any_cause'), (3, '1-4', 'micro_recall'), (4, '1-4', 'exact')]
        if width == 10:
            if rule == 'R2':
                assert row[8:] == ['---', '---']
            else:
                metrics += [(8, 'all', 'brier'), (9, 'all', 'ece')]
        for col, level, key in metrics:
            assert abs(float(row[col]) - float(values[level][key])) < .00050001, (model, rule, key)

check_calibration('_calib', {'Raw, 0.5': 'R0', 'Isotonic, 0.5': 'R1i',
                             'Platt, 0.5': 'R1s', 'Recall matched': 'R2'}, 10)
check_calibration('A11_setlevel_full', {v: 'R3_' + v for v in ('0.90', '0.95', '0.99')}, 8)
print('Tables 9 and G.2(d): absolute metrics match for all 14 rows, N=34500 for L1-4.')
m6=read('fixed_c/single/comparison.csv')
assert len(m6)==12

# Figure 5 uses four rows of eight tests per classifier, separate from Table 5.
figure = read('d2027sp/tables/fig5_per_detector_holm32.csv')
assert len(figure) == 64
for model in ('lr', 'hgb'):
    group = [x for x in figure if x['model'] == model]
    assert len({(x['row'], x['char']) for x in group}) == len(group) == 32
    adjusted = holm({i: float(x['p']) for i, x in enumerate(group)})
    assert all(abs(float(x['p_holm32']) - adjusted[i]) < 1e-10 for i, x in enumerate(group))
print('Figure 5: Holm correction checked for both families of 32 tests.')
