"""Independent checks against the saved HW4 results (NumPy required)."""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
import csv
import json
import math
import statistics
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
def rows(p):return list(csv.DictReader(open(p)))
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(a,b)

# Project means, population variances, medians, and each empirical quartile.
raw=rows(ROOT/'judge_v2/scores.csv')
gold={r['example_id']:int(r['gold_bad']) for r in rows(ROOT.parent/'hw2/data/tau_bench_hw2_gold.csv')}
fields={'Overall':'overall_badness','Task':'task_badness','Context':'context_badness',
        'Trajectory':'trajectory_badness','Answer':'answer_badness','Policy':'policy_badness'}
for r in rows(OUT/'project_statistics.csv'):
    data=[t for t in raw if t['system'].startswith(r['system']+'_')]
    v=[(float(t['overall_badness'])-gold[t['example_id']])**2 if r['metric']=='Brier loss' else float(t[fields[r['metric']]]) for t in data]
    close(r['mean'],statistics.mean(v));close(r['variance'],statistics.pvariance(v));close(r['median'],statistics.median(v))
    z=sorted(v)
    for p,k in [(.25,'q1'),(.75,'q3')]:
        h=(len(z)-1)*p;l=math.floor(h);u=math.ceil(h);close(r[k],z[l]+(h-l)*(z[u]-z[l]))

# Group and genre means recomputed with Decimal arithmetic.
logs=list(csv.DictReader(open(ROOT/'data/2-log.tsv'),delimiter='\t'))
for r in rows(OUT/'population_groups.csv'):
    v=[Decimal(t['metric']) for t in logs if t['expertise']==r['group']]
    close(r['arithmetic'],sum(v)/len(v));assert int(r['n'])==len(v)
for r in rows(OUT/'population_genres.csv'):
    for g in ['novice','professional']:
        v=[Decimal(t['metric']) for t in logs if t['genre']==r['genre'] and t['expertise']==g]
        close(r[g+'_mean'],sum(v)/len(v))

models=sorted(json.load(open(ROOT/'data/3-data.json')),key=lambda m:m['model'])
names=[m['model'] for m in models];byid=defaultdict(dict)
for m in models:
    for a in m['answers']:byid[a['id']][m['model']]=a['metrics']
assert len(byid)==249 and 225 not in byid and 315 in byid and all(len(v)==110 for v in byid.values())
saved=defaultdict(dict)
for r in rows(OUT/'per_answer_rankings.csv'):saved[int(r['answer_id'])][r['model']]=r
for q,v in byid.items():
    x=np.array([[int(Decimal(z)*10**8) for z in v[n].values()] for n in names],dtype=np.int64)
    # Vectorized Pareto dominance, independent of the pairwise implementation.
    ge=(x[:,None,:]>=x[None,:,:]).all(axis=2)
    gt=(x[:,None,:]>x[None,:,:]).any(axis=2)
    pareto=(ge&gt).sum(axis=1)
    # Vectorized first-difference leximin comparison.
    y=np.sort(x,axis=1);diff=y[:,None,:]!=y[None,:,:];first=diff.argmax(axis=2)
    lhs=np.take_along_axis(np.broadcast_to(y[:,None,:],(110,110,10)),first[:,:,None],axis=2)[:,:,0]
    rhs=np.take_along_axis(np.broadcast_to(y[None,:,:],(110,110,10)),first[:,:,None],axis=2)[:,:,0]
    leximin=((lhs>rhs)&diff.any(axis=2)).sum(axis=1)
    prod=[math.prod(map(int,z)) for z in x]
    order=sorted(range(110),key=lambda j:(-prod[j],names[j]))
    for pos,j in enumerate(order):assert int(saved[q][names[j]]['geometric_rank'])==pos+1
    for j,n in enumerate(names):
        r=saved[q][n];assert int(r['pareto_wins'])==pareto[j] and int(r['leximin_wins'])==leximin[j]
        close(r['minimum'],min(x[j])/1e8);close(r['arithmetic'],sum(map(int,x[j]))/1e9)

# Check Borda point totals, plus MC4 sink layers and stationary distributions.
for r in rows(OUT/'borda_full.csv'):
    for k in ['leximin','pareto']:
        assert int(r[k])==sum(111-int(saved[q][r['model']][k+'_rank']) for q in byid)
for method in ['arithmetic','geometric','leximin']:
    rank=np.array([[int(saved[q][n][method+'_rank']) for n in names] for q in sorted(byid)])
    better=(rank[:,:,None]>rank[:,None,:]).sum(axis=0)>124.5
    recs=rows(OUT/f'mc4_{method}_full.csv');layers=defaultdict(list)
    for r in recs:layers[int(r['layer'])].append(r)
    remaining=list(range(110))
    for layer,recs in sorted(layers.items()):
        ids=[names.index(r['model']) for r in recs];other=sorted(set(remaining)-set(ids))
        assert not other or not better[np.ix_(ids,other)].any()
        p=better[np.ix_(ids,ids)].astype(float)/len(ids);np.fill_diagonal(p,1-p.sum(axis=1))
        a=p.T-np.eye(len(ids));a[-1,:]=1;b=np.zeros(len(ids));b[-1]=1
        pi=np.linalg.solve(a,b)
        assert np.max(np.abs(pi-np.array([float(r['conditional_stationary']) for r in recs])))<1e-10
        remaining=other
    assert not remaining
print('PASS: project statistics, population means, exact GM ranks, vectorized pairwise wins, Borda totals, MC4 sink layers and independent stationary solves; confirmed corrected ID 315.')
