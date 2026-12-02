"""Reproduce HW4 tables/rankings/boxplots. Requires Python 3 and NumPy."""
from pathlib import Path
from collections import defaultdict, Counter
from decimal import Decimal
import csv
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
METRICS = ['P_1','recip_rank','recip_rank_cut_10','P_30','err_cut_10',
           'ndcg','map','Rprec','P_10','recall_30']
BADNESS = ['overall_badness','task_badness','context_badness',
           'trajectory_badness','answer_badness','policy_badness']
LABELS = ['Overall','Task','Context','Trajectory','Answer','Policy','Brier loss']


def esc(s):
    return str(s).replace('_', r'\_').replace('%',r'\%')


def fmt(x):
    if x is None: return '---'
    if x == 0: return '0'
    if 0 < abs(x) < .00005: return f'{x:.2e}'
    return f'{x:.4f}'


def write_csv(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def table(name, headers, rows, spec=None):
    spec=spec or ('l'+'r'*(len(headers)-1))
    lines=[r'\begin{tabular}{'+spec+'}',r'\toprule',
           ' & '.join(headers)+r'\\',r'\midrule']
    lines += [' & '.join(map(str,row))+r'\\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}']
    (OUT/name).write_text('\n'.join(lines))


def geometric(x):
    if any(v == 0 for v in x): return 0.0
    return math.exp(math.fsum(math.log(float(v)) for v in x)/len(x))


def describe(x):
    x=np.array(x,dtype=float); mean=float(np.mean(x)); d=x-mean
    var=float(np.mean(d*d)); q1,q3=np.quantile(x,[.25,.75],method='linear')
    return dict(n=len(x),mean=mean,geomean=geometric(x),median=float(np.median(x)),
                midhinge=float((q1+q3)/2),variance=var,min=float(min(x)),
                max=float(max(x)),range=float(np.ptp(x)),iqr=float(q3-q1),
                skewness=float(np.mean(d**3)/var**1.5) if var else None,
                kurtosis=float(np.mean(d**4)/var**2) if var else None,
                excess_kurtosis=float(np.mean(d**4)/var**2-3) if var else None,
                q1=float(q1),q3=float(q3))


def project(scores_path=None):
    rows=list(csv.DictReader(open(scores_path or (ROOT/'judge_v2/scores.csv' if (ROOT/'judge_v2/scores.csv').exists() else ROOT.parent/'hw2/data/judge_scores.csv'))))
    gold={r['example_id']:int(r['gold_bad']) for r in csv.DictReader(open(ROOT.parent/'hw2/data/tau_bench_hw2_gold.csv'))}
    groups=defaultdict(dict)
    for r in rows:
        s=r['system'].split('_')[0]; eid=r['example_id']
        vals=[float(r[k]) for k in BADNESS]
        assert eid not in groups[s] and all(0<=v<=1 for v in vals)
        groups[s][eid]=vals+[(vals[0]-gold[eid])**2]
    assert len(groups)==4 and all(set(g)==set(gold) for g in groups.values()) and len(gold)==40
    desc=[]; series={}
    for s,g in sorted(groups.items()):
        arr=np.array([g[e] for e in sorted(gold)])
        for j,label in enumerate(LABELS):
            series[s,j]=arr[:,j]
            desc.append(dict(system=s,metric=label,**describe(arr[:,j])))
    write_csv('project_statistics.csv',desc)
    central=[]; rest=[]
    for j,label in enumerate(LABELS):
        for s in sorted(groups):
            r=next(r for r in desc if r['system']==s and r['metric']==label)
            central.append([label if s=='S0' else '',s]+[fmt(r[k]) for k in ['mean','geomean','median','midhinge']])
            rest.append([label if s=='S0' else '',s]+[fmt(r[k]) for k in ['variance','min','max','range','iqr','skewness','kurtosis','excess_kurtosis']])
    table('project_central.tex',['Metric','System','Mean','Geom. mean','Median','Midhinge'],central,'llrrrr')
    table('project_other.tex',['Metric','Sys.','Variance','Min','Max','Range','IQR','Skew.','Kurt.','Excess'],rest,'llrrrrrrrr')
    plots=[]
    for j,label in enumerate(LABELS):
        order=sorted(groups,key=lambda s:(np.median(series[s,j]),s))
        p=[r'\begin{tikzpicture}\begin{axis}[width=.46\textwidth,height=.26\textheight,'
           r'ymin=-.05,ymax=1.08,boxplot/draw direction=y,xtick={1,2,3,4},'
           'xticklabels={'+','.join(order)+'},title={'+label+'},'
           r'title style={font=\small},tick label style={font=\scriptsize},'
           r'ylabel={Value},label style={font=\small},grid=major,grid style={gray!15}]']
        for pos,s in enumerate(order,1):
            a=series[s,j]; q1,med,q3=np.quantile(a,[.25,.5,.75],method='linear'); iqr=q3-q1
            inside=a[(a>=q1-1.5*iqr)&(a<=q3+1.5*iqr)]; outside=a[(a<q1-1.5*iqr)|(a>q3+1.5*iqr)]
            points=' '.join(f'(0,{v:.10g})' for v in sorted(set(outside)))
            p.append(r'\addplot+[boxplot prepared={'
                     f'draw position={pos},lower whisker={min(inside):.10g},lower quartile={q1:.10g},'
                     f'median={med:.10g},upper quartile={q3:.10g},upper whisker={max(inside):.10g}'
                     r'},mark=*,mark size=1.5pt] coordinates {'+points+'};')
        p.append(r'\end{axis}\end{tikzpicture}')
        plots.append('\n'.join(p))
    (OUT/'project_plots1.tex').write_text('\n'.join(plots[:2])+r'\par\medskip'+'\n'+'\n'.join(plots[2:4]))
    (OUT/'project_plots2.tex').write_text('\n'.join(plots[4:6])+r'\par\medskip'+'\n'+plots[6])
    print('Project Brier:',[(r['system'],r['mean']) for r in desc if r['metric']=='Brier loss'])
    # Descriptive hypothesis checks; no new judge calls.
    checks={}
    for s in sorted(groups):
        checks[s]={}
        for y in [0,1]:
            v=[g[0] for eid,g in groups[s].items() if gold[eid]==y]
            checks[s][str(y)]=sum(v)/len(v)
    (OUT/'project_label_means.json').write_text(json.dumps(checks,indent=2))
    return desc


def population():
    rows=list(csv.DictReader(open(ROOT/'data/2-log.tsv'),delimiter='\t'))
    groups=defaultdict(list); cells=defaultdict(list)
    for r in rows:
        v=float(r['metric']); groups[r['expertise']].append(v);cells[r['genre'],r['expertise']].append(v)
    summary=[]
    for g in ['novice','professional']:
        v=groups[g];summary.append(dict(group=g,n=len(v),arithmetic=math.fsum(v)/len(v),geometric=geometric(v)))
    write_csv('population_groups.csv',summary)
    table('population_groups.tex',['Group','$N$','Arithmetic mean','Geometric mean'],
          [[r['group'],r['n'],f"{r['arithmetic']:.6f}",f"{r['geometric']:.6f}"] for r in summary],'lrrr')
    genres=sorted({r['genre'] for r in rows}); detail=[]
    for genre in genres:
        d={'genre':genre}
        for g in ['novice','professional']:
            v=cells[genre,g]; d[g+'_n']=len(v);d[g+'_mean']=math.fsum(v)/len(v)
        detail.append(d)
    write_csv('population_genres.csv',detail)
    table('population_genres.tex',['Genre','Novice mean','Professional mean'],
          [[r['genre'],f"{r['novice_mean']:.6f}",f"{r['professional_mean']:.6f}"] for r in detail],'lrr')
    table('population_counts.tex',['Genre','Novice $N$','Professional $N$'],
          [[r['genre'],r['novice_n'],r['professional_n']] for r in detail],'lrr')
    pooled={g:sum((len(cells[t,'novice'])+len(cells[t,'professional']))/len(rows)*(math.fsum(cells[t,g])/len(cells[t,g])) for t in genres) for g in groups}
    equal={g:sum(math.fsum(cells[t,g])/len(cells[t,g]) for t in genres)/len(genres) for g in groups}
    print('Population',summary,'pooled genre',pooled,'equal genre',equal)
    (OUT/'population_standardized.json').write_text(json.dumps({'pooled':pooled,'equal':equal},indent=2))


def ranks_from_order(order):
    r=np.empty(len(order),dtype=int);r[order]=np.arange(1,len(order)+1);return r


def score_order(v):
    # Models are already in case-sensitive alphabetical order.
    return sorted(range(len(v)),key=lambda i:(-float(v[i]),i))


def scc(adj):
    """Tarjan SCCs; adj is a boolean directed adjacency matrix."""
    n=len(adj); index=0; stack=[]; on=set(); idx={}; low={}; comps=[]
    def visit(v):
        nonlocal index
        idx[v]=low[v]=index;index+=1;stack.append(v);on.add(v)
        for w in np.flatnonzero(adj[v]):
            w=int(w)
            if w not in idx:visit(w);low[v]=min(low[v],low[w])
            elif w in on:low[v]=min(low[v],idx[w])
        if low[v]==idx[v]:
            c=[]
            while True:
                w=stack.pop();on.remove(w);c.append(w)
                if w==v:break
            comps.append(sorted(c))
    for v in range(n):
        if v not in idx:visit(v)
    return comps


def mc4(rankings):
    """Original majority MC4 with recursive sink-SCC removal (no teleportation)."""
    n=rankings.shape[1]
    votes=np.sum(rankings[:,:,None]>rankings[:,None,:],axis=0)
    better=votes>len(rankings)/2 # better[i,j] means j beats i
    assert np.all(np.diag(better)==False)
    assert np.all((better|better.T)|np.eye(n,dtype=bool)) # odd number of full rankings
    remaining=list(range(n)); order=[]; records=[]; layers=[]
    while remaining:
        a=better[np.ix_(remaining,remaining)]
        comps=scc(a); sinks=[]
        for c in comps:
            others=sorted(set(range(len(remaining)))-set(c))
            if not others or not np.any(a[np.ix_(c,others)]):sinks.append(c)
        assert len(sinks)==1 # a tournament has a unique sink SCC
        c=sinks[0]; ids=[remaining[i] for i in c]; k=len(ids)
        p=better[np.ix_(ids,ids)].astype(float)/k
        np.fill_diagonal(p,1-p.sum(axis=1))
        pi=np.ones(k)/k
        for it in range(100000):
            nxt=pi@p
            if np.max(np.abs(nxt-pi))<1e-15:pi=nxt;break
            pi=nxt
        else:raise RuntimeError('MC4 did not converge')
        assert np.max(np.abs(pi@p-pi))<1e-13 and abs(pi.sum()-1)<1e-11
        # Equal to 12 decimal places is the numerical tie convention.
        local=sorted(range(k),key=lambda z:(-round(float(pi[z]),12),ids[z]))
        order.extend(ids[z] for z in local)
        for z in local:records.append({'index':ids[z],'layer':len(layers)+1,'conditional_stationary':float(pi[z])})
        layers.append(k);remaining=[i for i in remaining if i not in ids]
    return order,records,layers


def multi():
    data=sorted(json.load(open(ROOT/'data/3-data.json')),key=lambda m:m['model'])
    names=[m['model'] for m in data];ids=sorted(a['id'] for a in data[0]['answers']);n=len(names);N=len(ids)
    assert n==110 and N==249 and len(set(names))==n
    # Exact integers preserve all eight supplied decimal places for comparisons.
    x=np.empty((N,n,10),dtype=np.int64)
    for j,m in enumerate(data):
        amap={a['id']:a for a in m['answers']};assert sorted(amap)==ids
        for i,q in enumerate(ids):
            assert set(amap[q]['metrics'])==set(METRICS)
            x[i,j]=[int(Decimal(amap[q]['metrics'][k])*10**8) for k in METRICS]
    assert np.all((x>=0)&(x<=10**8))
    v=x/1e8
    amin=v.min(axis=2);amean=v.mean(axis=2)
    gm=np.zeros((N,n));positive=np.all(x>0,axis=2);gm[positive]=np.exp(np.log(v[positive]).mean(axis=1))
    scores={'P1':v[:,:,0].mean(axis=0),'minimum':amin.mean(axis=0),
            'arithmetic':amean.mean(axis=0),'geometric':gm.mean(axis=0)}
    def extremes(name,values,integer=False):
        order=score_order(values)
        rows=[]
        for pos in list(range(5))+list(range(n-5,n)):
            j=order[pos];rows.append([pos+1,r'\texttt{'+names[j]+'}',str(int(values[j])) if integer else f'{values[j]:.8f}'])
        table(name,['Rank','Model','Score'],rows,'rlr')
        return order
    for method,vals in scores.items():extremes('multi_'+method+'.tex',vals)
    ranksets={k:np.empty((N,n),int) for k in ['arithmetic','geometric','leximin','pareto']}
    wins={k:np.empty((N,n),int) for k in ['leximin','pareto']}
    for i,q in enumerate(ids):
        # Arithmetic comparisons use exact integer sums.
        ranksets['arithmetic'][i]=ranks_from_order(score_order(x[i].sum(axis=1)))
        ranksets['geometric'][i]=ranks_from_order(score_order(gm[i]))
        tuples=[tuple(sorted(z)) for z in x[i]]
        for kind in ['leximin','pareto']:
            w=np.zeros(n,int)
            for a in range(n):
                for b in range(a+1,n):
                    if kind=='leximin':
                        if tuples[a]>tuples[b]:w[a]+=1
                        elif tuples[b]>tuples[a]:w[b]+=1
                    else:
                        if np.all(x[i,a]>=x[i,b]) and np.any(x[i,a]>x[i,b]):w[a]+=1
                        elif np.all(x[i,b]>=x[i,a]) and np.any(x[i,b]>x[i,a]):w[b]+=1
            order=score_order(w);wins[kind][i]=w;ranksets[kind][i]=ranks_from_order(order)
            if q in [31,63,67,68,315]:
                rows=[]
                for pos in list(range(5))+list(range(n-5,n)):
                    j=order[pos];rows.append([pos+1,r'\texttt{'+names[j]+'}',w[j],f'{w[j]/(n-1):.6f}'])
                table(f'{kind}_{q}.tex',['Rank','Model','Wins','Win rate'],rows,'rlrr')
    allrows=[]
    for i,q in enumerate(ids):
        for j,name in enumerate(names):
            allrows.append(dict(answer_id=q,model=name,minimum=amin[i,j],arithmetic=amean[i,j],geometric=gm[i,j],
                                leximin_wins=wins['leximin'][i,j],pareto_wins=wins['pareto'][i,j],
                                **{k+'_rank':int(ranksets[k][i,j]) for k in ranksets}))
    write_csv('per_answer_rankings.csv',allrows)
    globalrows=[]
    for j,name in enumerate(names):globalrows.append(dict(model=name,**{k:float(a[j]) for k,a in scores.items()}))
    write_csv('global_metric_aggregates.csv',globalrows)
    bordas={}
    for method in ['leximin','pareto']:
        bc=(n-ranksets[method]+1).sum(axis=0)
        assert bc.sum()==N*n*(n+1)//2
        extremes('borda_'+method+'.tex',bc,True);bordas[method]=bc
    write_csv('borda_full.csv',[dict(model=name,**{k:int(v[j]) for k,v in bordas.items()}) for j,name in enumerate(names)])
    diagnostics={}
    for method in ['arithmetic','geometric','leximin']:
        order,recs,layers=mc4(ranksets[method]);diagnostics[method]={'layer_sizes':layers}
        rows=[]
        for pos in list(range(5))+list(range(n-5,n)):
            j=order[pos];r=next(r for r in recs if r['index']==j)
            mass=r['conditional_stationary']
            rows.append([pos+1,r'\texttt{'+names[j]+'}',r['layer'],f'{mass:.3e}' if mass<1e-6 else f'{mass:.8f}'])
        table('mc4_'+method+'.tex',['Rank','Model','Layer','Within-layer mass'],rows,'rlrr')
        write_csv('mc4_'+method+'_full.csv',[dict(rank=p+1,model=names[r['index']],layer=r['layer'],conditional_stationary=r['conditional_stationary']) for p,r in enumerate(recs)])
    diagnostics['zero_geometric_fraction']=float((gm==0).mean());diagnostics['answer_ids']=ids
    (OUT/'multitask_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    print('MC4 layers:',{k:v for k,v in diagnostics.items() if k not in ['answer_ids']})
    print('P1 extremes:',[(names[j],scores['P1'][j]) for j in score_order(scores['P1'])[:5]])
    return diagnostics


def self_checks():
    assert geometric([0,.5,1])==0
    assert math.isclose(geometric([.25,1]),.5)
    d=describe([0,1]);assert d['variance']==.25 and d['median']==.5
    # Unanimous rankings must produce the entire same order, not just the winner.
    ranks=np.tile(np.arange(1,5),(3,1));order,_,layers=mc4(ranks)
    assert order==list(range(4)) and layers==[1,1,1,1]
    # A majority cycle has one 3-node SCC and equal stationary probabilities.
    ranks=np.array([[1,2,3],[3,1,2],[2,3,1]])
    order,recs,layers=mc4(ranks);assert layers==[3] and order==[0,1,2]
    assert all(abs(r['conditional_stationary']-1/3)<1e-12 for r in recs)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True);self_checks();project();population();multi()
    paths=[ROOT/'data/2-log.tsv',ROOT/'data/3-data.json',ROOT/'judge_v2/scores.csv',ROOT.parent/'hw2/data/tau_bench_hw2_gold.csv']
    (OUT/'input_sha256.json').write_text(json.dumps({str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
