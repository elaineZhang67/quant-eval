"""Compute prespecified failure-detection metrics after predictions are frozen.

Uses numpy only. Gold labels are read here, never by the inference runner.
Partial systems are excluded from cross-system comparisons, not imputed.
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'failure_detection_data_516'


def ratio(a, b):
    return float(a / b) if b else None


def ap(y, p):
    """Threshold-group AP: tied scores enter together."""
    total = float(y.sum())
    if not total:
        return None
    order = np.argsort(-p, kind='stable')
    ps, ys = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps)-1]
    tp = np.cumsum(ys)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) / total * tp / (ends+1)))


def selection_weights(p, k, descending=True):
    """Uniform random selection in a tied boundary group, using expectations."""
    if k == 0:
        return np.zeros(len(p))
    scores = -p if descending else p
    threshold = np.sort(scores)[k-1]
    better, equal = scores < threshold, scores == threshold
    return better.astype(float) + equal * (k-better.sum())/equal.sum()


def metrics(y, p):
    n = len(y)
    flag = p >= .5
    tp, fp = int(np.sum(flag & (y == 1))), int(np.sum(flag & (y == 0)))
    fn, tn = int(np.sum(~flag & (y == 1))), int(np.sum(~flag & (y == 0)))
    result = {'N': n, 'failures': int(y.sum()), 'prevalence': float(y.mean()),
              'brier': float(np.mean((p-y)**2)), 'ap': ap(y, p),
              'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
              'precision': ratio(tp, tp+fp), 'recall': ratio(tp, tp+fn),
              'FNR': ratio(fn, fn+tp), 'FPR': ratio(fp, fp+tn),
              'confident_miss': ratio(np.sum((p <= .2) & (y == 1)), y.sum()),
              'confident_false_alarm': ratio(np.sum((p >= .8) & (y == 0)), (y == 0).sum()),
              'mean_p_success': float(p[y == 0].mean()) if np.any(y == 0) else None,
              'mean_p_failure': float(p[y == 1].mean()) if np.any(y == 1) else None}
    result['separation'] = (result['mean_p_failure']-result['mean_p_success']
                            if result['mean_p_failure'] is not None and result['mean_p_success'] is not None else None)
    for fraction in [.05, .1, .2]:
        k = math.ceil(fraction*n)
        hits = float(selection_weights(p, k) @ y)
        suffix = str(round(fraction*100))
        result['review_K_'+suffix] = k
        result['P_at_'+suffix+'pct'] = hits/k
        result['R_at_'+suffix+'pct'] = ratio(hits, y.sum())
    for fraction in [.25, .5, .75]:
        k = math.ceil(fraction*n)
        result['retained_failure_'+str(round(fraction*100))+'pct'] = float(selection_weights(p, k, False) @ y/k)
    _, counts = np.unique(p, return_counts=True)
    result['score_collision_pair_rate'] = ratio(np.sum(counts*(counts-1)), n*(n-1))
    result.update(mean=float(p.mean()), median=float(np.median(p)),
                  Q1=float(np.quantile(p,.25)), Q3=float(np.quantile(p,.75)),
                  variance=float(np.var(p)), minimum=float(p.min()), maximum=float(p.max()),
                  geometric_mean=0.0 if np.any(p == 0) else float(np.exp(np.log(p).mean())))
    result['IQR'] = result['Q3']-result['Q1']
    result['midhinge'] = (result['Q1']+result['Q3'])/2
    result['range'] = result['maximum']-result['minimum']
    result['skewness'] = float(np.mean((p-p.mean())**3)/np.var(p)**1.5) if np.var(p)>0 else None
    result['excess_kurtosis'] = float(np.mean((p-p.mean())**4)/np.var(p)**2-3) if np.var(p)>0 else None
    return result


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def rankdata(x):
    values, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends-counts+1+ends)/2)[inverse]


def correlations(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return None, None
    spearman = float(np.corrcoef(rankdata(a), rankdata(b))[0,1])
    i,j = np.triu_indices(len(a), 1)
    da, db = np.sign(a[i]-a[j]), np.sign(b[i]-b[j])
    denom = np.sqrt(np.sum(da != 0)*np.sum(db != 0))
    return spearman, ratio(np.sum(da*db), denom)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', nargs='+', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT/'results_failure_516')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--permutations', type=int, default=10000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    labels = {r['example_id']: int(r['failure']) for r in csv.DictReader((DATA/'test_labels.csv').open())}
    index = {r['example_id']: r for r in csv.DictReader((DATA/'test_index.csv').open())}
    ids = sorted(labels)
    y = np.array([labels[i] for i in ids])
    systems, resources = {}, {}
    for path in args.scores:
        for row in csv.DictReader(path.open()):
            eid, system = row['example_id'], row['system']
            if eid not in index:
                raise ValueError('Non-test ID in analysis input')
            p = float(row['failure_probability'])
            if not np.isfinite(p) or not 0 <= p <= 1:
                raise ValueError('Invalid probability')
            dest = systems.setdefault(system, {})
            if eid in dest:
                raise ValueError('Duplicate system/example: '+system+' '+eid)
            dest[eid] = p
            resources.setdefault(system, []).append(row)
    complete = {s: np.array([values[i] for i in ids]) for s, values in systems.items() if set(values)==set(ids)}
    status = {s: {'valid_predictions': len(systems.get(s, {})), 'expected': len(ids),
                   'complete': s in complete} for s in ['S0','constant_0.5','S1','S2','S3','S4','S5']}
    (args.out/'status.json').write_text(json.dumps(status, indent=2))
    group_masks = {'pooled': np.ones(len(ids), dtype=bool)}
    for field in ['domain','source_agent']:
        for value in sorted({r[field] for r in index.values()}):
            group_masks[field+'='+value] = np.array([index[i][field]==value for i in ids])
    summary, curves, calibration, resource_rows = [], [], [], []
    for system, p in sorted(complete.items()):
        for group, mask in group_masks.items():
            summary.append({'system': system, 'group': group, **metrics(y[mask],p[mask])})
        domain_brier = [metrics(y[m],p[m])['brier'] for g,m in group_masks.items() if g.startswith('domain=')]
        summary.append({'system':system, 'group':'equal_domain_macro', 'brier':float(np.mean(domain_brier))})
        for k in range(1,len(ids)+1):
            top_hits = float(selection_weights(p,k) @ y)
            curves.append({'system':system, 'kind':'review_budget', 'fraction':k/len(ids),
                           'precision':top_hits/k,'recall':ratio(top_hits,y.sum())})
            curves.append({'system':system,'kind':'risk_coverage','fraction':k/len(ids),
                           'risk':float(selection_weights(p,k,False) @ y/k)})
        for threshold in sorted(set(p),reverse=True):
            hit = p >= threshold
            curves.append({'system':system,'kind':'threshold_PR','threshold':threshold,
                           'precision':ratio(y[hit].sum(),hit.sum()),'recall':ratio(y[hit].sum(),y.sum())})
        for b in range(10):
            lo, hi = b/10,(b+1)/10
            selected = (p >= lo) & ((p < hi) if b < 9 else (p <= hi))
            calibration.append({'system':system,'bin_lower':lo,'bin_upper':hi,'N':int(selected.sum()),
              'predicted_mean':float(p[selected].mean()) if selected.any() else None,
              'observed_failure_rate':float(y[selected].mean()) if selected.any() else None})
        rr = resources[system]
        latencies = [float(r['latency_seconds']) for r in rr if r.get('latency_seconds')]
        resource_rows.append({'system':system,'N':len(rr),
            'latency_median_seconds':float(np.median(latencies)) if latencies else None,
            'latency_p95_seconds':float(np.quantile(latencies,.95)) if latencies else None,
            **{k:(sum(float(r[k]) for r in rr) if all(r.get(k) not in [None,''] for r in rr) else None) for k in
               ['input_tokens','output_tokens','cached_input_tokens','retries','estimated_cost_usd']},
            'cost_scope':'successful saved responses only; audit raw attempts for total billing'})
    write_csv(args.out/'metrics.csv',summary)
    write_csv(args.out/'curves.csv',curves)
    write_csv(args.out/'calibration.csv',calibration)
    write_csv(args.out/'resources.csv',resource_rows)
    # Cluster resampling within each domain maintains the prespecified domain mix.
    clusters = {}
    for i,eid in enumerate(ids):
        row = index[eid]
        clusters.setdefault((row['domain'],row['task_id']), []).append(i)
    keys = sorted(clusters)
    by_domain = [[clusters[k] for k in keys if k[0]==d] for d in ['airline','retail']]
    rng = np.random.default_rng(20261202)
    draws = [np.concatenate([np.asarray(g)[rng.integers(len(g),size=len(g))].ravel() for g in by_domain])
             for _ in range(args.bootstrap)]
    cis = []
    endpoints = ['brier','ap','retained_failure_50pct','separation']
    for system,p in sorted(complete.items()):
        samples = {k:[] for k in endpoints}
        for draw in draws:
            yy, pp = y[draw],p[draw]
            vals = {'brier':float(np.mean((pp-yy)**2)), 'ap':ap(yy,pp),
                    'retained_failure_50pct':float(selection_weights(pp,math.ceil(len(pp)*.5),False) @ yy/math.ceil(len(pp)*.5)),
                    'separation':float(pp[yy==1].mean()-pp[yy==0].mean()) if 0<yy.sum()<len(yy) else None}
            for k,v in vals.items():
                if v is not None: samples[k].append(v)
        point=metrics(y,p)
        for k,v in samples.items():
            cis.append({'system':system,'endpoint':k,'estimate':point[k],
                        'ci_low':float(np.quantile(v,.025)) if v else None,
                        'ci_high':float(np.quantile(v,.975)) if v else None,
                        'valid_bootstraps':len(v),'resampling_unit':'domain-stratified task cluster'})
    write_csv(args.out/'confidence_intervals.csv',cis)
    pairs, correlations_rows = [],[]
    llms = [s for s in ['S1','S2','S3','S4','S5'] if s in complete]
    for a,b in itertools.combinations(sorted(complete),2):
        pa,pb=complete[a],complete[b]
        rho,tau=correlations(pa,pb)
        correlations_rows.append({'system_a':a,'system_b':b,'spearman':rho,'kendall_tau_b':tau,
                                  'same_example_tie_rate':float(np.mean(pa==pb))})
        if a not in llms or b not in llms: continue
        delta=(pa-y)**2-(pb-y)**2
        taskdelta=np.array([delta[clusters[k]].mean() for k in keys])
        observed=float(taskdelta.mean())
        signs=rng.choice([-1,1],size=(args.permutations,len(keys)))
        null=(signs*taskdelta).mean(axis=1)
        pv=(np.sum(np.abs(null)>=abs(observed)-1e-15)+1)/(args.permutations+1)
        boots=[float(delta[d].mean()) for d in draws]
        pairs.append({'a':a,'b':b,'brier_a_minus_b':observed,'p_raw':float(pv),
                      'p_bonferroni_10':min(1,float(pv)*10),
                      'ci_low':float(np.quantile(boots,.025)) if boots else None,
                      'ci_high':float(np.quantile(boots,.975)) if boots else None})
    write_csv(args.out/'brier_pairwise_tests.csv',pairs)
    write_csv(args.out/'score_correlations.csv',correlations_rows)
    # Pareto frontier on Brier, AP, cost, restricted to complete LLM systems.
    front=[]
    pooled={r['system']:r for r in summary if r['group']=='pooled'}
    costs={r['system']:r['estimated_cost_usd']/r['N'] for r in resource_rows
           if r['estimated_cost_usd'] is not None}
    for s in llms:
        if pooled[s]['ap'] is None or s not in costs: continue
        v=np.array([pooled[s]['brier'],-pooled[s]['ap'],costs[s]])
        dominated=[]
        for other in llms:
            if other==s or pooled[other]['ap'] is None or other not in costs: continue
            w=np.array([pooled[other]['brier'],-pooled[other]['ap'],costs[other]])
            if np.all(w<=v) and np.any(w<v): dominated.append(other)
        front.append({'system':s,'dominated_by':';'.join(dominated),'pareto':not dominated})
    write_csv(args.out/'pareto.csv',front)
    (args.out/'analysis_notes.json').write_text(json.dumps({
        'bootstrap_repetitions':args.bootstrap,'permutation_repetitions':args.permutations,
        'task_clusters':len(keys),'ties':'exact stored probabilities; fractional random tie boundary',
        'AP':'non-interpolated threshold-group average precision; no positives => undefined',
        'variance':'population variance; kurtosis is excess kurtosis',
        'brier_significant_pair_fraction': sum(r['p_bonferroni_10']<.05 for r in pairs)/10 if len(pairs)==10 else None,
        'human_validity':'pending independent human labels; model agreement is not human validity',
        'format_invariance':'pending development perturbation inference',
        'missing_systems':[s for s in ['S1','S2','S3','S4','S5'] if s not in complete],
        'constant_baseline':'development prevalence = 0.5; same predictions, not a separate independent system',
    },indent=2))
    print(json.dumps({'complete_systems':sorted(complete),'pending_llms':[s for s in ['S1','S2','S3','S4','S5'] if s not in complete],
                      'N':len(ids),'task_clusters':len(keys),'output':str(args.out)},indent=2))


if __name__=='__main__':
    main()
