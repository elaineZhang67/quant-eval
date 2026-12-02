"""Build a revised project section only after every fresh judgment is complete."""
from pathlib import Path
import csv,json,math,statistics,importlib.util,re,shutil,zipfile,hashlib
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'judge_v2'
spec=importlib.util.spec_from_file_location('analysis',ROOT/'analyze_hw4.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
raw=list(csv.DictReader((RUN/'scores.csv').open()))
assert len(raw)==160 and len({(r['example_id'],r['system']) for r in raw})==160,'Incomplete rerun'
evidence=[json.loads(l) for l in (RUN/'evidence.jsonl').read_text().splitlines()]
assert len(evidence)==160
assert all(r['model']=='qwen3:8b' for r in evidence if not r['system'].startswith('S0'))
assert all(r['prompt_eval_count']+r['eval_count']<24576 for r in evidence if not r['system'].startswith('S0'))
manifest=json.loads((RUN/'manifest.json').read_text());assert not manifest['uses_gold_labels']
a.OUT=RUN/'results';a.OUT.mkdir(exist_ok=True)
desc=a.project(RUN/'scores.csv')
gold={r['example_id']:int(r['gold_bad']) for r in csv.DictReader((ROOT.parent/'hw2/data/tau_bench_hw2_gold.csv').open())}
# Independently recompute moments and interpolated quartiles using Python stdlib.
for r in desc:
    rows=[t for t in raw if t['system'].startswith(r['system']+'_')]
    field=dict(zip(a.LABELS,a.BADNESS+['Brier loss']))[r['metric']]
    v=[(float(t['overall_badness'])-gold[t['example_id']])**2 if field=='Brier loss' else float(t[field]) for t in rows]
    for key,val in [('mean',statistics.mean(v)),('median',statistics.median(v)),('variance',statistics.pvariance(v))]:
        assert math.isclose(r[key],val,abs_tol=1e-12)
    v.sort()
    for p,k in [(.25,'q1'),(.75,'q3')]:
        h=39*p;lo=math.floor(h);hi=math.ceil(h)
        assert math.isclose(r[k],v[lo]+(h-lo)*(v[hi]-v[lo]),abs_tol=1e-12)
old=list(csv.DictReader((ROOT.parent/'hw2/data/judge_scores.csv').open()))
oldmeans={s:statistics.mean([(float(r['overall_badness'])-gold[r['example_id']])**2 for r in old if r['system'].startswith(s+'_')]) for s in ['S0','S1','S2','S3']}
newmeans={r['system']:r['mean'] for r in desc if r['metric']=='Brier loss'}
labels=json.loads((a.OUT/'project_label_means.json').read_text())
a.table('comparison.tex',['System','Old Brier','New Brier','Change'],[[s,f'{oldmeans[s]:.4f}',f'{newmeans[s]:.4f}',f'{newmeans[s]-oldmeans[s]:+.4f}'] for s in oldmeans])
a.table('separation.tex',['System','Clean mean','Bad mean','$\\delta_s$'],[[s,f'{labels[s]["0"]:.4f}',f'{labels[s]["1"]:.4f}',f'{labels[s]["1"]-labels[s]["0"]:+.4f}'] for s in oldmeans])
d1=newmeans['S3']-newmeans['S1'];d2=newmeans['S3']-newmeans['S2']
h1='The descriptive results support H1 against both comparators.' if d1<0 and d2<0 else 'The descriptive results do not support H1 against both comparators.'
h2=', '.join(s for s in oldmeans if labels[s]['1']>labels[s]['0']) or 'none of the systems'
findings=(r'\textbf{Rerun findings.} '+h1+f" S3 minus S1 is {d1:+.4f}; S3 minus S2 is {d2:+.4f}.\n"
          +r'\begin{center}\small'+(a.OUT/'comparison.tex').read_text()+r'\end{center}'+'\n'
          +r'The old run used Qwen3-4B; the new run uses Qwen3-8B with revised prompts and full schemas. Negative changes indicate lower proxy-label Brier loss. These are observed differences on the same pilot, not an isolated model-size effect. A constant prediction of 0.5 has Brier loss 0.25 on this balanced set.'+'\n'
          +r'\begin{center}\small'+(a.OUT/'separation.tex').read_text()+r'\end{center}'+'\n'
          +'Only S0 assigns a higher mean badness score to the bad-labeled examples. All three LLM judges have negative $\\delta_s$, so this pilot does not support H2 for them. Although S3 improves over its previous run, every system still has higher Brier loss than the constant-0.5 baseline. The revised workflow therefore remains weak against these proxy labels. These comparisons do not establish statistical significance or human-label accuracy.')
t=(RUN/'project_template.tex').read_text()
for key,file in [('CENTRAL','project_central.tex'),('OTHER','project_other.tex'),('PLOTS1','project_plots1.tex'),('PLOTS2','project_plots2.tex')]:t=t.replace('@@'+key+'@@',(a.OUT/file).read_text())
t=t.replace('@@FINDINGS@@',findings)
(RUN/'project_section.tex').write_text(t)
main=ROOT/'hw4_solution.tex';original=main.read_text();start=original.index(r'\section{Project}');end=original.index(r'\section{Population-level metrics}')
assert original[start:end].rstrip().endswith(r'\clearpage')
main.write_text(original[:start]+t+'\n\\clearpage\n'+original[end:])
# Preserve the same revised section for future template regeneration.
tp=ROOT/'tmp/solution_template.tex';ts=tp.read_text();i=ts.index(r'\section{Project}');j=ts.index(r'\section{Population-level metrics}');tp.write_text(ts[:i]+t+'\n\\clearpage\n'+ts[j:])
for p in a.OUT.glob('project*'):shutil.copy2(p,ROOT/'results'/p.name)
header=original[:original.index(r'\begin{document}')]
(ROOT/'hw4_project_v2.tex').write_text(header+r'\begin{document}\maketitle'+ '\n'+t+'\n'+r'\end{document}')
with zipfile.ZipFile(ROOT/'hw4_overleaf.zip','w',zipfile.ZIP_DEFLATED) as z:z.write(main,'main.tex')
(RUN/'comparison.json').write_text(json.dumps({'old_brier':oldmeans,'new_brier':newmeans,'label_means':labels,'h1_differences':[d1,d2]},indent=2))
(ROOT/'README.txt').write_text((ROOT/'README.txt').read_text().replace('It uses the completed original 40-context, four-system HW2 run, not the\nincomplete with-schemas rerun. It includes all six badness scores plus\noverall Brier loss. No new model judgments were fabricated or requested.', 'Project results now use the fresh 40-context Qwen3-8B run in judge_v2,\nwith improved label-blind prompts and full schemas. The original project\nis archived in judge_v2/baseline. All six badness scores and Brier loss\nwere recomputed; raw responses and exact prompts are retained.'))
ap=ROOT/'analyze_hw4.py'
aps=ap.read_text().replace("open(scores_path or ROOT.parent/'hw2/data/judge_scores.csv')","open(scores_path or (ROOT/'judge_v2/scores.csv' if (ROOT/'judge_v2/scores.csv').exists() else ROOT.parent/'hw2/data/judge_scores.csv'))")
aps=aps.replace("ROOT.parent/'hw2/data/judge_scores.csv',ROOT.parent/'hw2/data/tau_bench_hw2_gold.csv'","ROOT/'judge_v2/scores.csv',ROOT.parent/'hw2/data/tau_bench_hw2_gold.csv'")
ap.write_text(aps)
hp=ROOT/'results/input_sha256.json'
hashes=json.loads(hp.read_text())
hashes['hw4/judge_v2/scores.csv']=hashlib.sha256((RUN/'scores.csv').read_bytes()).hexdigest()
hashes['hw4/judge_v2/manifest.json']=hashlib.sha256((RUN/'manifest.json').read_bytes()).hexdigest()
hp.write_text(json.dumps(hashes,indent=2))
vp=ROOT/'verify_hw4.py'
vs=vp.read_text().replace("raw=rows(ROOT.parent/'hw2/data/judge_scores.csv')","raw=rows(ROOT/'judge_v2/scores.csv')")
vp.write_text(vs)
print('Verified 160 rows, model identity, token budget, moments, and quartiles.')
print(json.dumps({'old':oldmeans,'new':newmeans,'separation':labels},indent=2))
