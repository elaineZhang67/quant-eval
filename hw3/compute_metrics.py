"""Reproduce HW3 metrics and LaTeX plots; Python standard library only."""
from collections import Counter
from pathlib import Path
import csv
import json
import math
import re

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
GAMMAS = (0.5, 0.8, 0.95)
FRUIT = {'banana', 'orange', 'strawberry'}


def tokenize(text, stopwords):
    return [w for w in re.sub(r'[^a-z0-9]', ' ', text.lower()).split()
            if w not in stopwords]


def ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def rouge(candidate, reference):
    return sum((Counter(candidate) & Counter(reference)).values()) / len(reference)


def read_utility(candidate, reference, gamma, no_fruit=False):
    counts, seen = Counter(reference), Counter()
    utility = 0.0
    for pos, gram in enumerate(candidate):
        if no_fruit and FRUIT.intersection(gram):
            break
        seen[gram] += 1
        if seen[gram] <= counts[gram]:
            utility += gamma ** pos
    return utility / ((1-gamma**len(reference))/(1-gamma))


def coords(points):
    return ' '.join(f'({x:.12g},{y:.12g})' for x, y in points)


def ecdf(values):
    counts = Counter(values)
    points = [(0, 0)]
    seen = 0
    for x in sorted(counts):
        seen += counts[x]
        points.append((x, seen/len(values)))
    return points + [(1, 1)]


def axis(xlabel, ylabel, title, plots):
    return (r'\begin{tikzpicture}\begin{axis}['
            r'width=.46\textwidth,height=.30\textheight,xmin=0,xmax=1,ymin=0,ymax=1,'
            r'grid=major,grid style={gray!15},tick label style={font=\scriptsize},'
            r'label style={font=\small},title style={font=\small},'
            r'legend style={font=\scriptsize,at={(.98,.02)},anchor=south east},'
            f'xlabel={{{xlabel}}},ylabel={{{ylabel}}},title={{{title}}}]\n'
            + '\n'.join(plots) + '\n' + r'\end{axis}\end{tikzpicture}')


def plot(values, color='blue', scatter=False):
    style = f'only marks,mark=*,mark size=1.1pt,{color},opacity=.65' if scatter else f'const plot,thick,{color}'
    return f'\\addplot[{style}] coordinates {{{coords(values)}}};'


def main():
    OUT.mkdir(exist_ok=True)
    stopwords = set((ROOT/'3-stopwords.tsv').read_text().split())
    reference = tokenize((ROOT/'2-reference.tsv').read_text(), stopwords)
    rows = []
    for line in (ROOT/'2-data.tsv').read_text().splitlines():
        model_id, text = line.split('\t', 1)
        tokens = tokenize(text, stopwords)
        row = {'model_id': model_id, 'tokens': len(tokens),
               'first_fruit': next((i+1 for i, w in enumerate(tokens) if w in FRUIT), '')}
        for n in (1, 2):
            cand, ref = ngrams(tokens, n), ngrams(reference, n)
            row[f'rouge{n}'] = rouge(cand, ref)
            for g in GAMMAS:
                row[f'ru{n}_{g}'] = read_utility(cand, ref, g)
                row[f'nf{n}_{g}'] = read_utility(cand, ref, g, True)
        rows.append(row)
    with (OUT/'scores.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Basic semantic checks, including clipping and the fruit boundary.
    ref = [('a',), ('a',), ('b',)]
    assert rouge([('a',)]*5, ref) == 2/3
    assert math.isclose(read_utility(ref, ref, .8), 1)
    assert read_utility([('banana',), ('a',)], ref, .8, True) == 0
    assert math.isclose(read_utility([('a',), ('banana',), ('b',)], ref, .8, True), 1/(1+.8+.8**2))
    assert len(rows) == 200 and len({r['model_id'] for r in rows}) == 200
    for r in rows:
        for n in (1, 2):
            for g in GAMMAS:
                assert 0 <= r[f'nf{n}_{g}'] <= r[f'ru{n}_{g}'] + 1e-12 <= 1+1e-12
                if not r['first_fruit']:
                    assert r[f'nf{n}_{g}'] == r[f'ru{n}_{g}']
    summary = {'N': len(rows), 'reference_tokens': len(reference),
               'fruit_summaries': sum(bool(r['first_fruit']) for r in rows)}
    keys = ['rouge1', 'rouge2'] + [f'{p}_{g}' for p in ('ru1','ru2','nf1') for g in GAMMAS]
    lines = [r'\begin{tabular}{lrrr}\toprule Metric & Minimum & Mean & Maximum\\\midrule']
    for key in keys:
        v = [r[key] for r in rows]
        summary[key] = {'min': min(v), 'mean': sum(v)/len(v), 'max': max(v)}
        label = key.replace('rouge', r'ROUGE$_')+'$' if key.startswith('rouge') else None
        if label is None:
            p, g = key.split('_')
            label = ('ReadUtilityNoFruit' if p.startswith('nf') else 'ReadUtility') + f'$_{{{p[-1]}}}$ ($\\gamma={g}$)'
        lines.append(f'{label} & {min(v):.4f} & {sum(v)/len(v):.4f} & {max(v):.4f}\\\\')
    lines.append(r'\bottomrule\end{tabular}')
    (OUT/'summary_table.tex').write_text('\n'.join(lines))
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2))
    (OUT/'rouge1_ecdf.tex').write_text(axis('ROUGE$_1$', 'Empirical CDF', 'ROUGE$_1$ ($N=200$)', [plot(ecdf([r['rouge1'] for r in rows]))]))
    for family, xprefix, yprefix, xlab, ylab in (
        ('ru1', 'rouge1', 'ru1', r'ROUGE$_1$', r'ReadUtility$_1$'),
        ('ru2', 'rouge2', 'ru2', r'ROUGE$_2$', r'ReadUtility$_2$'),
        ('nf1', 'ru1', 'nf1', r'ReadUtility$_1$', r'ReadUtilityNoFruit$_1$')):
        plots = []
        for g, color in zip(GAMMAS, ('blue', 'red', 'teal')):
            plots += [plot(ecdf([r[f'{yprefix}_{g}'] for r in rows]), color), f'\\addlegendentry{{$\\gamma={g}$}}']
        panels = [axis(ylab, 'Empirical CDF', 'Score distribution', plots)]
        for g in GAMMAS:
            xkey = xprefix if xprefix.startswith('rouge') else f'{xprefix}_{g}'
            points = [(r[xkey], r[f'{yprefix}_{g}']) for r in rows]
            panels.append(axis(xlab, ylab, f'$\\gamma={g}$', [plot(points, scatter=True)]))
        (OUT/f'{family}_plots.tex').write_text(panels[0]+'\n'+panels[1]+r'\par\medskip'+'\n'+panels[2]+'\n'+panels[3])
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
