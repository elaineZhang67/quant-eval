"""Create classified NoFruit plots from existing scores, preserving originals."""
from pathlib import Path
import csv
from compute_metrics import axis, plot, ecdf, coords, GAMMAS
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
rows = list(csv.DictReader((OUT / 'scores.csv').open()))
no_fruit = [r for r in rows if not r['first_fruit']]
fruit = [r for r in rows if r['first_fruit']]
assert len(no_fruit) == 150 and len(fruit) == 50
plots = []
for g, color in zip(GAMMAS, ('blue', 'red', 'teal')):
    plots += [plot(ecdf([float(r[f'nf1_{g}']) for r in rows]), color),
              rf'\addlegendentry{{$\gamma={g}$}}']
panels = [axis(r'ReadUtilityNoFruit$_1$', 'Empirical CDF', 'All 200 summaries', plots)]
for g in GAMMAS:
    plots = [r'\addplot[black,dashed,thick,no marks] coordinates {(0,0) (1,1)};',
             r'\addlegendentry{$y=x$}']
    for group, style, label in (
        (no_fruit, 'blue,mark=o,mark size=1.8pt', 'No fruit (150)'),
        (fruit, 'orange!85!black,mark=triangle*,mark size=2pt', 'Contains fruit (50)')):
        points = [(float(r[f'ru1_{g}']), float(r[f'nf1_{g}'])) for r in group]
        assert all(y <= x + 1e-12 for x, y in points)
        plots += [rf'\addplot[only marks,{style},opacity=.8] coordinates {{{coords(points)}}};',
                  rf'\addlegendentry{{{label}}}']
    panels.append(axis(r'ReadUtility$_1$', r'ReadUtilityNoFruit$_1$',
                       rf'$\gamma={g}$', plots).replace('ymax=1,', 'ymax=1,clip=false,'))
body = panels[0]+'\n'+panels[1]+r'\par\medskip'+'\n'+panels[2]+'\n'+panels[3]
(OUT / 'nf1_plots_classified.tex').write_text(body)
caption = (r'Top left: empirical CDFs of ReadUtilityNoFruit$_1$ over all 200 summaries. '
           r'Other panels: ordinary ReadUtility$_1$ (horizontal) versus ReadUtilityNoFruit$_1$ '
           r'(vertical), with the dashed reference line $y=x$. Blue open circles denote '
           r'summaries without banana, orange, or strawberry (150 samples); orange triangles '
           r'denote summaries containing at least one of these tokens after preprocessing '
           r'(50 samples). Each sample appears in every scatter panel; coincident points may '
           r'overlap. Scores are not jittered. Samples without fruit have equal scores. '
           r'Samples containing fruit lie on or below the line; equality can occur when no '
           r'additional matching credit remains after stopping.')
figure = '\\begin{figure}[htbp]\n\\centering\n'+body+'\n\\caption{'+caption+'}\n\\end{figure}'
standalone = ('\\documentclass[11pt]{article}\n\\usepackage[letterpaper,margin=.7in]{geometry}\n'
              '\\usepackage{amsmath,pgfplots}\n\\pgfplotsset{compat=1.18}\n'
              '\\pagestyle{empty}\n\\begin{document}\n'+figure+'\n\\end{document}\n')
(ROOT / 'nofruit_classified.tex').write_text(standalone)
source = (ROOT / 'hw3_solution.tex').read_text()
start = source.index(r'\begin{figure}', source.index(r'\subsection*{4(a)--(b).'))
end = source.index(r'\end{figure}', start) + len(r'\end{figure}')
(ROOT / 'hw3_solution_classified.tex').write_text(source[:start]+figure+source[end:])
print('Created classified figure, standalone LaTeX, and revised full homework LaTeX.')
