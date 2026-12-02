"""Embed generated results into a standalone LaTeX submission."""
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent
s=(ROOT/'tmp/solution_template.tex').read_text()
def read(name): return (ROOT/'results'/name).read_text()
def two(m):
    return ('\n\\begin{center}\\begin{minipage}[t]{.49\\linewidth}\\centering'
            '\\textbf{'+m[1]+'}\\par\\smallskip{\\scriptsize\n'+read(m[2])+'}\n'
            '\\end{minipage}\\hfill\n\\begin{minipage}[t]{.49\\linewidth}\\centering'
            '\\textbf{'+m[3]+'}\\par\\smallskip{\\scriptsize\n'+read(m[4])+'}\n'
            '\\end{minipage}\\end{center}\n')
s=re.sub(r'\\twotables\{([^}]+)\}\{([^}]+)\}\{([^}]+)\}\{([^}]+)\}',two,s)
s=re.sub(r'\\resulttable\{([^}]+)\}',lambda m:'\n\\begin{center}\\small\n'+read(m[1])+'\n\\end{center}\n',s)
s=re.sub(r'\\input\{results/([^}]+)\}',lambda m:m[0] if '#' in m[1] else '\n'+read(m[1])+'\n',s)
(ROOT/'hw4_solution.tex').write_text(s)
print('Wrote',ROOT/'hw4_solution.tex')
