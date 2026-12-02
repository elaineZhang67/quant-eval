HW4 deliverables
================

hw4_solution.tex is a standalone LaTeX document. All tables and boxplot
coordinates are embedded. Upload it to Overleaf and compile with pdfLaTeX.
hw4_solution.pdf is the verified 17-page compiled version.
hw4_overleaf.zip contains the same source as main.tex for a direct upload.

The project continues the HW2/HW3 tool-agent SFT quality-judging project.
Project results now use the fresh 40-context Qwen3-8B run in judge_v2,
with improved label-blind prompts and full schemas. The original project
is archived in judge_v2/baseline. All six badness scores and Brier loss
were recomputed; raw responses and exact prompts are retained.

TA correction to Q3.3
---------------------
The TA corrected requested answer ID 225 to 315. The updated solution
reports leximin and Pareto rankings for IDs 31, 63, 67, 68, and 315.
All five IDs are present. Cross-answer aggregates continue to use all
249 supplied answers; they were already included in the original run.

Reproduce the analysis from the quant eval workspace
--------------------------------------------------
Requires Python 3 and NumPy (quantile with method='linear').

python3 hw4/analyze_hw4.py
python3 hw4/verify_hw4.py
python3 hw4/build_latex.py

To compile manually, change into hw4 and run twice:
pdflatex -interaction=nonstopmode -halt-on-error hw4_solution.tex

Inputs:
  hw4/data/2-log.tsv
  hw4/data/3-data.json
  hw4/judge_v2/scores.csv
  hw4/judge_v2/manifest.json
  hw2/data/judge_scores.csv (old-run comparison)
  hw2/data/tau_bench_hw2_gold.csv

Editing:
  hw4_solution.tex can be edited directly for submission.
  Regenerating with build_latex.py overwrites it from
  tmp/solution_template.tex and the results/*.tex fragments.

Results:
  project_statistics.csv: 28 system/metric combinations; population moments
  population_groups.csv, population_genres.csv: writing-log summaries
  per_answer_rankings.csv: 27,390 answer/model rows and pairwise win counts
  global_metric_aggregates.csv: P_1 and three scalar aggregation scores
  borda_full.csv: totals over all 249 answer rankings
  mc4_*_full.csv: complete rankings, sink-removal layers, conditional masses
  multitask_diagnostics.json: MC4 component sizes, IDs and GM zero fraction
  input_sha256.json: hashes of all four numerical inputs

Conventions:
  Zero-containing geometric means are zero, with no epsilon smoothing.
  Pareto incomparability is a non-win, not an alphabetical pairwise win.
  Equal final win rates are ordered by case-sensitive model names.
  MC4 follows the original majority transition and recursive sink-SCC
  extension, without teleportation. Within-layer numerical masses tied
  to 12 decimals are ordered alphabetically.

Validation:
  verify_hw4.py independently checks project moments and quartiles, Decimal
  population means, exact-product geometric ranks, vectorized leximin and
  Pareto wins, Borda totals, and MC4 sink structure and stationary solutions.
  LaTeX passed both pdfLaTeX and the desktop editor's compiler; rendered
  pages were inspected for clipping, table layout, and plot readability.
