# Homework 2 project data and code

This folder uses the official historical trajectories from
[`sierra-research/tau-bench`](https://github.com/sierra-research/tau-bench).
The raw files cover `retail` and `airline` for GPT-4o and Claude 3.5 Sonnet.
They are kept in `hw2/data/tau_bench/`.

## 1. Build the 40-context homework subset

Run from the `quant eval` directory:

```bash
python3 hw2/prepare_tau_bench_subset.py
```

This creates:

- `hw2/data/tau_bench_hw2.jsonl`: judge-facing examples. It excludes the
  reward and expected gold actions to prevent label leakage.
- `hw2/data/tau_bench_hw2_gold.csv`: hidden rewards and binary gold labels.
- `hw2/data/judge_scores_template.csv`: 40 examples × 4 judge systems.
- `hw2/data/judge_scores.csv`: a working copy to fill; rerunning the preparation
  script does not overwrite it.
- `hw2/data/tau_bench_hw2_manifest.json`: sampling information.

The sample contains 5 clean and 5 bad examples from each of the four
domain/agent source files. `reward = 1` is treated as clean and `reward = 0`
as bad. The seed is 42.

The historical JSON contains the system policy, user request, tool calls,
observations, and final response. It does not embed the full tool schemas.
When constructing the final judge prompts, load the corresponding retail or
airline schemas from the tau-bench package. Do not show the judge the gold CSV,
the reward, or `info.task.actions`.

The judge runner accepts `--tool-schemas PATH` when `PATH` is a JSON object
with `retail` and `airline` keys. Their values may contain the provider-specific
tool schema arrays. Without this option, the runner supplies the tool names
observed in the trajectory and S3 is instructed to abstain when a missing
schema matters.

## 2. Run the judge systems

The runner resumes from completed rows and saves after every judgment. First
test the local deterministic baseline:

```bash
python3 hw2/run_tau_bench_judges.py \
  --systems S0_deterministic_validator
```

For S1--S3, set `OPENAI_API_KEY` and pass the same model to all three methods.
Start with a small test because the full run makes 240 API calls:

```bash
python3 hw2/run_tau_bench_judges.py \
  --model YOUR_MODEL_NAME \
  --systems S1_holistic_llm S2_dimension_llm S3_evidence_hybrid \
  --limit 3
```

After checking the first outputs, rerun without `--limit`; completed rows are
skipped. The numerical outputs go to `judge_scores.csv`, while textual evidence
goes to `judge_evidence.jsonl`. The runner never reads the gold-label file.

The same runner also supports a local Ollama model:

```bash
python3 hw2/run_tau_bench_judges.py \
  --provider ollama \
  --model qwen3:4b \
  --systems S1_holistic_llm S2_dimension_llm S3_evidence_hybrid
```

Each of the six badness fields must be a number in `[0, 1]`:

- `overall_badness`
- `task_badness`
- `context_badness`
- `trajectory_badness`
- `answer_badness`
- `policy_badness`

Use `decision` for `accept`, `reject`, or `human-review`. Latency and cost are
optional for this homework analysis.

## 3. Run the analysis

Install the analysis packages once:

```bash
python3 -m pip install -r hw2/requirements_project.txt
```

Then run:

```bash
python3 hw2/analyze_hw2_project.py --scores hw2/data/judge_scores.csv
```

The script validates the score file and writes tables and figures to
`hw2/results/`. The LaTeX file automatically includes these outputs when it is
compiled from the `quant eval` directory:

```bash
pdflatex -output-directory=hw2 hw2/hw2_project_part1.tex
pdflatex -output-directory=hw2 hw2/hw2_project_part1.tex
```

Before the score file is complete, the LaTeX compiles with red placeholders
for every empirical result.
