# Tool-agent failure detection with LLM judges

Course project on evaluating judges of completed tool-agent trajectories and
prioritizing human review. The current outcome is benchmark task failure,
`1 - reward`; it is not a gold label for supervised fine-tuning suitability.

## Data and systems

The local source archive contains 1,980 tau-bench trajectories over 165 tasks.
The current test split contains 516 trajectories from all 129 tasks not used in
the 40-example development pilot: 32 airline tasks and 97 retail tasks, with
two GPT-4o and two Claude trajectories per task. Labels are separate from
judge-facing inputs. Domain results and equal-domain Brier are reported alongside
pooled results because domain sample sizes differ.

| System | Method |
|---|---|
| S0 | Existing deterministic structural heuristic |
| S1 | Holistic task-failure audit |
| S2 | Dimension-wise audit |
| S3 | S1 plus Python structural checks |
| S4 | S1 plus goal-to-outcome checklist |
| S5 | S4 plus the same structural checks as S3 |

All five LLM methods should use the same model and generation configuration
within each model experiment. Two backbone models require two separate runs:
516 × 5 × 2 = 5,160 valid test judgments, plus development pilots and retries.
Model choices and API connectivity must be verified before inference. Prepared
GPT request files are historical candidates, not completed model predictions.

## Reproduction

Use Python 3 and `pip install -r requirements.txt`.

```sh
python3 project/prepare_failure_detection_data.py
python3 project/run_failure_judges.py baseline --split test --examples 0
python3 project/analyze_failure_judges.py --scores project/runs/baselines/scores.csv
```

See `project/experiment_plan.txt` for endpoints, hypotheses, sampling, and
statistical tests, and `project/RUN_STATUS.txt` for what has actually run.
`project/failure_detection_data_516/manifest.json` records input hashes.
The previous 256-example split and earlier homework runs are retained as
historical artifacts; do not combine them with the current test predictions.

Metrics include Brier, threshold-group AP, precision/recall, fixed review
budgets, retained-set failure, confidence errors, calibration, domain/source
subgroups, clustered intervals, and paired Brier tests. Human validity needs
independent human labels. All partial/missing LLM runs are explicitly identified.

## Repository contents and credentials

`hw1`–`hw4` retain analysis source, data, and generated results; `project`
contains the current experiment. API keys, SSH private keys, environment files,
virtual environments, compiled LaTeX intermediates, and local course PDFs are
excluded. Keep credentials outside the repository; never commit a live key.
Prepared request files contain benchmark inputs but no authentication headers.

The synthetic task data and trajectories originate from
[tau-bench](https://github.com/sierra-research/tau-bench), described in
[Yao et al. (2024)](https://arxiv.org/abs/2406.12045). Upstream code is not
vendored here; clone it separately into `hw2/vendor/tau-bench` if rebuilding
tool schemas. Preserve upstream attribution and applicable license terms.

Current experiment setting: `xhigh` reasoning for every S1–S5 method, with
a 32,768-token completion ceiling (including reasoning). Earlier low-effort
prepared files are historical and superseded; use the `*_xhigh_*` run paths
in `project/aws/README.txt`. No model inference has run under either setting.
