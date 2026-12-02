QWEN3.8-27B AWS PREPARATION (not yet deployed)

Model: official Qwen/Qwen3.8-27B, BF16. Revision pinned in qwen38_model.json.
Weights: about 55.6 GB. This Mac has less free space than the checkpoint.
Download directly onto an AWS data volume with at least 70 GiB free.
Allow more capacity for dependencies, results and Docker images (150 GB or more
is a practical starting disk allocation, not a measured minimum).
Do not upload model weights to GitHub.

The BF16 weights alone exceed a 24 GB GPU. Start hardware planning with one
80 GB GPU or a supported multi-GPU setup; actual KV-cache/concurrency capacity
must be checked at startup. No instance has been selected or launched.

On the AWS host, in a dedicated Python environment:
  pip install 'vllm>=0.17.0' 'transformers>=5.8.0' huggingface_hub numpy
  python project/aws/download_qwen38.py
  bash project/aws/serve_qwen38.sh
Record pip freeze, GPU type/driver, and the actual vLLM version in run artifacts
before the experiment. Install command follows the official recipe; this exact
hardware/environment combination has not yet been tested.

In a second terminal, from repository root:
  python project/run_chat_judges.py --split development --examples 10 --run-dir project/runs/qwen38_xhigh_dev
Inspect valid output rate, context limits, evidence and token/latency counts
using development inputs only. Then freeze configuration and run:
  python project/run_chat_judges.py --split test --examples 0 --run-dir project/runs/qwen38_xhigh_test
  python project/analyze_failure_judges.py --scores project/runs/baselines/scores.csv project/runs/qwen38_xhigh_test/scores.csv --out project/results_qwen38_xhigh

The server binds to loopback. Use SSH forwarding rather than exposing it publicly.
The runner performs 5 methods on each trajectory; all methods use identical
sampling parameters. Thinking is enabled with xhigh effort; output cap is 32768.
The cap includes reasoning and final output; it is not a target length.
Measure actual reasoning tokens and truncation rate in the development pilot.
Truncations are errors, not valid predictions. There is no implicit truncation
or fallback to an alternative model. Pilot failures must be resolved before
starting the full test run. Never tune from test-label outcomes.

DeepSeek comparison remains pending an exact model ID and working access.
If it is added, use separate run/result directories, not duplicate S1-S5 rows
mixed into the same analysis invocation.

Sources checked 2026-12-02:
https://huggingface.co/Qwen/Qwen3.8-27B
https://recipes.vllm.ai/Qwen/Qwen3.8-27B
