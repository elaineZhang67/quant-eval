Fresh label-blind judge rerun. Model and configuration: manifest.json.
Exact prompts: prompts.json. Scores are saved after each judgment in scores.csv.
Raw model responses: raw_responses.jsonl; audit evidence: evidence.jsonl.
Inference never reads gold labels. Analysis must wait for all 160 rows.
The initial 4-row timing pilot is kept separately in judge_v2_pilot and is not mixed into this run.
Resume: PYTHONDONTWRITEBYTECODE=1 python3 hw4/run_project_judges_v2.py
