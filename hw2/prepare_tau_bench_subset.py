#!/usr/bin/env python3
"""Create a small, reproducible tau-bench dataset for Homework 2.

The script samples successful and failed historical trajectories from the
retail and airline domains.  It writes judge-facing examples separately from
the gold labels so that the tau-bench reward cannot leak into judge prompts.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any


SOURCES = {
    "gpt-4o-airline.json": ("gpt-4o", "airline"),
    "gpt-4o-retail.json": ("gpt-4o", "retail"),
    "sonnet-35-new-airline.json": ("claude-3.5-sonnet", "airline"),
    "sonnet-35-new-retail.json": ("claude-3.5-sonnet", "retail"),
}

JUDGE_SYSTEMS = (
    "S0_deterministic_validator",
    "S1_holistic_llm",
    "S2_dimension_llm",
    "S3_evidence_hybrid",
)

SCORE_COLUMNS = (
    "overall_badness",
    "task_badness",
    "context_badness",
    "trajectory_badness",
    "answer_badness",
    "policy_badness",
)


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def extract_tool_names(trajectory: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for message in trajectory:
        for call in message.get("tool_calls") or []:
            name = (call.get("function") or {}).get("name")
            if name:
                names.add(str(name))
    return sorted(names)


def final_assistant_response(trajectory: list[dict[str, Any]]) -> str:
    for message in reversed(trajectory):
        if message.get("role") == "assistant" and message.get("content"):
            return str(message["content"])
    return ""


def system_policy(trajectory: list[dict[str, Any]]) -> str:
    for message in trajectory:
        if message.get("role") == "system":
            return str(message.get("content") or "")
    return ""


def sample_rows(
    rows: list[dict[str, Any]], per_label: int, rng: random.Random, source: str
) -> list[dict[str, Any]]:
    by_bad_label: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for row in rows:
        reward = float(row["reward"])
        if reward not in (0.0, 1.0):
            raise ValueError(f"Non-binary reward {reward} in {source}")
        gold_bad = int(reward == 0.0)
        by_bad_label[gold_bad].append(row)

    chosen: list[dict[str, Any]] = []
    for gold_bad, candidates in by_bad_label.items():
        if len(candidates) < per_label:
            raise ValueError(
                f"{source} has only {len(candidates)} examples with gold_bad={gold_bad}; "
                f"cannot sample {per_label}."
            )
        chosen.extend(rng.sample(candidates, per_label))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", type=Path, default=Path("hw2/data/tau_bench")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("hw2/data"))
    parser.add_argument(
        "--per-label-per-source",
        type=int,
        default=5,
        help="Examples to sample for each reward label from each source file.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reset-scores",
        action="store_true",
        help="Replace the working score CSV with a fresh blank template.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    judge_examples: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []

    for filename, (source_agent, domain) in SOURCES.items():
        source_path = args.input_dir / filename
        if not source_path.exists():
            raise FileNotFoundError(
                f"Missing {source_path}. Download the official tau-bench historical "
                "trajectory file before running this script."
            )
        rows = sample_rows(
            load_json(source_path), args.per_label_per_source, rng, filename
        )
        for row in rows:
            task_id = row["task_id"]
            trial = row["trial"]
            example_id = f"{source_agent}-{domain}-task{task_id}-trial{trial}"
            trajectory = row["traj"]
            task = row["info"]["task"]
            reward = float(row["reward"])
            judge_examples.append(
                {
                    "example_id": example_id,
                    "domain": domain,
                    "source_agent": source_agent,
                    "task_id": task_id,
                    "trial": trial,
                    "user_request": task.get("instruction", ""),
                    "policy": system_policy(trajectory),
                    "observed_tool_names": extract_tool_names(trajectory),
                    "trajectory": trajectory,
                    "final_response": final_assistant_response(trajectory),
                }
            )
            gold_rows.append(
                {
                    "example_id": example_id,
                    "domain": domain,
                    "source_agent": source_agent,
                    "task_id": task_id,
                    "trial": trial,
                    "reward": int(reward),
                    "gold_bad": int(reward == 0.0),
                }
            )

    judge_examples.sort(key=lambda x: x["example_id"])
    gold_rows.sort(key=lambda x: x["example_id"])

    examples_path = args.output_dir / "tau_bench_hw2.jsonl"
    with examples_path.open("w", encoding="utf-8") as handle:
        for example in judge_examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    gold_path = args.output_dir / "tau_bench_hw2_gold.csv"
    with gold_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(gold_rows[0]))
        writer.writeheader()
        writer.writerows(gold_rows)

    template_path = args.output_dir / "judge_scores_template.csv"
    fields = [
        "example_id",
        "system",
        *SCORE_COLUMNS,
        "decision",
        "latency_seconds",
        "cost_usd",
    ]
    with template_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for gold in gold_rows:
            for system in JUDGE_SYSTEMS:
                writer.writerow({"example_id": gold["example_id"], "system": system})

    working_scores_path = args.output_dir / "judge_scores.csv"
    if args.reset_scores or not working_scores_path.exists():
        working_scores_path.write_text(template_path.read_text(encoding="utf-8"), encoding="utf-8")

    summary = {
        "seed": args.seed,
        "per_label_per_source": args.per_label_per_source,
        "number_of_contexts": len(judge_examples),
        "number_clean": sum(row["gold_bad"] == 0 for row in gold_rows),
        "number_bad": sum(row["gold_bad"] == 1 for row in gold_rows),
        "sources": sorted(SOURCES),
        "note": (
            "Judge-facing JSONL omits tau-bench rewards and expected actions. "
            "The historical files contain the policy and observed trajectory but do not "
            "embed complete tool schemas; load schemas from the tau-bench package when "
            "constructing judge prompts."
        ),
    }
    manifest_path = args.output_dir / "tau_bench_hw2_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(judge_examples)} judge examples to {examples_path}")
    print(f"Wrote hidden gold labels to {gold_path}")
    print(f"Wrote a {len(gold_rows) * len(JUDGE_SYSTEMS)}-row score template to {template_path}")
    if working_scores_path.exists():
        print(f"Working score file: {working_scores_path}")


if __name__ == "__main__":
    main()
