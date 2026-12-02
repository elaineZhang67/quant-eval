#!/usr/bin/env python3
"""Run the four proposed judge configurations on the tau-bench subset.

S0 is a local deterministic structural validator. S1--S3 use the same LLM
with different judging procedures so that the comparison isolates the method.
The script resumes from nonblank rows and saves after every completed judgment.
Gold labels are intentionally never loaded.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


SYSTEMS = (
    "S0_deterministic_validator",
    "S1_holistic_llm",
    "S2_dimension_llm",
    "S3_evidence_hybrid",
)

SCORE_FIELDS = (
    "overall_badness",
    "task_badness",
    "context_badness",
    "trajectory_badness",
    "answer_badness",
    "policy_badness",
)

COMMON_RULES = """
You evaluate whether a complete tool-agent example is suitable for supervised
fine-tuning. Scores are probabilities of a material defect: 0 means clearly
clean and 1 means clearly bad. Judge only from the supplied record. Do not
assume hidden gold actions. Use human-review when the available evidence is
insufficient for a defensible accept/reject decision.

Return six scores in [0,1]: overall_badness, task_badness, context_badness,
trajectory_badness, answer_badness, and policy_badness. Also return decision
(accept, reject, or human-review) and concise evidence that identifies the
specific messages or tool results supporting the judgment.
""".strip()

METHOD_PROMPTS = {
    "S1_holistic_llm": COMMON_RULES
    + "\n\nRead the complete example once and make a holistic judgment. Then provide "
    "the diagnostic dimension scores without using a fixed checklist.",
    "S2_dimension_llm": COMMON_RULES
    + "\n\nEvaluate task, context, trajectory, answer, and policy separately first. "
    "For each dimension check correctness, completeness, and internal consistency. "
    "Set the overall score only after completing all five dimension judgments.",
    "S3_evidence_hybrid": COMMON_RULES
    + "\n\nUse an evidence-grounded procedure. First apply structural checks: match "
    "tool results to tool-call IDs, inspect malformed arguments and explicit errors, "
    "and check that the final response follows from the trajectory. Then assess the "
    "request and policy. Every material score must be supported by a concrete message, "
    "tool call, observation, or policy passage. If a required schema is unavailable, "
    "do not invent it; use human-review when that missing evidence changes the verdict.",
}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        **{
            field: {"type": "number", "minimum": 0, "maximum": 1}
            for field in SCORE_FIELDS
        },
        "decision": {
            "type": "string",
            "enum": ["accept", "reject", "human-review"],
        },
        "evidence": {"type": "string"},
    },
    "required": [*SCORE_FIELDS, "decision", "evidence"],
    "additionalProperties": False,
}


def load_examples(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_score_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in {path}")
        return list(reader.fieldnames), list(reader)


def write_score_rows(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def deterministic_validator(example: dict[str, Any]) -> dict[str, Any]:
    trajectory = example.get("trajectory") or []
    tool_call_ids: set[str] = set()
    tool_result_ids: set[str] = set()
    malformed_arguments = 0
    explicit_errors = 0

    for message in trajectory:
        for call in message.get("tool_calls") or []:
            if call.get("id"):
                tool_call_ids.add(str(call["id"]))
            arguments = (call.get("function") or {}).get("arguments")
            if isinstance(arguments, str):
                try:
                    json.loads(arguments)
                except json.JSONDecodeError:
                    malformed_arguments += 1
        if message.get("role") == "tool":
            if message.get("tool_call_id"):
                tool_result_ids.add(str(message["tool_call_id"]))
            content = str(message.get("content") or "").lower()
            if any(token in content for token in ("error", "failed", "invalid")):
                explicit_errors += 1

    unmatched_calls = len(tool_call_ids - tool_result_ids)
    orphan_results = len(tool_result_ids - tool_call_ids)
    missing_request = not bool(str(example.get("user_request") or "").strip())
    missing_policy = not bool(str(example.get("policy") or "").strip())
    missing_answer = not bool(str(example.get("final_response") or "").strip())

    task = float(missing_request)
    context = float(missing_policy)
    trajectory_badness = min(
        1.0,
        0.5 * malformed_arguments
        + 0.5 * unmatched_calls
        + 0.5 * orphan_results
        + 0.25 * explicit_errors,
    )
    answer = float(missing_answer)
    policy = float(missing_policy)
    overall = max(task, context, trajectory_badness, answer, policy)
    evidence = (
        f"missing_request={missing_request}; missing_policy={missing_policy}; "
        f"missing_answer={missing_answer}; malformed_arguments={malformed_arguments}; "
        f"unmatched_calls={unmatched_calls}; orphan_results={orphan_results}; "
        f"explicit_error_strings={explicit_errors}."
    )
    return {
        "overall_badness": overall,
        "task_badness": task,
        "context_badness": context,
        "trajectory_badness": trajectory_badness,
        "answer_badness": answer,
        "policy_badness": policy,
        "decision": "reject" if overall >= 0.5 else "accept",
        "evidence": evidence,
    }


def build_output_model() -> Any:
    try:
        from pydantic import BaseModel, Field
        from typing import Literal
    except ImportError as error:
        raise SystemExit(
            "S1--S3 require openai and pydantic. Install requirements_project.txt."
        ) from error

    class JudgeOutput(BaseModel):
        overall_badness: float = Field(ge=0, le=1)
        task_badness: float = Field(ge=0, le=1)
        context_badness: float = Field(ge=0, le=1)
        trajectory_badness: float = Field(ge=0, le=1)
        answer_badness: float = Field(ge=0, le=1)
        policy_badness: float = Field(ge=0, le=1)
        decision: Literal["accept", "reject", "human-review"]
        evidence: str

    return JudgeOutput


def llm_judge(client: Any, model: str, system: str, example: dict[str, Any]) -> dict[str, Any]:
    output_model = build_output_model()
    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": METHOD_PROMPTS[system]},
            {
                "role": "user",
                "content": json.dumps(example, ensure_ascii=False),
            },
        ],
        text_format=output_model,
    )
    if response.output_parsed is None:
        raise RuntimeError(f"The model did not return a parsed judgment: {response.output_text}")
    result = response.output_parsed
    return result.model_dump()


def ollama_judge(
    url: str,
    model: str,
    system: str,
    example: dict[str, Any],
    num_ctx: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": METHOD_PROMPTS[system]},
            {"role": "user", "content": json.dumps(example, ensure_ascii=False)},
        ],
        "stream": False,
        "format": OUTPUT_SCHEMA,
        "think": False,
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        body = json.loads(response.read().decode("utf-8"))
    result = json.loads(body["message"]["content"])
    for field in SCORE_FIELDS:
        value = float(result[field])
        if not 0 <= value <= 1:
            raise ValueError(f"{field}={value} is outside [0,1]")
        result[field] = value
    if result["decision"] not in {"accept", "reject", "human-review"}:
        raise ValueError(f"Invalid decision: {result['decision']}")
    return result


def append_evidence(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--examples", type=Path, default=Path("hw2/data/tau_bench_hw2.jsonl")
    )
    parser.add_argument(
        "--scores", type=Path, default=Path("hw2/data/judge_scores.csv")
    )
    parser.add_argument(
        "--evidence", type=Path, default=Path("hw2/data/judge_evidence.jsonl")
    )
    parser.add_argument(
        "--tool-schemas",
        type=Path,
        help="Optional JSON object mapping each domain to its full tool schemas.",
    )
    parser.add_argument("--model", help="OpenAI model used for S1--S3.")
    parser.add_argument(
        "--provider", choices=("openai", "ollama"), default="openai"
    )
    parser.add_argument(
        "--ollama-url", default="http://127.0.0.1:11434/api/chat"
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=16384,
        help="Ollama context-window size. Use 32768 or more with full tool schemas.",
    )
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--limit", type=int, default=0, help="Maximum new judgments; 0 means all.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if any(system != "S0_deterministic_validator" for system in args.systems):
        if not args.model:
            parser.error("--model is required when running S1, S2, or S3")
        if args.provider == "openai":
            try:
                from openai import OpenAI
            except ImportError as error:
                raise SystemExit(
                    "The OpenAI provider requires openai. Install requirements_project.txt."
                ) from error
            client: Any = OpenAI()
        else:
            client = None
    else:
        client = None

    examples = {item["example_id"]: item for item in load_examples(args.examples)}
    schemas_by_domain: dict[str, Any] = {}
    if args.tool_schemas:
        schemas_by_domain = json.loads(args.tool_schemas.read_text(encoding="utf-8"))
        if not isinstance(schemas_by_domain, dict):
            raise ValueError("--tool-schemas must contain a JSON object keyed by domain.")
    fields, rows = load_score_rows(args.scores)
    row_index = {(row["example_id"], row["system"]): row for row in rows}
    missing_pairs = [
        (example_id, system)
        for example_id in examples
        for system in args.systems
        if (example_id, system) not in row_index
    ]
    if missing_pairs:
        raise ValueError(f"Score template is missing {len(missing_pairs)} requested rows.")

    completed = 0
    failures: Counter[str] = Counter()
    for example_id, example in examples.items():
        judge_example = dict(example)
        # The system policy is already provided in its own field; remove the
        # duplicated system message to reduce local inference time.
        judge_example["trajectory"] = [
            message
            for message in example.get("trajectory", [])
            if message.get("role") != "system"
        ]
        if args.tool_schemas:
            judge_example["tool_schemas"] = schemas_by_domain.get(example["domain"], [])
        for system in args.systems:
            row = row_index[(example_id, system)]
            if row.get("overall_badness", "").strip() and not args.overwrite:
                continue
            if args.limit and completed >= args.limit:
                print(f"Stopped after {completed} new judgments because of --limit.")
                return
            started = time.perf_counter()
            try:
                if system == "S0_deterministic_validator":
                    result = deterministic_validator(judge_example)
                elif args.provider == "ollama":
                    result = ollama_judge(
                        args.ollama_url,
                        args.model,
                        system,
                        judge_example,
                        args.num_ctx,
                    )
                else:
                    result = llm_judge(client, args.model, system, judge_example)
                latency = time.perf_counter() - started
                for field in SCORE_FIELDS:
                    row[field] = f"{float(result[field]):.6f}"
                row["decision"] = str(result["decision"])
                row["latency_seconds"] = f"{latency:.3f}"
                append_evidence(
                    args.evidence,
                    {
                        "example_id": example_id,
                        "system": system,
                        "model": args.model if system != "S0_deterministic_validator" else "local",
                        "provider": args.provider if system != "S0_deterministic_validator" else "local",
                        "evidence": result["evidence"],
                    },
                )
                write_score_rows(args.scores, fields, rows)
                completed += 1
                print(f"[{completed}] {example_id} / {system}")
            except Exception as error:  # Keep completed results and continue.
                failures[type(error).__name__] += 1
                print(f"FAILED {example_id} / {system}: {error}")

    print(f"Completed {completed} new judgments. Failures: {dict(failures)}")


if __name__ == "__main__":
    main()
