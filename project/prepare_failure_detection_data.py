"""Prepare task-disjoint judge inputs without inference or label-based sampling."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HW2 = ROOT.parent / "hw2"
SEED = 20261201
SOURCES = {
    "gpt-4o-airline.json": ("gpt-4o", "airline"),
    "gpt-4o-retail.json": ("gpt-4o", "retail"),
    "sonnet-35-new-airline.json": ("claude-3.5-sonnet", "airline"),
    "sonnet-35-new-retail.json": ("claude-3.5-sonnet", "retail"),
}


def example_id(model, domain, row):
    return f"{model}-{domain}-task{row['task_id']}-trial{row['trial']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["all-remaining", "balanced"], default="all-remaining")
    args = parser.parse_args()
    out = ROOT / ("failure_detection_data_516" if args.scope == "all-remaining"
                  else "failure_detection_data")
    rng = random.Random(SEED)
    dev = [json.loads(line) for line in (HW2 / "data/tau_bench_hw2.jsonl").read_text().splitlines()]
    excluded = {(r["domain"], int(r["task_id"])) for r in dev}
    grouped = defaultdict(lambda: defaultdict(list))
    hashes = {}
    for filename, (model, domain) in SOURCES.items():
        path = HW2 / "data/tau_bench" / filename
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in json.loads(path.read_text()):
            grouped[(domain, int(row["task_id"]))][model].append(row)

    selected = []
    for domain in ["airline", "retail"]:
        tasks = sorted(key for key in grouped if key[0] == domain and key not in excluded)
        assert len(tasks) >= 32
        chosen = tasks if args.scope == "all-remaining" or len(tasks) == 32 else rng.sample(tasks, 32)
        for key in sorted(chosen):
            for model in ["gpt-4o", "claude-3.5-sonnet"]:
                trials = sorted(grouped[key][model], key=lambda row: row["trial"])
                # Sample indices using task, source and trial IDs only, never rewards.
                for row in rng.sample(trials, 2):
                    selected.append((model, domain, row))
    selected.sort(key=lambda item: example_id(*item))
    expected = 516 if args.scope == "all-remaining" else 256
    assert len(selected) == expected
    assert len({example_id(*item) for item in selected}) == expected
    assert all((domain, int(row["task_id"])) not in excluded for _, domain, row in selected)

    inputs, labels, index = [], [], []
    for model, domain, row in selected:
        eid = example_id(model, domain, row)
        trace = row["traj"]
        policy = next((m.get("content", "") for m in trace if m["role"] == "system"), "")
        final = next((m["content"] for m in reversed(trace)
                      if m["role"] == "assistant" and m.get("content")), "")
        record = {
            "example_id": eid, "domain": domain, "source_agent": model,
            "task_id": row["task_id"], "trial": row["trial"],
            "user_request": row["info"]["task"].get("instruction", ""),
            "policy": policy, "trajectory": trace, "final_response": final,
        }
        inputs.append(record)
        reward = float(row["reward"])
        assert reward in (0, 1)
        labels.append({"example_id": eid, "reward": int(reward), "failure": int(reward == 0)})
        index.append({"example_id": eid, "domain": domain, "source_agent": model,
                      "task_id": row["task_id"], "trial": row["trial"]})

    out.mkdir(exist_ok=True)
    contents = {
        "test_inputs.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in inputs),
        "development_inputs.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev),
    }
    import io
    for name, rows in [("test_labels.csv", labels), ("test_index.csv", index)]:
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        contents[name] = buffer.getvalue()

    # Reserve an unbiased audit subset: one trial from each of 20 tasks/domain.
    audit_rng = random.Random(SEED + 1)
    audit_ids = []
    for domain in ["airline", "retail"]:
        tasks = sorted({r["task_id"] for r in inputs if r["domain"] == domain})
        for task in audit_rng.sample(tasks, 20):
            candidates = [r["example_id"] for r in inputs
                          if r["domain"] == domain and r["task_id"] == task]
            audit_ids.append(audit_rng.choice(candidates))
    contents["blind_audit_ids.json"] = json.dumps(sorted(audit_ids), indent=2) + "\n"

    # Save sampling provenance without exposing label distribution to prompt tuning.
    manifest = {
        "version": "failure-detection-" + args.scope + "-v1", "seed": SEED,
        "selection_uses_rewards": False, "test_trajectories": len(inputs),
        "test_tasks": len({(r["domain"], r["task_id"]) for r in inputs}),
        "per_domain": dict(Counter(r["domain"] for r in inputs)),
        "per_task": {"gpt-4o": 2, "claude-3.5-sonnet": 2},
        "excluded_development_tasks": [list(k) for k in sorted(excluded)],
        "development_trajectories": len(dev), "blind_audit_trajectories": len(audit_ids),
        "source_sha256": hashes,
        "file_sha256": {name: hashlib.sha256(text.encode()).hexdigest()
                        for name, text in contents.items()},
        "status": "inputs prepared; inference not run",
        "judge_input_rule": "Strip example_id/source_agent/task_id/trial metadata before inference. "
                            "Never load test_labels.csv or raw benchmark expected actions in inference.",
    }
    contents["manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    for name, text in contents.items():
        target = out / name
        if target.exists() and target.read_bytes() != text.encode():
            raise RuntimeError(f"Existing split differs: {target}")
    for name, text in contents.items():
        (out / name).write_bytes(text.encode())
    print(json.dumps({"test": len(inputs), "tasks": manifest["test_tasks"],
                      "domains": dict(Counter(r["domain"] for r in inputs)),
                      "dev_overlap": 0, "audit": len(audit_ids)}, indent=2))


if __name__ == "__main__":
    main()
