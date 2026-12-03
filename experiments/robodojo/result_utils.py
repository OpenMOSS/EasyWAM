"""RoboDojo layout records and per-task/per-suite metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from experiments.result_io import write_json_atomic


def result_parent(root: Path, task_name: str, env_cfg_type: str, seed: int, tag: str) -> Path:
    return (
        root / "eval_result" / "RoboDojo" / task_name / "easywam_policy"
        / env_cfg_type / f"{seed}_ckpt_name={tag},action_type=joint"
    )


def _valid_terminal(row):
    return (
        isinstance(row, dict) and type(row.get("success")) is bool
        and type(row.get("roboscope_steps")) is int and row["roboscope_steps"] >= 0
        and type(row.get("score")) in (int, float) and 0 <= row["score"] <= 1
    )


def read_native_results(path, layout_ids):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = list(payload["details"].values())
    if (
        payload["eval_time"] != len(layout_ids) or not all(_valid_terminal(row) for row in rows)
        or sorted(row.get("layout_id", -1) for row in rows) != layout_ids
    ):
        raise ValueError(f"Invalid RoboDojo results for layouts {layout_ids} in {path}.")
    return rows


def layout_result_path(output, job):
    return output / "episodes" / job["task_name"] / f"{job['layout_id']:04d}.json"


def read_layout(output, job):
    try:
        row = json.loads(layout_result_path(output, job).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if _valid_terminal(row) and row.get("job") == job:
        return row
    return None


def summarize_results(output_dir, tasks, identities):
    def summarize(expected, records):
        count = len(records)
        successes = sum(record["success"] for record in records)
        return {
            "expected_episodes": expected, "completed_episodes": count, "successes": successes,
            "steps": sum(record["roboscope_steps"] for record in records),
            "success_rate": successes / count if count else None,
            "mean_score": sum(record["score"] for record in records) / count if count else None,
            "complete": count == expected,
        }

    per_task = []
    per_suite = {}
    for task in tasks:
        count = task["episodes"]
        records = [
            read_layout(output_dir, identities[task["task_name"], layout])
            for layout in range(count)
        ]
        completed = [record for record in records if record is not None]
        per_task.append({**task, **summarize(count, completed)})
        expected, suite_records = per_suite.setdefault(task["suite"], ([], []))
        expected.append(count)
        suite_records.extend(completed)

    payload = {
        "suites": {
            name: summarize(sum(expected), records)
            for name, (expected, records) in per_suite.items()
        },
        "per_task": per_task,
    }
    write_json_atomic(output_dir / "summary.json", payload)
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_task[0]))
        writer.writeheader()
        writer.writerows(per_task)
    return per_task
