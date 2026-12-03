"""Result validation for the published RoboDojo simulation protocol."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def result_parent(root: Path, task_name: str, env_cfg_type: str, seed: int, tag: str) -> Path:
    return (
        root / "eval_result" / "RoboDojo" / task_name / "easywam_policy"
        / env_cfg_type / f"{seed}_ckpt_name={tag},action_type=joint"
    )


def valid_result(path: Path, expected: int) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        details = payload["details"]
        if not isinstance(details, dict) or len(details) < expected:
            return False
        if int(payload["eval_time"]) < expected:
            return False
        entries = sorted((int(key), item) for key, item in details.items())
        for expected_index, (index, item) in enumerate(entries[:expected]):
            if expected_index != index:
                return False
            if not isinstance(item, dict) or not isinstance(item.get("success"), bool):
                return False
            score = float(item["score"])
            if not 0.0 <= score <= 1.0:
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False


def archived_result(output_dir: Path, job: dict) -> Path:
    return output_dir / "results" / job["task_name"] / f"seed{job['seed']}.json"


def _summarize_jobs(output_dir: Path, jobs: list[dict]) -> list[dict]:
    rows = []
    for job in jobs:
        count = job["episodes"]
        result = archived_result(output_dir, job)
        if not valid_result(result, count):
            rows.append({**job, "complete": False, "result_path": None})
            continue
        payload = json.loads(result.read_text(encoding="utf-8"))
        details = [item for _, item in sorted(
            (int(key), item) for key, item in payload["details"].items()
        )[:count]]
        rows.append({
            **job,
            "complete": True,
            "success_rate": 100.0 * sum(bool(item["success"]) for item in details) / count,
            "score": 100.0 * sum(float(item["score"]) for item in details) / count,
            "result_path": str(result),
        })
    return rows


def summarize_results(output_dir: Path, jobs: list[dict]) -> list[dict]:
    rows = _summarize_jobs(output_dir, jobs)
    output_dir.mkdir(parents=True, exist_ok=True)
    by_task: dict[tuple[str, int], dict[str, dict]] = {}
    for row in rows:
        base = row["task_name"].removesuffix("_random")
        by_task.setdefault((base, row["seed"]), {})[
            "random" if row["task_name"].endswith("_random") else "standard"
        ] = row
    per_task = []
    for (task_name, seed), phases in sorted(by_task.items()):
        if "standard" not in phases and "random" in phases:
            entry = phases["random"]
            per_task.append({
                "task_name": entry["task_name"], "dimension": entry["dimension"],
                "seed": seed, "complete": entry["complete"],
                **({"success_rate": entry["success_rate"], "score": entry["score"]}
                   if entry["complete"] else {}),
            })
            continue
        required = ("standard", "random") if phases.get("standard", {}).get("dimension") == "generalization" else ("standard",)
        if not all(phases.get(name, {}).get("complete") for name in required):
            per_task.append({"task_name": task_name, "seed": seed, "complete": False})
            continue
        entries = [phases[name] for name in required]
        count = sum(entry["episodes"] for entry in entries)
        per_task.append({
            "task_name": task_name, "dimension": entries[0]["dimension"], "seed": seed,
            "complete": True,
            "success_rate": sum(entry["success_rate"] * entry["episodes"] for entry in entries) / count,
            "score": sum(entry["score"] * entry["episodes"] for entry in entries) / count,
        })
    dimension_scores = {}
    for dimension in sorted({row["dimension"] for row in per_task if row["complete"]}):
        values = [row for row in per_task if row["complete"] and row["dimension"] == dimension]
        by_seed_values: dict[int, list[dict]] = {}
        for row in values:
            by_seed_values.setdefault(row["seed"], []).append(row)
        dimension_scores[dimension] = {
            metric: sum(
                sum(row[metric] for row in seed_rows) / len(seed_rows)
                for seed_rows in by_seed_values.values()
            ) / len(by_seed_values)
            for metric in ("success_rate", "score")
        } | {
            "completed_cells": len(values),
        }
    complete_cells = [row for row in per_task if row["complete"]]
    seed_dimensions: dict[int, dict[str, list[dict]]] = {}
    for row in complete_cells:
        seed_dimensions.setdefault(row["seed"], {}).setdefault(row["dimension"], []).append(row)
    seed_overall = []
    for dimension_rows in seed_dimensions.values():
        seed_overall.append({
            metric: sum(
                sum(row[metric] for row in values) / len(values)
                for values in dimension_rows.values()
            ) / len(dimension_rows)
            for metric in ("success_rate", "score")
        })
    summary = {
        "jobs": rows,
        "per_task_seed": per_task,
        "dimensions": dimension_scores,
        "overall": {
            "completed_cells": len(complete_cells),
            "expected_cells": len(per_task),
            "complete": len(complete_cells) == len(per_task),
            "success_rate": (
                sum(row["success_rate"] for row in seed_overall) / len(seed_overall)
                if seed_overall else None
            ),
            "score": (
                sum(row["score"] for row in seed_overall) / len(seed_overall)
                if seed_overall else None
            ),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("task_name", "dimension", "seed", "episodes", "complete", "success_rate", "score", "result_path"))
        for row in rows:
            writer.writerow((
                row["task_name"], row["dimension"], row["seed"], row["episodes"],
                row["complete"], row.get("success_rate", ""), row.get("score", ""),
                row.get("result_path") or "",
            ))
    return rows


def write_official_summary(root: Path) -> None:
    summary_env = os.environ.copy()
    summary_env["ROBODOJO_EVAL_ROOT"] = str(root / "eval_result/RoboDojo")
    subprocess.run(
        [sys.executable, str(root / "scripts/internal/summarize_result.py")],
        cwd=root, env=summary_env, check=True,
    )
    print(f"Official summary: {root / 'eval_result/RoboDojo/_summary.md'}")


def archive_result(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(source.read_bytes())
    temporary.replace(destination)
