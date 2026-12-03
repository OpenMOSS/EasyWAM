"""Validation helpers for resumable RoboTwin evaluation results."""

from __future__ import annotations

import csv

from experiments.result_io import write_json_atomic

PHASES = ("clean", "random")


def summarize_results(output_dir, tasks, selected, episodes):
    from experiments.result_io import read_episode

    grouped = {}
    for job in episodes:
        key = (job["task_name"], job["phase"])
        grouped.setdefault(key, []).append(read_episode(output_dir, job))

    def rate(task, phase):
        records = grouped.get((task, phase))
        if records and all(record is not None for record in records):
            return sum(record["success"] for record in records) / len(records)
        return None

    phases = {phase for phase, _ in selected}
    rows = [(task, rate(task, "clean"), rate(task, "random")) for task in tasks]
    clean_scores = [row[1] for row in rows if row[1] is not None]
    random_scores = [row[2] for row in rows if row[2] is not None]
    clean_mean = sum(clean_scores) / len(clean_scores) if clean_scores else None
    random_mean = sum(random_scores) / len(random_scores) if random_scores else None
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task_name", "clean_success_rate", "random_success_rate"])
        writer.writerows(rows)
        writer.writerow(["__overall__", clean_mean, random_mean])
    payload = {
        "per_task": [
            {"task_name": task, "clean_success_rate": clean, "random_success_rate": random}
            for task, clean, random in rows
        ],
        "overall": {
            "complete": all(
                len(scores) == len(tasks)
                for phase, scores in zip(PHASES, (clean_scores, random_scores))
                if phase in phases
            ),
            "clean_mean_success_rate": clean_mean,
            "random_mean_success_rate": random_mean,
        },
    }
    write_json_atomic(output_dir / "summary.json", payload)
