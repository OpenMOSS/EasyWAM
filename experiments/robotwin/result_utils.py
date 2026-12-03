"""Validation helpers for resumable RoboTwin evaluation results."""

from __future__ import annotations

import csv
from pathlib import Path

from experiments.result_io import write_json_atomic

PHASES = ("clean", "random")


def _parse_success_rate(lines: list[str]) -> float:
    for line in reversed(lines):
        try:
            value = float(line.strip())
        except ValueError:
            continue
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Success rate is outside [0, 1]: {value}")
        return value
    raise ValueError("No success rate found.")


def _read_phase_rate(output_dir: Path, task: str, phase: str, episodes: int) -> float | None:
    path = output_dir / task / f"_result_{phase}.txt"
    try:
        with path.open(encoding="utf-8") as handle:
            if handle.readline().strip() != f"Episodes: {episodes}":
                return None
            return _parse_success_rate(handle.readlines())
    except (OSError, ValueError):
        return None


def valid_phase_result(output_dir: Path, task: str, phase: str, episodes: int) -> bool:
    return _read_phase_rate(output_dir, task, phase, episodes) is not None


def task_is_complete(
    output_dir: Path, task: str, episodes: int, *, phases: tuple[str, ...] = PHASES,
) -> bool:
    return all(valid_phase_result(output_dir, task, phase, episodes) for phase in phases)


def normalize_phase_result(
    phase_root: Path,
    *,
    previous_results: set[Path],
    canonical_result: Path,
    episodes: int,
) -> Path:
    results = {path.resolve() for path in phase_root.rglob("_result.txt")}
    created = results - previous_results
    if len(created) != 1:
        raise RuntimeError(
            f"Expected exactly one new RoboTwin result under {phase_root}, found {len(created)}."
        )
    result = created.pop()
    source = result.read_text(encoding="utf-8")
    _parse_success_rate(source.splitlines())
    canonical_result.parent.mkdir(parents=True, exist_ok=True)
    temporary = canonical_result.with_suffix(".tmp")
    temporary.write_text(f"Episodes: {episodes}\n{source}", encoding="utf-8")
    temporary.replace(canonical_result)
    return result


def summarize_results(
    output_dir: Path, tasks: list[str], episodes: int, *, phases: tuple[str, ...] = PHASES,
) -> None:
    rows = []
    for task in tasks:
        clean, random = (
            _read_phase_rate(output_dir, task, phase, episodes) if phase in phases else None
            for phase in PHASES
        )
        rows.append((task, clean, random))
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
