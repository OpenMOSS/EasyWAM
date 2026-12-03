"""Atomic JSON and JSONL output used by the benchmark managers and workers."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def _atomic_output(path, *, sync):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", encoding="utf-8", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            if sync:
                handle.flush()
                os.fsync(handle.fileno())
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json_atomic(path, payload, *, indent=2, newline=False, sync=True, **options):
    with _atomic_output(path, sync=sync) as handle:
        json.dump(payload, handle, indent=indent, **options)
        if newline:
            handle.write("\n")


def write_jsonl(path, records, *, sort_keys=False):
    with _atomic_output(path, sync=True) as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=sort_keys) + "\n")


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def episode_jobs(task, count, max_steps, protocol):
    if count < 1 or max_steps < 1:
        raise ValueError("Episode count and horizon must be positive.")
    for index in range(count):
        yield {
            **task,
            "episode_id": index,
            "episode_protocol": protocol,
            "max_steps": max_steps,
        }


def prepare_episodes(output, jobs):
    output = Path(output)
    path = output / "episodes.jsonl"
    jobs = list(jobs)
    if not jobs or len({_identity(job) for job in jobs}) != len(jobs):
        raise ValueError("Expected a nonempty manifest with distinct episode identities.")
    if path.is_file():
        if [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] != jobs:
            raise ValueError(f"Episode manifest differs from {path}; use a new output directory.")
    else:
        if (output / "manager_config.yaml").exists():
            raise ValueError(f"{output} predates episode results. Use a new output directory.")
        write_jsonl(path, jobs, sort_keys=True)
    return jobs


def _identity(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def episode_path(output, job):
    return Path(output) / "episodes" / f"{_identity(job)}.json"


def read_episode(output, job):
    try:
        payload = json.loads(episode_path(output, job).read_text(encoding="utf-8"))
        if (
            payload["job"] == job
            and type(payload["success"]) is bool
            and type(payload["steps"]) is int
            and 0 <= payload["steps"] <= job["max_steps"]
            and type(payload["duration"]) in (int, float)
            and math.isfinite(payload["duration"])
            and payload["duration"] >= 0
            and payload["termination"] in {"success", "horizon", "simulator_done", "group_success"}
            and (payload["termination"] != "horizon" or payload["steps"] == job["max_steps"])
        ):
            return payload
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def write_episode(output, job, result):
    write_json_atomic(episode_path(output, job), {**result, "job": job})


def aggregate_episodes(output, jobs, destination, metadata):
    records = [read_episode(output, job) for job in jobs]
    if any(record is None for record in records):
        destination.unlink(missing_ok=True)
        return
    success = [job["episode_id"] for job, record in zip(jobs, records) if record["success"]]
    failures = [job["episode_id"] for job, record in zip(jobs, records) if not record["success"]]
    psnr = [record["future_video_psnr_mean"] for record in records if record.get("future_video_psnr_mean") is not None]
    result = {
        **metadata,
        "task_description": records[0]["task_description"],
        "total_episodes": len(jobs),
        "successes": len(success),
        "success_episodes": success,
        "failure_episodes": failures,
        "duration": sum(record["duration"] for record in records),
    }
    if psnr:
        result["future_video_psnr_mean"] = sum(psnr) / len(psnr)
    write_json_atomic(destination, result)
