"""Hydra launcher for independent VLABench simulators and batched model servers."""
from __future__ import annotations

import json
import math
import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import hydra
from omegaconf import OmegaConf

from experiments.rollout_pool import (
    build_pool_slots,
    evaluation_directory,
    free_port,
    resolve_gpu_ids,
    run_eval_preflight,
    run_client_pool,
    terminate_process_groups,
)
from experiments.vlabench.eval_vlabench_worker import DONE_MARKER
from experiments.vlabench.vlabench_utils import build_jobs, make_manifest, upstream_identity
from experiments.vlabench.result_utils import is_complete, result_path, summarize_results, write_json_atomic
from easywam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


def _wait_ready(process, url, timeout):
    from experiments.vlabench.vlabench_utils import PolicyClient
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Policy server exited with code {process.returncode}")
        try:
            client = PolicyClient(url, timeout=1)
            try:
                if client.call("ping") == "pong":
                    return
            finally:
                client.close()
        except (OSError, TimeoutError):
            time.sleep(.2)
    raise TimeoutError(f"Server startup timed out: {url}")


def run(cfg):
    ev, multi = cfg.EVALUATION, cfg.MULTIRUN
    output = Path(str(ev.output_dir)).expanduser().resolve()
    root = Path(str(ev.vlabench_root)).expanduser().resolve()
    jobs = build_jobs(root, list(ev.tracks), None if ev.tasks is None else list(ev.tasks),
                      num_trials=ev.num_trials, seed=int(cfg.seed),
                      custom_track_file=ev.custom_track_file)
    upstream = upstream_identity(root)
    with evaluation_directory(output, cfg, check_config=False):
        return _run_locked(cfg, output, root, jobs, upstream)


def _run_locked(cfg, output, root, jobs, upstream):
    ev, multi = cfg.EVALUATION, cfg.MULTIRUN
    if bool(multi.create_only):
        if (output / "manifest.json").exists():
            raise ValueError("create_only requires an output directory without an existing experiment")
        output.mkdir(parents=True, exist_ok=True)
        write_json_atomic(output / "tasks.json", jobs)
        write_json_atomic(output / "upstream.json", upstream)
        OmegaConf.save(OmegaConf.to_container(cfg, resolve=True), output / "manager_config.yaml")
        return {"created_jobs": len(jobs), "output_dir": str(output)}

    if cfg.ckpt is None:
        raise ValueError("ckpt is required except in create_only mode")
    manifest = make_manifest(cfg, jobs, upstream)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Output directory belongs to another experiment; choose a new output_dir")
    fingerprint = manifest["fingerprint"]
    # Validate resource settings before writing any run artifacts.
    batch_size = int(multi.inference_batch_size)
    if batch_size <= 0:
        raise ValueError("MULTIRUN.inference_batch_size must be positive.")
    if ev.video_mode not in {"none", "all", "failures"}:
        raise ValueError("video_mode must be none, all or failures")
    if ev.render_backend not in {"osmesa", "egl", "glfw"}:
        raise ValueError("render_backend must be osmesa, egl or glfw")
    timeout_keys = ("startup_timeout_seconds", "episode_timeout_seconds", "request_timeout_seconds")
    timeouts = [float(ev[key]) for key in timeout_keys]
    if any(not math.isfinite(value) or value <= 0 for value in timeouts):
        raise ValueError("Timeouts must be finite and positive.")
    pending = [job for job in jobs if not is_complete(output, job, fingerprint)]
    simulator_python = sys.executable if ev.sim_python is None else str(ev.sim_python)
    if "/" in simulator_python:
        simulator_python = str(Path(simulator_python).expanduser().absolute())
    if pending:
        environment = dict(os.environ, MUJOCO_GL=str(ev.render_backend),
                           VLABENCH_ROOT=str(root / "VLABench"))
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), environment.get("PYTHONPATH"))))
        run_eval_preflight(
            [simulator_python, "-c", "from VLABench.envs import load_env"], env=environment,
        )
    cpu_mode = str(ev.device) == "cpu"
    gpu_ids = [0] if cpu_mode else resolve_gpu_ids(num_gpus=int(multi.num_gpus), gpu_ids=multi.gpu_ids)
    slots, env_slots = build_pool_slots(
        gpu_ids, workers_per_gpu=int(multi.workers_per_gpu),
        sim_envs_per_gpu=multi.sim_envs_per_gpu, pending_jobs=len(pending),
    )
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(manifest_path, manifest)
    write_json_atomic(output / "tasks.json", jobs)
    OmegaConf.save(OmegaConf.to_container(cfg, resolve=True), output / "manager_config.yaml")
    if not pending:
        result = summarize_results(output, jobs, fingerprint)
        if not result["overall"]["complete"]:
            raise RuntimeError(f"VLABench run incomplete; inspect {output / 'summary.json'}")
        return result
    (output / "workers").mkdir(exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    processes, handles, urls = [], [], []
    simulator_processes: dict[int, subprocess.Popen] = {}
    simulator_lock = threading.Lock()
    stopping = threading.Event()

    def _close_slot_worker(slot_index: int) -> None:
        with simulator_lock:
            process = simulator_processes.pop(slot_index, None)
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        terminate_process_groups([process])
        if process.stdout is not None:
            try:
                process.stdout.close()
            except OSError:
                pass

    def _ensure_slot_worker(slot) -> subprocess.Popen:
        with simulator_lock:
            existing = simulator_processes.get(slot.worker_index)
            if existing is not None and existing.poll() is None:
                return existing
            if stopping.is_set():
                raise RuntimeError("Evaluation interrupted")
            command = [
                simulator_python, "-u", str(ROOT / "experiments/vlabench/eval_vlabench_worker.py"),
                "--root", str(root),
                "--request-timeout", str(ev.request_timeout_seconds),
                "--gripper-threshold", str(ev.gripper_threshold),
                "--gripper-width", str(ev.gripper_width),
                "--video-mode", str(ev.video_mode),
            ]
            if ev.episode_horizon is not None:
                command.extend(["--horizon", str(ev.episode_horizon)])
            environment = os.environ.copy()
            environment.update(MUJOCO_GL=str(ev.render_backend), PYTHONUNBUFFERED="1",
                               CUDA_VISIBLE_DEVICES="", VLABENCH_ROOT=str(root / "VLABench"))
            if not cpu_mode and ev.render_backend == "egl":
                environment["MUJOCO_EGL_DEVICE_ID"] = str(slot.gpu_id)
            process = subprocess.Popen(
                command, cwd=ROOT, env=environment,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                bufsize=0, start_new_session=True,
            )
            simulator_processes[slot.worker_index] = process
            return process

    def run_one(slot, _index, job, url, server):
        if stopping.is_set():
            raise RuntimeError("Evaluation interrupted")
        if is_complete(output, job, fingerprint):
            return
        destination = result_path(output, job)
        key = f"{job['track']}_{job['task_name']}_{job['episode_id']:04d}"
        job_file = output / "workers" / f"{key}.json"
        write_json_atomic(job_file, job)
        process = _ensure_slot_worker(slot)
        deadline = time.monotonic() + float(ev.episode_timeout_seconds)
        spec = {
            "job": str(job_file),
            "result": str(destination),
            "server": url,
            "fingerprint": fingerprint,
        }
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write((json.dumps(spec) + "\n").encode("utf-8"))
            process.stdin.flush()
            stdout_fd = process.stdout.fileno()
            buffer = bytearray()
            done = False
            with (output / "logs" / f"{key}.log").open("a", encoding="utf-8") as log:
                while not done:
                    if stopping.is_set() or server.poll() is not None:
                        raise RuntimeError("VLABench evaluation or policy server stopped.")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Simulator episode timed out")
                    ready, _, _ = select.select([stdout_fd], [], [], min(1.0, remaining))
                    if not ready:
                        if process.poll() is not None:
                            raise RuntimeError(f"Simulator exited (exit={process.returncode}); see {key}.log")
                        continue
                    chunk = os.read(stdout_fd, 4096)
                    if not chunk:
                        code = process.poll()
                        raise RuntimeError(f"Simulator closed stdout (exit={code}); see {key}.log")
                    buffer.extend(chunk)
                    while (newline := buffer.find(b"\n")) != -1:
                        line = bytes(buffer[:newline + 1]).decode("utf-8", errors="replace")
                        del buffer[:newline + 1]
                        log.write(line)
                        log.flush()
                        if line.startswith(DONE_MARKER):
                            outcome = json.loads(line[len(DONE_MARKER):])
                            if not outcome.get("ok"):
                                raise RuntimeError(outcome.get("error", f"Simulator failed; see {key}.log"))
                            done = True
                            break
        except BaseException:
            _close_slot_worker(slot.worker_index)
            raise
        if not is_complete(output, job, fingerprint):
            _close_slot_worker(slot.worker_index)
            raise RuntimeError(f"Simulator did not complete; see {key}.log")

    def record_error(_index, job, error):
        if not is_complete(output, job, fingerprint):
            write_json_atomic(result_path(output, job), {
                **{k: v for k, v in job.items() if k != "episode_config"},
                "status": "error", "error": str(error), "attempts": 2, "fingerprint": fingerprint,
            })

    def abort():
        stopping.set()
        with simulator_lock:
            active = list(simulator_processes.values())
            simulator_processes.clear()
        for process in active:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
        terminate_process_groups(active)

    mps = None
    if not cpu_mode:
        policy_counts: dict[int, int] = {}
        for slot in slots:
            policy_counts[slot.gpu_id] = policy_counts.get(slot.gpu_id, 0) + 1
        if any(c > 1 for c in policy_counts.values()):
            from experiments.cuda_mps import CudaMpsSession

            mps = CudaMpsSession(gpu_ids=list(policy_counts), log_dir=output / "logs" / "mps")
            mps.start()

    try:
        for slot in slots:
            config = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            config.ckpt = manifest["checkpoint"]
            config.EVALUATION.dataset_stats_path = manifest["dataset_stats"]
            config.EVALUATION.device = "cpu" if str(ev.device) == "cpu" else "cuda:0"
            config_path = output / "workers" / f"model_{slot.worker_index}.yaml"
            OmegaConf.save(config, config_path)
            port = free_port()
            log = (output / "logs" / f"model_{slot.worker_index}.log").open("a")
            handles.append(log)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES="" if cpu_mode else str(slot.gpu_id),
                       PYTHONUNBUFFERED="1")
            if mps is not None:
                env.update(mps.client_env(slot.gpu_id))
            process = subprocess.Popen([sys.executable, str(ROOT / "experiments/vlabench/policy.py"),
                                        "--config", str(config_path), "--port", str(port)],
                                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            processes.append(process)
            url = f"ws://127.0.0.1:{port}"
            urls.append(url)
        for process, url in zip(processes, urls):
            _wait_ready(process, url, float(ev.startup_timeout_seconds))
        run_client_pool(pending, env_slots, dict(zip(urls, processes)),
                        run_one, abort, record_error)
    finally:
        abort()
        if mps is not None:
            for process in processes:
                mps.terminate_clients(process.pid)
        terminate_process_groups(processes)
        if mps is not None:
            mps.stop()
        for handle in handles:
            handle.close()
        result = summarize_results(output, jobs, fingerprint)
    if not result["overall"]["complete"]:
        raise RuntimeError(f"VLABench run incomplete; inspect {output / 'summary.json'}")
    return result


@hydra.main(version_base=None, config_path="../../configs", config_name="benchmark/sim_vlabench")
def main(cfg):
    print(json.dumps(run(cfg), ensure_ascii=False))


if __name__ == "__main__":
    main()
