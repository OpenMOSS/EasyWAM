"""Persistent RoboTwin simulator workers with a separate model server."""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import hydra
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from easywam.utils.config_resolvers import register_default_resolvers
from experiments.result_io import read_episode, write_episode
from experiments.robotwin.robotwin_utils import _resolve_dataset_stats_path, _resolve_path
from experiments.robotwin.simulator import DONE_MARKER, RECORD_MARKER
from experiments.rollout_pool import RolloutDispatcher, terminate_process_groups

register_default_resolvers()


def run_job(process, job, endpoint, output, log, *, packet, last):
    if read_episode(output, job) is not None:
        return
    spec = {"job": job, "endpoint": endpoint, "packet": packet, "last": last}
    process.stdin.write(json.dumps(spec) + "\n")
    process.stdin.flush()
    recorded = False
    for line in process.stdout:
        log.write(line)
        log.flush()
        if line.startswith(RECORD_MARKER):
            if recorded:
                raise RuntimeError("RoboTwin simulator returned an extra result.")
            record = json.loads(line[len(RECORD_MARKER):])
            success, steps, duration = record["success"], record["steps"], record["duration"]
            if (record["episode_id"] != job["episode_id"] or record["scene_seed"] != job["scene_seed"]
                    or type(success) is not bool or type(steps) is not int
                    or not 0 <= steps <= job["max_steps"]
                    or record["termination"] != ("success" if success else "horizon")
                    or (not success and steps != job["max_steps"])
                    or type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0):
                raise RuntimeError(f"Unexpected RoboTwin terminal record: {record}.")
            write_episode(output, job, record)
            recorded = True
        if line.strip() == DONE_MARKER:
            if recorded:
                return
            break
    raise RuntimeError(f"RoboTwin simulator returned no terminal result for {job}.")


@hydra.main(version_base=None, config_path="../../configs", config_name="benchmark/sim_robotwin.yaml")
def main(cfg: DictConfig) -> None:
    checkpoint = _resolve_path(str(cfg.ckpt))
    if os.environ.get("EASYWAM_POOL_ROLE") == "policy":
        from experiments.robotwin.policy import serve
        cfg.EVALUATION.dataset_stats_path = str(_resolve_dataset_stats_path(cfg, checkpoint))
        serve(cfg)
        return

    output = _resolve_path(str(cfg.EVALUATION.output_dir))
    root = _resolve_path(str(cfg.EVALUATION.robotwin_root))
    dispatcher = RolloutDispatcher(Path(str(cfg.WORKER.task_file)))
    actor_count = int(os.environ["EASYWAM_ACTORS"])
    simulator_python = cfg.EVALUATION.sim_python
    command = [
        str(Path(simulator_python).expanduser().absolute()) if simulator_python else sys.executable,
        "-u", str(Path(__file__).with_name("simulator.py")),
    ]

    sim_env = os.environ.copy()
    threads = cfg.MULTIRUN.sim_cpu_threads
    if threads is not None:
        if type(threads) is not int or threads <= 0:
            raise ValueError("MULTIRUN.sim_cpu_threads must be a positive integer or null.")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "EASYWAM_SIM_CPU_THREADS"):
            sim_env[key] = str(threads)
    sim_env["EASYWAM_ROBOTWIN_TIMING"] = "1" if cfg.EVALUATION.timing_enabled else "0"

    @contextmanager
    def start_simulator():
        process = subprocess.Popen(
            command, cwd=root, env=sim_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
        )
        try:
            dispatcher.queue.register_simulator(process.pid)
            yield process
        finally:
            try:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            finally:
                terminate_process_groups([process], grace_seconds=0)
                process.stdout.close()
                dispatcher.queue.unregister_simulator(process.pid)

    def actor_main(index):
        log_path = output / "logs" / f"native_{cfg.gpu_id}_{os.getpid()}_{index:03d}.log"
        with log_path.open("a", encoding="utf-8") as log, ExitStack() as simulator:
            process = None
            last_group = None
            while True:
                with dispatcher.job(preferred_group=last_group, spread_groups=True) as claimed:
                    if claimed is None:
                        return
                    packet, raw, endpoint = claimed
                    jobs = [job for job in json.loads(raw) if read_episode(output, job) is None]
                    if jobs:
                        last_group = f"{jobs[0]['task_config']}:{jobs[0]['task_name']}"
                    for ep_idx, job in enumerate(jobs):
                        for attempt in (1, 2):
                            try:
                                if not Path(endpoint + ".ready").exists():
                                    endpoint = next((path for path in dispatcher.policies
                                                     if Path(path + ".ready").exists()), endpoint)
                                if process is None:
                                    process = simulator.enter_context(start_simulator())
                                run_job(process, job, endpoint, output, log,
                                        packet=packet, last=ep_idx == len(jobs) - 1)
                            except Exception:
                                logging.exception("RoboTwin packet %s episode %s failed on attempt %s",
                                                  packet, job["episode_id"], attempt)
                                simulator.close()
                                process = None
                                if read_episode(output, job) is not None:
                                    break
                            else:
                                break


    with ThreadPoolExecutor(max_workers=actor_count) as executor:
        list(executor.map(actor_main, range(actor_count)))


if __name__ == "__main__":
    main()
