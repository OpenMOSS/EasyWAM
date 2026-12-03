"""Persistent RoboTwin simulator workers with a separate model server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hydra
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from utils.config_resolvers import register_default_resolvers
from experiments.result_io import read_episode, write_episode
from experiments.robotwin.robotwin_utils import _resolve_dataset_stats_path, _resolve_path, load_runtime
from experiments.rollout_pool import RolloutDispatcher

register_default_resolvers()

RECORD_MARKER = "ROBOSCOPE_ROBOTWIN_RECORD "
DONE_MARKER = "ROBOSCOPE_ROBOTWIN_TASK_DONE "


def run_episode(process, job, endpoint, deploy, checkpoint, output, log):
    task, suite = job["task_name"], job["task_config"]
    spec = {
        "env": {
            "ROBOSCOPE_INFERENCE_SOCKET": endpoint,
            "ROBOSCOPE_ROBOTWIN_TASK": task,
            "ROBOTWIN_EPISODE_START": str(job["episode_id"]),
            "ROBOTWIN_TEST_NUM": "1",
            "ROBOTWIN_INSTRUCTION_SEED_LIMIT": "100",
            "ROBOTWIN_SEED_CACHE_PATH": str(output / "seed-cache" / suite / f"{task}.pkl"),
            "ROBOTWIN_VIDEO_ROOT": str(output / "native" / suite / task),
        },
        "args": [
            "--config", str(deploy), "--policy_ckpt_path", str(checkpoint),
            "--overrides", "--task_name", task, "--task_config", suite,
            "--ckpt_setting", "easywam", "--seed", "0",
            "--policy_name", "model2robotwin_interface",
        ],
    }
    process.stdin.write(json.dumps(spec) + "\n")
    process.stdin.flush()
    rows = []
    for line in process.stdout:
        log.write(line)
        log.flush()
        if line.startswith(RECORD_MARKER):
            rows.append(json.loads(line[len(RECORD_MARKER):]))
        if line.startswith(DONE_MARKER):
            if not json.loads(line[len(DONE_MARKER):])["ok"]:
                break
            if len(rows) != 1:
                raise RuntimeError(f"Expected one RoboTwin record for {job}, got {len(rows)}.")
            record = rows[0]
            if record["episode_index"] != job["episode_id"] or record["seed"] != job["seed"]:
                raise RuntimeError(f"Unexpected RoboTwin terminal record: {record}.")
            success, steps = record["success"], record["steps"]
            if type(success) is not bool or type(steps) is not int or not 0 <= steps <= job["max_steps"]:
                raise RuntimeError(f"Invalid RoboTwin outcome: {record}.")
            return {"success": success, "steps": steps, "duration": record["elapsed_s"],
                    "termination": "success" if success else
                    "horizon" if steps == job["max_steps"] else "simulator_done"}
    raise RuntimeError(f"RoboTwin simulator stopped while evaluating {job}.")


@hydra.main(version_base="1.3", config_path="../../configs", config_name="benchmark/sim_robotwin.yaml")
def main(cfg: DictConfig) -> None:
    checkpoint = _resolve_path(str(cfg.ckpt))
    if os.environ.get("EASYWAM_POOL_ROLE") == "policy":
        from experiments.robotwin.policy import serve
        cfg.EVALUATION.dataset_stats_path = str(_resolve_dataset_stats_path(cfg, checkpoint))
        serve(cfg)
        return

    output = _resolve_path(str(cfg.EVALUATION.output_dir))
    install_dir = _resolve_path(str(cfg.EVALUATION.robotwin_runtime))
    root, runtime, _ = load_runtime(install_dir)
    dispatcher = RolloutDispatcher(Path(str(cfg.WORKER.task_file)))
    actor_count = int(os.environ["EASYWAM_ACTORS"])
    command = [
        str(install_dir / runtime["benchmark_python"]), "-u",
        str(Path(__file__).with_name("simulator.py")),
        str(install_dir / runtime["launcher_path"]), "--script", str(root / "script/eval_policy.py"),
    ]
    environment = {
        **os.environ, "ROBOTWIN_ACTION_TYPE": "qpos", "ROBOTWIN_DISABLE_VIDEO": "1",
        "ROBOTWIN_OBS_STRIDE": str(cfg.EVALUATION.replan_steps),
        "ROBOTWIN_EVAL_SESSION": "1", "ROBOTWIN_SEED_CACHE_ENABLED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    def actor_main(index):
        deploy = install_dir / runtime["deploy_policy_path"]
        log_path = output / "logs" / f"native_{cfg.gpu_id}_{os.getpid()}_{index:03d}.log"
        with log_path.open("a", encoding="utf-8") as log:
            with subprocess.Popen(
                command, cwd=root, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            ) as process:
                try:
                    while True:
                        with dispatcher.job() as claimed:
                            if claimed is None:
                                return
                            _, raw, endpoint = claimed
                            job = json.loads(raw)
                            if read_episode(output, job) is None:
                                result = run_episode(process, job, endpoint, deploy, checkpoint, output, log)
                                write_episode(output, job, result)
                finally:
                    process.stdin.close()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

    with ThreadPoolExecutor(max_workers=actor_count) as executor:
        list(executor.map(actor_main, range(actor_count)))


if __name__ == "__main__":
    main()
