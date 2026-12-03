"""Persistent EasyWAM worker for an external RoboTwin checkout."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hydra
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.robotwin.robotwin_utils import (  # noqa: E402
    _resolve_dataset_stats_path,
    _resolve_path,
    build_eval_command,
    prepare_phase_root,
    optional_text,
    validate_robotwin_root,
)
from experiments.robotwin.result_utils import normalize_phase_result, valid_phase_result  # noqa: E402
from experiments.rollout_pool import (
    free_port,
    RolloutDispatcher,
    wait_for_server,
)
from experiments.robotwin.policy_server import policy_config, server_command


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_robotwin.yaml",
)
def main(cfg: DictConfig) -> None:
    task_file = cfg.WORKER.get("task_file")
    if not task_file:
        raise ValueError("WORKER.task_file is required.")
    task_path = Path(str(task_file)).expanduser().resolve()
    checkpoint = _resolve_path(str(cfg.ckpt), base=PROJECT_ROOT)
    robotwin_root = validate_robotwin_root(
        _resolve_path(str(cfg.EVALUATION.robotwin_root), base=PROJECT_ROOT),
        str(cfg.EVALUATION.eval_script)
    )
    output_dir = Path(str(cfg.EVALUATION.output_dir)).expanduser().resolve()
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    worker_index = int(cfg.WORKER.worker_index)
    if os.environ.get("EASYWAM_POOL_ROLE") == "policy":
        _serve(cfg, robotwin_root, checkpoint, output_dir, worker_index)
        return

    dispatcher = RolloutDispatcher(task_path)
    if not dispatcher.tasks:
        return
    actor_count = int(os.environ["EASYWAM_ACTORS"])

    def actor_main():
        while True:
            with dispatcher.job() as claimed:
                if claimed is None:
                    return
                _, raw, endpoint = claimed
                job = json.loads(raw)
                task_name, phase = job["task_name"], job["phase"]
                episodes = int(cfg.EVALUATION.eval_num_episodes)
                if valid_phase_result(output_dir, task_name, phase, episodes):
                    continue
                port = int(Path(endpoint).read_text())
                phase_root = output_dir / task_name / "upstream" / phase
                prepare_phase_root(robotwin_root, phase_root)
                previous = {path.resolve() for path in phase_root.rglob("_result.txt")}
                client_cmd = build_eval_command(
                    robotwin_root=robotwin_root, eval_script=str(cfg.EVALUATION.eval_script),
                    task_name=task_name,
                    task_config=job["task_config"], policy_name=str(cfg.EVALUATION.policy_name),
                    checkpoint_tag=checkpoint.stem, host="127.0.0.1", port=port,
                    env_cfg_type=str(cfg.EVALUATION.env_cfg_type),
                    action_type=str(cfg.EVALUATION.action_type), seed=int(cfg.seed),
                    episodes=episodes, instruction_type=optional_text(cfg.EVALUATION.instruction_type),
                )
                log = log_dir / f"worker_{worker_index:03d}_{task_name}_{phase}.log"
                with log.open("w", encoding="utf-8") as handle:
                    subprocess.run(client_cmd, cwd=phase_root, stdout=handle,
                                   stderr=subprocess.STDOUT, check=True)
                counts = re.findall(r"Final success rate: (\d+)/(\d+)", log.read_text(encoding="utf-8"))
                if len(counts) != 1 or int(counts[0][1]) != episodes:
                    raise RuntimeError(f"RoboTwin did not complete {episodes} episodes; inspect {log}")
                normalize_phase_result(
                    phase_root, previous_results=previous,
                    canonical_result=output_dir / task_name / f"_result_{phase}.txt",
                    episodes=episodes,
                )

    with ThreadPoolExecutor(max_workers=actor_count, thread_name_prefix="rollout") as executor:
        futures = [executor.submit(actor_main) for _ in range(actor_count)]
        for future in futures:
            future.result()


def _serve(cfg, robotwin_root, checkpoint, output_dir, worker_index):
    port = free_port()
    dataset_stats = _resolve_dataset_stats_path(cfg, checkpoint)
    server_config = policy_config(cfg, checkpoint, dataset_stats)
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env["PYTHONUNBUFFERED"] = "1"
    log_dir = output_dir / "logs"
    server_log_path = log_dir / f"worker_{worker_index:03d}_server.log"
    with server_log_path.open("a", encoding="utf-8") as server_log:
        server_cmd = server_command(robotwin_root, port, server_config)
        server = subprocess.Popen(
            server_cmd,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=server_log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server(server, port)
            endpoint = Path(os.environ["EASYWAM_POLICY_ENDPOINT"])
            temporary = endpoint.with_suffix(".tmp")
            temporary.write_text(str(port), encoding="utf-8")
            temporary.replace(endpoint)
            endpoint.with_suffix(".ready").touch()
            if server.wait():
                raise RuntimeError(f"Policy server exited; inspect {server_log_path}")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
