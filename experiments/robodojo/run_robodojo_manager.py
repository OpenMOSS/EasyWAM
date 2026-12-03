"""Multi-GPU, dynamically batched EasyWAM evaluation for RoboDojo."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.robodojo.result_utils import (  # noqa: E402
    archive_result,
    archived_result,
    result_parent,
    valid_result,
    summarize_results,
    write_official_summary,
)
from experiments.robodojo.robodojo_utils import (  # noqa: E402
    _checkpoint_tag,
    _resolve_dataset_stats_path,
    _resolve_path,
    _select_jobs,
    _sim_launch,
    create_task_file,
    install_policy_adapter,
    load_inventory,
    validate_robodojo_root,
)
from experiments.rollout_pool import (
    build_worker_slots,
    evaluation_directory,
    free_port,
    resolve_gpu_ids,
    run_client_pool,
    wait_for_server,
)
from experiments.robodojo.policy_server import policy_config, server_command


def _terminate(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _run_client_with_retries(
    command: list[str], root: Path, env: dict[str, str], log_path: Path,
    server: subprocess.Popen, stop: threading.Event,
    clients: list[subprocess.Popen], clients_lock: threading.Lock,
) -> int:
    """Keep RoboDojo's run ID stable across recoverable simulator restarts."""
    code = -1
    with log_path.open("w", encoding="utf-8") as log:
        for attempt in range(10):
            if stop.is_set() or server.poll() is not None:
                break
            process = subprocess.Popen(
                command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            with clients_lock:
                clients.append(process)
            try:
                while process.poll() is None:
                    if server.poll() is not None or stop.is_set():
                        process.terminate()
                    time.sleep(2)
                code = int(process.returncode)
            finally:
                with clients_lock:
                    clients.remove(process)
            if code not in (99, 134, 139) or stop.is_set() or server.poll() is not None:
                break
            print(f"RoboDojo simulator restart {attempt + 1}/10 (exit={code})", flush=True)
            time.sleep(5)
    return code


@hydra.main(version_base="1.3", config_path="../../configs", config_name="benchmark/sim_robodojo.yaml")
def main(cfg: DictConfig) -> None:
    if str(cfg.EVALUATION.action_type) != "joint":
        raise ValueError("RoboDojo EasyWAM evaluation requires action_type=joint.")
    root = validate_robodojo_root(
        _resolve_path(str(cfg.EVALUATION.robodojo_root)),
        eval_script=str(cfg.EVALUATION.eval_script), env_cfg_type=str(cfg.EVALUATION.env_cfg_type),
    )
    records = load_inventory(root)
    if cfg.EVALUATION.task_name is None:
        canonical = [record for record in records if record.get("variant") == "standard"]
        random_variants = [record for record in records if record.get("variant") == "random"]
        if len(canonical) != 42 or len(random_variants) != 12:
            raise ValueError(
                "Expected the official RoboDojo inventory of 42 tasks and "
                f"12 random variants; found {len(canonical)} and {len(random_variants)}."
            )
    override = cfg.EVALUATION.eval_num_episodes
    override = None if override is None else int(override)
    jobs = _select_jobs(records, cfg.EVALUATION.task_name, list(cfg.EVALUATION.seeds), override)
    if not jobs:
        raise ValueError("No RoboDojo jobs selected.")
    create_only = bool(cfg.MULTIRUN.get("create_only", False))
    checkpoint = None
    stats = None
    if not create_only:
        if cfg.ckpt is None:
            raise ValueError("ckpt must be set unless MULTIRUN.create_only=true.")
        checkpoint = _resolve_path(str(cfg.ckpt), base=PROJECT_ROOT)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        stats = _resolve_dataset_stats_path(cfg, checkpoint)
    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir), base=PROJECT_ROOT)
    with evaluation_directory(output_dir, cfg):
        _run_locked(cfg, output_dir, root, jobs, checkpoint, stats, override, create_only)


def _run_locked(cfg, output_dir, root, jobs, checkpoint, stats, override, create_only):
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "manager_config.yaml")
    task_file_value = cfg.MULTIRUN.get("task_file")
    selected_task_file = (
        _resolve_path(str(task_file_value), base=PROJECT_ROOT)
        if task_file_value else output_dir / "tasks.jsonl"
    )
    create_task_file(selected_task_file, jobs)
    if create_only:
        return
    assert checkpoint is not None and stats is not None
    install_policy_adapter(root)
    tag = _checkpoint_tag(checkpoint)
    pending = [
        job for job in jobs
        if not valid_result(archived_result(output_dir, job), job["episodes"])
    ]
    print(f"RoboDojo: {len(jobs) - len(pending)} complete; {len(pending)} pending", flush=True)
    if not pending:
        summarize_results(output_dir, jobs)
        if override is None and cfg.EVALUATION.task_name is None and list(cfg.EVALUATION.seeds) == [0, 1, 2]:
            write_official_summary(root)
        return

    multirun = cfg.MULTIRUN
    num_gpus = int(multirun.num_gpus)
    candidate_ids = multirun.get("gpu_ids")
    policy_ids = resolve_gpu_ids(
        num_gpus=int(multirun.policy_num_gpus),
        gpu_ids=multirun.get("policy_gpu_ids") or candidate_ids,
    )
    env_ids = resolve_gpu_ids(
        num_gpus=int(multirun.env_num_gpus),
        gpu_ids=multirun.get("env_gpu_ids") or candidate_ids,
    )
    if num_gpus <= 0:
        raise ValueError("MULTIRUN.num_gpus must be positive.")
    sim_envs_per_gpu = multirun.sim_envs_per_gpu
    if type(sim_envs_per_gpu) is not int or sim_envs_per_gpu <= 0:
        raise ValueError("MULTIRUN.sim_envs_per_gpu must be a positive integer.")
    env_slots = build_worker_slots(
        num_gpus=len(env_ids), gpu_ids=env_ids, workers_per_gpu=1, pending_jobs=len(pending),
    )
    policy_slots = build_worker_slots(
        num_gpus=len(policy_ids), gpu_ids=policy_ids,
        workers_per_gpu=int(multirun.workers_per_gpu), pending_jobs=len(env_slots),
    )
    if not policy_slots or not env_slots:
        raise ValueError("At least one policy worker and simulator worker are required.")
    if int(multirun.inference_batch_size) <= 0:
        raise ValueError("inference_batch_size must be positive.")
    log_dir = output_dir / "logs"
    worker_dir = output_dir / "workers"
    log_dir.mkdir(parents=True, exist_ok=True)
    worker_dir.mkdir(parents=True, exist_ok=True)
    task_file = worker_dir / "pending_jobs.jsonl"
    create_task_file(task_file, pending)
    server_config = policy_config(cfg, checkpoint, stats)
    servers: list[subprocess.Popen] = []
    clients: list[subprocess.Popen] = []
    handles = []
    clients_lock = threading.Lock()
    stop = threading.Event()
    ports: list[int] = []
    try:
        for slot in policy_slots:
            port = free_port()
            ports.append(port)
            log = (log_dir / f"policy_{slot.worker_index:03d}_gpu_{slot.gpu_id}.log").open("a", encoding="utf-8")
            handles.append(log)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(slot.gpu_id)
            env["PYTHONUNBUFFERED"] = "1"
            command = server_command(root, port, server_config)
            server = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            servers.append(server)
        for server, port in zip(servers, ports):
            wait_for_server(server, port)

        def run_one(slot, job_index, job, endpoint, server):
            task_name = str(job["task_name"])
            seed = int(job["seed"])
            log_path = log_dir / f"sim_{slot.worker_index:03d}_{task_name}_seed{seed}.log"
            command, env = _sim_launch(
                root=root, eval_script=str(cfg.EVALUATION.eval_script),
                task_name=task_name, seed=seed, episodes=int(job["episodes"]),
                env_cfg_type=str(cfg.EVALUATION.env_cfg_type), checkpoint_tag=tag,
                physical_gpu=slot.gpu_id, port=int(endpoint),
                sim_env=None if cfg.EVALUATION.sim_env is None else str(cfg.EVALUATION.sim_env),
                sim_envs_per_gpu=sim_envs_per_gpu,
                run_id=f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{os.getpid()}_{job_index}",
            )
            print(f"[{job_index + 1}/{len(pending)}] GPU {slot.gpu_id}: {task_name} seed={seed}", flush=True)
            code = _run_client_with_retries(
                command, root, env, log_path, server, stop, clients, clients_lock
            )
            if code != 0:
                raise RuntimeError(f"RoboDojo client failed ({code}); inspect {log_path}")
            parent = result_parent(root, task_name, str(cfg.EVALUATION.env_cfg_type), seed, tag)
            result = parent / env["ROBODOJO_RUN_ID"] / "_result.json"
            if not valid_result(result, int(job["episodes"])):
                raise RuntimeError(f"RoboDojo client exited without a complete result; inspect {log_path}")
            archive_result(result, archived_result(output_dir, job))

        def abort():
            stop.set()
            with clients_lock:
                _terminate(list(clients))

        run_client_pool(pending, env_slots, dict(zip(map(str, ports), servers)), run_one, abort)
    finally:
        stop.set()
        with clients_lock:
            _terminate(list(clients))
        _terminate(servers)
        for handle in handles:
            handle.close()
        rows = summarize_results(output_dir, jobs)
        print(f"RoboDojo complete jobs: {sum(row['complete'] for row in rows)}/{len(rows)}", flush=True)
    if all(row["complete"] for row in rows) and override is None and cfg.EVALUATION.task_name is None and list(cfg.EVALUATION.seeds) == [0, 1, 2]:
        write_official_summary(root)
    print(f"EasyWAM summary: {output_dir}")


if __name__ == "__main__":
    main()
