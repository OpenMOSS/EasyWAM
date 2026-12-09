"""Multi-GPU, dynamically batched EasyWAM evaluation for RoboDojo."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from hashlib import sha256
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.robodojo.result_utils import (  # noqa: E402
    layout_result_path,
    read_layout,
    read_native_results,
    result_parent,
    summarize_results,
)
from experiments.robodojo.robodojo_utils import (  # noqa: E402
    _checkpoint_tag,
    _resolve_dataset_stats_path,
    _resolve_path,
    select_protocol_tasks,
    _sim_launch,
    create_task_file,
    load_inventory,
    policy_config,
    server_command,
    validate_robodojo_root,
)
from experiments.robodojo.eval_robodojo_worker import REPLACEMENTS, evaluator_source, main_source
from experiments.result_io import prepare_episodes, write_json_atomic
from experiments.rollout_pool import (
    build_worker_slots,
    evaluation_directory,
    free_port,
    resolve_gpu_ids,
    run_client_pool,
    terminate_process_groups,
    wait_for_server,
)


def _run_client_with_retries(
    command: list[str], root: Path, env: dict[str, str], log_path: Path,
    server: subprocess.Popen, stop: threading.Event,
    clients: list[subprocess.Popen], clients_lock: threading.Lock,
) -> int:
    """Keep RoboDojo's run ID stable across recoverable simulator restarts."""
    code = -1
    with log_path.open("w", encoding="utf-8") as log:
        for attempt in range(10):
            with clients_lock:
                if stop.is_set() or server.poll() is not None:
                    break
                process = subprocess.Popen(
                    command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                clients.append(process)
            try:
                while process.poll() is None:
                    if server.poll() is not None or stop.wait(1):
                        break
            finally:
                with clients_lock:
                    if process in clients:
                        terminate_process_groups([process])
                        clients.remove(process)
            code = process.returncode
            if code not in (99, 134, 139) or stop.is_set() or server.poll() is not None:
                break
            print(f"RoboDojo simulator restart {attempt + 1}/10 (exit={code})", flush=True)
            stop.wait(5)
    return code


@hydra.main(version_base=None, config_path="../../configs", config_name="benchmark/sim_robodojo.yaml")
def main(cfg: DictConfig) -> None:
    if str(cfg.EVALUATION.action_type) != "joint":
        raise ValueError("RoboDojo EasyWAM evaluation requires action_type=joint.")
    root = validate_robodojo_root(
        _resolve_path(str(cfg.EVALUATION.robodojo_root)),
        eval_script=str(cfg.EVALUATION.eval_script), env_cfg_type=str(cfg.EVALUATION.env_cfg_type),
    )
    records = load_inventory(root)
    override = cfg.EVALUATION.eval_num_episodes
    jobs = select_protocol_tasks(
        records, cfg.EVALUATION.task_name, list(cfg.EVALUATION.suites), override,
    )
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
        _run_locked(cfg, output_dir, root, jobs, checkpoint, stats, create_only)


def _run_locked(cfg, output_dir, root, jobs, checkpoint, stats, create_only):
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes = prepare_episodes(output_dir, (
        {"task_name": job["task_name"], "suite": job["suite"], "seed": job["seed"],
         "layout_id": layout, "episode_protocol": "roboscope-robodojo-arx-x5"}
        for job in jobs for layout in range(job["episodes"])
    ))
    identities = {(job["task_name"], job["layout_id"]): job for job in episodes}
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
    for module in REPLACEMENTS:
        evaluator_source(root, module)
    main_source(root / str(cfg.EVALUATION.eval_script))
    tag = _checkpoint_tag(checkpoint)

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

    pending = []
    for job in jobs:
        task = job["task_name"]
        layouts = [index for index in range(job["episodes"]) if read_layout(output_dir, identities[task, index]) is None]
        pending.extend(
            {**job, "layout_ids": layouts[start:start + sim_envs_per_gpu]}
            for start in range(0, len(layouts), sim_envs_per_gpu)
        )
    missing = sum(len(job["layout_ids"]) for job in pending)
    print(f"RoboDojo episodes: {len(episodes) - missing} complete; {missing} pending", flush=True)
    if not pending:
        summarize_results(output_dir, jobs, identities)
        return

    seed = str(jobs[0]["seed"])
    layout_root = root / "Assets/Eval_Layout/RoboDojo" / str(cfg.EVALUATION.env_cfg_type) / seed
    if not layout_root.is_dir():
        raise FileNotFoundError(f"RoboDojo evaluation layouts are missing under {layout_root}.")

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
    log_dir.mkdir(parents=True, exist_ok=True)
    server_config = policy_config(cfg, checkpoint, stats)
    servers: list[subprocess.Popen] = []
    clients: list[subprocess.Popen] = []
    handles = []
    clients_lock = threading.Lock()
    stop = threading.Event()
    ports: list[int] = []
    def abort():
        stop.set()
        with clients_lock:
            terminate_process_groups(clients)
            clients.clear()

    mps = None
    policy_counts: dict[int, int] = {}
    for slot in policy_slots:
        policy_counts[slot.gpu_id] = policy_counts.get(slot.gpu_id, 0) + 1
    if str(cfg.EVALUATION.get("device") or "cuda") != "cpu" and any(c > 1 for c in policy_counts.values()):
        from experiments.cuda_mps import CudaMpsSession

        mps = CudaMpsSession(gpu_ids=list(policy_counts), log_dir=log_dir / "mps")
        mps.start()

    try:
        for slot in policy_slots:
            port = free_port()
            ports.append(port)
            log = (log_dir / f"policy_{slot.worker_index:03d}_gpu_{slot.gpu_id}.log").open("a", encoding="utf-8")
            handles.append(log)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(slot.gpu_id)
            if mps is not None:
                env.update(mps.client_env(slot.gpu_id))
            env["PYTHONUNBUFFERED"] = "1"
            command = server_command(root, port, server_config)
            server = subprocess.Popen(
                command, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            servers.append(server)
        for server, port in zip(servers, ports):
            wait_for_server(server, port)

        def run_one(slot, job_index, job, endpoint, server):
            task_name = str(job["task_name"])
            seed = int(job["seed"])
            layouts = job["layout_ids"]
            identity = f"{output_dir}:{task_name}:{layouts}"
            run_id = "easywam-" + sha256(identity.encode()).hexdigest()[:24]
            log_path = log_dir / f"sim_{task_name}_{layouts[0]:04d}.log"
            command, env = _sim_launch(
                root=root, eval_script=str(cfg.EVALUATION.eval_script),
                task_name=task_name, seed=seed, episodes=len(layouts),
                env_cfg_type=str(cfg.EVALUATION.env_cfg_type), checkpoint_tag=tag,
                physical_gpu=slot.gpu_id, port=int(endpoint),
                sim_env=None if cfg.EVALUATION.sim_env is None else str(cfg.EVALUATION.sim_env),
                sim_envs_per_gpu=len(layouts), run_id=run_id, layout_ids=layouts,
                save_video=bool(cfg.EVALUATION.save_video),
            )
            print(f"[{job_index + 1}/{len(pending)}] GPU {slot.gpu_id}: {task_name} seed={seed}", flush=True)
            code = _run_client_with_retries(
                command, root, env, log_path, server, stop, clients, clients_lock
            )
            if code != 0:
                raise RuntimeError(f"RoboDojo client failed ({code}); inspect {log_path}")
            parent = result_parent(root, task_name, str(cfg.EVALUATION.env_cfg_type), seed, tag)
            result = parent / env["ROBODOJO_RUN_ID"] / "_result.json"
            for row in read_native_results(result, layouts):
                identity = identities[task_name, row["layout_id"]]
                write_json_atomic(layout_result_path(output_dir, identity), {**row, "job": identity})

        run_client_pool(pending, env_slots, dict(zip(map(str, ports), servers)), run_one, abort)
    finally:
        abort()
        if mps is not None:
            for server in servers:
                mps.terminate_clients(server.pid)
        terminate_process_groups(servers)
        if mps is not None:
            mps.stop()
        for handle in handles:
            handle.close()
        rows = summarize_results(output_dir, jobs, identities)
        print(f"RoboDojo complete tasks: {sum(row['complete'] for row in rows)}/{len(rows)}", flush=True)
    if not all(row["complete"] for row in rows):
        raise RuntimeError(f"Incomplete RoboDojo results in {output_dir}")
    print(f"EasyWAM summary: {output_dir}")


if __name__ == "__main__":
    main()
