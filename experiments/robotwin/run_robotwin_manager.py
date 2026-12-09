"""RoboTwin manager using persistent model-server workers."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.result_io import prepare_episodes, read_episode, write_jsonl
from experiments.robotwin.result_utils import summarize_results
from experiments.robotwin.robotwin_utils import (
    _resolve_path, export_scene_manifest, load_scene_jobs, read_scene_manifest, scene_specs, select_task_phases,
)
from experiments.rollout_pool import (
    build_pool_slots,
    evaluation_directory,
    resolve_gpu_ids,
    run_eval_preflight,
    run_worker_pools,
    terminate_process_groups,
)

WORKER_ENTRY = PROJECT_ROOT / "experiments" / "robotwin" / "eval_robotwin_worker.py"


def _is_blocked_override(raw: str) -> bool:
    key = raw.split("=", 1)[0].lstrip("+~")
    return key in {
        "ckpt",
        "gpu_id",
        "EVALUATION.output_dir",
        "EVALUATION.task_name",
    } or key.startswith(
        ("MULTIRUN.", "WORKER.", "hydra.")
    )


def episode_packets(jobs):
    by_task = {}
    for job in jobs:
        key = job["task_config"], job["task_name"]
        by_task.setdefault(key, []).append(job)
    return [group[start:start + 5] for group in by_task.values() for start in range(0, len(group), 5)]


def scan_scene_manifests(cfg, root, directory, pending, simulator_python):
    gpu_ids = resolve_gpu_ids(
        num_gpus=int(cfg.MULTIRUN.num_gpus), gpu_ids=cfg.MULTIRUN.get("gpu_ids"),
    )[:len(pending)]
    print(f"Preparing {len(pending)} RoboTwin scene manifests on GPUs {gpu_ids}; logs in {directory}",
          flush=True)
    with tempfile.TemporaryDirectory(prefix="easywam-robotwin-scenes-") as temp:
        processes = {}
        try:
            for index, gpu_id in enumerate(gpu_ids):
                request_file = Path(temp) / f"gpu_{gpu_id}.jsonl"
                write_jsonl(request_file, pending[index::len(gpu_ids)])
                log_file = directory / f"prepare_gpu_{gpu_id}.log"
                with request_file.open("rb") as source, log_file.open("ab") as log:
                    processes[gpu_id] = subprocess.Popen(
                        [str(simulator_python), "-u", str(WORKER_ENTRY.with_name("simulator.py")), "--prepare"],
                        cwd=root, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)},
                        stdin=source, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    )
            while True:
                statuses = {gpu_id: process.poll() for gpu_id, process in processes.items()}
                for gpu_id, status in statuses.items():
                    if status:
                        raise RuntimeError(f"RoboTwin scene preparation failed on GPU {gpu_id} "
                                           f"({status}); see {directory / f'prepare_gpu_{gpu_id}.log'}")
                if all(status == 0 for status in statuses.values()):
                    break
                time.sleep(0.2)
        finally:
            terminate_process_groups(processes.values())


def prepare_scene_manifests(cfg, root, directory, specs, simulator_python):
    destination = directory / str(cfg.EVALUATION.scene_seed) / "scene_manifest.json"
    with evaluation_directory(directory, cfg, check_config=False):
        pending = [spec for spec in specs if len(read_scene_manifest(spec)) < spec["count"]]
        if pending:
            scan_scene_manifests(cfg, root, directory, pending, simulator_python)
        export_scene_manifest(specs, destination)
        print(f"RoboTwin scene manifest exported to {destination}")


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_robotwin.yaml",
)
def main(cfg: DictConfig) -> None:
    create_only = bool(cfg.MULTIRUN.create_only)
    checkpoint = _resolve_path(str(cfg.ckpt)) if cfg.ckpt is not None else None
    if not create_only and (checkpoint is None or not checkpoint.is_file()):
        raise FileNotFoundError(f"Checkpoint is missing: {checkpoint}")
    root = _resolve_path(str(cfg.EVALUATION.robotwin_root))
    selected = select_task_phases(cfg.MULTIRUN.task_configs)
    directory = _resolve_path(str(cfg.EVALUATION.scene_manifest_dir))
    tasks, specs_to_prepare = scene_specs(
        root, directory, selected, int(cfg.EVALUATION.eval_num_episodes),
        cfg.EVALUATION.task_name, seed=int(cfg.EVALUATION.scene_seed),
    )
    simulator_python = Path(cfg.EVALUATION.sim_python or sys.executable).expanduser().absolute()
    if create_only:
        prepare_scene_manifests(cfg, root, directory, specs_to_prepare, simulator_python)
        return

    manifest_file = cfg.EVALUATION.scene_manifest_file
    if manifest_file is not None and cfg.EVALUATION.scene_seed != 0:
        raise ValueError("A fixed RoboTwin scene manifest requires EVALUATION.scene_seed=0. "
                         "Set EVALUATION.scene_manifest_file=null to use locally prepared scenes.")
    manifest_file = _resolve_path(str(manifest_file)) if manifest_file is not None else None
    jobs_from_manifest = load_scene_jobs(specs_to_prepare, manifest_file)
    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir))
    with evaluation_directory(output_dir, cfg):
        episodes = prepare_episodes(output_dir, jobs_from_manifest)
        OmegaConf.save(cfg, output_dir / "manager_config.yaml")
        jobs = [job for job in episodes if read_episode(output_dir, job) is None]
        print(f"Completed episodes: {len(episodes) - len(jobs)}; pending episodes: {len(jobs)}")
        if not jobs:
            summarize_results(output_dir, tasks, selected, episodes)
            return

        if str(cfg.model.get("_target_", "")).startswith("easywam.runtime.create_easywam_"):
            from easywam.model.helpers.checkpoint import check_policy_checkpoint_metadata

            check_policy_checkpoint_metadata(checkpoint)

        run_eval_preflight(
            [str(simulator_python), str(WORKER_ENTRY.with_name("simulator.py")), "--verify"],
            cwd=root,
        )

        num_gpus = int(cfg.MULTIRUN.num_gpus)
        gpu_ids = resolve_gpu_ids(
            num_gpus=num_gpus,
            gpu_ids=cfg.MULTIRUN.get("gpu_ids"),
        )
        workers_per_gpu = int(cfg.MULTIRUN.workers_per_gpu)
        batch_size = int(cfg.MULTIRUN.inference_batch_size)
        if batch_size <= 0:
            raise ValueError(
                "inference_batch_size must be positive."
            )
        packets = episode_packets(jobs)
        slots, env_slots = build_pool_slots(
            gpu_ids, workers_per_gpu=workers_per_gpu,
            sim_envs_per_gpu=cfg.MULTIRUN.sim_envs_per_gpu, pending_jobs=len(packets),
        )

        worker_dir = output_dir / "workers"
        log_dir = output_dir / "logs"
        worker_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        task_choice = HydraConfig.get().runtime.choices.get("task")
        extra = [
            value
            for value in HydraConfig.get().overrides.task
            if not _is_blocked_override(value)
        ]
        specs = []
        task_path = worker_dir / "pending_jobs.jsonl"
        write_jsonl(task_path, packets)

        for slot in slots:
            worker_index = slot.worker_index
            gpu_id = slot.gpu_id
            command = [
                sys.executable,
                str(WORKER_ENTRY),
                f"task={task_choice}",
                f"ckpt={checkpoint}",
                f"gpu_id={gpu_id}",
                f"WORKER.task_file={task_path}",
                f"EVALUATION.output_dir={output_dir}",
                f"WORKER.worker_index={worker_index}",
                f"MULTIRUN.workers_per_gpu={workers_per_gpu}",
                f"MULTIRUN.sim_cpu_threads={'null' if cfg.MULTIRUN.sim_cpu_threads is None else cfg.MULTIRUN.sim_cpu_threads}",
                f"MULTIRUN.inference_batch_size={batch_size}",
                f"MULTIRUN.inference_batch_wait_ms={float(cfg.MULTIRUN.inference_batch_wait_ms)}",
                f"MULTIRUN.prompt_cache_size={int(cfg.MULTIRUN.prompt_cache_size)}",
                *extra,
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env.setdefault("PYTHONFAULTHANDLER", "1")
            env.setdefault("PYTHONUNBUFFERED", "1")
            env.setdefault("TORCH_SHOW_CPP_STACKTRACES", "1")
            specs.append((command, PROJECT_ROOT, env))
        try:
            run_worker_pools(specs, env_slots=env_slots, task_file=task_path, log_dir=log_dir)
        finally:
            summarize_results(output_dir, tasks, selected, episodes)
        if any(read_episode(output_dir, job) is None for job in jobs):
            raise RuntimeError(f"RoboTwin evaluation incomplete; inspect {output_dir}")
        print(f"RoboTwin evaluation complete: {output_dir}")


if __name__ == "__main__":
    main()
