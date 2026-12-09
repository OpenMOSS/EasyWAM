"""Multi-GPU manager using persistent standard-LIBERO model workers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKER_ENTRY = PROJECT_ROOT / "experiments" / "libero" / "eval_libero_worker.py"
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiments.libero.simulator import activate_checkout
from experiments.rollout_pool import (
    build_pool_slots,
    configure_osmesa_worker_env,
    evaluation_directory,
    resolve_gpu_ids,
    run_worker_pools,
)
from experiments.libero.result_utils import summarize_results  # noqa: E402
from experiments.libero.libero_utils import get_max_steps
from experiments.result_io import (
    aggregate_episodes,
    episode_jobs,
    prepare_episodes,
    read_episode,
    write_jsonl,
)


def create_task_file(
    output_file: Path, task_suite_names: list[str], task_ids: list[int] | None = None,
) -> Path:
    from libero.libero import benchmark

    if not task_suite_names or len(set(task_suite_names)) != len(task_suite_names):
        raise ValueError("MULTIRUN.task_suite_names must contain a non-empty list of distinct suites.")
    if task_ids is not None and (
        not task_ids
        or any(type(task_id) is not int or task_id < 0 for task_id in task_ids)
        or len(set(task_ids)) != len(task_ids)
    ):
        raise ValueError("MULTIRUN.task_ids must contain distinct non-negative integer IDs.")

    benchmark_dict = benchmark.get_benchmark_dict()
    rows = []
    for suite_name in task_suite_names:
        if suite_name not in benchmark_dict:
            raise ValueError(f"Unknown LIBERO task suite: {suite_name}")
        count = int(benchmark_dict[suite_name]().n_tasks)
        selected = range(count) if task_ids is None else task_ids
        for task_id in selected:
            if task_id >= count:
                raise ValueError(f"Task ID {task_id} is out of range for {suite_name} ({count} tasks).")
            rows.append(f"{suite_name},{task_id}\n")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("".join(rows), encoding="utf-8")
    print(f"Task list created: {output_file} ({len(rows)} tasks)")
    return output_file


def _read_task_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _is_blocked_override(raw: str) -> bool:
    key = raw.split("=", 1)[0].lstrip("+~")
    return key in {
        "task",
        "ckpt",
        "gpu_id",
        "EVALUATION.output_dir",
    } or key.startswith(
        ("MULTIRUN.", "WORKER.", "hydra.")
    )


def run_evaluation(cfg: DictConfig, groups, task_choice: str, output_dir: Path) -> None:
    jobs = [job for group in groups.values() for job in group]
    pending = [job for job in jobs if read_episode(output_dir, job) is None]
    expected_episodes = int(cfg.EVALUATION.num_trials)

    def summarize():
        for (suite, task_id), group in groups.items():
            aggregate_episodes(
                output_dir, group, output_dir / suite / f"gpu0_task{task_id}_results.json",
                {"task_suite": suite, "task_id": task_id},
            )
        summarize_results(str(output_dir), selected=set(groups), expected_episodes=expected_episodes)

    print(f"Completed episodes: {len(jobs) - len(pending)}; pending episodes: {len(pending)}")
    if not pending:
        summarize()
        return
    if str(cfg.model.get("_target_", "")).startswith("easywam.runtime.create_easywam_"):
        from easywam.model.helpers.checkpoint import check_policy_checkpoint_metadata

        check_policy_checkpoint_metadata(str(cfg.ckpt))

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
    slots, env_slots = build_pool_slots(
        gpu_ids, workers_per_gpu=workers_per_gpu,
        sim_envs_per_gpu=cfg.MULTIRUN.sim_envs_per_gpu, pending_jobs=len(pending),
    )

    worker_dir = output_dir / "workers"
    log_dir = output_dir / "logs"
    worker_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    extra = [value for value in HydraConfig.get().overrides.task if not _is_blocked_override(value)]
    specs = []
    shared_task_path = worker_dir / "pending_episodes.jsonl"
    write_jsonl(shared_task_path, pending)

    for slot in slots:
        worker_index = slot.worker_index
        gpu_id = slot.gpu_id
        command = [
            sys.executable,
            str(WORKER_ENTRY),
            f"task={task_choice}",
            f"ckpt={cfg.ckpt}",
            f"gpu_id={gpu_id}",
            f"EVALUATION.output_dir={output_dir}",
            f"WORKER.task_file={shared_task_path}",
            f"WORKER.worker_index={worker_index}",
            f"MULTIRUN.workers_per_gpu={workers_per_gpu}",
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
        run_worker_pools(
            specs, env_slots=env_slots, task_file=shared_task_path, log_dir=log_dir,
            configure_render=configure_osmesa_worker_env,
        )
    finally:
        summarize()
    if any(read_episode(output_dir, job) is None for job in pending):
        raise RuntimeError(f"LIBERO evaluation incomplete; inspect {output_dir}")


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_libero.yaml",
)
def main(cfg: DictConfig) -> None:
    if cfg.ckpt is None:
        raise ValueError("ckpt must not be None.")
    output_dir = Path(
        os.path.expanduser(os.path.expandvars(str(cfg.EVALUATION.output_dir)))
    ).resolve()
    with evaluation_directory(output_dir, cfg):
        activate_checkout(cfg.EVALUATION.libero_root, output_dir / "runtime/libero_config", prepare=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        task_file_cfg = cfg.MULTIRUN.get("task_file")
        task_file = (
            Path(str(task_file_cfg)).expanduser().resolve()
            if task_file_cfg
            else output_dir / "tasks.txt"
        )
        ids = cfg.MULTIRUN.task_ids
        create_task_file(
            task_file, list(cfg.MULTIRUN.task_suite_names), None if ids is None else list(ids)
        )
        count = int(cfg.EVALUATION.num_trials)
        if not 1 <= count <= 50:
            raise ValueError("LIBERO supports between 1 and 50 published initial states per task.")
        groups = {}
        for row in _read_task_lines(task_file):
            suite, task_id = row.split(",")
            task_id = int(task_id)
            groups[suite, task_id] = list(episode_jobs(
                {"suite": suite, "task_id": task_id}, count,
                get_max_steps(suite, cfg.EVALUATION.get("max_steps")), "roboscope-libero",
            ))
        prepare_episodes(output_dir, (job for group in groups.values() for job in group))
        OmegaConf.save(cfg, output_dir / "manager_config.yaml")
        if bool(cfg.MULTIRUN.get("create_only", False)):
            return
        task_choice = HydraConfig.get().runtime.choices.get("task")
        if not task_choice:
            raise ValueError("Hydra task choice is empty.")
        run_evaluation(cfg, groups, str(task_choice), output_dir)


if __name__ == "__main__":
    main()
