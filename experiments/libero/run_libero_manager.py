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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.render_backend import (  # noqa: E402
    configure_mujoco_worker_env,
)
from experiments.libero.result_utils import summarize_results, valid_result_path  # noqa: E402
from experiments.rollout_pool import (
    build_pool_slots,
    evaluation_directory,
    resolve_gpu_ids,
    run_worker_pools,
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


def run_evaluation(cfg: DictConfig, task_file: Path, task_choice: str, output_dir: Path) -> None:
    all_tasks = _read_task_lines(task_file)
    expected_episodes = int(cfg.EVALUATION.num_trials)
    selected = set()
    tasks = []
    for task in all_tasks:
        suite_name, raw_task_id = task.split(",", 1)
        item = (suite_name, int(raw_task_id))
        if item in selected:
            raise ValueError(f"Duplicate LIBERO task: {item}")
        selected.add(item)
        if valid_result_path(
            output_dir, suite_name, int(raw_task_id), expected_episodes
        ) is None:
            tasks.append(task)
    print(f"Completed tasks: {len(all_tasks) - len(tasks)}; pending tasks: {len(tasks)}")
    if not tasks:
        summarize_results(str(output_dir), selected=selected, expected_episodes=expected_episodes)
        return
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
        sim_envs_per_gpu=cfg.MULTIRUN.sim_envs_per_gpu, pending_jobs=len(tasks),
    )

    worker_dir = output_dir / "workers"
    log_dir = output_dir / "logs"
    worker_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    extra = [value for value in HydraConfig.get().overrides.task if not _is_blocked_override(value)]
    specs = []
    shared_task_path = worker_dir / "pending_tasks.txt"
    shared_task_path.write_text("\n".join(tasks) + "\n", encoding="utf-8")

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
            configure_render=configure_mujoco_worker_env,
        )
    finally:
        summarize_results(str(output_dir), selected=selected, expected_episodes=expected_episodes)
    if any(valid_result_path(output_dir, suite, task, expected_episodes) is None
           for suite, task in selected):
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
        OmegaConf.save(cfg, output_dir / "manager_config.yaml")
        if bool(cfg.MULTIRUN.get("create_only", False)):
            return
        task_choice = HydraConfig.get().runtime.choices.get("task")
        if not task_choice:
            raise ValueError("Hydra task choice is empty.")
        run_evaluation(cfg, task_file, str(task_choice), output_dir)


if __name__ == "__main__":
    main()
