"""Long-lived worker for the standard LIBERO benchmark."""

from __future__ import annotations

import csv
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from libero.libero import benchmark

from experiments.libero.rollout import (  # noqa: E402
    build_eval_runtime,
    evaluate_task_with_runtime,
)
from experiments.libero.result_utils import valid_result_path, write_json_atomic  # noqa: E402
from experiments.local_policy import connect_policy, serve_local_policy
from experiments.rollout_pool import RolloutDispatcher  # noqa: E402


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_libero.yaml",
)
def main(cfg: DictConfig) -> None:
    task_file_value = cfg.WORKER.get("task_file")
    if not task_file_value:
        raise ValueError("WORKER.task_file is required.")
    task_path = Path(str(task_file_value)).expanduser().resolve()

    output_dir = Path(str(cfg.EVALUATION.output_dir)).expanduser().resolve()
    if os.environ.get("EASYWAM_POOL_ROLE") == "policy":
        serve_local_policy(cfg, build_eval_runtime)
        return
    dispatcher = RolloutDispatcher(task_path)
    if not dispatcher.tasks:
        return
    base_runtime = build_eval_runtime(cfg, load_model=False)
    actor_count = int(os.environ["EASYWAM_ACTORS"])
    worker_index = int(cfg.WORKER.get("worker_index", cfg.gpu_id))

    def actor_main(actor_index: int) -> None:
        benchmark_dict = benchmark.get_benchmark_dict()
        suites = {}
        while True:
            with dispatcher.job() as claimed:
                if claimed is None:
                    return
                task_index, raw, endpoint = claimed
                with connect_policy(endpoint) as policy:
                    runtime = replace(base_runtime, model=policy)
                    suite_name, task_id_text = next(csv.reader([raw]))
                    suite_name = suite_name.strip()
                    if not suite_name:
                        raise ValueError(f"Invalid empty suite name in {task_path}.")
                    task_id = int(task_id_text)
                    destination = output_dir / suite_name / f"gpu{worker_index}_task{task_id}_results.json"
                    if valid_result_path(output_dir, suite_name, task_id, int(cfg.EVALUATION.num_trials)) is not None:
                        continue
                    logging.info(
                        "[Task %d/%d] Actor %d started %s:%d",
                        task_index + 1, len(dispatcher.tasks), actor_index, suite_name, task_id,
                    )
                    local_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
                    with open_dict(local_cfg):
                        local_cfg.EVALUATION.task_suite_name = suite_name
                        local_cfg.EVALUATION.task_id = task_id
                    if suite_name not in suites:
                        suites[suite_name] = benchmark_dict[suite_name]()
                    result = evaluate_task_with_runtime(local_cfg, runtime, task_suite=suites[suite_name])
                    write_json_atomic(destination, result)
                    logging.info(
                        "[Task %d/%d] Actor %d completed %s:%d: successes=%d/%d duration=%.2fs",
                        task_index + 1, len(dispatcher.tasks), actor_index, suite_name, task_id,
                        result["successes"], result["total_episodes"], result["duration"],
                    )

    with ThreadPoolExecutor(max_workers=actor_count, thread_name_prefix="rollout") as executor:
        futures = [executor.submit(actor_main, index) for index in range(actor_count)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
