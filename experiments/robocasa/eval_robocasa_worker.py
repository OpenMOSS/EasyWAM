"""Long-lived model worker for dynamically batched RoboCasa rollouts."""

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

from experiments.robocasa.rollout import (  # noqa: E402
    build_eval_runtime,
    evaluate_task_with_runtime,
)
from experiments.robocasa.result_utils import (  # noqa: E402
    write_json_atomic,
    task_result_path,
    valid_result_path,
)
from experiments.local_policy import connect_policy, serve_local_policy
from experiments.rollout_pool import RolloutDispatcher  # noqa: E402


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_robocasa.yaml",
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
        while True:
            with dispatcher.job() as claimed:
                if claimed is None:
                    return
                task_index, raw, endpoint = claimed
                with connect_policy(endpoint) as policy:
                    runtime = replace(base_runtime, model=policy)
                    task_set, task_name = (value.strip() for value in next(csv.reader([raw])))
                    if not task_set or not task_name:
                        raise ValueError(f"Invalid RoboCasa task row in {task_path}.")
                    if valid_result_path(
                        output_dir,
                        task_set,
                        task_name,
                        str(cfg.EVALUATION.split),
                        int(cfg.EVALUATION.num_trials),
                    ):
                        continue
                    logging.info(
                        "[Task %d/%d] actor=%d task=%s/%s",
                        task_index + 1,
                        len(dispatcher.tasks),
                        actor_index,
                        task_set,
                        task_name,
                    )
                    local_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
                    with open_dict(local_cfg):
                        local_cfg.EVALUATION.task_set = task_set
                        local_cfg.EVALUATION.task_name = task_name
                    result = evaluate_task_with_runtime(
                        local_cfg,
                        runtime,
                        result_metadata={"worker_index": worker_index, "actor_index": actor_index},
                    )
                    write_json_atomic(
                        task_result_path(output_dir, task_set, task_name), result
                    )
                    logging.info(
                        "Completed %s/%s: %d/%d in %.2fs",
                        task_set,
                        task_name,
                        result["successes"],
                        result["total_episodes"],
                        result["duration"],
                    )

    with ThreadPoolExecutor(
        max_workers=actor_count, thread_name_prefix="robocasa-rollout"
    ) as executor:
        futures = [executor.submit(actor_main, index) for index in range(actor_count)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
