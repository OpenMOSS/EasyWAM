"""Long-lived single-GPU worker for LIBERO-Pro evaluation."""

from __future__ import annotations

import json
from contextlib import ExitStack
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

from experiments.libero_pro.libero_pro_utils import (  # noqa: E402
    activate_runtime,
    get_libero_env,
    instantiate_suite,
    resolve_path,
)
from experiments.result_io import read_episode, write_episode
from experiments.local_policy import connect_policy, serve_local_policy
from experiments.rollout_pool import RolloutDispatcher  # noqa: E402


@hydra.main(
    version_base="1.3",
    config_path="../../configs",
    config_name="benchmark/sim_libero_pro.yaml",
)
def main(cfg: DictConfig) -> None:
    task_file_value = cfg.WORKER.get("task_file")
    config_value = cfg.EVALUATION.get("libero_pro_config_path")
    if not task_file_value or not config_value:
        raise ValueError(
            "WORKER.task_file and "
            "EVALUATION.libero_pro_config_path are required."
        )
    activate_runtime(cfg.EVALUATION.libero_pro_root, config_value)

    # Import only after the requested LIBERO-Pro checkout has been activated.
    from libero.libero import benchmark

    from experiments.libero.rollout import (
        build_eval_runtime,
        evaluate_task_episode,
        open_task_environment,
    )

    task_file = resolve_path(str(task_file_value))
    output_dir = resolve_path(str(cfg.EVALUATION.output_dir))
    if os.environ.get("EASYWAM_POOL_ROLE") == "policy":
        serve_local_policy(cfg, build_eval_runtime)
        return
    dispatcher = RolloutDispatcher(task_file)
    if not dispatcher.tasks:
        return
    base_runtime = build_eval_runtime(cfg, load_model=False)
    actor_count = int(os.environ["EASYWAM_ACTORS"])
    os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    def actor_main(actor_index: int) -> None:
        suites = {}
        task_key = None
        with ExitStack() as environments:
            while True:
                with dispatcher.job() as claimed:
                    if claimed is None:
                        return
                    task_index, raw, endpoint = claimed
                    job = json.loads(raw)
                    if read_episode(output_dir, job) is not None:
                        continue
                    suite_name = job["suite"]
                    task_id = job["task_id"]
                    if suite_name not in suites:
                        suites[suite_name] = instantiate_suite(benchmark, suite_name)
                    suite = suites[suite_name]
                    if str(suite.get_task(task_id).name) != job["task_name"]:
                        raise RuntimeError(f"Task manifest mismatch for {suite_name}:{task_id}.")
                    local_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
                    with open_dict(local_cfg):
                        local_cfg.EVALUATION.task_suite_name = suite_name
                        local_cfg.EVALUATION.task_id = task_id
                        local_cfg.EVALUATION.max_steps = job["max_steps"]
                    if task_key != (suite_name, task_id):
                        task_key = None
                        environments.close()
                        initial_states = suite.get_task_init_states(task_id)
                        env, description = open_task_environment(local_cfg, suite.get_task(task_id), get_libero_env)
                        environments.callback(env.close)
                        task_key = (suite_name, task_id)
                    logging.info(
                        "[Episode %d/%d] Actor %d started %s:%d:%d",
                        task_index + 1, len(dispatcher.tasks), actor_index, suite_name, task_id,
                        job["episode_id"],
                    )
                    try:
                        with connect_policy(endpoint) as policy:
                            runtime = replace(base_runtime, model=policy)
                            result = evaluate_task_episode(
                                local_cfg, runtime, initial_states=initial_states, episode_id=job["episode_id"],
                                env=env, task_description=description,
                            )
                    except Exception:
                        task_key = None
                        environments.close()
                        raise
                    write_episode(output_dir, job, result)
                    logging.info(
                        "[Episode %d/%d] %s:%d:%d %s after %d steps (%.2fs)",
                        task_index + 1, len(dispatcher.tasks), suite_name, task_id, job["episode_id"],
                        result["termination"], result["steps"], result["duration"],
                    )

    with ThreadPoolExecutor(
        max_workers=actor_count, thread_name_prefix="rollout"
    ) as executor:
        futures = [executor.submit(actor_main, index) for index in range(actor_count)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
