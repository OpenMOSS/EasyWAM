"""Long-lived single-GPU worker for LIBERO-Pro evaluation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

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


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="benchmark/sim_libero_pro.yaml",
)
def main(cfg: DictConfig) -> None:
    task_file_value = cfg.WORKER.get("task_file")
    config_value = cfg.EVALUATION.get("libero_pro_config_path")
    if not task_file_value or not config_value:
        raise ValueError(
            "WORKER.task_file and EVALUATION.libero_pro_config_path are required."
        )
    activate_runtime(cfg.EVALUATION.libero_pro_root, config_value)

    # Import only after the requested LIBERO-Pro checkout has been activated.
    from libero.libero import benchmark
    from experiments.libero.rollout import run_libero_worker_actors

    task_file = resolve_path(str(task_file_value))
    output_dir = resolve_path(str(cfg.EVALUATION.output_dir))
    os.environ.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    run_libero_worker_actors(
        cfg,
        task_file=task_file,
        output_dir=output_dir,
        open_suite=lambda name: instantiate_suite(benchmark, name),
        create_env=get_libero_env,
        verify_task_name=True,
    )


if __name__ == "__main__":
    main()
