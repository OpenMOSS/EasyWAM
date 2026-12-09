"""Long-lived single-GPU worker for LIBERO-Plus evaluation."""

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

from experiments.libero.rollout import run_libero_worker_actors  # noqa: E402
from experiments.libero.simulator import activate_checkout  # noqa: E402
from experiments.libero_plus.libero_plus_utils import get_libero_env, instantiate_suite  # noqa: E402


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="benchmark/sim_libero_plus.yaml",
)
def main(cfg: DictConfig) -> None:
    if int(cfg.EVALUATION.num_trials) != 1:
        raise ValueError("LIBERO-Plus requires EVALUATION.num_trials=1.")
    task_file_value = cfg.WORKER.get("task_file")
    if not task_file_value:
        raise ValueError("WORKER.task_file is required.")
    task_file = Path(str(task_file_value)).expanduser().resolve()
    output_dir = Path(str(cfg.EVALUATION.output_dir)).expanduser().resolve()

    if os.environ.get("EASYWAM_POOL_ROLE") == "policy":
        run_libero_worker_actors(
            cfg, task_file=task_file, output_dir=output_dir,
            open_suite=lambda name: None, create_env=get_libero_env,
        )
        return

    activate_checkout(cfg.EVALUATION.libero_root, output_dir / "runtime/libero_config")
    from libero.libero import benchmark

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
