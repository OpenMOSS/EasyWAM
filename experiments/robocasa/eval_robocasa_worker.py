"""RoboCasa365 policy and rollout worker."""

from __future__ import annotations

import inspect
import json
import logging
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import PartialState
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from easywam.data.lerobot.processors.wam_processor import WAMProcessor  # noqa: E402
from easywam.data.lerobot.prompts import DEFAULT_PROMPT  # noqa: E402
from easywam.data.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from experiments.robocasa.simulator import CAMERA_KEYS, STATE_KEYS, RoboCasaEnvProcess  # noqa: E402
from experiments.local_policy import RemotePolicy, connect_policy, serve_local_policy
from experiments.rollout_pool import RolloutDispatcher
from experiments.result_io import read_episode, write_episode
from experiments.robocasa.robocasa_utils import ACTION_STEPS, CONSTRUCTOR_SEED, NATIVE_ENVS
from easywam.model.helpers.inference import (  # noqa: E402
    configure_inference_compile_from_config,
    configure_model_execution,
)

from easywam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()

os.environ["TOKENIZERS_PARALLELISM"] = "false"

@dataclass
class RoboCasaEvalRuntime:
    model: torch.nn.Module | RemotePolicy | None
    processor: WAMProcessor
    action_horizon: int
    input_w: int
    input_h: int


def extract_robocasa_state(observation: dict[str, Any]) -> np.ndarray:
    """Flatten state in exactly the order used by RoboCasa365 LeRobot data."""
    state = np.concatenate([np.asarray(observation[key]) for key in STATE_KEYS])
    if state.shape != (16,):
        raise ValueError(f"Expected 16-D RoboCasa state, got shape {state.shape}.")
    return state.astype(np.float32, copy=False)


def concatenate_robocasa_images(observation: dict[str, Any]) -> np.ndarray:
    """Concatenate left, right, and wrist RGB cameras in training order."""
    images = [np.asarray(observation[key], dtype=np.uint8) for key in CAMERA_KEYS]
    if any(image.shape != (256, 256, 3) for image in images):
        raise ValueError(
            "RoboCasa evaluation expects three 256x256 RGB observations; got "
            f"{[image.shape for image in images]}."
        )
    return np.concatenate(images, axis=1)


def robocasa_action_dict(action: np.ndarray) -> dict[str, np.ndarray]:
    """Map the RoboCasa365 12-D dataset action to the Gym action dictionary."""
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (12,):
        raise ValueError(f"Expected a 12-D RoboCasa action, got shape {action.shape}.")
    # Do not use robocasa.utils.env_utils.convert_action: its flat order differs
    # from the official RoboCasa365 LeRobot dataset used for training here.
    return {
        "action.base_motion": action[0:4].copy(),
        "action.control_mode": action[4:5].copy(),
        "action.end_effector_position": action[5:8].copy(),
        "action.end_effector_rotation": action[8:11].copy(),
        "action.gripper_close": action[11:12].copy(),
    }


def _normalize_mixed_precision(value: str) -> str:
    key = str(value).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(f"Unsupported mixed_precision: {value}.")
    return key


def _model_dtype(value: str) -> torch.dtype:
    return {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        _normalize_mixed_precision(value)
    ]


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    candidates: list[Path] = []
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    if explicit:
        candidates.append(Path(os.path.expandvars(os.path.expanduser(str(explicit)))))
    ckpt = Path(os.path.expandvars(os.path.expanduser(str(cfg.ckpt))))
    candidates.extend(parent / "dataset_stats.json" for parent in list(ckpt.parents)[:4])
    for candidate in candidates:
        if candidate.resolve().is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not locate dataset_stats.json beside the checkpoint. Pass "
        "EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def _normalize_state(state: np.ndarray, processor: WAMProcessor) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("RoboCasa evaluation expects one merged state field.")
    key = state_meta[0]["key"]
    batch = {"state": {key: torch.as_tensor(state).float().unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    batch = processor.normalizer.forward(batch)
    return batch["state"][key]


def _denormalize_action(action: torch.Tensor, processor: WAMProcessor) -> np.ndarray:
    if action.ndim != 2:
        raise ValueError(f"Expected action [T,D], got {tuple(action.shape)}.")
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError("RoboCasa evaluation expects one merged action field.")
    key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][key]
    return normalizer.backward(action.unsqueeze(0).float().cpu()).numpy()


def observation_to_model_input(
    observation: dict[str, Any], runtime: RoboCasaEvalRuntime
) -> tuple[np.ndarray, torch.Tensor]:
    rgb = concatenate_robocasa_images(observation)
    if (rgb.shape[0], rgb.shape[1]) != (runtime.input_h, runtime.input_w):
        raise ValueError(
            f"Concatenated image is {rgb.shape[:2]}, but config expects "
            f"{(runtime.input_h, runtime.input_w)}."
        )
    proprio = _normalize_state(extract_robocasa_state(observation), runtime.processor)
    return rgb, proprio


def _predict_action_chunk(
    observation: dict[str, Any],
    instruction: str,
    runtime: RoboCasaEvalRuntime,
    cfg: DictConfig,
) -> np.ndarray:
    rgb, proprio = observation_to_model_input(observation, runtime)
    prompt = DEFAULT_PROMPT.format(task=instruction)
    configured_steps = cfg.EVALUATION.get("num_inference_steps")
    kwargs = {
        "input_rgb": rgb,
        "action_horizon": runtime.action_horizon,
        "negative_prompt": str(cfg.EVALUATION.get("negative_prompt", "")),
        "text_cfg_scale": float(cfg.EVALUATION.get("text_cfg_scale", 1.0)),
        "num_inference_steps": int(
            cfg.eval_num_inference_steps if configured_steps is None else configured_steps
        ),
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.sigma_shift)
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
    }
    if getattr(runtime.model, "_eval_supports_num_video_frames", False):
        kwargs["num_video_frames"] = (
            (int(cfg.data.train.num_frames) - 1)
            // int(cfg.data.train.action_video_freq_ratio)
            + 1
        )

    prediction = runtime.model.submit("action", prompt=prompt, **kwargs)

    action = _denormalize_action(prediction["action"], runtime.processor)[0]
    if action.shape[-1] != 12:
        raise ValueError(f"Model returned action dimension {action.shape[-1]}, expected 12.")
    return action


def _video_mode(cfg: DictConfig) -> str:
    mode = str(cfg.EVALUATION.get("video_mode", "none")).lower()
    if mode not in {"none", "failures", "all"}:
        raise ValueError("EVALUATION.video_mode must be one of: none, failures, all.")
    return mode


def _save_video(
    path: Path, frames: list[np.ndarray], instruction: str, *, fps: int
) -> None:
    if not frames:
        return
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps)
    path.with_suffix(".txt").write_text(instruction + "\n", encoding="utf-8")


@dataclass
class EpisodeSlot:
    observation: dict
    instruction: str
    steps: int = 0
    done: bool = False
    success: bool = False
    recent_success: deque = field(default_factory=lambda: deque(maxlen=2))
    frames: list = field(default_factory=list)


def run_episode_group(envs, runtimes, cfg, horizon, pool):
    video_mode = _video_mode(cfg)
    slots = []
    for env in envs:
        if env.horizon != horizon:
            raise RuntimeError(f"RoboCasa simulator horizon {env.horizon} differs from {horizon}.")
        observation = env.reset()
        slots.append(EpisodeSlot(observation, str(observation["annotation.human.task_description"])))

    def predict(slot, runtime):
        actions = _predict_action_chunk(slot.observation, slot.instruction, runtime, cfg)
        if len(actions) < ACTION_STEPS:
            raise ValueError(f"RoboCasa needs {ACTION_STEPS} actions per inference.")
        return actions

    group_success = False
    while not all(slot.done for slot in slots):
        # Native inference includes even finished slots. Each slot has its own policy connection.
        predictions = list(pool.map(predict, slots, runtimes))
        pending = []
        for slot, env, chunk in zip(slots, envs, predictions):
            if not slot.done:
                actions = [robocasa_action_dict(action) for action in chunk[:min(ACTION_STEPS, horizon - slot.steps)]]
                future = pool.submit(env.step_group, actions, slot.steps, save_video=video_mode != "none")
                pending.append((slot, future))
        for slot, future in pending:
            slot.observation, native_done, successes, frames = future.result()
            slot.frames.extend(frames)
            slot.steps += len(successes)
            slot.done = native_done or slot.steps == horizon
            slot.success = slot.success or any(successes)
            slot.recent_success.extend(successes)
        if all(slot.recent_success and slot.recent_success[0] for slot in slots):
            group_success = True
            break
    return slots, group_success


def evaluate_task_groups(cfg, runtime, *, groups, endpoint, output_dir):
    task = groups[0][0]
    with ExitStack() as stack:
        envs, runtimes = [], []
        for slot in range(NATIVE_ENVS):
            env = RoboCasaEnvProcess(
                task["task_name"], task["split"], CONSTRUCTOR_SEED + slot,
                simulator_python=Path(cfg.EVALUATION.sim_python or sys.executable).expanduser().absolute(),
                source_root=Path(cfg.EVALUATION.robocasa_root).expanduser().resolve(),
            )
            stack.callback(env.close)
            envs.append(env)
            runtimes.append(replace(runtime, model=stack.enter_context(connect_policy(endpoint))))

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=NATIVE_ENVS))
        for jobs in groups:
            started = time.perf_counter()
            slots, group_success = run_episode_group(envs, runtimes, cfg, task["max_steps"], pool)
            elapsed = time.perf_counter() - started
            for job, slot in zip(jobs, slots):
                if read_episode(output_dir, job) is not None:
                    continue
                video_mode = _video_mode(cfg)
                if video_mode == "all" or (video_mode == "failures" and not slot.success):
                    suffix = "success" if slot.success else "failure"
                    video = output_dir / job["task_set"] / job["task_name"] / "videos"
                    _save_video(
                        video / f"episode_{job['episode_id']:03d}_{suffix}.mp4",
                        slot.frames, slot.instruction, fps=10,
                    )
                termination = "group_success" if group_success else (
                    "horizon" if slot.steps == job["max_steps"] else "simulator_done"
                )
                write_episode(output_dir, job, {
                    "success": slot.success, "steps": slot.steps, "termination": termination,
                    "task_description": slot.instruction, "duration": elapsed,
                })


def build_eval_runtime(cfg: DictConfig, *, load_model: bool = True) -> RoboCasaEvalRuntime:
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _video_mode(cfg)

    model = None
    if load_model:
        PartialState().config = cfg
        model_device = str(
            cfg.EVALUATION.get("device")
            or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        model = instantiate(
            cfg.model,
            model_dtype=_model_dtype(cfg.get("mixed_precision", "bf16")),
            device=model_device,
        )
        model = configure_model_execution(
            model,
            vae_micro_batch_size=cfg.get("vae_micro_batch_size", 1),
            inference_cross_kv_reuse=cfg.get("inference_cross_kv_reuse", True),
        )
        model.load_checkpoint(str(cfg.ckpt), merge_lora=True)
        model = model.to(model_device).eval()
        model = configure_inference_compile_from_config(model, cfg.EVALUATION)
        model._eval_supports_num_video_frames = (
            "num_video_frames" in inspect.signature(model.infer_action_batch).parameters
        )

    dataset_stats_path = _resolve_dataset_stats_path(cfg)
    dataset_stats = load_dataset_stats_from_json(str(dataset_stats_path))
    processor: WAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(dataset_stats)
    logging.info("Using dataset stats: %s", dataset_stats_path)

    configured_horizon = cfg.EVALUATION.get("action_horizon")
    action_horizon = (
        int(cfg.data.train.num_frames) - 1
        if configured_horizon is None
        else int(configured_horizon)
    )
    if action_horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {action_horizon}.")
    video_size = cfg.data.train.video_size
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H,W], got {video_size}.")
    return RoboCasaEvalRuntime(
        model=model,
        processor=processor,
        action_horizon=action_horizon,
        input_h=int(video_size[0]),
        input_w=int(video_size[1]),
    )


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
    def actor_main():
        while True:
            with dispatcher.job() as claimed:
                if claimed is None:
                    return
                _, raw, endpoint = claimed
                evaluate_task_groups(
                    cfg, base_runtime, groups=json.loads(raw), endpoint=endpoint, output_dir=output_dir,
                )

    with ThreadPoolExecutor(
        max_workers=actor_count, thread_name_prefix="robocasa-rollout"
    ) as executor:
        futures = [executor.submit(actor_main) for _ in range(actor_count)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
