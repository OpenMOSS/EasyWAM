"""RoboCasa365 policy and rollout worker."""

from __future__ import annotations

import json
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
import hydra
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from easywam.data.lerobot.processors.wam_processor import WAMProcessor  # noqa: E402
from easywam.data.lerobot.prompts import DEFAULT_PROMPT  # noqa: E402
from experiments.policy_utils import (  # noqa: E402
    denormalize_action,
    load_eval_model,
    load_eval_processor,
    normalize_state,
    num_video_frames,
    resolve_action_horizon,
)
from experiments.robocasa.simulator import CAMERA_KEYS, STATE_KEYS, RoboCasaEnvProcess  # noqa: E402
from experiments.local_policy import RemotePolicy, connect_policy, serve_local_policy
from experiments.rollout_pool import RolloutDispatcher
from experiments.result_io import read_episode, write_episode
from experiments.robocasa.robocasa_utils import ACTION_STEPS, CONSTRUCTOR_SEED, NATIVE_ENVS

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


def observation_to_model_input(
    observation: dict[str, Any], runtime: RoboCasaEvalRuntime
) -> tuple[np.ndarray, torch.Tensor]:
    rgb = concatenate_robocasa_images(observation)
    if (rgb.shape[0], rgb.shape[1]) != (runtime.input_h, runtime.input_w):
        raise ValueError(
            f"Concatenated image is {rgb.shape[:2]}, but config expects "
            f"{(runtime.input_h, runtime.input_w)}."
        )
    proprio = normalize_state(extract_robocasa_state(observation), runtime.processor)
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
        kwargs["num_video_frames"] = num_video_frames(cfg)

    prediction = runtime.model.submit("action", prompt=prompt, **kwargs)

    action = denormalize_action(prediction["action"], runtime.processor)[0]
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
    gate_enabled = bool(cfg.EVALUATION.get("chunk_camera_rendering", True)) and video_mode == "none"
    while not all(slot.done for slot in slots):
        active = [(slot, env, runtime) for slot, env, runtime in zip(slots, envs, runtimes) if not slot.done]
        predictions = list(pool.map(predict, (item[0] for item in active), (item[2] for item in active)))
        pending = []
        for (slot, env, _runtime), chunk in zip(active, predictions):
            actions = [robocasa_action_dict(action) for action in chunk[:min(ACTION_STEPS, horizon - slot.steps)]]
            future = pool.submit(
                env.step_group, actions, slot.steps,
                save_video=video_mode != "none", gate_enabled=gate_enabled,
            )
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

    model = load_eval_model(cfg) if load_model else None
    processor, _ = load_eval_processor(cfg)
    action_horizon = resolve_action_horizon(cfg)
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
    version_base=None,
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
