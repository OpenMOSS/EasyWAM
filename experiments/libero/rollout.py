"""Shared rollout implementation for LIBERO, LIBERO-Plus, and LIBERO-Pro."""

import json
import logging
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiments.image_utils import center_crop_resize as _center_crop_resize
from experiments.local_policy import PolicyConnectionPool, RemotePolicy, serve_local_policy
from experiments.policy_utils import (
    denormalize_action,
    load_eval_model,
    load_eval_processor,
    normalize_state,
    num_video_frames,
    resolve_action_horizon,
)
from experiments.result_io import read_episode, write_episode
from experiments.rollout_pool import RolloutDispatcher

from easywam.data.lerobot.processors.wam_processor import WAMProcessor
from easywam.data.lerobot.prompts import DEFAULT_PROMPT

from easywam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()

os.environ["TOKENIZERS_PARALLELISM"] = "false"


@dataclass
class LiberoEvalRuntime:
    model: torch.nn.Module | RemotePolicy | None
    processor: WAMProcessor
    action_horizon: int
    input_w: int
    input_h: int


def _obs_to_model_input(
    obs: dict,
    cfg: DictConfig,
    processor: WAMProcessor,
    width: int,
    height: int,
):
    imgs = get_libero_image(obs)
    image_meta = processor.shape_meta["images"]
    if len(image_meta) < int(processor.num_output_cameras):
        raise ValueError(
            f"shape_meta.images has {len(image_meta)} entries, "
            f"but num_output_cameras={processor.num_output_cameras}."
        )

    def _meta_to_hw(meta: dict, camera_idx: int) -> tuple[int, int]:
        shape = meta["shape"]
        if len(shape) != 3:
            raise ValueError(f"shape_meta.images[{camera_idx}].shape must be [C,H,W], got {shape}")
        return int(shape[1]), int(shape[2])

    concatenation = cfg.data.train.get("concat_multi_camera", "horizontal")
    num_cameras = processor.num_output_cameras
    if num_cameras == 1:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        rgb = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
    elif num_cameras == 2:
        primary_h, primary_w = _meta_to_hw(image_meta[0], camera_idx=0)
        wrist_h, wrist_w = _meta_to_hw(image_meta[1], camera_idx=1)
        primary = _center_crop_resize(imgs["image"], width=primary_w, height=primary_h)
        wrist = _center_crop_resize(imgs["wrist_image"], width=wrist_w, height=wrist_h)
        if concatenation == "horizontal":
            rgb = np.concatenate([primary, wrist], axis=1)
        elif concatenation == "vertical":
            rgb = np.concatenate([primary, wrist], axis=0)
        else:
            raise ValueError(f"Invalid concat_multi_camera: {concatenation}")
    else:
        raise ValueError(f"LIBERO eval currently supports num_output_cameras in [1, 2], got {num_cameras}.")

    actual_h, actual_w = int(rgb.shape[0]), int(rgb.shape[1])
    expected_h, expected_w = int(height), int(width)
    image_shapes = [meta["shape"] for meta in image_meta]
    assert actual_h == expected_h and actual_w == expected_w, (
        "Input image size mismatch after per-camera resize + concat: "
        f"got (H,W)=({actual_h},{actual_w}), expected (H,W)=({expected_h},{expected_w}) "
        f"from data.train.video_size={[expected_h, expected_w]}; "
        f"shape_meta.images={image_shapes}, concat_multi_camera={concatenation}."
    )

    proprio = normalize_state(_extract_sim_state(obs), processor)
    return rgb, proprio, imgs


def _extract_sim_state(obs: dict) -> np.ndarray:
    """Build simulator state from current observation.

    This is used as proprio input for model inference.
    """
    state = np.concatenate(
        (
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return state


def _validate_visualize_future_video_cfg(cfg: DictConfig) -> None:
    if not bool(cfg.EVALUATION.get("visualize_future_video", False)):
        return

    video_dit_config = cfg.model.get("video_dit_config")
    if video_dit_config is None:
        video_dit_config = cfg.model.backbone.get("dit_config", {})
    action_conditioned = video_dit_config.get("action_conditioned", False)
    if action_conditioned is not False:
        raise ValueError(
            "EVALUATION.visualize_future_video=true requires "
            "model.backbone.dit_config.action_conditioned=false."
        )


def _select_predicted_future_frames(pred_video: list[Image.Image], cfg: DictConfig) -> list[Image.Image]:
    if len(pred_video) == 0:
        raise ValueError("`infer_joint` returned an empty predicted video.")

    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    keep_frames = 1 + num_future_frames
    return list(pred_video[:keep_frames])


def _get_future_frame_capture_steps(cfg: DictConfig) -> list[int]:
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    action_video_freq_ratio = int(cfg.data.train.action_video_freq_ratio)
    num_future_frames = replan_steps // action_video_freq_ratio
    return [step_idx * action_video_freq_ratio for step_idx in range(num_future_frames + 1)]


def _frame_to_rgb_array(frame: Any) -> np.ndarray:
    if isinstance(frame, dict):
        images = []
        for value in frame.values():
            value_array = np.array(value) if isinstance(value, Image.Image) else np.array(value, copy=True)
            images.append(value_array)
        return np.concatenate(images, axis=1)
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"))
    return np.array(frame, copy=True)


def _compute_clip_mean_psnr(
    gt_frames: list[Any],
    pred_frames: list[Any],
    eps: float = 1e-8,
) -> Optional[float]:
    if len(gt_frames) == 0 or len(pred_frames) == 0:
        return None
    assert len(gt_frames) == len(pred_frames), (
        "GT/pred frame count mismatch for PSNR: "
        f"len(gt_frames)={len(gt_frames)} len(pred_frames)={len(pred_frames)}. "
        "This indicates temporal misalignment in future-video capture."
    )
    num_frames = len(gt_frames)

    frame_psnr_values = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        gt_image = _frame_to_rgb_array(gt_frame)
        pred_image = _frame_to_rgb_array(pred_frame)
        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_f32 = gt_image.astype(np.float32)
        pred_f32 = pred_image.astype(np.float32)
        mse = float(np.mean((pred_f32 - gt_f32) ** 2))
        psnr = 10.0 * np.log10((255.0 * 255.0) / max(mse, eps))
        frame_psnr_values.append(float(psnr))

    if len(frame_psnr_values) == 0:
        return None
    return float(np.mean(frame_psnr_values))


def _predict_action_chunk(
    obs: dict,
    task_description: str,
    model: RemotePolicy,
    processor: WAMProcessor,
    cfg: DictConfig,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    timing: dict[str, float],
) -> tuple[np.ndarray, dict, Optional[list[Image.Image]]]:
    num_inference_steps_cfg = cfg.EVALUATION.get("num_inference_steps", None)
    if num_inference_steps_cfg is None:
        num_inference_steps = int(cfg.get("eval_num_inference_steps", 20))
    else:
        num_inference_steps = int(num_inference_steps_cfg)
    prompt_template = DEFAULT_PROMPT
    prompt = prompt_template.format(task=task_description)
    rgb, proprio, imgs = _obs_to_model_input(
        obs,
        cfg=cfg,
        processor=processor,
        width=input_w,
        height=input_h,
    )

    infer_kwargs = {
        "input_rgb": rgb,
        "action_horizon": action_horizon,
        "num_inference_steps": num_inference_steps,
        "proprio": proprio,
        "sigma_shift": (
            None
            if cfg.EVALUATION.get("sigma_shift") is None
            else float(cfg.EVALUATION.get("sigma_shift"))
        ),
        "seed": None if cfg.get("seed") is None else int(cfg.seed),
        "rand_device": str(cfg.EVALUATION.get("rand_device", "cpu")),
    }
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    predicted_future_frames = None
    if visualize_future_video or bool(getattr(model, "_eval_supports_num_video_frames", False)):
        infer_kwargs["num_video_frames"] = num_video_frames(cfg)

    infer_started = time.perf_counter()
    pred = model.submit(
        "joint" if visualize_future_video else "action",
        prompt=prompt,
        **infer_kwargs,
    )
    timing["prompt_encode_seconds"] += float(pred.get("prompt_encode_seconds", 0.0))
    if visualize_future_video:
        predicted_future_frames = _select_predicted_future_frames(pred["video"], cfg)
    timing["inference_seconds"] += time.perf_counter() - infer_started
    action = pred["action"]  # [T, D]

    action = denormalize_action(action, processor)[0]  # [T, D]

    # The dataloader flips the sign of the gripper action to align with other datasets
    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
    action[..., -1] = action[..., -1] * 2 - 1
    action = invert_gripper_action(action)
    if bool(cfg.EVALUATION.get("binarize_gripper", False)):
        action[..., -1] = np.sign(action[..., -1])
    return action, imgs, predicted_future_frames


DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
LIBERO_ENV_RESOLUTION = 256


def get_libero_dummy_action():
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]

def get_libero_image(obs):
    """Extracts image from observations and preprocesses it."""
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    # IMPORTANT: rotate 180 degrees to match train preprocessing

    # [yc] wrist image
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    # IMPORTANT: rotate 180 degrees to match train preprocessing

    return {
        "image": img,
        "wrist_image": wrist_img
    }

def save_rollout_video(rollout_dir, rollout_images, idx, success, task_description, fps=24):
    """Saves an MP4 replay of an episode."""
    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    mp4_path = f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}--task={processed_task_description}.mp4"
    import imageio
    from PIL import Image, ImageDraw

    video_writer = imageio.get_writer(mp4_path, fps=fps)
    for img in rollout_images:
        if isinstance(img, dict):
            image = []
            for key, value in img.items():
                value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
                pil_img = Image.fromarray(value_array)
                draw = ImageDraw.Draw(pil_img)
                draw.text((10, 10), f"{key}", fill=(255, 255, 255))
                image.append(np.array(pil_img))
            frame = np.concatenate(image, axis=1)
        elif isinstance(img, Image.Image):
            frame = np.array(img.convert("RGB"))
        else:
            frame = np.array(img)
        video_writer.append_data(frame)
    video_writer.close()
    print(f"Saved rollout MP4 at path {mp4_path}")
    return mp4_path


def save_prediction_video(
    rollout_dir,
    gt_frames,
    pred_frames,
    idx,
    replan_idx,
    success,
    task_description,
    fps=8,
):
    """Saves an MP4 comparison of ground-truth and predicted future frames for one replanning clip."""
    from PIL import Image, ImageDraw

    num_frames = min(len(gt_frames), len(pred_frames))
    if num_frames <= 0:
        raise ValueError("Cannot save prediction video with empty GT/pred frame lists.")

    stitched_frames = []
    for gt_frame, pred_frame in zip(gt_frames[:num_frames], pred_frames[:num_frames]):
        if isinstance(gt_frame, dict):
            gt_images = []
            for value in gt_frame.values():
                value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
                gt_images.append(value_array)
            gt_image = np.concatenate(gt_images, axis=1)
        elif isinstance(gt_frame, Image.Image):
            gt_image = np.array(gt_frame.convert("RGB"))
        else:
            gt_image = np.array(gt_frame)

        if isinstance(pred_frame, Image.Image):
            pred_image = np.array(pred_frame.convert("RGB"))
        else:
            pred_image = np.array(pred_frame)

        target_h, target_w = pred_image.shape[:2]
        if gt_image.shape[:2] != (target_h, target_w):
            gt_image = np.array(
                Image.fromarray(gt_image).resize((target_w, target_h), resample=Image.BILINEAR)
            )

        gt_pil = Image.fromarray(gt_image)
        ImageDraw.Draw(gt_pil).text((10, 10), "gt", fill=(255, 255, 255))
        pred_pil = Image.fromarray(pred_image)
        ImageDraw.Draw(pred_pil).text((10, 10), "pred", fill=(255, 255, 255))
        stitched_frames.append(
            Image.fromarray(np.concatenate([np.array(pred_pil), np.array(gt_pil)], axis=0))
        )

    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    try:
        replan_tag = f"{int(replan_idx):04d}"
    except (TypeError, ValueError):
        replan_tag = str(replan_idx)
    mp4_path = (
        f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}"
        f"--task={processed_task_description}--replan={replan_tag}--gt-pred.mp4"
    )
    from easywam.utils.video_io import save_mp4

    save_mp4(stitched_frames, mp4_path, fps=fps)
    print(f"Saved predicted future comparison MP4 at path {mp4_path}")
    return mp4_path

def quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55

    Converts quaternion to axis-angle format.
    Returns a unit vector direction scaled by its angle in radians.

    Args:
        quat (np.array): (x,y,z,w) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def invert_gripper_action(action):
    """
    Flips the sign of the gripper action (last dimension of action vector).
    This is necessary for some environments where -1 = open, +1 = close, since
    the RLDS dataloader aligns gripper actions such that 0 = close, 1 = open.
    """
    action[..., -1] = action[..., -1] * -1.0
    return action


class ActionEnsembler:
    def __init__(self):
        self.action_cache = defaultdict(list)

    def reset(self):
        self.action_cache.clear()

    def add_actions(self, action_chunk: np.ndarray, start_timestamp: int):
        horizon, action_dim = action_chunk.shape

        for i in range(horizon):
            target_ts = start_timestamp + i
            self.action_cache[target_ts].append(action_chunk[i, :])

    def get_action(self, timestamp: int) -> np.ndarray:
        if timestamp not in self.action_cache:
            raise ValueError(f"No actions cached for timestamp {timestamp}")
        preds = self.action_cache[timestamp]
        stacked_preds = np.stack(preds, axis=0)
        averaged_action = np.mean(stacked_preds, axis=0)
        return averaged_action


def _get_video_mode(cfg: DictConfig) -> str:
    mode = str(cfg.EVALUATION.get("video_mode", "none")).strip().lower()
    if mode not in {"none", "failures", "all"}:
        raise ValueError(
            f"Unsupported EVALUATION.video_mode: {mode}. "
            "Expected one of: ['none', 'failures', 'all']."
        )
    return mode


def run_single_episode(
    env,
    initial_state,
    task_description: str,
    model: RemotePolicy,
    processor: WAMProcessor,
    cfg: DictConfig,
    episode_idx: int,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    timing: dict[str, float],
    max_steps: int,
) -> tuple[bool, str, int, list, list[dict[str, Any]], Optional[float]]:
    max_steps = int(max_steps)
    replan_steps = int(cfg.EVALUATION.get("replan_steps", 5))
    num_steps_wait = int(cfg.EVALUATION.get("num_steps_wait", 5))
    use_action_ensembler = bool(cfg.EVALUATION.get("use_action_ensembler", False))
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    collect_rollout_video = _get_video_mode(cfg) != "none"
    capture_steps = set(_get_future_frame_capture_steps(cfg)[1:])

    sim_started = time.perf_counter()
    obs, done, terminated = env.start_episode(
        initial_state, [get_libero_dummy_action()] * num_steps_wait,
        gate_enabled=bool(cfg.EVALUATION.chunk_camera_rendering)
        and not collect_rollout_video and not visualize_future_video,
    )
    timing["simulation_seconds"] += time.perf_counter() - sim_started
    if use_action_ensembler:
        ensembler = ActionEnsembler()
        ensembler.reset()

    replay_images = []
    predicted_future_video_clips: list[dict[str, Any]] = []
    episode_future_clip_psnr: list[float] = []
    pending_actions: list[list[float]] = []
    current_predicted_future_clip: Optional[dict[str, Any]] = None
    current_replan_step = 0
    current_replan_idx = -1

    t = 0
    pbar = tqdm(
        total=max_steps,
        desc=f"Episode {episode_idx + 1}",
        disable=not bool(cfg.EVALUATION.get("progress", True)),
    )
    while t < max_steps and not (done or terminated):
        pbar.update(1)
        if len(pending_actions) == 0:
            action_chunk, imgs, predicted_future_frames = _predict_action_chunk(
                obs=obs,
                task_description=task_description,
                model=model,
                processor=processor,
                cfg=cfg,
                action_horizon=action_horizon,
                input_w=input_w,
                input_h=input_h,
                timing=timing,
            )
            if predicted_future_frames is not None:
                current_replan_idx += 1
                current_predicted_future_clip = {
                    "replan_idx": current_replan_idx,
                    "gt_frames": [imgs.copy()],
                    "pred_frames": predicted_future_frames,
                }
            else:
                current_predicted_future_clip = None
            current_replan_step = 0
            if use_action_ensembler:
                ensembler.add_actions(action_chunk, t)
                pending_actions = [ensembler.get_action(ts).tolist() for ts in range(t, t + replan_steps)]
            else:
                pending_actions = action_chunk[:replan_steps].tolist()
            if collect_rollout_video:
                replay_images.append(imgs.copy())
        else:
            if collect_rollout_video:
                imgs = get_libero_image(obs)
                replay_images.append(imgs.copy())

        sim_started = time.perf_counter()
        if not collect_rollout_video and not visualize_future_video:
            actions = pending_actions[:max_steps - t]
            obs, done, executed, terminated = env.step_chunk(actions)
            pbar.update(executed - 1)
            t += executed - 1
            del pending_actions[:executed]
        else:
            obs, _, done, info = env.step(pending_actions.pop(0))
            terminated = info["_evaluation_terminated"]
        timing["simulation_seconds"] += time.perf_counter() - sim_started
        if visualize_future_video and current_predicted_future_clip is not None:
            current_replan_step += 1
            if current_replan_step in capture_steps:
                current_predicted_future_clip["gt_frames"].append(get_libero_image(obs))
            if done or terminated or not pending_actions or t + 1 == max_steps:
                expected_frame_count = 1 + sum(
                    1 for capture_step in capture_steps if capture_step <= current_replan_step
                )
                gt_len = len(current_predicted_future_clip["gt_frames"])
                pred_len = len(current_predicted_future_clip["pred_frames"])
                assert gt_len == expected_frame_count, (
                    "GT future frames do not match expected capture count: "
                    f"gt_len={gt_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']} "
                    f"current_replan_step={current_replan_step} capture_steps={sorted(capture_steps)}."
                )
                assert pred_len >= expected_frame_count, (
                    "Predicted future frames shorter than expected capture count: "
                    f"pred_len={pred_len} expected={expected_frame_count} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                if pred_len != expected_frame_count:
                    logging.info(
                        "Align predicted clip length to executed steps: "
                        "episode=%s replan=%s done=%s expected=%s pred_full=%s",
                        episode_idx,
                        current_predicted_future_clip["replan_idx"],
                        done,
                        expected_frame_count,
                        pred_len,
                    )
                current_predicted_future_clip["pred_frames"] = current_predicted_future_clip["pred_frames"][
                    :expected_frame_count
                ]
                assert len(current_predicted_future_clip["gt_frames"]) == len(
                    current_predicted_future_clip["pred_frames"]
                ), (
                    "GT/pred frame count mismatch after alignment: "
                    f"len(gt_frames)={len(current_predicted_future_clip['gt_frames'])} "
                    f"len(pred_frames)={len(current_predicted_future_clip['pred_frames'])} "
                    f"episode={episode_idx} replan={current_predicted_future_clip['replan_idx']}."
                )
                clip_psnr = _compute_clip_mean_psnr(
                    current_predicted_future_clip["gt_frames"],
                    current_predicted_future_clip["pred_frames"],
                )
                if clip_psnr is not None:
                    episode_future_clip_psnr.append(clip_psnr)
                predicted_future_video_clips.append(current_predicted_future_clip)
                current_predicted_future_clip = None
        t += 1
        if done or terminated:
            break
    pbar.close()

    episode_mean_psnr = (
        float(np.mean(episode_future_clip_psnr)) if len(episode_future_clip_psnr) > 0 else None
    )
    reason = "success" if done else "simulator_done" if terminated else "horizon"
    return bool(done), reason, t, replay_images, predicted_future_video_clips, episode_mean_psnr


def evaluate_episode(
    env,
    task_description,
    initial_state,
    trial_idx,
    model: RemotePolicy,
    processor: WAMProcessor,
    cfg: DictConfig,
    video_dir: Path,
    predicted_video_dir: Path,
    *,
    action_horizon: int,
    input_w: int,
    input_h: int,
    task_id: int,
    max_steps: int,
) -> dict:
    timing = {
        "environment_initialize_seconds": 0.0,
        "prompt_encode_seconds": 0.0,
        "inference_seconds": 0.0,
        "simulation_seconds": 0.0,
    }
    resolved_task_id = int(task_id)
    visualize_future_video = bool(cfg.EVALUATION.get("visualize_future_video", False))
    video_mode = _get_video_mode(cfg)
    if video_mode != "none":
        video_dir.mkdir(parents=True, exist_ok=True)
    if visualize_future_video:
        predicted_video_dir.mkdir(parents=True, exist_ok=True)
    success, termination, steps, replay_images, predicted_future_video_clips, episode_mean_psnr = run_single_episode(
        env=env,
        initial_state=initial_state,
        task_description=task_description,
        model=model,
        processor=processor,
        cfg=cfg,
        episode_idx=trial_idx,
        action_horizon=action_horizon,
        input_w=input_w,
        input_h=input_h,
        timing=timing,
        max_steps=max_steps,
    )
    if video_mode == "all" or (video_mode == "failures" and not success):
        save_rollout_video(
            video_dir,
            replay_images,
            f"task{resolved_task_id}_trial{trial_idx}",
            success=success,
            task_description=task_description,
        )
    if visualize_future_video:
        if len(predicted_future_video_clips) == 0:
            logging.warning(
                "No predicted future frames collected for task %s trial %s.",
                resolved_task_id,
                trial_idx,
            )
        else:
            all_gt_frames = []
            all_pred_frames = []
            for clip in predicted_future_video_clips:
                all_gt_frames.extend(clip["gt_frames"])
                all_pred_frames.extend(clip["pred_frames"])
                save_prediction_video(
                    predicted_video_dir,
                    clip["gt_frames"],
                    clip["pred_frames"],
                    f"task{resolved_task_id}_trial{trial_idx}",
                    clip["replan_idx"],
                    success=success,
                    task_description=task_description,
                )
            save_prediction_video(
                predicted_video_dir,
                all_gt_frames,
                all_pred_frames,
                f"task{resolved_task_id}_trial{trial_idx}",
                "all",
                success=success,
                task_description=task_description,
            )

    results = {
        "success": success,
        "termination": termination,
        "steps": steps,
        "task_description": task_description,
        "future_video_psnr_mean": episode_mean_psnr,
    }
    if bool(cfg.EVALUATION.get("timing_enabled", False)):
        results["timing"] = timing
    return results


def build_eval_runtime(cfg: DictConfig, *, load_model: bool = True) -> LiberoEvalRuntime:
    if cfg.ckpt is None:
        raise ValueError("cfg.ckpt must not be None.")
    _validate_visualize_future_video_cfg(cfg)
    _get_video_mode(cfg)

    model = load_eval_model(cfg) if load_model else None
    processor, _ = load_eval_processor(cfg)
    action_horizon = resolve_action_horizon(cfg)

    video_size = cfg.data.train.get("video_size", [224, 224])
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H, W], got {video_size}")
    return LiberoEvalRuntime(
        model=model,
        processor=processor,
        action_horizon=action_horizon,
        input_w=int(video_size[1]),
        input_h=int(video_size[0]),
    )


def open_task_environment(cfg, task, create_env):
    return create_env(
        task, LIBERO_ENV_RESOLUTION, int(cfg.EVALUATION.env_seed),
        prompt_source=str(cfg.EVALUATION.prompt_source),
    )


def evaluate_task_episode(
    cfg,
    runtime,
    *,
    initial_states,
    episode_id,
    env,
    task_description,
    suite_name: str,
    task_id: int,
    max_steps: int,
):
    started = time.perf_counter()
    suite = str(suite_name)
    resolved_task_id = int(task_id)
    if not 0 <= episode_id < len(initial_states):
        raise ValueError(f"{suite}:{resolved_task_id} lacks published initial state {episode_id}.")
    directory = Path(cfg.EVALUATION.output_dir) / suite
    result = evaluate_episode(
        env, task_description, initial_states[episode_id], episode_id, runtime.model, runtime.processor,
        cfg, directory / "videos", directory / "predicted_videos",
        action_horizon=runtime.action_horizon, input_w=runtime.input_w, input_h=runtime.input_h,
        task_id=resolved_task_id, max_steps=max_steps,
    )
    result["duration"] = time.perf_counter() - started
    return result


def run_libero_worker_actors(
    cfg: DictConfig,
    *,
    task_file: Path,
    output_dir: Path,
    open_suite: Callable[[str], Any],
    create_env: Callable[..., Any],
    verify_task_name: bool = False,
) -> None:
    if os.environ.get("EASYWAM_POOL_ROLE") == "policy":
        serve_local_policy(cfg, build_eval_runtime)
        return
    dispatcher = RolloutDispatcher(task_file)
    if not dispatcher.tasks:
        return
    base_runtime = build_eval_runtime(cfg, load_model=False)
    actor_count = int(os.environ["EASYWAM_ACTORS"])

    def actor_main(actor_index: int) -> None:
        suites: dict[str, Any] = {}
        task_key = None
        with ExitStack() as environments, PolicyConnectionPool() as connections:
            while True:
                preferred = None if task_key is None else f"{task_key[0]}:{task_key[1]}"
                with dispatcher.job(preferred_group=preferred, spread_groups=True) as claimed:
                    if claimed is None:
                        return
                    task_index, raw, endpoint = claimed
                    job = json.loads(raw)
                    if read_episode(output_dir, job) is not None:
                        continue
                    suite_name = job["suite"]
                    task_id = job["task_id"]
                    if suite_name not in suites:
                        suites[suite_name] = open_suite(suite_name)
                    suite = suites[suite_name]
                    if verify_task_name and str(suite.get_task(task_id).name) != job["task_name"]:
                        raise RuntimeError(f"Task manifest mismatch for {suite_name}:{task_id}.")
                    if task_key != (suite_name, task_id):
                        task_key = None
                        environments.close()
                        initial_states = suite.get_task_init_states(task_id)
                        env, description = open_task_environment(cfg, suite.get_task(task_id), create_env)
                        environments.callback(env.close)
                        task_key = (suite_name, task_id)
                    logging.info(
                        "[Episode %d/%d] Actor %d started %s:%d:%d",
                        task_index + 1, len(dispatcher.tasks), actor_index, suite_name, task_id,
                        job["episode_id"],
                    )
                    try:
                        policy = connections.get(endpoint)
                        runtime = replace(base_runtime, model=policy)
                        result = evaluate_task_episode(
                            cfg, runtime, initial_states=initial_states, episode_id=job["episode_id"],
                            env=env, task_description=description,
                            suite_name=suite_name, task_id=task_id, max_steps=job["max_steps"],
                        )
                    except Exception:
                        connections.drop(endpoint)
                        task_key = None
                        environments.close()
                        raise
                    write_episode(output_dir, job, result)
                    logging.info(
                        "[Episode %d/%d] %s:%d:%d %s after %d steps (%.2fs)",
                        task_index + 1, len(dispatcher.tasks), suite_name, task_id, job["episode_id"],
                        result["termination"], result["steps"], result["duration"],
                    )

    with ThreadPoolExecutor(max_workers=actor_count, thread_name_prefix="rollout") as executor:
        futures = [executor.submit(actor_main, index) for index in range(actor_count)]
        for future in futures:
            future.result()
