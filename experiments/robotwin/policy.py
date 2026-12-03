"""Dual-arm EasyWAM policy for RoboTwin."""

import inspect
import logging
import os
import signal
import socketserver
import sys
import time
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.lerobot.processors.wam_processor import WAMProcessor
from data.lerobot.prompts import DEFAULT_PROMPT
from data.lerobot.utils.normalizer import load_dataset_stats_from_json
from experiments.local_policy import receive, send
from experiments.batched_inference import DynamicInferenceBatcher
from experiments.image_utils import (
    concatenate_head_and_wrists,
    resize_rgb as _resize_rgb,
    rgb_to_tensor,
)
from model.helpers.inference import configure_inference_compile_from_config, configure_model_execution

logger = logging.getLogger(__name__)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    key = str(mixed_precision).strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


class RoboTwinPolicy:
    def __init__(self, cfg: DictConfig) -> None:
        evaluation = cfg.EVALUATION
        multi = cfg.MULTIRUN
        data = cfg.data.train
        device = str(evaluation.device or "cuda")
        dtype = _mixed_precision_to_model_dtype(cfg.mixed_precision)
        checkpoint = str(cfg.ckpt)
        stats_path = Path(evaluation.dataset_stats_path)

        self.action_horizon = (
            int(data.num_frames) - 1 if evaluation.action_horizon is None
            else int(evaluation.action_horizon)
        )
        if self.action_horizon <= 0:
            raise ValueError("EVALUATION.action_horizon must be positive.")
        self.replan_steps = max(1, min(int(evaluation.replan_steps), self.action_horizon))
        steps = evaluation.num_inference_steps
        self.num_inference_steps = int(cfg.eval_num_inference_steps if steps is None else steps)
        self.sigma_shift = None if evaluation.sigma_shift is None else float(evaluation.sigma_shift)
        self.seed = None if cfg.seed is None else int(cfg.seed)
        self.text_cfg_scale = float(evaluation.text_cfg_scale)
        self.negative_prompt = str(evaluation.negative_prompt)
        self.rand_device = str(evaluation.rand_device)
        self.timing_enabled = bool(evaluation.timing_enabled)
        self._num_video_frames = (int(data.num_frames) - 1) // int(data.action_video_freq_ratio) + 1

        self.model = instantiate(cfg.model, model_dtype=dtype, device=device)
        self.model = configure_model_execution(
            self.model,
            vae_micro_batch_size=cfg.get("vae_micro_batch_size", 1),
            inference_cross_kv_reuse=cfg.get("inference_cross_kv_reuse", True),
        )
        self.model.load_checkpoint(checkpoint, merge_lora=True)
        self.model = self.model.to(device).eval()
        self.model = configure_inference_compile_from_config(self.model, evaluation)
        self._supports_num_video_frames = (
            "num_video_frames" in inspect.signature(self.model.infer_action_batch).parameters
        )

        self.processor: WAMProcessor = instantiate(data.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))
        batch_size = int(multi.inference_batch_size)
        self.batcher = DynamicInferenceBatcher(
            self.model,
            max_batch_size=batch_size,
            wait_ms=float(multi.inference_batch_wait_ms),
            prompt_cache_size=int(multi.prompt_cache_size),
        )
        logger.info(
            "Initialized RoboTwin policy | ckpt=%s | stats=%s | horizon=%d | replan=%d",
            checkpoint,
            stats_path,
            self.action_horizon,
            self.replan_steps,
        )

    def _normalize_state(self, state: np.ndarray) -> torch.Tensor:
        state_meta = self.processor.shape_meta["state"]
        if len(state_meta) != 1:
            raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
        state_key = state_meta[0]["key"]

        state_batch = {
            "state": {
                state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            }
        }
        state_batch = self.processor.action_state_transform(state_batch)
        state_batch = self.processor.normalizer.forward(state_batch)
        return state_batch["state"][state_key]

    def _denormalize_action(self, action: torch.Tensor) -> np.ndarray:
        if action.ndim != 2:
            raise ValueError(f"Expected action tensor [T,D], got {tuple(action.shape)}")

        action_meta = self.processor.shape_meta["action"]
        if len(action_meta) != 1:
            raise ValueError("Expected exactly one merged action key in shape_meta['action'].")

        action_key = action_meta[0]["key"]
        normalizer = self.processor.normalizer.normalizers["action"][action_key]
        denorm = normalizer.backward(action.unsqueeze(0).to(dtype=torch.float32, device="cpu"))
        return denorm.numpy()

    def predict(self, features):
        head = _resize_rgb(features["images.head"], (320, 256))
        left = _resize_rgb(features["images.left_wrist"], (160, 128))
        right = _resize_rgb(features["images.right_wrist"], (160, 128))
        image_tensor = rgb_to_tensor(concatenate_head_and_wrists(head, left, right))
        proprio = self._normalize_state(np.asarray(features["state.joints"], dtype=np.float32))
        instruction = str(features["language.instruction"])
        prompt = DEFAULT_PROMPT.format(task=instruction)
        infer_kwargs = {
            "action_horizon": self.action_horizon,
            "negative_prompt": self.negative_prompt,
            "text_cfg_scale": self.text_cfg_scale,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "rand_device": self.rand_device,
        }
        if self._supports_num_video_frames:
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        pred = self.batcher.submit(
            "action", prompt=prompt, input_image=image_tensor,
            proprio=proprio, seed=self.seed, **infer_kwargs,
        )
        if self.timing_enabled:
            logger.info("RoboTwin inference took %.3fs", time.perf_counter() - infer_t0)
        chunk = self._denormalize_action(pred["action"])[0][:self.replan_steps]
        if chunk.ndim != 2 or chunk.shape[1] != 14 or not len(chunk) or not np.isfinite(chunk).all():
            raise ValueError("RoboTwin requires a nonempty chunk of finite 14-D joint actions.")
        # The native launcher accepts arm joints first and maps grippers into qpos.
        return chunk[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]]

    def close(self):
        self.batcher.close()


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        episode = None
        while True:
            try:
                operation, payload = receive(self.rfile)
            except EOFError:
                return
            try:
                result = None
                if operation == "reset":
                    episode = payload["context"]["episode_id"]
                elif operation == "end_episode" and episode == payload["episode_id"]:
                    episode = None
                elif operation == "act":
                    observation = payload["observation"]
                    if episode is None or observation["episode_id"] != episode:
                        raise ValueError("Policy inference requires a matching reset.")
                    result = {"action_chunk": {"actions": self.server.policy.predict(observation["features"])}}
                else:
                    raise ValueError(f"Unexpected RoboTwin operation {operation!r}.")
            except Exception as error:
                send(self.wfile, (False, f"{type(error).__name__}: {error}"))
            else:
                send(self.wfile, (True, result))


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 128


def _exit_on_terminate(_signum, _frame):
    raise SystemExit


def serve(cfg):
    signal.signal(signal.SIGTERM, _exit_on_terminate)
    policy = RoboTwinPolicy(cfg)
    endpoint = os.environ["EASYWAM_POLICY_ENDPOINT"]
    try:
        with Server(endpoint, Handler) as server:
            server.policy = policy
            Path(endpoint + ".ready").touch()
            server.serve_forever()
    finally:
        policy.close()
