"""Dual-arm EasyWAM policy for RoboTwin."""

import logging
import os
import signal
import socketserver
import sys
import time
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from easywam.data.lerobot.prompts import DEFAULT_PROMPT
from experiments.local_policy import receive, send
from experiments.batched_inference import DynamicInferenceBatcher
from experiments.image_utils import (
    concatenate_head_and_wrists,
    resize_rgb as _resize_rgb,
)
from experiments.policy_utils import (
    denormalize_action,
    load_eval_model,
    load_eval_processor,
    normalize_state,
    num_video_frames,
    resolve_action_horizon,
)

logger = logging.getLogger(__name__)


class RoboTwinPolicy:
    def __init__(self, cfg: DictConfig) -> None:
        evaluation = cfg.EVALUATION
        multi = cfg.MULTIRUN

        self.action_horizon = resolve_action_horizon(cfg)
        self.replan_steps = max(1, min(int(evaluation.replan_steps), self.action_horizon))
        steps = evaluation.num_inference_steps
        self.num_inference_steps = int(cfg.eval_num_inference_steps if steps is None else steps)
        self.sigma_shift = None if evaluation.sigma_shift is None else float(evaluation.sigma_shift)
        self.seed = None if cfg.seed is None else int(cfg.seed)
        self.rand_device = str(evaluation.rand_device)
        self.timing_enabled = bool(evaluation.timing_enabled)
        self._num_video_frames = num_video_frames(cfg)

        self.model = load_eval_model(cfg)
        self._supports_num_video_frames = bool(getattr(self.model, "_eval_supports_num_video_frames", False))
        self.processor, stats_path = load_eval_processor(cfg)
        batch_size = int(multi.inference_batch_size)
        self.batcher = DynamicInferenceBatcher(
            self.model,
            max_batch_size=batch_size,
            wait_ms=float(multi.inference_batch_wait_ms),
            prompt_cache_size=int(multi.prompt_cache_size),
        )
        logger.info(
            "Initialized RoboTwin policy | ckpt=%s | stats=%s | horizon=%d | replan=%d",
            cfg.ckpt,
            stats_path,
            self.action_horizon,
            self.replan_steps,
        )

    def predict(self, features):
        head = _resize_rgb(features["images.head"], (320, 256))
        left = _resize_rgb(features["images.left_wrist"], (160, 128))
        right = _resize_rgb(features["images.right_wrist"], (160, 128))
        image_rgb = concatenate_head_and_wrists(head, left, right)
        proprio = normalize_state(np.asarray(features["state.joints"], dtype=np.float32), self.processor)
        instruction = str(features["language.instruction"])
        prompt = DEFAULT_PROMPT.format(task=instruction)
        infer_kwargs = {
            "action_horizon": self.action_horizon,
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": self.sigma_shift,
            "rand_device": self.rand_device,
        }
        if self._supports_num_video_frames:
            infer_kwargs["num_video_frames"] = int(self._num_video_frames)
        infer_t0 = time.perf_counter() if self.timing_enabled else 0.0
        pred = self.batcher.submit(
            "action", prompt=prompt, input_image=image_rgb,
            proprio=proprio, seed=self.seed, **infer_kwargs,
        )
        if self.timing_enabled:
            logger.info("RoboTwin inference took %.3fs", time.perf_counter() - infer_t0)
        chunk = denormalize_action(pred["action"], self.processor)[0][:self.replan_steps]
        if chunk.ndim != 2 or chunk.shape[1] != 14 or not len(chunk) or not np.isfinite(chunk).all():
            raise ValueError("RoboTwin requires a nonempty chunk of finite 14-D joint actions.")
        return chunk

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
