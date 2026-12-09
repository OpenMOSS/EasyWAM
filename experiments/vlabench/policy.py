"""Run a model server in the EasyWAM environment; no VLABench imports here."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


import threading

import numpy as np
import torch

from easywam.data.lerobot.prompts import DEFAULT_PROMPT
from experiments.batched_inference import DynamicInferenceBatcher
from experiments.policy_utils import (
    denormalize_action,
    load_eval_model,
    load_eval_processor,
    normalize_state,
    num_video_frames,
    resolve_action_horizon,
)
from easywam.utils.pytorch_utils import set_global_seed
from experiments.vlabench.vlabench_utils import image_tensor


class PolicySession:
    def __init__(self, predict_chunk, replan_steps: int, *, seed=42):
        if replan_steps <= 0:
            raise ValueError("replan_steps must be positive")
        self.predict_chunk = predict_chunk
        self.replan_steps = int(replan_steps)
        self._lock = threading.Lock()
        self.seed = seed
        self._chunk_index = 0

    def reset(self, seed=None):
        with self._lock:
            self._chunk_index = 0
            if seed is not None:
                self.seed = int(seed)

    def predict(self, payload):
        with self._lock:
            instruction = payload["instruction"]
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("Expected a nonempty instruction")
            seed = None if self.seed is None else self.seed + self._chunk_index
            actions = np.asarray(self.predict_chunk(payload, seed), dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] != 10 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("Model must return finite [horizon,10] actions")
            self._chunk_index += 1
            return actions[:self.replan_steps]

    def close(self):
        self.reset()


class VLABenchRuntime:
    def __init__(self, cfg):
        evaluation = cfg.EVALUATION
        checkpoint = Path(str(cfg.ckpt)).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        set_global_seed(int(cfg.seed))
        self.processor, _ = load_eval_processor(cfg)
        self.model = load_eval_model(cfg)
        self.horizon = resolve_action_horizon(cfg)
        if int(evaluation.replan_steps) <= 0 or int(evaluation.num_inference_steps) <= 0:
            raise ValueError("Action horizon, replan steps and inference steps must be positive")
        self.num_video_frames = num_video_frames(cfg)
        self.cfg = cfg
        self.batcher = DynamicInferenceBatcher(
            self.model, max_batch_size=int(cfg.MULTIRUN.inference_batch_size),
            wait_ms=float(cfg.MULTIRUN.inference_batch_wait_ms),
            prompt_cache_size=int(cfg.MULTIRUN.prompt_cache_size))

    @torch.inference_mode()
    def predict_chunk(self, payload, seed):
        raw_state = np.asarray(payload["state"], dtype=np.float32).reshape(10)
        if not np.isfinite(raw_state).all():
            raise ValueError("Nonfinite proprioception")
        state = normalize_state(raw_state, self.processor)
        ev = self.cfg.EVALUATION
        kwargs = dict(action_horizon=self.horizon, num_inference_steps=int(ev.num_inference_steps),
                      sigma_shift=None if ev.sigma_shift is None else float(ev.sigma_shift),
                      rand_device=str(ev.rand_device), num_video_frames=self.num_video_frames)
        result = self.batcher.submit("action", prompt=DEFAULT_PROMPT.format(task=payload["instruction"]),
                                     input_image=image_tensor(payload["cameras"]),
                                     proprio=state[0], seed=seed, **kwargs)
        return denormalize_action(result["action"], self.processor)[0]

    def new_session(self):
        return PolicySession(self.predict_chunk, min(int(self.cfg.EVALUATION.replan_steps), self.horizon),
                             seed=int(self.cfg.seed))

    def close(self):
        self.batcher.close()


def main():
    from omegaconf import OmegaConf
    from experiments.vlabench.vlabench_utils import create_server

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    runtime = VLABenchRuntime(OmegaConf.load(args.config))
    try:
        with create_server(runtime.new_session, host=args.host, port=args.port) as server:
            server.serve_forever()
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
