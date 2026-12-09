"""Dual-arm EasyWAM policy for the RoboDojo XPolicyLab server."""

import argparse
import asyncio
import inspect
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from easywam.data.lerobot.processors.wam_processor import WAMProcessor
from easywam.data.lerobot.prompts import DEFAULT_PROMPT
from easywam.data.lerobot.utils.normalizer import load_dataset_stats_from_json
from experiments.batched_inference import DynamicInferenceBatcher
from experiments.image_utils import (
    concatenate_head_and_wrists,
    resize_rgb as _resize_rgb,
    rgb_to_tensor,
)
from easywam.model.helpers.inference import configure_inference_compile_from_config, configure_model_execution

logger = logging.getLogger(__name__)


@dataclass
class _PolicySession:
    observation: Optional[Dict[str, Any]] = None
    batch_observations: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    timing: Dict[str, float] = field(
        default_factory=lambda: {"prompt_encode_s": 0.0, "infer_s": 0.0, "sim_s": 0.0}
    )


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


def _observation_instruction(observation: Dict[str, Any]) -> str:
    value = observation.get("instruction", observation.get("instructions", ""))
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return str(value)


def pack_xpolicylab_joint_state(observation: Dict[str, Any]) -> np.ndarray:
    """Pack XPolicyLab dual-arm joint state in the joint-only dataset order."""
    state = observation.get("state")
    if not isinstance(state, dict):
        raise KeyError("XPolicyLab observation is missing the 'state' mapping.")
    keys = (
        "left_arm_joint_state",
        "left_ee_joint_state",
        "right_arm_joint_state",
        "right_ee_joint_state",
    )
    missing = [key for key in keys if key not in state]
    if missing:
        raise KeyError(f"XPolicyLab observation is missing state keys: {missing}")
    vector = np.concatenate(
        [np.asarray(state[key], dtype=np.float32).reshape(-1) for key in keys]
    )
    if vector.shape != (14,):
        raise ValueError(f"Expected a 14-D joint state, got shape {vector.shape}.")
    return vector


def action_vector_to_xpolicylab(action: np.ndarray) -> Dict[str, Any]:
    """Convert EasyWAM's 14-D action to XPolicyLab joint fields."""
    vector = np.asarray(action, dtype=np.float32).reshape(-1)
    if vector.shape != (14,):
        raise ValueError(f"Expected a 14-D RoboDojo action, got shape {vector.shape}.")
    fields: Dict[str, Any] = {
        "left_arm_joint_state": vector[:6],
        "left_ee_joint_state": vector[6:7],
        "right_arm_joint_state": vector[7:13],
        "right_ee_joint_state": vector[13:14],
    }
    return fields


class XPolicyLabPolicy:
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
        self._batch_executor = ThreadPoolExecutor(max_workers=batch_size)

        self._sessions: Dict[str, _PolicySession] = {}
        self._sessions_lock = threading.Lock()

        logger.info(
            "Initialized RoboDojo policy | ckpt=%s | stats=%s | horizon=%d | replan=%d",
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

    def _build_image_tensor(self, observation: Dict[str, Any]) -> torch.Tensor:
        vision = observation.get("vision")
        if not isinstance(vision, dict):
            raise KeyError("XPolicyLab observation is missing the 'vision' mapping.")

        def camera_rgb(name: str) -> np.ndarray:
            camera = vision.get(name)
            if not isinstance(camera, dict) or "color" not in camera:
                raise KeyError(f"XPolicyLab observation is missing vision.{name}.color.")
            return np.asarray(camera["color"], dtype=np.uint8)

        head = _resize_rgb(camera_rgb("cam_head"), (320, 256))
        left = _resize_rgb(camera_rgb("cam_left_wrist"), (160, 128))
        right = _resize_rgb(camera_rgb("cam_right_wrist"), (160, 128))
        image = concatenate_head_and_wrists(head, left, right)
        return rgb_to_tensor(image)

    def _infer_action_chunk(
        self, observation: Dict[str, Any], instruction: str, session: _PolicySession
    ) -> np.ndarray:
        image_tensor = self._build_image_tensor(observation)
        state_vector = pack_xpolicylab_joint_state(observation)
        proprio = self._normalize_state(state_vector)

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
            prompt_seconds = float(pred.get("prompt_encode_seconds", 0.0))
            session.timing["prompt_encode_s"] += prompt_seconds
            session.timing["infer_s"] += max(0.0, time.perf_counter() - infer_t0 - prompt_seconds)

        action_tensor = pred["action"]  # [T, D]
        action_chunk = self._denormalize_action(action_tensor)[0]  # [T, D]
        return action_chunk

    def invoke(self, session_id: str, command: str, payload: Any = None) -> Any:
        with self._sessions_lock:
            session = self._sessions.setdefault(session_id, _PolicySession())
        if command == "update_obs":
            if not isinstance(payload, dict):
                raise TypeError("update_obs expects one XPolicyLab observation mapping.")
            session.observation = payload
            return None
        if command == "update_obs_batch":
            if not isinstance(payload, list):
                raise TypeError("update_obs_batch expects a list of observations.")
            observations = {}
            for observation in payload:
                if not isinstance(observation, dict) or "env_idx" not in observation:
                    raise TypeError("Each batch observation must contain env_idx.")
                index = int(observation["env_idx"])
                if index in observations:
                    raise ValueError(f"Duplicate env_idx in batch: {index}")
                observations[index] = observation
            session.batch_observations = observations
            return None
        if command == "get_action":
            if session.observation is None:
                raise ValueError("get_action requires update_obs to be called first.")
            instruction = _observation_instruction(session.observation)
            action_chunk = self._infer_action_chunk(
                session.observation, instruction, session
            )
            n_exec = min(self.replan_steps, action_chunk.shape[0])
            return [
                action_vector_to_xpolicylab(action_chunk[index])
                for index in range(n_exec)
            ]
        if command == "get_action_batch":
            if not isinstance(payload, list):
                raise TypeError("get_action_batch expects a list of environment indices.")
            indices = [int(index) for index in payload]
            if len(set(indices)) != len(indices):
                raise ValueError("get_action_batch contains duplicate environment indices.")
            missing = [index for index in indices if index not in session.batch_observations]
            if missing:
                raise ValueError(f"Missing observations for environment indices: {missing}")

            def infer(index: int) -> list[Dict[str, Any]]:
                observation = session.batch_observations[index]
                instruction = _observation_instruction(observation)
                chunk = self._infer_action_chunk(observation, instruction, session)
                return [
                    action_vector_to_xpolicylab(chunk[step])
                    for step in range(min(self.replan_steps, chunk.shape[0]))
                ]

            return list(self._batch_executor.map(infer, indices))
        if command == "reset":
            session.observation = None
            session.batch_observations.clear()
            session.timing = {"prompt_encode_s": 0.0, "infer_s": 0.0, "sim_s": 0.0}
            return None
        if command == "trial_end":
            session.observation = None
            session.batch_observations.clear()
            return None
        if command == "get_timing_rollout":
            return {key: float(value) for key, value in session.timing.items()}
        raise AttributeError(f"No policy command named {command!r}")

    def close_session(self, session_id: str) -> None:
        with self._sessions_lock:
            self._sessions.pop(session_id, None)

    def close(self) -> None:
        self._batch_executor.shutdown(wait=True)
        self.batcher.close()


def _session_id(frame: Any) -> str:
    return str(
        frame.evaluation_id
        or frame.trial_id
        or frame.action_case_id
        or "robodojo-default"
    )


def _install_xpolicylab_path(sim_root: Path) -> None:
    xpolicylab_root = sim_root / "XPolicyLab"
    if not (xpolicylab_root / "client_server" / "ws" / "model_server.py").is_file():
        raise FileNotFoundError(
            "The XPolicyLab submodule is missing. Clone the simulator with "
            "--recurse-submodules or run git submodule update --init --recursive."
        )
    sys.path.insert(0, str(sim_root))
    sys.path.insert(0, str(xpolicylab_root))


def _server_class():
    from client_server.ws.model_server import PolicyServer
    from client_server.ws.protocol.messages import MessageType
    from XPolicyLab.utils.process_data import decode_obs_images

    class SessionAwarePolicyServer(PolicyServer):
        async def _invoke(self, frame: Any, command: str, payload: Any = None) -> Any:
            return await asyncio.to_thread(
                self.model.invoke, _session_id(frame), command, payload
            )

        async def _dispatch_frame(self, frame: Any):
            if frame.message_type == MessageType.CALL:
                command = frame.payload.get("func_name")
                if not isinstance(command, str) or not command or command.startswith("_"):
                    raise ValueError(f"Invalid model function: {command!r}")
                payload = frame.payload.get("obs")
                if payload is not None and command in {"update_obs", "update_obs_batch"}:
                    payload = await asyncio.to_thread(decode_obs_images, payload)
                started = time.perf_counter()
                result = await self._invoke(frame, command, payload)
                response = {"ok": True, "latency_ms": (time.perf_counter() - started) * 1000}
                if result is not None:
                    response["result"] = result
                return self._reply(frame, MessageType.CALL_RESULT, response)

            if frame.message_type == MessageType.RESET:
                result = await self._invoke(frame, "reset")
                response = {"ok": True}
                if result is not None:
                    response["result"] = result
                return self._reply(frame, MessageType.RESET_RESULT, response)

            if frame.message_type == MessageType.PREPARE_CASE:
                return self._reply(frame, MessageType.PREPARE_CASE_ACK, {"ok": True})

            if frame.message_type == MessageType.TRIAL_END:
                result = await self._invoke(frame, "trial_end", dict(frame.payload))
                response = {"ok": True}
                if result is not None:
                    response["result"] = result
                return self._reply(frame, MessageType.TRIAL_END_ACK, response)

            if frame.message_type == MessageType.CLOSE:
                close_session = getattr(self.model, "close_session", None)
                if callable(close_session):
                    await asyncio.to_thread(close_session, _session_id(frame))
                return None

            return await super()._dispatch_frame(frame)

    return SessionAwarePolicyServer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    sim_root = args.sim_root.expanduser().resolve()
    _install_xpolicylab_path(sim_root)
    config = OmegaConf.create(json.loads(args.config))

    from client_server.ws.model_server import PolicyServerConfig

    model = XPolicyLabPolicy(config)
    server_type = _server_class()
    server = server_type(
        model,
        PolicyServerConfig(host=args.host, port=args.port),
    )
    try:
        asyncio.run(server.serve_forever())
    finally:
        close = getattr(model, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
