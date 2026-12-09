"""Shared model, processor, and normalization helpers for evaluation policies."""

from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

from easywam.data.lerobot.processors.wam_processor import WAMProcessor
from easywam.data.lerobot.utils.normalizer import load_dataset_stats_from_json
from easywam.model.helpers.inference import (
    configure_inference_compile_from_config,
    configure_model_execution,
)
from easywam.utils.pytorch_utils import mixed_precision_to_dtype


def resolve_eval_device(cfg: DictConfig) -> str:
    eval_device = cfg.EVALUATION.get("device")
    if eval_device is not None:
        return str(eval_device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    candidates: list[Path] = []
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    if explicit is not None:
        candidates.append(Path(os.path.expandvars(os.path.expanduser(str(explicit)))))
    if cfg.get("ckpt") is not None:
        ckpt = Path(os.path.expandvars(os.path.expanduser(str(cfg.ckpt))))
        candidates.extend(parent / "dataset_stats.json" for parent in list(ckpt.parents)[:4])

    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved

    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def num_video_frames(cfg: DictConfig) -> int:
    return (int(cfg.data.train.num_frames) - 1) // int(cfg.data.train.action_video_freq_ratio) + 1


def resolve_action_horizon(cfg: DictConfig) -> int:
    configured = cfg.EVALUATION.get("action_horizon")
    horizon = int(cfg.data.train.num_frames) - 1 if configured is None else int(configured)
    if horizon <= 0:
        raise ValueError(f"EVALUATION.action_horizon must be positive, got {horizon}.")
    return horizon


def normalize_state(state: np.ndarray, processor: WAMProcessor) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("Expected exactly one merged state key in shape_meta['state'].")
    state_key = state_meta[0]["key"]
    batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    batch = processor.normalizer.forward(batch)
    return batch["state"][state_key]


def denormalize_action(action: torch.Tensor, processor: WAMProcessor) -> np.ndarray:
    if action.ndim != 2:
        raise ValueError(f"Expected action tensor [T,D], got {tuple(action.shape)}")
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError("Expected exactly one merged action key in shape_meta['action'].")
    action_key = action_meta[0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    return normalizer.backward(action.detach().unsqueeze(0).to(dtype=torch.float32, device="cpu")).numpy()


def load_eval_processor(
    cfg: DictConfig, stats_path: str | Path | None = None
) -> tuple[WAMProcessor, Path]:
    resolved_stats = (
        Path(str(stats_path)).expanduser().resolve()
        if stats_path is not None
        else resolve_dataset_stats_path(cfg)
    )
    processor: WAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(resolved_stats)))
    logging.info("Using dataset stats: %s", resolved_stats)
    return processor, resolved_stats


def load_eval_model(cfg: DictConfig) -> torch.nn.Module:
    device = resolve_eval_device(cfg)
    model_dtype = mixed_precision_to_dtype(str(cfg.get("mixed_precision", "bf16")))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
    model = configure_model_execution(
        model,
        vae_micro_batch_size=cfg.get("vae_micro_batch_size", 1),
        inference_cross_kv_reuse=cfg.get("inference_cross_kv_reuse", True),
    )
    model.load_checkpoint(str(cfg.ckpt), merge_lora=True)
    logging.info("Loaded checkpoint via model.load_checkpoint: %s", cfg.ckpt)
    model = model.to(device).eval()
    model = configure_inference_compile_from_config(model, cfg.EVALUATION)
    model._eval_supports_num_video_frames = (
        "num_video_frames" in inspect.signature(model.infer_action_batch).parameters
    )
    return model
