import hashlib
from pathlib import Path
from typing import Any

import torch


TEXT_EMBEDDING_CACHE_VERSION = 3


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def text_embedding_cache_filename(
    prompt_or_hash: str,
    context_len: int,
    encoder_id: str,
    *,
    is_hash: bool = False,
    dtype: torch.dtype | None = None,
) -> str:
    hashed = prompt_or_hash if is_hash else prompt_hash(prompt_or_hash)
    suffix = {
        None: "",
        torch.bfloat16: "",
        torch.float16: ".fp16",
        torch.float32: ".fp32",
    }[dtype]
    stem = f"{hashed}.text_len{int(context_len)}.{encoder_id}"
    return f"{stem}{suffix}.pt"


def build_text_embedding_payload(
    *,
    context: torch.Tensor,
    mask: torch.Tensor,
    context_len: int,
    encoder_id: str,
    prompt_digest: str,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    payload = {
        "format_version": TEXT_EMBEDDING_CACHE_VERSION,
        "encoder_id": str(encoder_id),
        "context_len": int(context_len),
        "prompt_hash": str(prompt_digest),
        "context": context.to(device="cpu", dtype=dtype).contiguous(),
        "mask": mask.to(device="cpu", dtype=torch.bool).contiguous(),
    }
    validate_text_embedding_payload(
        payload,
        expected_context_len=context_len,
        expected_encoder_id=encoder_id,
        expected_prompt_hash=prompt_digest,
        expected_dtype=dtype,
    )
    return payload


def validate_text_embedding_payload(
    payload: Any,
    *,
    expected_context_len: int,
    expected_encoder_id: str,
    expected_prompt_hash: str,
    expected_dtype: torch.dtype | None = None,
) -> None:
    if not isinstance(payload, dict):
        raise TypeError(
            f"Text embedding cache must contain a dict, got {type(payload).__name__}."
        )
    required = {"context", "mask", "format_version", "encoder_id", "context_len", "prompt_hash"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(
            f"Text embedding cache is missing fields: {sorted(missing)}. "
            "Regenerate text embeddings with +overwrite=true."
        )
    for field, expected, label in (
        ("format_version", TEXT_EMBEDDING_CACHE_VERSION, "format version"),
        ("encoder_id", expected_encoder_id, "encoder"),
        ("context_len", expected_context_len, "context length"),
        ("prompt_hash", expected_prompt_hash, "prompt hash"),
    ):
        actual = payload[field]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(
                f"Text embedding cache {label} mismatch: expected {expected}, got {actual}. "
                "Regenerate text embeddings with +overwrite=true."
            )

    context = payload["context"]
    mask = payload["mask"]
    if not isinstance(context, torch.Tensor) or context.ndim != 2:
        raise ValueError(
            f"`context` must be a [L,D] tensor, got {type(context)} "
            f"with shape={getattr(context, 'shape', None)}."
        )
    if not isinstance(mask, torch.Tensor) or mask.ndim != 1:
        raise ValueError(
            f"`mask` must be a [L] tensor, got {type(mask)} "
            f"with shape={getattr(mask, 'shape', None)}."
        )
    if (
        context.shape[0] != expected_context_len
        or mask.shape[0] != expected_context_len
    ):
        raise ValueError(
            "Text embedding cache sequence length mismatch: "
            f"context={context.shape[0]}, mask={mask.shape[0]}, "
            f"expected={expected_context_len}."
        )
    if context.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
        raise TypeError(f"Unsupported text embedding dtype: {context.dtype}.")
    if expected_dtype is not None and context.dtype != expected_dtype:
        raise TypeError(
            f"Text embedding dtype mismatch: expected {expected_dtype}, got {context.dtype}."
        )
    if mask.dtype != torch.bool:
        raise TypeError(f"`mask` must use bool, got {mask.dtype}.")


def load_text_embedding_cache(
    cache_path: str | Path,
    context_len: int,
    encoder_id: str,
    prompt_digest: str,
    *,
    expected_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing text embedding cache: {path}. "
            "Run scripts/precompute_text_embeds.py for the selected task."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    validate_text_embedding_payload(
        payload,
        expected_context_len=context_len,
        expected_encoder_id=encoder_id,
        expected_prompt_hash=prompt_digest,
        expected_dtype=expected_dtype,
    )
    return payload
