import logging
import json
import os
import uuid
from pathlib import Path
from typing import Any

import hydra
import torch
import pyarrow.parquet as pq
import torch.distributed as dist
from omegaconf import DictConfig, ListConfig
from tqdm import tqdm

from easywam.data.lerobot.prompts import DEFAULT_PROMPT
from easywam.data.lerobot.lerobot.datasets.utils import load_info, load_tasks
from easywam.data.lerobot.text_embedding_cache import (
    build_text_embedding_payload,
    load_text_embedding_cache,
    prompt_hash,
    text_embedding_cache_filename,
)
from easywam.model.backbone import load_backbone_text_encoder, normalize_backbone_config
from easywam.utils.pytorch_utils import mixed_precision_to_dtype
from easywam.utils.config_resolvers import register_default_resolvers
from easywam.utils.logging_config import get_logger, setup_logging

register_default_resolvers()
logger = get_logger(__name__)


def _init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 1, 0

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")

    return True, dist.get_rank(), dist.get_world_size(), local_rank


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y"}:
            return True
        if text in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _iter_dataset_nodes(node: Any, path: str = "data"):
    if isinstance(node, DictConfig):
        if "dataset_dirs" in node and node.get("dataset_dirs") is not None:
            yield path, node
        for key, value in node.items():
            yield from _iter_dataset_nodes(value, f"{path}.{key}")
    elif isinstance(node, ListConfig):
        for idx, value in enumerate(node):
            yield from _iter_dataset_nodes(value, f"{path}[{idx}]")


def _collect_dataset_settings(data_cfg: DictConfig):
    dataset_dirs: list[str] = []
    cache_dirs: list[Path] = []
    context_lens = set()

    for node_path, node in _iter_dataset_nodes(data_cfg, path="data"):
        raw_dirs = node["dataset_dirs"]

        cache_dir = node.get("text_embedding_cache_dir")
        if cache_dir is None or not str(cache_dir).strip():
            raise ValueError(
                f"Missing `text_embedding_cache_dir` for dataset node `{node_path}` "
                "(this node defines `dataset_dirs`)."
            )

        seen_dirs: set[str] = {str(Path(d).expanduser().resolve()) for d in dataset_dirs}
        for ds in raw_dirs:
            ds_str = str(ds)
            resolved = str(Path(ds_str).expanduser().resolve())
            if resolved not in seen_dirs:
                seen_dirs.add(resolved)
                dataset_dirs.append(ds_str)

        cache_dir_path = Path(str(cache_dir)).expanduser()
        if cache_dir_path not in cache_dirs:
            cache_dirs.append(cache_dir_path)

        context_len = node.get("context_len")
        if context_len is not None:
            context_lens.add(int(context_len))

        logger.info(
            "Discovered dataset node `%s` with %d dataset_dirs.",
            node_path,
            len(raw_dirs),
        )

    return dataset_dirs, cache_dirs, context_lens


def _resolve_context_len(context_lens: set[int]) -> int:
    if not context_lens:
        raise ValueError("Missing `context_len` in data config.")
    if len(context_lens) != 1:
        raise ValueError(
            f"Found multiple context_len values in data config: {sorted(context_lens)}. "
            "Please keep them consistent."
        )
    return next(iter(context_lens))


def _read_unique_prompts(dataset_dirs: list[str]) -> list[str]:
    prompts: list[str] = []
    seen = set()
    total_task_rows = 0

    for ds_dir in dataset_dirs:
        root = Path(ds_dir)
        version = str(load_info(root).get("codebase_version"))
        if version != "v3.0":
            raise ValueError(
                f"Unsupported LeRobot dataset version {version!r} at {root}; "
                "expected v3.0."
            )
        table = pq.ParquetFile(root / "meta/tasks.parquet")
        names = table.schema_arrow.names
        if "task_index" not in names:
            raise ValueError(f"LeRobot v3 task metadata is missing task_index: {root}")
        metadata = json.loads((table.schema_arrow.metadata or {}).get(b"pandas", b"{}"))
        index_columns = [
            column
            for column in metadata.get("index_columns", [])
            if isinstance(column, str)
        ]
        if "task" in names and "task" not in index_columns:
            task_columns = ["task"]
        elif index_columns:
            task_columns = index_columns
        elif "__index_level_0__" in names:
            task_columns = ["__index_level_0__"]
        else:
            raise ValueError(
                f"Missing task text column in {root / 'meta/tasks.parquet'}"
            )
        task_indices = set()
        for batch in table.iter_batches(columns=["task_index", *task_columns]):
            columns = [batch.column(i).to_pylist() for i in range(batch.num_columns)]
            for task_index, *labels in zip(*columns):
                task_index = int(task_index)
                if task_index in task_indices:
                    raise ValueError(
                        f"LeRobot v3 task metadata contains duplicate task indices: {root}"
                    )
                task_indices.add(task_index)
                task = labels[0] if len(labels) == 1 else tuple(labels)
                prompt = DEFAULT_PROMPT.format(task=str(task))
                total_task_rows += 1
                if prompt not in seen:
                    seen.add(prompt)
                    prompts.append(prompt)

    logger.info(
        "Loaded %d task rows from %d datasets, deduplicated to %d prompts.",
        total_task_rows,
        len(dataset_dirs),
        len(prompts),
    )
    return prompts


def _get_override_prompt(override_instruction: Any) -> str | None:
    if override_instruction is None:
        return None
    task = str(override_instruction).strip()
    if task == "":
        return None
    return DEFAULT_PROMPT.format(task=task)


def _atomic_torch_save(
    payload: dict[str, Any], output_path: Path, *, ensure_parent: bool = True
):
    if ensure_parent:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp.{uuid.uuid4().hex}"
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, output_path)


def _cache_filename(
    prompt_digest: str,
    context_len: int,
    encoder_id: str,
    dtype: torch.dtype | None = None,
) -> str:
    return text_embedding_cache_filename(
        prompt_digest, context_len, encoder_id, is_hash=True, dtype=dtype
    )


def _iter_embedding_rows(
    context: torch.Tensor, mask: torch.Tensor, *, dtype: torch.dtype | None = None
):
    context = context.detach().to(device="cpu", dtype=dtype)
    mask = mask.detach().to(device="cpu", dtype=torch.bool)
    for i in range(context.shape[0]):
        yield (
            context[i].clone(memory_format=torch.contiguous_format),
            mask[i].clone(memory_format=torch.contiguous_format),
        )


def _cache_payload(
    context: torch.Tensor,
    mask: torch.Tensor,
    context_len: int,
    encoder_id: str,
    prompt_digest: str,
) -> dict[str, Any]:
    return build_text_embedding_payload(
        context=context,
        mask=mask,
        context_len=context_len,
        encoder_id=encoder_id,
        prompt_digest=prompt_digest,
    )


@hydra.main(config_path="../configs", config_name="train", version_base=None)
def main(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)

    is_distributed, rank, world_size, local_rank = _init_distributed()
    if is_distributed and rank == 0:
        logger.info("Distributed enabled: world_size=%d", world_size)
    if (
        (not is_distributed)
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    ):
        logger.info(
            "Multi-GPU available. To use it, run: torchrun --standalone --nproc_per_node=%d scripts/precompute_text_embeds.py",
            torch.cuda.device_count(),
        )

    overwrite = _to_bool(cfg.get("overwrite", False))
    model_cfg = cfg.model
    if model_cfg is None:
        raise ValueError("`cfg.model` is required.")
    if cfg.data is None:
        raise ValueError("`cfg.data` is required.")

    dataset_dirs, cache_dirs, context_lens = _collect_dataset_settings(cfg.data)
    if not cache_dirs:
        raise ValueError("No `text_embedding_cache_dir` found under `cfg.data`.")

    context_len = _resolve_context_len(context_lens)
    override_prompt = _get_override_prompt(cfg.get("override_instruction"))
    if override_prompt is not None:
        prompts = [override_prompt]
        logger.info(
            "Using override_instruction; skipping dataset scan and encoding exactly 1 prompt."
        )
    else:
        if not dataset_dirs:
            raise ValueError("No `dataset_dirs` found under `cfg.data`.")
        prompts = _read_unique_prompts(dataset_dirs)
    if not prompts:
        logger.warning("No prompts found in the configured datasets; nothing to do.")
        return

    if torch.cuda.is_available():
        device = f"cuda:{local_rank}" if is_distributed else "cuda"
    else:
        device = "cpu"
    torch_dtype = mixed_precision_to_dtype(cfg.mixed_precision)
    backbone_cfg = model_cfg.get("backbone")
    if backbone_cfg is None:
        raise ValueError("`cfg.model.backbone` is required.")
    backbone_cfg = normalize_backbone_config(backbone_cfg)
    enc_id = str(backbone_cfg["text_encoder_id"])
    if not enc_id.strip():
        raise ValueError(
            "`text_encoder_id` must be provided by the model configuration."
        )

    stats = {
        str(cache_dir): {"new": 0, "overwrite": 0, "skip": 0}
        for cache_dir in cache_dirs
    }
    local_prompts = prompts[rank::world_size] if is_distributed else prompts
    fully_cached_local = 0
    invalid_local = 0
    validated_paths: set[Path] = set()
    if not overwrite:
        prompts_to_encode: list[str] = []
        for prompt in local_prompts:
            hashed = prompt_hash(prompt)
            filename = _cache_filename(hashed, context_len, enc_id, torch_dtype)
            paths = [cache_dir / filename for cache_dir in cache_dirs]
            for path in paths:
                if path.is_file():
                    try:
                        load_text_embedding_cache(
                            path, context_len, enc_id, hashed, expected_dtype=torch_dtype
                        )
                    except Exception as exc:
                        # All distributed ranks must reach the count collective.
                        invalid_local += 1
                        logger.error("Invalid text cache %s: %s", path, exc)
                    else:
                        validated_paths.add(path)
            if all(path in validated_paths for path in paths):
                fully_cached_local += 1
                for cache_dir in cache_dirs:
                    stats[str(cache_dir)]["skip"] += 1
            else:
                prompts_to_encode.append(prompt)
        local_prompts = prompts_to_encode

    prompts_encoded_local = len(local_prompts)
    prompts_encoded_global = prompts_encoded_local
    fully_cached_global = fully_cached_local
    invalid_global = invalid_local
    if is_distributed:
        reduce_device = (
            torch.device(device) if device.startswith("cuda") else torch.device("cpu")
        )
        count_tensor = torch.tensor(
            [prompts_encoded_local, fully_cached_local, invalid_local],
            device=reduce_device,
            dtype=torch.long,
        )
        dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
        prompts_encoded_global = int(count_tensor[0].item())
        fully_cached_global = int(count_tensor[1].item())
        invalid_global = int(count_tensor[2].item())
    if invalid_global:
        if is_distributed:
            dist.destroy_process_group()
        raise ValueError("Invalid existing text embeddings. Regenerate them with +overwrite=true.")
    if (not is_distributed) or rank == 0:
        logger.info(
            "Per-prompt cache: required=%d cached=%d to_encode=%d overwrite=%s",
            len(prompts),
            fully_cached_global,
            prompts_encoded_global,
            overwrite,
        )

    if prompts_encoded_global == 0:
        logger.info(
            "All required text embeddings are cached; skipping text encoder initialization."
        )
        if is_distributed:
            dist.barrier()
            dist.destroy_process_group()
        return

    logger.info(
        "Preparing text encoder: encoder_id=%s device=%s dtype=%s context_len=%d overwrite=%s",
        enc_id,
        device,
        torch_dtype,
        context_len,
        overwrite,
    )
    for cache_dir in cache_dirs:
        cache_dir.mkdir(parents=True, exist_ok=True)
    encoder = load_backbone_text_encoder(
        backbone_cfg,
        device=device,
        torch_dtype=torch_dtype,
        context_len=context_len,
    )

    over_length_prompts = 0
    with tqdm(
        total=len(local_prompts),
        desc=(
            f"Encoding prompts (rank {rank}/{world_size})"
            if is_distributed
            else "Encoding prompts"
        ),
        unit="prompt",
        dynamic_ncols=True,
        disable=is_distributed and rank != 0,
    ) as pbar:
        with torch.no_grad():
            encode_batch_size = encoder.batch_size
            for start in range(0, len(local_prompts), encode_batch_size):
                batch_prompts = local_prompts[start : start + encode_batch_size]
                encoded = encoder.encode_batch(batch_prompts)
                context, mask, token_mask = (
                    encoded.context,
                    encoded.mask,
                    encoded.token_mask,
                )
                over_length_prompts += int(token_mask.all(dim=1).sum().item())

                for prompt, (context_i, mask_i) in zip(
                    batch_prompts,
                    _iter_embedding_rows(context, mask, dtype=torch_dtype),
                ):
                    hashed = prompt_hash(prompt)
                    context_i[~mask_i] = 0
                    payload = _cache_payload(
                        context_i, mask_i, context_len, enc_id, hashed
                    )
                    filename = _cache_filename(hashed, context_len, enc_id, torch_dtype)
                    for cache_dir in cache_dirs:
                        cache_path = cache_dir / filename
                        key = str(cache_dir)
                        exists = cache_path.exists()
                        if cache_path in validated_paths:
                            stats[key]["skip"] += 1
                            continue
                        if exists:
                            stats[key]["overwrite"] += 1
                        else:
                            stats[key]["new"] += 1
                        _atomic_torch_save(payload, cache_path, ensure_parent=False)

                pbar.update(len(batch_prompts))

    over_length_global = over_length_prompts
    if is_distributed:
        reduce_device = (
            torch.device(device) if device.startswith("cuda") else torch.device("cpu")
        )
        over_tensor = torch.tensor(
            [over_length_prompts], device=reduce_device, dtype=torch.long
        )
        dist.all_reduce(over_tensor, op=dist.ReduceOp.SUM)
        over_length_global = int(over_tensor.item())
        counts_tensor = torch.tensor(
            [
                [
                    stats[str(cache_dir)]["new"],
                    stats[str(cache_dir)]["overwrite"],
                    stats[str(cache_dir)]["skip"],
                ]
                for cache_dir in cache_dirs
            ],
            device=reduce_device,
            dtype=torch.long,
        )
        dist.all_reduce(counts_tensor, op=dist.ReduceOp.SUM)
        if rank == 0:
            for index, cache_dir in enumerate(cache_dirs):
                key = str(cache_dir)
                stats[key]["new"] = int(counts_tensor[index, 0].item())
                stats[key]["overwrite"] = int(counts_tensor[index, 1].item())
                stats[key]["skip"] = int(counts_tensor[index, 2].item())

    if (not is_distributed) or rank == 0:
        logger.info("Finished precomputing text embeddings.")
        logger.info(
            "Over-length prompts (mask all True, i.e. no padding after truncation/max_length=%d): %d/%d",
            context_len,
            over_length_global,
            prompts_encoded_global,
        )
        for cache_dir in cache_dirs:
            key = str(cache_dir)
            logger.info(
                "Cache dir: %s | new=%d overwrite=%d skip=%d",
                key,
                stats[key]["new"],
                stats[key]["overwrite"],
                stats[key]["skip"],
            )

    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
