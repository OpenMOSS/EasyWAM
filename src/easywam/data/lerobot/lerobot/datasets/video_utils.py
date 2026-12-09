import importlib
import logging
import warnings
from pathlib import Path

import torch
import torchvision


def get_safe_default_codec():
    if importlib.util.find_spec("torchcodec"):
        return "torchcodec"
    else:
        logging.warning(
            "'torchcodec' is not available in your platform, falling back to 'pyav' as a default decoder"
        )
        return "pyav"


def decode_video_frames(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str | None = None,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if backend is None:
        backend = get_safe_default_codec()
    if backend == "torchcodec":
        try:
            return decode_video_frames_torchcodec(video_path, timestamps, tolerance_s, output_dtype=output_dtype)
        except Exception as err:
            warnings.warn(
                f"torchcodec video decode failed ({type(err).__name__}: {err}); falling back to torchvision/pyav."
            )
            return decode_video_frames_torchvision(video_path, timestamps, tolerance_s, backend="pyav", output_dtype=output_dtype)
    elif backend in ["pyav", "video_reader"]:
        return decode_video_frames_torchvision(video_path, timestamps, tolerance_s, backend, output_dtype=output_dtype)
    else:
        raise ValueError(f"Unsupported video backend: {backend}")


def decode_video_frames_torchvision(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str = "pyav",
    log_loaded_timestamps: bool = False,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    video_path = str(video_path)

    keyframes_only = False
    torchvision.set_video_backend(backend)
    if backend == "pyav":
        keyframes_only = True

    reader = torchvision.io.VideoReader(video_path, 'video')

    first_ts = min(timestamps)
    last_ts = max(timestamps)

    reader.seek(first_ts, keyframes_only=keyframes_only)

    loaded_frames = []
    loaded_ts = []
    for frame in reader:
        current_ts = frame["pts"]
        if log_loaded_timestamps:
            logging.info(f"frame loaded at timestamp={current_ts:.4f}")
        loaded_frames.append(frame["data"])
        loaded_ts.append(current_ts)
        if current_ts >= last_ts:
            break

    if backend == "pyav":
        reader.container.close()

    reader = None

    query_ts = torch.tensor(timestamps, dtype=torch.float32)
    loaded_ts = torch.tensor(loaded_ts, dtype=torch.float32)

    dist = torch.cdist(query_ts[:, None], loaded_ts[:, None], p=1)
    min_, argmin_ = dist.min(1)

    is_within_tol = min_ < tolerance_s
    assert is_within_tol.all(), (
        f"One or several query timestamps unexpectedly violate the tolerance ({min_[~is_within_tol]} > {tolerance_s=})."
        "It means that the closest frame that can be loaded from the video is too far away in time."
        "This might be due to synchronization issues with timestamps during data collection."
        "To be safe, we advise to ignore this item during training."
        f"\nqueried timestamps: {query_ts}"
        f"\nloaded timestamps: {loaded_ts}"
        f"\nvideo: {video_path}"
        f"\nbackend: {backend}"
    )

    closest_frames = torch.stack([loaded_frames[idx] for idx in argmin_])
    closest_ts = loaded_ts[argmin_]

    if log_loaded_timestamps:
        logging.info(f"{closest_ts=}")

    if output_dtype != torch.uint8:
        closest_frames = closest_frames.to(output_dtype) / 255

    assert len(timestamps) == len(closest_frames)
    return closest_frames


def decode_video_frames_torchcodec(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    device: str = "cpu",
    log_loaded_timestamps: bool = False,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if importlib.util.find_spec("torchcodec"):
        from torchcodec.decoders import VideoDecoder
    else:
        raise ImportError("torchcodec is required but not available.")

    decoder = VideoDecoder(video_path, device=device, seek_mode='approximate')
    average_fps = decoder.metadata.average_fps
    frame_indices = list(dict.fromkeys(round(ts * average_fps) for ts in timestamps))
    frames_batch = decoder.get_frames_at(indices=frame_indices)
    query_ts = torch.tensor(timestamps, dtype=torch.float32)
    loaded_ts = frames_batch.pts_seconds.to(dtype=torch.float32)
    distances = torch.cdist(query_ts[:, None], loaded_ts[:, None], p=1)
    minimum, nearest = distances.min(1)
    assert (minimum < tolerance_s).all(), (
        f"Video timestamps violate tolerance {tolerance_s}: {minimum.tolist()}; video={video_path}"
    )
    if len(timestamps) == len(frame_indices) and torch.equal(nearest, torch.arange(len(frame_indices), device=nearest.device)):
        closest_frames = frames_batch.data
    else:
        closest_frames = frames_batch.data.index_select(0, nearest.to(frames_batch.data.device))
    if log_loaded_timestamps:
        logging.info("Loaded timestamps: %s", loaded_ts[nearest].tolist())
    if output_dtype != torch.uint8:
        closest_frames = closest_frames.to(output_dtype) / 255
    return closest_frames
