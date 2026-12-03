"""VLABench episode inventories, policy inputs and local transport."""
from __future__ import annotations

import hashlib
import json
import subprocess
import threading
from pathlib import Path

import numpy as np

from experiments.local_policy import MAX_MESSAGE_BYTES, pack, unpack

UPSTREAM_REVISION = "cf588fe60c0c7282174fe979f5913170cfe69017"


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def validate_root(root) -> Path:
    root = Path(root).expanduser().resolve()
    if not (root / "VLABench/configs/evaluation/tracks").is_dir():
        raise FileNotFoundError(f"Not a VLABench checkout: {root}")
    return root


def upstream_identity(root) -> dict:
    root = validate_root(root)
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            capture_output=True, text=True)
    # Hash execution sources too: local edits must invalidate resumed results.
    sources = {}
    for path in sorted((root / "VLABench").rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json"}:
            sources[str(path.relative_to(root))] = file_digest(path)
    return {"commit": result.stdout.strip() if result.returncode == 0 else None,
            "source_digest": digest(sources)}


def build_jobs(root, tracks, tasks=None, *, num_trials=10, seed=42, custom_track_file=None):
    root = validate_root(root)
    if type(num_trials) is not int or num_trials <= 0:
        raise ValueError("num_trials must be a positive integer")
    tracks = list(tracks)
    if not tracks or len(tracks) != len(set(tracks)):
        raise ValueError("tracks must be nonempty and distinct")
    selected = None if tasks is None else set(tasks)
    if selected is not None and (not selected or len(selected) != len(tasks)):
        raise ValueError("tasks must be nonempty and distinct when supplied")
    inventories = {}
    for track in tracks:
        if track == "track_5_cross_task":
            if not custom_track_file:
                raise ValueError("Track 5 requires EVALUATION.custom_track_file")
            path = Path(custom_track_file).expanduser().resolve()
        elif track in FIXED_TRACKS:
            path = root / "VLABench/configs/evaluation/tracks" / f"{track}.json"
        else:
            raise ValueError(f"Unsupported VLABench track: {track}")
        inventory = json.loads(path.read_text())
        if not isinstance(inventory, dict) or not inventory:
            raise ValueError(f"Empty or invalid track inventory: {path}")
        inventories[track] = inventory
    available = {task for inventory in inventories.values() for task in inventory}
    if selected is not None and selected - available:
        raise ValueError(f"Tasks absent from selected tracks: {sorted(selected-available)}")
    jobs = []
    for track, inventory in inventories.items():
        for task, episodes in inventory.items():
            if selected is not None and task not in selected:
                continue
            if not isinstance(task, str) or not task or "/" in task or "\\" in task or task in {".", ".."}:
                raise ValueError(f"Invalid task identity: {task!r}")
            if not isinstance(episodes, list):
                raise ValueError(f"Invalid episode list: {track}/{task}")
            # Same precondition as the official Evaluator: a uniform requested
            # episode count must be available for every selected task.
            if len(episodes) < num_trials:
                raise ValueError(f"{track}/{task}: requested {num_trials} episodes, but only "
                                 f"{len(episodes)} official configurations are available. "
                                 f"Set EVALUATION.num_trials<={len(episodes)} or explicitly "
                                 "select tasks with sufficient configurations.")
            for index in range(num_trials):
                config = episodes[index]
                if not isinstance(config, dict):
                    raise ValueError(f"Invalid episode config: {track}/{task}/{index}")
                jobs.append({"track": track, "task_name": task, "episode_id": index,
                             "seed": int(seed) + index, "episode_config": config,
                             "episode_digest": digest(config)})
    if not jobs:
        raise ValueError("No selected VLABench jobs")
    return jobs


def _stats_path(cfg, checkpoint):
    if cfg.EVALUATION.dataset_stats_path:
        path = Path(str(cfg.EVALUATION.dataset_stats_path)).expanduser().resolve()
    else:
        path = next((parent / "dataset_stats.json" for parent in checkpoint.parents
                     if (parent / "dataset_stats.json").is_file()), None)
    if path is None or not path.is_file():
        raise FileNotFoundError("Set EVALUATION.dataset_stats_path to the training dataset_stats.json")
    return path


def make_manifest(cfg, jobs, upstream):
    from omegaconf import OmegaConf

    checkpoint = Path(str(cfg.ckpt)).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    stats = _stats_path(cfg, checkpoint)
    ev = OmegaConf.to_container(cfg.EVALUATION, resolve=True)
    # Placement, concurrency and output paths do not change experiment identity.
    for name in ("output_dir", "vlabench_root", "sim_python", "render_backend", "video_mode",
                 "startup_timeout_seconds", "episode_timeout_seconds", "request_timeout_seconds"):
        ev.pop(name, None)
    ev["dataset_stats_path"] = None
    identity = {"contract_version": CONTRACT_VERSION, "upstream": upstream,
                "checkpoint_sha256": file_digest(checkpoint), "stats_sha256": file_digest(stats),
                "seed": int(cfg.seed), "mixed_precision": str(cfg.mixed_precision),
                "model": OmegaConf.to_container(cfg.model, resolve=True),
                "processor": OmegaConf.to_container(cfg.data.train.processor, resolve=True),
                "execution": {"vae_micro_batch_size": cfg.vae_micro_batch_size,
                              "inference_cross_kv_reuse": cfg.inference_cross_kv_reuse},
                "evaluation": ev, "jobs_digest": digest(jobs)}
    return {"fingerprint": digest(identity), "identity": identity,
            "checkpoint": str(checkpoint), "dataset_stats": str(stats)}


CONTRACT_VERSION = 2
CAMERA_INDICES = (2, 3, 0)
CAMERA_SIZES = ((256, 320), (128, 160), (128, 160))
FIXED_TRACKS = (
    "track_1_in_distribution", "track_2_cross_category", "track_3_common_sense",
    "track_4_semantic_instruction", "track_6_unseen_texture",
)


def _finite(value, width: int, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.ndim < 1 or value.shape[-1] != width or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite [...,{width}], got {value.shape}")
    return value


def euler_xyz_to_matrix(euler) -> np.ndarray:
    x, y, z = np.moveaxis(_finite(euler, 3, "Euler XYZ"), -1, 0)
    cx, cy, cz, sx, sy, sz = np.cos(x), np.cos(y), np.cos(z), np.sin(x), np.sin(y), np.sin(z)
    # Extrinsic xyz: Rz @ Ry @ Rx, matching scipy Rotation.from_euler('xyz').
    return np.stack((cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx,
                     sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx,
                     -sy, cy*sx, cy*cx), axis=-1).reshape(x.shape + (3, 3))


def matrix_to_rot6d(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[-2:] != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected finite [...,3,3] rotation matrices")
    return matrix[..., :2, :].reshape(matrix.shape[:-2] + (6,))


def rot6d_to_matrix(value) -> np.ndarray:
    value = _finite(value, 6, "rotation-6D")
    a, b = value[..., :3], value[..., 3:]
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Degenerate rotation-6D first row")
    a = a / norm
    b = b - (a*b).sum(axis=-1, keepdims=True)*a
    norm = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Degenerate rotation-6D parallel rows")
    b = b / norm
    return np.stack((a, b, np.cross(a, b)), axis=-2)


def matrix_to_euler_xyz(matrix) -> np.ndarray:
    r = np.asarray(matrix, dtype=np.float64)
    pitch = np.arcsin(np.clip(-r[..., 2, 0], -1, 1))
    singular = np.hypot(r[..., 0, 0], r[..., 1, 0]) < 1e-7
    roll = np.where(singular, 0., np.arctan2(r[..., 2, 1], r[..., 2, 2]))
    yaw = np.where(singular, np.arctan2(-r[..., 0, 1], r[..., 1, 1]),
                   np.arctan2(r[..., 1, 0], r[..., 0, 0]))
    return np.stack((roll, pitch, yaw), axis=-1)


def quaternion_wxyz_to_matrix(quaternion) -> np.ndarray:
    q = _finite(quaternion, 4, "quaternion wxyz")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Zero quaternion")
    w, x, y, z = np.moveaxis(q / norm, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(w.shape + (3, 3))


def eef7_to_eef10(value) -> np.ndarray:
    value = _finite(value, 7, "dataset EEF pose")
    return np.concatenate((value[..., :3], matrix_to_rot6d(euler_xyz_to_matrix(value[..., 3:6])),
                           value[..., 6:7]), axis=-1).astype(np.float32)


def observation_to_state(observation: dict) -> np.ndarray:
    ee = _finite(observation["ee_state"], 8, "ee_state")
    base = _finite(observation["robot_frame"], 3, "robot_frame")
    if ee.ndim != 1 or base.ndim != 1:
        raise ValueError("Expected one robot observation")
    return np.concatenate((ee[:3]-base, matrix_to_rot6d(quaternion_wxyz_to_matrix(ee[3:7])),
                           ee[7:8])).astype(np.float32)


def action_to_target(action, robot_frame, *, gripper_threshold=.5, gripper_width=.04):
    action = _finite(action, 10, "action")
    base = _finite(robot_frame, 3, "robot_frame")
    if action.ndim != 1 or base.ndim != 1:
        raise ValueError("Expected one action and one robot frame")
    if not 0 <= gripper_threshold <= 1 or not np.isfinite(gripper_width) or gripper_width <= 0:
        raise ValueError("Invalid gripper threshold/width")
    return (action[:3] + base, matrix_to_euler_xyz(rot6d_to_matrix(action[3:9])),
            np.full(2, gripper_width if action[9] >= gripper_threshold else 0.))


def observation_cameras(observation: dict) -> list[np.ndarray]:
    rgb = np.asarray(observation["rgb"])
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or len(rgb) < 4:
        raise ValueError("rgb must be uint8 [at least 4 cameras,H,W,3]")
    return [np.ascontiguousarray(rgb[index]) for index in CAMERA_INDICES]


def image_tensor(cameras):
    """Match the dataset's ToTensor -> Resize -> robotwin canvas -> Normalize."""
    import torch
    from torchvision.transforms.functional import resize

    if len(cameras) != 3:
        raise ValueError("Exactly three cameras required")
    views = []
    for image, size in zip(cameras, CAMERA_SIZES):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Camera image must be uint8 HWC RGB")
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.
        views.append(resize(tensor, list(size), antialias=True))
    canvas = torch.cat((views[0], torch.cat(views[1:], dim=-1)), dim=-2)
    return (canvas * 2. - 1.).unsqueeze(0)


PROTOCOL_VERSION = 2


class PolicyClient:
    def __init__(self, url: str, *, timeout: float = 300):
        from websockets.sync.client import connect

        self.timeout = float(timeout)
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        self.connection = connect(url, open_timeout=self.timeout, close_timeout=5,
                                  max_size=MAX_MESSAGE_BYTES, compression=None)
        try:
            hello = unpack(self.connection.recv(timeout=self.timeout))
            if hello.get("protocol") != PROTOCOL_VERSION:
                raise ValueError("Incompatible EasyWAM policy protocol")
        except BaseException:
            self.connection.close()
            raise
        self._lock = threading.Lock()

    def call(self, command: str, payload=None):
        with self._lock:
            self.connection.send(pack({"command": command, "payload": payload}))
            try:
                response = unpack(self.connection.recv(timeout=self.timeout))
            except BaseException:
                # A late response cannot be mistaken for the next request.
                self.connection.close()
                raise
            if not response.get("ok"):
                raise RuntimeError(response.get("error", "Policy server failed"))
            return response.get("result")

    def reset(self, seed=None):
        return self.call("reset", {"seed": seed})

    def predict(self, payload):
        return self.call("predict", payload)

    def close(self):
        self.connection.close()


def create_server(session_factory, *, host="127.0.0.1", port=8000):
    from websockets.sync.server import serve

    def handler(connection):
        session = session_factory()
        try:
            connection.send(pack({"protocol": PROTOCOL_VERSION}))
            for raw in connection:
                try:
                    request = unpack(raw)
                    command, payload = request["command"], request.get("payload")
                    if command == "reset":
                        session.reset(**(payload or {}))
                        result = None
                    elif command == "predict":
                        result = session.predict(payload)
                    elif command == "ping":
                        result = "pong"
                    else:
                        raise ValueError(f"Unknown command: {command!r}")
                    response = {"ok": True, "result": result}
                except Exception as error:
                    response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                connection.send(pack(response))
        finally:
            session.close()

    return serve(handler, host, port, max_size=MAX_MESSAGE_BYTES, compression=None,
                 close_timeout=5)
