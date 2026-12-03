"""Isolated simulator process for one official episode (no model imports)."""
from __future__ import annotations

from collections import deque

import argparse
import json
import math
import random
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


from experiments.vlabench.vlabench_utils import PolicyClient
from experiments.vlabench.vlabench_utils import CAMERA_INDICES, action_to_target, observation_to_state


class EasyWAMVLABenchPolicy:
    name = "easywam"
    control_mode = "ee"

    def __init__(self, url, *, timeout=300, gripper_threshold=.5, gripper_width=.04):
        self.client = PolicyClient(url, timeout=timeout)
        self.gripper_threshold = gripper_threshold
        self.gripper_width = gripper_width

        self.actions = deque()
        self.instruction = None

    def reset(self, seed=None):
        self.actions.clear()
        self.instruction = None
        self.client.reset(seed=seed)

    def needs_observation(self, instruction):
        return not self.actions or instruction != self.instruction

    def predict(self, observation):
        instruction = observation.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("VLABench episode has no instruction")
        if self.needs_observation(instruction):
            self.actions.clear()
            self.actions.extend(self.client.predict({
                "cameras": observation["cameras"],
                "state": observation_to_state(observation),
                "instruction": instruction,
            }))
            self.instruction = instruction
        return action_to_target(self.actions.popleft(), observation["robot_frame"],
                                gripper_threshold=self.gripper_threshold,
                                gripper_width=self.gripper_width)

    def close(self):
        self.client.close()


def euler_to_quaternion(euler):
    x, y, z = np.asarray(euler, dtype=np.float64) / 2
    cx, cy, cz, sx, sy, sz = np.cos(x), np.cos(y), np.cos(z), np.sin(x), np.sin(y), np.sin(z)
    return (cx*cy*cz+sx*sy*sz, sx*cy*cz-cx*sy*sz,
            cx*sy*cz+sx*cy*sz, cx*cy*sz-sx*sy*cz)


def task_horizon(task_name):
    import json
    import os
    from VLABench.configs import name2config

    with open(os.path.join(os.environ["VLABENCH_ROOT"], "configs/task_config.json")) as handle:
        configurations = json.load(handle)
    group = next((key for key, tasks in name2config.items() if task_name in tasks), None)
    return int(configurations.get(group, {}).get("evaluation", {}).get("max_episode_length", 200))


def read_policy_observation(env, *, replan, capture_frame):
    if capture_frame is not None:
        frames = [env.render(camera_id=index, **env.render_options) for index in range(4)]
        capture_frame(np.asarray(frames))
    else:
        frames = None
    if not replan:
        return {}
    cameras = (
        [frames[index] for index in CAMERA_INDICES] if frames is not None else
        [env.render(camera_id=index, **env.render_options) for index in CAMERA_INDICES]
    )
    return {"cameras": cameras, "ee_state": env.robot.get_ee_state(env.physics)}


def run_episode(policy, task_name, episode_config, *, seed=42, horizon=None,
                env_factory=None, capture_frame=None):
    if env_factory is None:
        # Import only in the simulator process, after MUJOCO_GL has been set.
        from VLABench.envs import load_env
        import VLABench.tasks  # noqa: F401
        import VLABench.robots  # noqa: F401
        env_factory = load_env
    horizon = task_horizon(task_name) if horizon is None else int(horizon)
    if horizon <= 0:
        raise ValueError("Episode horizon must be positive")
    np.random.seed(seed)
    random.seed(seed)
    policy.reset(seed=seed)
    env = env_factory(task_name, episode_config=episode_config, random_init=False,
                      eval=False, run_mode="eval")
    try:
        env.reset()
        success, consumed = False, 0
        robot_frame = env.get_robot_frame_position()
        for index in range(horizon):
            instruction = env.task.get_instruction()
            observation = read_policy_observation(
                env, replan=policy.needs_observation(instruction), capture_frame=capture_frame,
            )
            observation["instruction"] = instruction
            observation["robot_frame"] = robot_frame
            position, euler, gripper = policy.predict(observation)
            _, joints = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=position,
                                                      quat=euler_to_quaternion(euler))
            action = np.concatenate((joints, gripper))
            timestep = env.step(action)  # official max_substeps=1
            success = bool(timestep.last())
            consumed = index if success else index + 1  # upstream consumed_step convention
            if success:
                break
        result = {
            "success": success, "consumed_step": consumed,
            "steps": consumed + int(success), "metric_errors": {},
        }
        for key, method in (("intention_score", lambda: env.get_intention_score(threshold=.1)),
                            ("progress_score", env.get_task_progress)):
            try:
                value = float(method())
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Metric outside [0,1]: {value}")
                result[key] = value
            except Exception as error:
                result[key] = None
                result["metric_errors"][key] = f"{type(error).__name__}: {error}"
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--server", required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--gripper-threshold", type=float, default=.5)
    parser.add_argument("--gripper-width", type=float, default=.04)
    parser.add_argument("--video-mode", choices=("none", "failures", "all"), default="none")
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ["VLABENCH_ROOT"] = str(args.root.resolve() / "VLABench")

    from experiments.vlabench.result_utils import write_json_atomic

    job = json.loads(args.job.read_text())
    policy = EasyWAMVLABenchPolicy(args.server, timeout=args.request_timeout,
                                  gripper_threshold=args.gripper_threshold,
                                  gripper_width=args.gripper_width)
    started = time.monotonic()
    # Stream to a temporary video instead of retaining a full rollout in RAM.
    writer = None
    video_path = args.result.with_suffix(".mp4")
    temporary_video = video_path.with_name(video_path.stem + ".partial.mp4")
    try:
        if args.video_mode != "none":
            import imageio.v2 as imageio
            args.result.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(temporary_video), fps=10, macro_block_size=1)

        def capture(rgb):
            import numpy as np
            writer.append_data(np.vstack((np.hstack(rgb[:2]), np.hstack(rgb[2:4]))))

        result = run_episode(policy, job["task_name"], job["episode_config"],
                             seed=job["seed"], horizon=args.horizon, capture_frame=capture if writer else None)
        if writer:
            writer.close()
            writer = None
            if args.video_mode == "all" or not result["success"]:
                os.replace(temporary_video, video_path)
        write_json_atomic(args.result, {**{k: v for k, v in job.items() if k != "episode_config"},
                                        **result, "status": "completed", "fingerprint": args.fingerprint,
                                        "duration_seconds": time.monotonic()-started})
    finally:
        if writer:
            writer.close()
        temporary_video.unlink(missing_ok=True)
        policy.close()


if __name__ == "__main__":
    main()
