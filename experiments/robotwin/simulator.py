"""Evaluate expert-valid episodes using the local RoboTwin task implementation."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import socket
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.local_policy import receive, send
from experiments.result_io import write_json_atomic
from experiments.robotwin.robotwin_utils import read_scene_manifest

RECORD_MARKER = "EASYWAM_ROBOTWIN_EPISODE "
DONE_MARKER = "EASYWAM_ROBOTWIN_DONE"


def load_native(root):
    path = root / "scripts/eval_policy_xpolicylab.py"
    spec = importlib.util.spec_from_file_location("native_robotwin", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def request(stream, operation, payload):
    send(stream, (operation, payload))
    success, result = receive(stream)
    if not success:
        raise RuntimeError(result)
    return result


def task_args(native, job):
    options = {"task_name": job["task_name"], "task_config": job["task_config"], "policy_name": "easywam"}
    args, _ = native.load_task_args(options)
    args.update(eval_mode=True, render_freq=0, eval_video_log=False)
    return args, native.resolve_eval_instruction(options, args)


def close_robot(env):
    robot = getattr(env, "robot", None)
    for arm in ("left", "right"):
        process = getattr(robot, f"{arm}_proc", None)
        if process is not None and process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        connection = getattr(robot, f"{arm}_conn", None)
        if connection is not None:
            connection.close()


@contextmanager
def packet_environment(native, task):
    env = native.class_decorator(task)
    initial = vars(env).copy()
    try:
        yield env, initial
    finally:
        close_robot(env)


@contextmanager
def scene(native, job, args, seed, *, env=None):
    own_env = env is None
    if own_env:
        env = native.class_decorator(job["task_name"])
    random.seed(seed)
    # The native method mutates its default lists. Give each scene its own bounds.
    env.get_cluttered_table = partial(
        env.get_cluttered_table, xlim=[-0.59, 0.59], ylim=[-0.34, 0.34], zlim=[0.741],
    )
    try:
        try:
            env.setup_demo(now_ep_num=job["episode_id"], seed=seed, is_test=True, **args)
        finally:
            del env.get_cluttered_table
        if env.step_lim != job["max_steps"]:
            raise RuntimeError(f"Unexpected native horizon for {job['task_name']}: {env.step_lim}.")
        yield env
    finally:
        clear_cache = (job["episode_id"] + 1) % args["clear_cache_freq"] == 0
        native.safe_close_env(env, clear_cache=clear_cache)
        if own_env:
            close_robot(env)


def expert_instruction(native, job, args, seed, instruction_type):
    with scene(native, job, args, seed) as env:
        try:
            info = env.play_once()
        except AssertionError as error:
            if str(error) != "target_pose cannot be None for move action.":
                raise
            return None, str(error)
        except (IndexError, TypeError) as error:
            # These native experts index a grasp result that may be missing.
            expected = {
                "put_bottles_dustbin": (IndexError, "list index out of range"),
                "click_alarmclock": (TypeError, "'NoneType' object is not subscriptable"),
            }
            task = job["task_name"]
            frame = error.__traceback__
            while frame.tb_next:
                frame = frame.tb_next
            if (expected.get(task) != (type(error), str(error))
                    or Path(frame.tb_frame.f_code.co_filename).name != f"{task}.py"
                    or frame.tb_frame.f_code.co_name != "play_once"):
                raise
            return None, str(error)
        if not (env.plan_success and env.check_success()):
            return None, "expert did not solve scene"
        return str(native.build_instruction(args, info, instruction_type, 100)), None


def prepare_scenes(native, spec):
    scenes = read_scene_manifest(spec)
    if len(scenes) >= spec["count"]:
        return
    identity = spec["identity"]
    seed = scenes[-1]["scene_seed"] + 1 if scenes else spec["first_seed"]
    while len(scenes) < spec["count"]:
        job = {**identity, "episode_id": len(scenes)}
        for _ in range(min(10_000, 2**32 - seed)):
            args, instruction_type = task_args(native, job)
            try:
                instruction, rejection = expert_instruction(native, job, args, seed, instruction_type)
            except native.UnStableError as error:
                instruction, rejection = None, str(error)
            if instruction is not None:
                scenes.append({"scene_seed": seed, "instruction": instruction})
                write_json_atomic(spec["path"], {"identity": identity, "scenes": scenes})
                print(f"{job['task_config']}/{job['task_name']} accepted seed={seed} "
                      f"({len(scenes)}/{spec['count']})", flush=True)
                seed += 1
                break
            print(f"{job['task_config']}/{job['task_name']} skipped seed={seed}: {rejection}", flush=True)
            seed += 1
        else:
            raise RuntimeError(f"No expert-valid RoboTwin scene found for {job['task_config']}/{job['task_name']}.")


def run_episode(native, stream, job, env, args):
    task, index = job["task_name"], job["episode_id"]
    started = time.perf_counter()
    instruction = job["instruction"]
    robot = getattr(env, "robot", None)
    planner = getattr(robot, "left_planner", None) or getattr(robot, "left_proc", None)
    with scene(native, job, args, job["scene_seed"], env=env):
        if os.environ.get("EASYWAM_ROBOTWIN_TIMING") == "1":
            current = getattr(env.robot, "left_planner", None) or getattr(env.robot, "left_proc", None)
            print(f"RoboTwin setup task={task} episode={index} seconds={time.perf_counter() - started:.3f} "
                  f"planner_reused={planner is not None and current is planner}", flush=True)
        env.set_instruction(instruction=instruction)
        episode_id = f"{task}:{job['task_config']}:{index}"
        request(stream, "reset", {"context": {"episode_id": episode_id}})
        while not native.is_episode_end(env):
            observation = env.get_obs()
            cameras = observation["observation"]
            features = {
                "images.head": np.asarray(cameras["head_camera"]["rgb"], dtype=np.uint8),
                "images.left_wrist": np.asarray(cameras["left_camera"]["rgb"], dtype=np.uint8),
                "images.right_wrist": np.asarray(cameras["right_camera"]["rgb"], dtype=np.uint8),
                "state.joints": np.asarray(observation["joint_action"]["vector"], dtype=np.float32),
                "language.instruction": instruction,
            }
            payload = {"observation": {"episode_id": episode_id, "features": features}}
            actions = request(stream, "act", payload)["action_chunk"]["actions"]
            for step, action in enumerate(actions, start=1):
                env.take_action(action, action_type="qpos")
                if native.is_episode_end(env):
                    break
                if env.crazy_random_light and step < len(actions):
                    env.get_obs()
        request(stream, "end_episode", {"episode_id": episode_id})
        steps = int(env.take_action_cnt)
        success = bool(env.eval_success)
        return {
            "episode_id": index, "scene_seed": job["scene_seed"], "success": success, "steps": steps,
            "termination": "success" if success else "horizon",
            "duration": time.perf_counter() - started,
        }


def serve_episodes(native, lines):
    packet_context = None
    packet = None
    try:
        for line in lines:
            spec = json.loads(line)
            job = spec["job"]
            if packet != spec["packet"]:
                if packet_context is not None:
                    raise RuntimeError("Received a new RoboTwin packet before closing the previous packet.")
                args, _ = task_args(native, job)
                packet_context = packet_environment(native, job["task_name"])
                env, initial = packet_context.__enter__()
                packet = spec["packet"]
            else:
                # Keep the native robot for its reset path, discarding state from the last task run.
                robot = env.robot
                vars(env).clear()
                vars(env).update(initial)
                env.robot = robot
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                connection.settimeout(900)
                connection.connect(spec["endpoint"])
                with connection.makefile("rwb") as stream:
                    result = run_episode(native, stream, job, env, deepcopy(args))
            print(RECORD_MARKER + json.dumps(result), flush=True)
            if spec["last"]:
                context, packet_context = packet_context, None
                context.__exit__(None, None, None)
                packet = None
                env = None
            print(DONE_MARKER, flush=True)
    finally:
        if packet_context is not None:
            packet_context.__exit__(None, None, None)


def main():
    threads = os.environ.get("EASYWAM_SIM_CPU_THREADS")
    if threads is not None:
        import torch

        torch.set_num_threads(int(threads))
        torch.set_num_interop_threads(int(threads))
    native = load_native(Path.cwd())
    if sys.argv[1:] == ["--verify"]:
        importlib.import_module("envs._base_task")
        return
    if sys.argv[1:] == ["--prepare"]:
        for line in sys.stdin:
            prepare_scenes(native, json.loads(line))
        return
    serve_episodes(native, sys.stdin)


if __name__ == "__main__":
    main()
