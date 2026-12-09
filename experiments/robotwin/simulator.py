"""Evaluate expert-valid episodes using the local RoboTwin task implementation."""

from __future__ import annotations

import gc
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


class GripperOnlyPlanner:
    """Lightweight qpos eval planner avoiding cuRobo MotionGen warmup and VRAM."""

    def __init__(self, robot_origion_pose, active_joints_name, all_joints, yml_path=None):
        self.robot_origion_pose = robot_origion_pose
        self.active_joints_name = active_joints_name
        self.all_joints = all_joints
        self.yml_path = yml_path

    def plan_grippers(self, now_val, target_val):
        num_step = 200
        return {
            "num_step": num_step,
            "per_step": (target_val - now_val) / num_step,
            "result": np.linspace(now_val, target_val, num_step),
        }


def install_gripper_only_planner():
    from envs.robot.planner import MplibPlanner
    from envs.robot.robot import Robot

    def patched_set_planner(self, scene=None):
        self.communication_flag = False
        self.left_planner = GripperOnlyPlanner(
            self.left_entity_origion_pose,
            self.left_arm_joints_name,
            [joint.get_name() for joint in self.left_entity.get_active_joints()],
        )
        self.right_planner = GripperOnlyPlanner(
            self.right_entity_origion_pose,
            self.right_arm_joints_name,
            [joint.get_name() for joint in self.right_entity.get_active_joints()],
        )
        if self.need_topp:
            self.left_mplib_planner = MplibPlanner(
                self.left_urdf_path,
                self.left_srdf_path,
                self.left_move_group,
                self.left_entity_origion_pose,
                self.left_entity,
                self.left_planner_type,
                scene,
            )
            self.right_mplib_planner = MplibPlanner(
                self.right_urdf_path,
                self.right_srdf_path,
                self.right_move_group,
                self.right_entity_origion_pose,
                self.right_entity,
                self.right_planner_type,
                scene,
            )

    Robot.set_planner = patched_set_planner


class _SharedSapien:
    engine = None
    renderer = None


def install_shared_engine():
    import sapien.core as sapien
    from sapien.render import set_global_config
    from envs._base_task import Base_Task

    if _SharedSapien.engine is None:
        set_global_config(max_num_materials=50000, max_num_textures=50000)
        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(32)
        sapien.render.set_ray_tracing_path_depth(8)
        sapien.render.set_ray_tracing_denoiser("oidn")
        _SharedSapien.engine = sapien.Engine()
        _SharedSapien.renderer = sapien.SapienRenderer()
        _SharedSapien.engine.set_renderer(_SharedSapien.renderer)

    def setup_scene_on_shared_engine(self, **kwargs):
        self.engine = _SharedSapien.engine
        self.renderer = _SharedSapien.renderer
        scene_config = sapien.SceneConfig()
        self.scene = self.engine.create_scene(scene_config)
        self.scene.set_timestep(kwargs.get("timestep", 1 / 250))
        self.scene.add_ground(kwargs.get("ground_height", 0))
        self.scene.default_physical_material = self.scene.create_physical_material(
            kwargs.get("static_friction", 0.5),
            kwargs.get("dynamic_friction", 0.5),
            kwargs.get("restitution", 0),
        )
        self.scene.set_ambient_light(kwargs.get("ambient_light", [0.5, 0.5, 0.5]))
        shadow = kwargs.get("shadow", True)
        direction_lights = kwargs.get("direction_lights", [[[0, 0.5, -1], [0.5, 0.5, 0.5]]])
        self.direction_light_lst = []
        for direction_light in direction_lights:
            if self.random_light:
                direction_light[1] = [np.random.rand(), np.random.rand(), np.random.rand()]
            self.direction_light_lst.append(
                self.scene.add_directional_light(direction_light[0], direction_light[1], shadow=shadow)
            )
        point_lights = kwargs.get("point_lights", [[[1, 0, 1.8], [1, 1, 1]], [[-1, 0, 1.8], [1, 1, 1]]])
        self.point_light_lst = []
        for point_light in point_lights:
            if self.random_light:
                point_light[1] = [np.random.rand(), np.random.rand(), np.random.rand()]
            self.point_light_lst.append(
                self.scene.add_point_light(point_light[0], point_light[1], shadow=shadow)
            )

    Base_Task.setup_scene = setup_scene_on_shared_engine


class _UnusedCamera:
    def __init__(self, name):
        self.name = name
        self.entity = self

    def set_pose(self, _pose):
        return None

    def __getattr__(self, attr):
        raise RuntimeError(f"RoboTwin camera {self.name!r} was skipped because it is unread during eval.")


class _LeanCameraScene:
    UNUSED = ("observer_camera", "world_camera1")

    def __init__(self, scene):
        self._scene = scene

    def add_camera(self, name, *args, **kwargs):
        if name in self.UNUSED:
            return _UnusedCamera(name)
        return self._scene.add_camera(name, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._scene, name)


def install_lean_cameras():
    from envs._base_task import Base_Task
    from envs.camera.camera import Camera

    used_static = ("head_camera",)
    fresh_load_camera = Base_Task.load_camera
    fresh_rgba = Camera.get_rgba

    def load_camera_lean(self, **kwargs):
        scene = self.scene
        self.scene = _LeanCameraScene(scene)
        try:
            fresh_load_camera(self, **kwargs)
        finally:
            self.scene = scene

    def update_picture_lean(self):
        if self.collect_wrist_camera:
            self.left_camera.take_picture()
            self.right_camera.take_picture()
        for camera, name in zip(self.static_camera_list, self.static_camera_name):
            if name in used_static:
                camera.take_picture()

    def get_rgba_lean(self):
        cameras, names = self.static_camera_list, self.static_camera_name
        kept = [(cam, name) for cam, name in zip(cameras, names) if name in used_static]
        self.static_camera_list = [cam for cam, _ in kept]
        self.static_camera_name = [name for _, name in kept]
        try:
            return fresh_rgba(self)
        finally:
            self.static_camera_list, self.static_camera_name = cameras, names

    Base_Task.load_camera = load_camera_lean
    Camera.update_picture = update_picture_lean
    Camera.get_rgba = get_rgba_lean


def install_fast_control_loop():
    """Hoist repeated passive-force compensation (_entity_qf) to once per substep."""
    from envs._base_task import Base_Task

    def _set_arm_joints(robot, target_position, target_velocity, arm_tag):
        joint_lst = robot.left_arm_joints if arm_tag == "left" else robot.right_arm_joints
        for j in range(len(joint_lst)):
            joint = joint_lst[j]
            joint.set_drive_target(target_position[j])
            joint.set_drive_velocity_target(target_velocity[j])

    def _set_gripper(robot, gripper_val, real_gripper_val, arm_tag, gripper_eps=0.1):
        gripper_val = np.clip(gripper_val, 0, 1)
        if arm_tag == "left":
            joints = robot.left_gripper
            robot.left_gripper_val = gripper_val
            gripper_scale = robot.left_gripper_scale
        else:
            joints = robot.right_gripper
            robot.right_gripper_val = gripper_val
            gripper_scale = robot.right_gripper_scale
        if not joints:
            return
        if (gripper_val - real_gripper_val > gripper_eps and gripper_eps > 0) or (
            gripper_val - real_gripper_val < gripper_eps and gripper_eps < 0
        ):
            gripper_val = real_gripper_val + gripper_eps
        real_gripper_val = gripper_scale[0] + gripper_val * (gripper_scale[1] - gripper_scale[0])
        for joint in joints:
            real_joint = joint[0]
            drive_target = real_gripper_val * joint[1] + joint[2]
            drive_velocity_target = np.clip(drive_target - real_joint.drive_target, -1.0, 1.0) * 0.05
            real_joint.set_drive_target(drive_target)
            real_joint.set_drive_velocity_target(drive_velocity_target)

    def take_action_fast(self, action, action_type="qpos"):
        if self.take_action_cnt == self.step_lim or self.eval_success:
            return
        self.take_action_cnt += 1
        self._update_render()

        actions = np.array([action])
        left_jointstate = self.robot.get_left_arm_jointState()
        right_jointstate = self.robot.get_right_arm_jointState()
        left_arm_dim = len(left_jointstate) - 1
        right_arm_dim = len(right_jointstate) - 1
        current_jointstate = np.array(left_jointstate + right_jointstate)

        left_arm_actions, left_gripper_actions = actions[:, :left_arm_dim], actions[:, left_arm_dim]
        right_arm_actions = actions[:, left_arm_dim + 1 : left_arm_dim + right_arm_dim + 1]
        right_gripper_actions = actions[:, left_arm_dim + right_arm_dim + 1]
        left_gripper_path = np.hstack((self.robot.get_left_gripper_val(), left_gripper_actions))
        right_gripper_path = np.hstack((self.robot.get_right_gripper_val(), right_gripper_actions))

        left_path = np.vstack((current_jointstate[:left_arm_dim], left_arm_actions))
        right_path = np.vstack(
            (current_jointstate[left_arm_dim + 1 : left_arm_dim + right_arm_dim + 1], right_arm_actions)
        )

        topp_left_flag, left_result = True, {}
        try:
            _, left_pos, left_vel, _, _ = self.robot.left_mplib_planner.TOPP(left_path, 1 / 250, verbose=True)
            left_result["position"], left_result["velocity"] = left_pos, left_vel
            left_n_step = left_result["position"].shape[0]
        except Exception:
            topp_left_flag = False
            left_n_step = 50
        if left_n_step == 0:
            topp_left_flag = False
            left_n_step = 50

        topp_right_flag, right_result = True, {}
        try:
            _, right_pos, right_vel, _, _ = self.robot.right_mplib_planner.TOPP(right_path, 1 / 250, verbose=True)
            right_result["position"], right_result["velocity"] = right_pos, right_vel
            right_n_step = right_result["position"].shape[0]
        except Exception:
            topp_right_flag = False
            right_n_step = 50
        if right_n_step == 0:
            topp_right_flag = False
            right_n_step = 50

        left_mod_num = left_n_step % len(left_gripper_actions)
        right_mod_num = right_n_step % len(right_gripper_actions)
        left_gripper_step = [0] + [
            left_n_step // len(left_gripper_actions) + (1 if i < left_mod_num else 0)
            for i in range(len(left_gripper_actions))
        ]
        right_gripper_step = [0] + [
            right_n_step // len(right_gripper_actions) + (1 if i < right_mod_num else 0)
            for i in range(len(right_gripper_actions))
        ]
        left_gripper = np.concatenate([
            np.linspace(left_gripper_path[i - 1], left_gripper_path[i], left_gripper_step[i] + 1)[1:]
            for i in range(1, left_gripper_path.shape[0])
        ])
        right_gripper = np.concatenate([
            np.linspace(right_gripper_path[i - 1], right_gripper_path[i], right_gripper_step[i] + 1)[1:]
            for i in range(1, right_gripper_path.shape[0])
        ])

        now_left_id, now_right_id = 0, 0
        while now_left_id < left_n_step or now_right_id < right_n_step:
            real_gripper_values = None
            if now_left_id < left_n_step and now_left_id / left_n_step <= now_right_id / right_n_step:
                if topp_left_flag:
                    _set_arm_joints(
                        self.robot, left_result["position"][now_left_id], left_result["velocity"][now_left_id], "left"
                    )
                real_gripper_values = self.robot.get_normal_real_gripper_val()
                _set_gripper(self.robot, left_gripper[now_left_id], real_gripper_values[0], "left")
                now_left_id += 1
            if now_right_id < right_n_step and now_right_id / right_n_step <= now_left_id / left_n_step:
                if topp_right_flag:
                    _set_arm_joints(
                        self.robot,
                        right_result["position"][now_right_id],
                        right_result["velocity"][now_right_id],
                        "right",
                    )
                if real_gripper_values is None:
                    real_gripper_values = self.robot.get_normal_real_gripper_val()
                _set_gripper(self.robot, right_gripper[now_right_id], real_gripper_values[1], "right")
                now_right_id += 1
            self.robot._entity_qf(self.robot.left_entity)
            self.robot._entity_qf(self.robot.right_entity)
            self.scene.step()
            self._update_render()
            if self.check_success():
                self.eval_success = True
                self.get_obs()
                return
        self._update_render()

    Base_Task.take_action = take_action_fast


def install_acyclic_check_arm_function():
    from envs._base_task import Base_Task

    gripper_checks = ("is_left_gripper_close", "is_right_gripper_close")

    def get_check_arm_function(self):
        try:
            value = self.__dict__["_easywam_check_arm_function"]
        except KeyError:
            raise AttributeError("check_arm_function") from None
        return getattr(self, value) if isinstance(value, str) else value

    def set_check_arm_function(self, function):
        name = getattr(function, "__name__", None)
        if getattr(function, "__self__", None) is self and name in gripper_checks:
            self.__dict__["_easywam_check_arm_function"] = name
        else:
            self.__dict__["_easywam_check_arm_function"] = function

    Base_Task.check_arm_function = property(get_check_arm_function, set_check_arm_function)


def install_eval_optimizations():
    install_gripper_only_planner()
    install_shared_engine()
    install_lean_cameras()
    install_fast_control_loop()
    install_acyclic_check_arm_function()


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
    connections: dict[str, tuple[socket.socket, object]] = {}

    def get_stream(endpoint: str):
        cached = connections.get(endpoint)
        if cached is not None:
            return cached[1]
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(900)
            conn.connect(endpoint)
            stream = conn.makefile("rwb")
        except BaseException:
            conn.close()
            raise
        connections[endpoint] = (conn, stream)
        return stream

    def drop_stream(endpoint: str):
        cached = connections.pop(endpoint, None)
        if cached is None:
            return
        conn, stream = cached
        try:
            stream.close()
        finally:
            conn.close()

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
            endpoint = spec["endpoint"]
            try:
                stream = get_stream(endpoint)
                result = run_episode(native, stream, job, env, deepcopy(args))
            except Exception:
                drop_stream(endpoint)
                raise
            print(RECORD_MARKER + json.dumps(result), flush=True)
            if spec["last"]:
                context, packet_context = packet_context, None
                context.__exit__(None, None, None)
                packet = None
                env = None
                gc.collect()
            print(DONE_MARKER, flush=True)
    finally:
        for endpoint in list(connections):
            drop_stream(endpoint)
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
    install_eval_optimizations()
    serve_episodes(native, sys.stdin)


if __name__ == "__main__":
    main()
