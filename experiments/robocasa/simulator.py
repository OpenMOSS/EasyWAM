"""One native RoboCasa environment in the pinned simulator interpreter."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import socket
import subprocess
import sys
import traceback
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.local_policy import pack, receive, send, unpack

CAMERA_KEYS = (
    "video.robot0_agentview_left",
    "video.robot0_agentview_right",
    "video.robot0_eye_in_hand",
)
ROBOSUITE_CAMERA_OBSERVABLES = (
    "robot0_agentview_left_image",
    "robot0_agentview_right_image",
    "robot0_eye_in_hand_image",
)
STATE_KEYS = (
    "state.base_position",
    "state.base_rotation",
    "state.end_effector_position_relative",
    "state.end_effector_rotation_relative",
    "state.gripper_qpos",
)
OBSERVATION_KEYS = (*CAMERA_KEYS, *STATE_KEYS, "annotation.human.task_description")


class RoboCasaCameraGate:
    """Skip intermediate EGL camera renders inside an open-loop action chunk."""

    def __init__(self) -> None:
        self.required = True
        self.renders = 0
        self.skipped = 0

    def _make_sensor(self, original: Any, initial_image: np.ndarray) -> Any:
        cached = initial_image

        @wraps(original)
        def sample(obs_cache: Any) -> np.ndarray:
            nonlocal cached
            if self.required:
                cached = original(obs_cache)
                self.renders += 1
            else:
                self.skipped += 1
            return cached

        return sample

    @contextmanager
    def install(
        self,
        env: Any,
        last_observation: Mapping[str, Any],
        *,
        enabled: bool,
    ) -> Iterator[None]:
        if not enabled:
            yield
            return
        inner = getattr(getattr(env, "unwrapped", env), "env", None)
        observables = getattr(inner, "_observables", None)
        if not isinstance(observables, Mapping):
            raise RuntimeError("RoboCasa environment does not expose an _observables mapping")
        originals = {}
        for name in ROBOSUITE_CAMERA_OBSERVABLES:
            observable = observables.get(name)
            if observable is None or not callable(getattr(observable, "_sensor", None)):
                raise RuntimeError(f"RoboCasa environment is missing callable camera observable {name!r}")
            originals[name] = observable._sensor
        try:
            for obs_name, cam_key in zip(ROBOSUITE_CAMERA_OBSERVABLES, CAMERA_KEYS):
                observables[obs_name]._sensor = self._make_sensor(originals[obs_name], last_observation[cam_key])
            yield
        finally:
            self.required = True
            for name, original in originals.items():
                observables[name]._sensor = original


class RoboCasaEnvProcessError(RuntimeError):
    pass


def verify_runtime():
    from experiments.robocasa.robocasa_utils import validate_upstream
    import robocasa.wrappers.gym_wrapper  # noqa: F401

    validate_upstream()


def _policy_observation(observation):
    return {key: observation[key] for key in OBSERVATION_KEYS}


def _step_group(env, payload, last_observation=None):
    actions, first_step, save_video, gate_enabled = payload
    successes, frames = [], []
    observation = last_observation
    gate = RoboCasaCameraGate()
    with gate.install(env, last_observation, enabled=bool(gate_enabled) and not save_video):
        total = len(actions)
        for offset, action in enumerate(actions):
            gate.required = offset == total - 1
            observation, _, terminated, truncated, info = env.step(action)
            successes.append(bool(info["success"]))
            if save_video and (first_step + offset) % 2 == 0:
                frames.append(observation["video.robot0_agentview_right"])
            if terminated or truncated:
                break
    return _policy_observation(observation), bool(terminated or truncated), successes, frames


def _environment_main(stream, task, split, seed):
    env = None
    command = "initialize"
    last_observation = None
    try:
        import gymnasium as gym
        import robocasa.wrappers.gym_wrapper  # noqa: F401
        from robocasa.utils.dataset_registry_utils import get_task_horizon

        env = gym.make(
            f"robocasa/{task}", split=split, seed=seed,
            camera_widths=256, camera_heights=256,
        )
        send(stream, ("ok", int(get_task_horizon(task))), encode=pack)
        while True:
            command, payload = receive(stream, decode=unpack)
            if command == "reset":
                observation, _ = env.reset()
                last_observation = _policy_observation(observation)
                result = last_observation
            elif command == "step_group":
                result = _step_group(env, payload, last_observation=last_observation)
                last_observation = result[0]
            else:
                raise ValueError(f"Unsupported RoboCasa command {command!r}.")
            send(stream, ("ok", result), encode=pack)
    except EOFError:
        return
    except Exception as error:
        send(stream, ("error", f"{command}: {type(error).__name__}: {error}\n{traceback.format_exc()}"), encode=pack)
    finally:
        if env is not None:
            env.close()


class RoboCasaEnvProcess:
    def __init__(self, task_name, split, seed, *, simulator_python, source_root):
        self.task_name = task_name
        self.socket, child = socket.socketpair()
        self.stream = None
        self.process = None
        try:
            with child:
                fd = child.fileno()
                environment = os.environ.copy()
                environment["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source_root), environment.get("PYTHONPATH"))))
                self.process = subprocess.Popen(
                    [str(simulator_python), "-u", __file__, str(fd), task_name, split, str(seed)],
                    env=environment, pass_fds=(fd,),
                )
            self.stream = self.socket.makefile("rwb")
            self.horizon = self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        try:
            status, value = receive(self.stream, decode=unpack)
        except EOFError as error:
            raise RoboCasaEnvProcessError(f"Native RoboCasa process exited for {self.task_name}.") from error
        if status != "ok":
            raise RoboCasaEnvProcessError(f"RoboCasa {self.task_name}: {value}")
        return value

    def _request(self, command, payload=None):
        send(self.stream, (command, payload), encode=pack)
        return self._receive()

    def reset(self):
        return self._request("reset")

    def step_group(self, actions, first_step, *, save_video, gate_enabled=True):
        return self._request("step_group", (actions, first_step, save_video, bool(gate_enabled)))

    def close(self):
        if self.socket.fileno() < 0:
            return
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            if self.stream is not None:
                self.stream.close()
        except OSError:
            pass
        finally:
            self.socket.close()
        if self.process is None:
            return
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()



if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        verify_runtime()
    else:
        fd, task, split, seed = sys.argv[1:]
        with socket.socket(fileno=int(fd)) as connection, connection.makefile("rwb") as stream:
            _environment_main(stream, task, split, int(seed))
