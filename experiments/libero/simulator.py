# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Spawn-isolated MuJoCo environment used by LIBERO evaluation workers."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import traceback
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any


import numpy as np
import yaml


CAMERA_OBSERVATIONS = ("agentview_image", "robot0_eye_in_hand_image")
PINNED_ROBOSUITE_VERSION = "1.4.0"
_VERSION_VERIFIED = False


def _verify_robosuite_version() -> None:
    global _VERSION_VERIFIED
    if _VERSION_VERIFIED:
        return
    actual = version("robosuite")
    if actual != PINNED_ROBOSUITE_VERSION:
        raise RuntimeError(
            f"ChunkCameraGate requires robosuite {PINNED_ROBOSUITE_VERSION}, found {actual}"
        )
    _VERSION_VERIFIED = True


def _verify_camera_observables(observables: Any, observation: Mapping[str, Any]) -> None:
    if not isinstance(observables, Mapping):
        raise RuntimeError("robosuite environment does not expose an _observables mapping")
    for name in CAMERA_OBSERVATIONS:
        if name not in observables:
            raise RuntimeError(f"robosuite environment is missing camera observable {name!r}")
        if not isinstance(observation.get(name), np.ndarray):
            raise RuntimeError(f"initial observation is missing RGB ndarray {name!r}")
    rs_obs = sys.modules.get("robosuite.utils.observables")
    no_corruption = getattr(rs_obs, "NO_CORRUPTION", None)
    no_filter = getattr(rs_obs, "NO_FILTER", None)
    no_delay = getattr(rs_obs, "NO_DELAY", None)
    for name, observable in observables.items():
        if not getattr(observable, "_active", True):
            continue
        sensor = getattr(observable, "_sensor", None)
        modality = getattr(observable, "modality", getattr(sensor, "__modality__", None))
        is_image = modality == "image" or name.endswith("_image")
        if name in CAMERA_OBSERVATIONS:
            if not callable(sensor):
                raise RuntimeError(f"camera observable {name!r} has no callable _sensor")
            corrupter = getattr(observable, "_corrupter", getattr(observable, "_corruptor", None))
            if corrupter not in (None, no_corruption):
                raise RuntimeError(f"camera observable {name!r} uses a corruptor; gating is unsafe")
            if getattr(observable, "_filter", None) not in (None, no_filter):
                raise RuntimeError(f"camera observable {name!r} uses a filter; gating is unsafe")
            if (
                getattr(observable, "_delayer", None) not in (None, no_delay)
                or getattr(observable, "_delay", 0) != 0
                or getattr(observable, "_current_delay", 0.0) != 0.0
            ):
                raise RuntimeError(f"camera observable {name!r} uses sensor delay; gating is unsafe")
        elif is_image:
            raise RuntimeError(
                f"unexpected active image observable {name!r}; expected only {CAMERA_OBSERVATIONS}"
            )


class ChunkCameraGate:
    """Gate RGB sensor execution while robosuite's native Observable clock advances.

    Toggling ``Observable.enabled`` would reset its sampling clock, and rendering after
    ``env.step()`` would sample at a different physics substep. Replacing ``_sensor`` for
    the episode preserves exact native sampling substeps for every consumed observation.
    """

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
        observation: Mapping[str, Any],
        *,
        enabled: bool,
        verify_version: bool = True,
    ) -> Iterator[None]:
        if not enabled:
            yield
            return

        if verify_version:
            _verify_robosuite_version()
        observables = getattr(getattr(env, "env", None), "_observables", None)
        _verify_camera_observables(observables, observation)
        originals = {name: observables[name]._sensor for name in CAMERA_OBSERVATIONS}

        try:
            for name, original in originals.items():
                observables[name]._sensor = self._make_sensor(original, observation[name])
            yield
        finally:
            self.required = True
            for name, original in originals.items():
                observables[name]._sensor = original


def activate_checkout(source_root, config_dir, *, prepare=False):
    """Make this run use its checkout and its own LIBERO asset paths."""
    source = Path(source_root).expanduser().resolve()
    benchmark = source / "libero/libero"
    config_dir = Path(config_dir).resolve()
    config = config_dir / "config.yaml"
    if prepare:
        entries = {
            "benchmark_root": benchmark,
            "bddl_files": benchmark / "bddl_files",
            "init_states": benchmark / "init_files",
            "assets": benchmark / "assets",
            "datasets": source / "datasets",
        }
        for key in ("bddl_files", "init_states", "assets"):
            if not entries[key].is_dir():
                raise FileNotFoundError(f"LIBERO checkout is missing {entries[key]}.")
        config_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = config_dir.parent / "numba"
        cache_dir.mkdir(exist_ok=True)
        os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_dir))
        config.write_text(yaml.safe_dump({key: str(value) for key, value in entries.items()}), encoding="utf-8")
    if not config.is_file():
        raise FileNotFoundError(config)
    pkg = sys.modules.get("libero.libero")
    if pkg is not None and Path(pkg.__file__).resolve().parent != benchmark:
        raise RuntimeError(f"LIBERO was already imported from {pkg.__file__}.")
    sys.path.insert(0, str(source))
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)


OBSERVATION_KEYS = (
    "agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
    "robot0_eef_quat", "robot0_gripper_qpos",
)


def _policy_observation(observation):
    return {key: observation[key] for key in OBSERVATION_KEYS}


class LiberoEnvProcessError(RuntimeError):
    """Raised when the isolated MuJoCo environment cannot serve a command."""


def _install_render_context_guard() -> None:
    """Rebind the EGL context before every render after long model inference gaps."""
    from robosuite.utils.binding_utils import MjRenderContext

    if getattr(MjRenderContext.render, "_libero_context_guard", False):
        return
    original_render = MjRenderContext.render

    def render_with_current_context(self, *args, **kwargs):
        self.gl_ctx.make_current()
        return original_render(self, *args, **kwargs)

    render_with_current_context._libero_context_guard = True
    MjRenderContext.render = render_with_current_context


def _create_env(env_args: dict[str, Any], seed: int | None):
    _install_render_context_guard()
    from libero.libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env


def _send_error(connection: Connection, command: str, error: BaseException) -> None:
    connection.send(
        (
            "error",
            {
                "command": command,
                "error_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
    )


def _step_chunk(env, observation, actions, gate_enabled):
    cameras = ChunkCameraGate()
    with cameras.install(env, observation, enabled=gate_enabled):
        for steps, action in enumerate(actions, start=1):
            cameras.required = steps == len(actions)
            observation, _, done, _ = env.step(action)
            terminated = bool(env.env.done)
            if done or terminated:
                break
    return observation, done, steps, terminated


def _environment_main(
    connection: Connection,
    env_args: dict[str, Any],
    seed: int | None,
) -> None:
    env = None
    try:
        env = _create_env(env_args, seed)
        connection.send(
            (
                "ok",
                {"language_instruction": str(env.language_instruction)},
            )
        )
        observation = None
        gate_enabled = False
        while True:
            try:
                command, payload = connection.recv()
            except EOFError:
                break
            try:
                if command == "start_episode":
                    state, actions, gate_enabled = payload
                    env.reset()
                    observation = env.set_init_state(state)
                    done = terminated = False
                    if actions:
                        observation, done, _, terminated = _step_chunk(env, observation, actions, gate_enabled)
                    result = _policy_observation(observation), done, terminated
                elif command == "step":
                    observation, reward, done, info = env.step(payload)
                    result = (
                        _policy_observation(observation), reward, done,
                        {**info, "_evaluation_terminated": bool(env.env.done)},
                    )
                elif command == "step_chunk":
                    observation, done, steps, terminated = _step_chunk(
                        env, observation, payload, gate_enabled,
                    )
                    result = _policy_observation(observation), done, steps, terminated
                else:
                    raise ValueError(f"Unsupported environment command: {command}")
                connection.send(("ok", result))
            except BaseException as error:
                _send_error(connection, command, error)
                break
    except BaseException as error:
        try:
            _send_error(connection, "initialize", error)
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except BaseException:
                pass
        connection.close()


class LiberoEnvProcess:
    """Small synchronous proxy whose MuJoCo and EGL state lives in a child."""

    def __init__(
        self,
        env_args: dict[str, Any],
        seed: int | None,
        *,
        task_label: str,
    ) -> None:
        context = mp.get_context("spawn")
        parent_connection, child_connection = context.Pipe()
        self._connection = parent_connection
        self._task_label = task_label
        self._closed = False
        self._process = context.Process(
            target=_environment_main,
            args=(child_connection, env_args, seed),
            name=f"libero-env-{task_label}",
            daemon=True,
        )
        try:
            try:
                self._process.start()
            finally:
                child_connection.close()
            metadata = self._receive("initialize")
            self.language_instruction = str(metadata["language_instruction"])
        except BaseException:
            self.close()
            raise

    def _process_failure(self, command: str) -> LiberoEnvProcessError:
        self._process.join(timeout=1)
        exit_code = self._process.exitcode
        if exit_code is None:
            detail = "closed its IPC channel"
        elif exit_code < 0:
            detail = f"exited from signal {-exit_code} (return code {exit_code})"
        else:
            detail = f"exited with return code {exit_code}"
        return LiberoEnvProcessError(
            f"LIBERO environment for {self._task_label} {detail} while handling {command}."
        )

    def _receive(self, command: str):
        try:
            status, payload = self._connection.recv()
        except (EOFError, BrokenPipeError, OSError) as error:
            raise self._process_failure(command) from error
        if status == "ok":
            return payload
        raise LiberoEnvProcessError(
            f"LIBERO environment for {self._task_label} failed during {payload['command']}: "
            f"{payload['error_type']}: {payload['message']}\n{payload['traceback']}"
        )

    def _request(self, command: str, payload=None):
        if self._closed:
            raise LiberoEnvProcessError(
                f"LIBERO environment for {self._task_label} is already closed."
            )
        try:
            self._connection.send((command, payload))
        except (BrokenPipeError, EOFError, OSError) as error:
            raise self._process_failure(command) from error
        return self._receive(command)

    def start_episode(self, initial_state, settle_actions, *, gate_enabled):
        return self._request("start_episode", (initial_state, settle_actions, gate_enabled))

    def step(self, action):
        return self._request("step", action)

    def step_chunk(self, actions):
        if not actions:
            raise ValueError("Action chunk must not be empty.")
        return self._request("step_chunk", actions)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._connection.close()
        if self._process.pid is None:
            return
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=2)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
