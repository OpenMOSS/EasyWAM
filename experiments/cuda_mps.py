"""Optional NVIDIA CUDA MPS session shared by policy inference replicas."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Sequence

MPS_PROCESS_COMM = "nvidia-cuda-mps"
DEFAULT_CONTROL = "nvidia-cuda-mps-control"
ACTIVE_THREAD_PERCENTAGE = 100
READY_TIMEOUT_S = 10.0
CONTROL_TIMEOUT_S = 20.0
QUIT_TIMEOUT_S = 15.0


class CudaMpsError(RuntimeError):
    """Raised when the CUDA MPS daemon or its clients fail."""


def running_mps_processes(proc: Path = Path("/proc")) -> list[int]:
    """Return PIDs of visible CUDA MPS daemons or servers."""
    found = []
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if comm == MPS_PROCESS_COMM:
            found.append(int(entry.name))
    return sorted(found)


def _pids(output: str) -> list[int]:
    fields = output.split()
    if any(not field.isdecimal() for field in fields):
        raise CudaMpsError(f"Unrecognized CUDA MPS PID list: {output!r}")
    return sorted({int(field) for field in fields})


def _process_group(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except (ProcessLookupError, PermissionError):
        return None


def _stop_group(process: subprocess.Popen) -> None:
    for sig, timeout_s in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=timeout_s)
            return
        except subprocess.TimeoutExpired:
            continue


class CudaMpsSession:
    """Manage one private CUDA MPS control daemon for policy replicas."""

    def __init__(
        self,
        *,
        gpu_ids: Sequence[int],
        log_dir: Path,
        control: str = DEFAULT_CONTROL,
    ) -> None:
        unique_ids = list(dict.fromkeys(int(gpu_id) for gpu_id in gpu_ids))
        if not unique_ids:
            raise ValueError("gpu_ids must not be empty.")
        self.gpu_ids = tuple(unique_ids)
        self._slot_by_gpu = {gpu_id: index for index, gpu_id in enumerate(self.gpu_ids)}
        self.log_dir = Path(log_dir)
        self.control = control
        self.pipe_dir: Path | None = None
        self._controller: subprocess.Popen | None = None
        self._controller_log = None
        self._control_lock = threading.Lock()

    def start(self) -> None:
        if self._controller is not None:
            raise CudaMpsError("CUDA MPS session is already running.")
        control = shutil.which(self.control)
        if control is None:
            raise CudaMpsError(f"CUDA MPS requires {self.control!r} on PATH.")
        self.control = control
        existing = running_mps_processes()
        if existing:
            raise CudaMpsError(f"Another CUDA MPS daemon or server is already running: PIDs {existing}")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.pipe_dir = Path(tempfile.mkdtemp(prefix="easywam-mps-", dir="/tmp"))
        self._controller_log = (self.log_dir / "mps_control.log").open("a", encoding="utf-8")
        self._controller = subprocess.Popen(
            [self.control, "-f"],
            env=self._daemon_env(),
            stdout=self._controller_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            self._wait_ready()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        controller = self._controller
        try:
            if controller is not None and controller.poll() is None:
                try:
                    for server, client in self.clients():
                        self._control(f"terminate_client {server} {client}")
                    self._control("quit")
                    controller.wait(timeout=QUIT_TIMEOUT_S)
                except (CudaMpsError, subprocess.TimeoutExpired):
                    _stop_group(controller)
        finally:
            self._controller = None
            if self._controller_log is not None:
                self._controller_log.close()
                self._controller_log = None
            if self.pipe_dir is not None:
                shutil.rmtree(self.pipe_dir, ignore_errors=True)
                self.pipe_dir = None

    def __enter__(self) -> CudaMpsSession:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def client_env(self, gpu_id: int) -> dict[str, str]:
        """Return environment variables that attach a policy process on ``gpu_id``."""
        if self.pipe_dir is None or self._controller is None:
            raise CudaMpsError("CUDA MPS session is not running.")
        if gpu_id not in self._slot_by_gpu:
            raise ValueError(f"GPU {gpu_id} is not managed by this CUDA MPS session.")
        return {
            "CUDA_MPS_PIPE_DIRECTORY": str(self.pipe_dir),
            "CUDA_MPS_LOG_DIRECTORY": str(self.log_dir),
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(ACTIVE_THREAD_PERCENTAGE),
            "CUDA_VISIBLE_DEVICES": str(self._slot_by_gpu[gpu_id]),
        }

    def terminate_clients(self, process_group: int) -> None:
        """Terminate MPS clients in ``process_group`` before signaling the process."""
        if self._controller is None or self._controller.poll() is not None:
            return
        try:
            for server, client in self.clients():
                if _process_group(client) == process_group:
                    self._control(f"terminate_client {server} {client}")
        except CudaMpsError:
            pass

    def clients(self) -> list[tuple[int, int]]:
        return [
            (server, client)
            for server in _pids(self._control("get_server_list"))
            for client in _pids(self._control(f"get_client_list {server}"))
        ]

    def _daemon_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("CUDA_MPS_")}
        env.update(
            CUDA_MPS_PIPE_DIRECTORY=str(self.pipe_dir),
            CUDA_MPS_LOG_DIRECTORY=str(self.log_dir),
            CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(ACTIVE_THREAD_PERCENTAGE),
            CUDA_VISIBLE_DEVICES=",".join(str(gpu_id) for gpu_id in self.gpu_ids),
        )
        return env

    def _wait_ready(self) -> None:
        assert self._controller is not None
        deadline = time.monotonic() + READY_TIMEOUT_S
        while True:
            if self._controller.poll() is not None:
                raise CudaMpsError(
                    f"CUDA MPS control daemon exited with {self._controller.returncode}; see {self.log_dir}"
                )
            try:
                self.clients()
                return
            except CudaMpsError:
                if time.monotonic() >= deadline:
                    raise
            time.sleep(0.1)

    def _control(self, command: str) -> str:
        with self._control_lock:
            try:
                result = subprocess.run(
                    [self.control],
                    input=command + "\n",
                    env=self._daemon_env(),
                    capture_output=True,
                    text=True,
                    timeout=CONTROL_TIMEOUT_S,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise CudaMpsError(f"CUDA MPS command {command!r} failed: {exc}") from exc
            if result.returncode != 0:
                raise CudaMpsError(
                    f"CUDA MPS command {command!r} exited {result.returncode}: "
                    f"{(result.stdout + result.stderr).strip()}"
                )
            return result.stdout.strip()
