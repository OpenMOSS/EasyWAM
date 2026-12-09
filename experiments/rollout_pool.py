"""Independent policy and rollout processes for the benchmark managers."""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import MutableMapping, Sequence


STARTUP_TIMEOUT_SECONDS = 600


@dataclass(frozen=True)
class WorkerSlot:
    worker_index: int
    gpu_id: int


def resolve_gpu_ids(
    *, num_gpus: int, gpu_ids: Sequence[int] | None = None
) -> list[int]:
    """Select ``num_gpus`` physical devices from an optional ordered candidate pool."""
    if num_gpus <= 0:
        raise ValueError("num_gpus must be positive.")
    if gpu_ids is None:
        return list(range(num_gpus))

    if any(
        isinstance(gpu_id, bool) or not isinstance(gpu_id, Integral)
        for gpu_id in gpu_ids
    ):
        raise ValueError("gpu_ids must contain integer device IDs.")
    resolved = [int(gpu_id) for gpu_id in gpu_ids]
    if not resolved:
        raise ValueError("gpu_ids must not be empty when configured.")
    if any(gpu_id < 0 for gpu_id in resolved):
        raise ValueError("gpu_ids must contain only non-negative device IDs.")
    if len(set(resolved)) != len(resolved):
        raise ValueError("gpu_ids must not contain duplicate device IDs.")
    if len(resolved) < num_gpus:
        raise ValueError(
            f"gpu_ids provides {len(resolved)} candidates, fewer than "
            f"num_gpus={num_gpus}."
        )
    return resolved[:num_gpus]


def build_worker_slots(
    *,
    num_gpus: int,
    workers_per_gpu: int,
    pending_jobs: int,
    gpu_ids: Sequence[int] | None = None,
) -> list[WorkerSlot]:
    """Assign model workers across GPUs in round-robin order."""
    resolved_gpu_ids = resolve_gpu_ids(num_gpus=num_gpus, gpu_ids=gpu_ids)
    if workers_per_gpu <= 0:
        raise ValueError("workers_per_gpu must be positive.")
    if pending_jobs < 0:
        raise ValueError("pending_jobs must not be negative.")
    gpu_count = len(resolved_gpu_ids)
    worker_count = min(pending_jobs, gpu_count * workers_per_gpu)
    return [
        WorkerSlot(
            worker_index=index,
            gpu_id=resolved_gpu_ids[index % gpu_count],
        )
        for index in range(worker_count)
    ]


def count_workers_by_gpu(slots: list[WorkerSlot]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for slot in slots:
        counts[slot.gpu_id] = counts.get(slot.gpu_id, 0) + 1
    return counts


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_server(process: subprocess.Popen, port: int, timeout: float = STARTUP_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Policy server exited with status {process.returncode}.")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"Timed out waiting for policy server on port {port}.")


def build_pool_slots(
    gpu_ids: list[int], *, workers_per_gpu: int, sim_envs_per_gpu: int, pending_jobs: int,
) -> tuple[list[WorkerSlot], list[WorkerSlot]]:
    """Allocate model and simulator slots independently, round-robin by GPU."""
    if type(sim_envs_per_gpu) is not int or sim_envs_per_gpu <= 0:
        raise ValueError("MULTIRUN.sim_envs_per_gpu must be a positive integer.")
    env_slots = build_worker_slots(
        num_gpus=len(gpu_ids), gpu_ids=gpu_ids, workers_per_gpu=sim_envs_per_gpu,
        pending_jobs=pending_jobs,
    )
    policy_slots = build_worker_slots(
        num_gpus=len(gpu_ids), gpu_ids=gpu_ids, workers_per_gpu=workers_per_gpu,
        pending_jobs=len(env_slots),
    )
    return policy_slots, env_slots


class WorkQueue:
    """Keep leases, task-group affinity and retries within one evaluation."""

    def __init__(
        self,
        path: Path,
        count: int | None = None,
        *,
        groups: Sequence[str | None] | None = None,
    ):
        self.path = path
        if count is not None:
            if groups is not None and len(groups) != count:
                raise ValueError("WorkQueue groups length must match count.")
            with closing(self.connect()) as db, db:
                db.execute(
                    "CREATE TABLE jobs (id INTEGER PRIMARY KEY, group_key TEXT, pid INTEGER, "
                    "policy TEXT, previous_policy TEXT, attempts INTEGER DEFAULT 0, done INTEGER DEFAULT 0)"
                )
                rows = (
                    ((i, None if groups is None else groups[i]) for i in range(count))
                )
                db.executemany("INSERT INTO jobs(id, group_key) VALUES (?, ?)", rows)
                db.execute("CREATE TABLE simulators (pid INTEGER PRIMARY KEY, host_pid INTEGER)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def claim(
        self,
        policies: list[str],
        *,
        preferred_group: str | None = None,
        spread_groups: bool = False,
    ):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = None
            if preferred_group is not None:
                row = db.execute(
                    "SELECT id, previous_policy FROM jobs WHERE pid IS NULL AND done=0 "
                    "AND attempts<2 AND group_key=? ORDER BY id LIMIT 1",
                    (preferred_group,),
                ).fetchone()
            if row is None and spread_groups:
                pending_groups = db.execute(
                    "SELECT group_key, COUNT(*), MIN(id) FROM jobs "
                    "WHERE pid IS NULL AND done=0 AND attempts<2 AND group_key IS NOT NULL "
                    "GROUP BY group_key"
                ).fetchall()
                if pending_groups:
                    running = dict(
                        db.execute(
                            "SELECT group_key, COUNT(*) FROM jobs "
                            "WHERE pid IS NOT NULL AND group_key IS NOT NULL GROUP BY group_key"
                        )
                    )
                    best_group = min(
                        pending_groups,
                        key=lambda item: (-item[1] / (running.get(item[0], 0) + 1), item[2]),
                    )[0]
                    row = db.execute(
                        "SELECT id, previous_policy FROM jobs WHERE pid IS NULL AND done=0 "
                        "AND attempts<2 AND group_key=? ORDER BY id LIMIT 1",
                        (best_group,),
                    ).fetchone()
            if row is None:
                row = db.execute(
                    "SELECT id, previous_policy FROM jobs WHERE pid IS NULL AND done=0 "
                    "AND attempts<2 ORDER BY id LIMIT 1"
                ).fetchone()
            if row is None:
                return None
            counts = dict(db.execute("SELECT policy, COUNT(*) FROM jobs WHERE pid IS NOT NULL "
                                     "GROUP BY policy"))
            policy = min(policies, key=lambda value: (value == row[1], counts.get(value, 0)))
            db.execute(
                "UPDATE jobs SET pid=?, policy=?, attempts=attempts+1 WHERE id=?",
                (os.getpid(), policy, row[0]),
            )
            return row[0], policy

    def register_simulator(self, pid):
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO simulators VALUES (?, ?)", (pid, os.getpid()))

    def unregister_simulator(self, pid):
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM simulators WHERE pid=?", (pid,))

    def kill_simulators(self, host_pid=None):
        with closing(self.connect()) as db, db:
            query, args = ("", ()) if host_pid is None else (" WHERE host_pid=?", (host_pid,))
            for pid, in db.execute("SELECT pid FROM simulators" + query, args):
                _signal_group(pid, signal.SIGKILL)
            db.execute("DELETE FROM simulators" + query, args)

    def release(self, job_id: int, done: bool) -> bool:
        with closing(self.connect()) as db, db:
            db.execute(
                "UPDATE jobs SET pid=NULL, previous_policy=policy, policy=NULL, done=? WHERE id=?",
                (int(done), job_id),
            )
            return not done and db.execute(
                "SELECT attempts FROM jobs WHERE id=?", (job_id,),
            ).fetchone()[0] >= 2

    def recover(self, pid: int):
        with closing(self.connect()) as db, db:
            db.execute(
                "UPDATE jobs SET pid=NULL, previous_policy=policy, policy=NULL WHERE pid=?",
                (pid,),
            )

    def remaining(self) -> int:
        with closing(self.connect()) as db:
            return db.execute("SELECT COUNT(*) FROM jobs WHERE done=0").fetchone()[0]

    def pending(self) -> bool:
        with closing(self.connect()) as db:
            return db.execute("SELECT EXISTS(SELECT 1 FROM jobs WHERE done=0 AND pid IS NULL "
                              "AND attempts<2)").fetchone()[0] == 1


class RolloutDispatcher:
    def __init__(self, task_file: Path):
        self.tasks = [line for line in task_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.queue = WorkQueue(Path(os.environ["EASYWAM_WORK_QUEUE"]))
        self.policies = json.loads(os.environ["EASYWAM_POLICY_ENDPOINTS"])

    @contextmanager
    def job(self, *, preferred_group: str | None = None, spread_groups: bool = False):
        ready = [path for path in self.policies if Path(path + ".ready").exists()]
        if not ready and self.queue.pending():
            raise RuntimeError("No policy replica is ready.")
        claimed = (
            self.queue.claim(ready, preferred_group=preferred_group, spread_groups=spread_groups)
            if ready
            else None
        )
        if claimed is None:
            yield None
            return
        index, policy = claimed
        try:
            yield index, self.tasks[index], policy
        except Exception:
            self.queue.release(index, False)
            logging.exception("Work item %s failed", index)
        else:
            self.queue.release(index, True)


def _signal_group(pid, signum):
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        pass


def terminate_process_groups(processes, *, grace_seconds=5):
    """Stop session leaders and descendants, even if a leader already exited."""
    processes = tuple(processes)

    for process in processes:
        _signal_group(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for process in processes:
        _signal_group(process.pid, signal.SIGKILL)
    for process in processes:
        process.wait()


def run_eval_preflight(command, *, cwd=None, env=None):
    """Run simulator checks in the same kind of process group as rollouts."""
    process = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True)
    try:
        if code := process.wait():
            raise subprocess.CalledProcessError(code, command)
    finally:
        terminate_process_groups([process])


def run_worker_pools(
    specs,
    *,
    env_slots: list[WorkerSlot],
    task_file: Path,
    log_dir: Path,
    configure_render=None,
    group_fn=None,
    use_mps: bool = True,
):
    """Specs carry the existing Hydra command and benchmark-specific environment."""
    lines = [line for line in task_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    count = len(lines)
    if count == 0:
        return
    if not specs or not env_slots:
        raise ValueError("Evaluation requires policy and simulator workers.")
    groups = [group_fn(line) for line in lines] if group_fn is not None else None
    with tempfile.TemporaryDirectory(prefix="easywam-", dir="/tmp") as runtime:
        root = Path(runtime)
        work = WorkQueue(root / "jobs.db", count, groups=groups)
        endpoints = [str(root / f"p{index}") for index in range(len(specs))]
        policy_processes = {}
        sim_processes = {}
        started_sims = set()
        restarts = set()

        def launch(spec, role, index, **extra):
            command, cwd, env = spec
            environment = dict(env, EASYWAM_POOL_ROLE=role, **extra)
            with (log_dir / f"{role}_{index:03d}.log").open("a", encoding="utf-8") as log:
                return subprocess.Popen(command, cwd=cwd, env=environment, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)

        # A lightweight rollout host starts the assigned environments for each GPU.
        specs_by_gpu = {}
        policy_counts_by_gpu: dict[int, int] = {}
        for spec in specs:
            gpu_id = int(spec[2]["CUDA_VISIBLE_DEVICES"])
            specs_by_gpu.setdefault(gpu_id, spec)
            policy_counts_by_gpu[gpu_id] = policy_counts_by_gpu.get(gpu_id, 0) + 1
        hosts = [
            (specs_by_gpu[gpu_id], env_count)
            for gpu_id, env_count in count_workers_by_gpu(env_slots).items()
        ]

        mps = None
        if use_mps and any(replicas > 1 for replicas in policy_counts_by_gpu.values()):
            from experiments.cuda_mps import CudaMpsSession

            mps = CudaMpsSession(gpu_ids=list(policy_counts_by_gpu), log_dir=log_dir / "mps")
            mps.start()
            logging.info("Started CUDA MPS session for policy replicas on GPUs %s", list(policy_counts_by_gpu))

        eval_started: float | None = None
        try:
            for i, spec in enumerate(specs):
                command, cwd, env = spec
                policy_env = env.copy()
                if mps is not None:
                    policy_env.update(mps.client_env(int(env["CUDA_VISIBLE_DEVICES"])))
                policy_processes[i] = launch(
                    (command, cwd, policy_env), "policy", i, EASYWAM_POLICY_ENDPOINT=endpoints[i]
                )
            deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
            while True:
                for i, process in list(policy_processes.items()):
                    timed_out = (time.monotonic() >= deadline
                                 and not Path(endpoints[i] + ".ready").exists())
                    if process.poll() is not None or timed_out:
                        if mps is not None:
                            mps.terminate_clients(process.pid)
                        terminate_process_groups([process])
                        Path(endpoints[i] + ".ready").unlink(missing_ok=True)
                        Path(endpoints[i]).unlink(missing_ok=True)
                        del policy_processes[i]
                        logging.error("Policy replica %s exited (%s)", i, process.returncode)
                if not policy_processes:
                    if work.remaining() == 0:
                        break
                    raise RuntimeError(f"All policy replicas exited; see {log_dir}")
                if any(Path(path + ".ready").exists() for path in endpoints):
                    if eval_started is None:
                        eval_started = time.monotonic()
                    for i, ((command, cwd, env), env_count) in enumerate(hosts):
                        if i in sim_processes or not work.pending():
                            continue
                        if i in started_sims:
                            if i in restarts:
                                continue
                            restarts.add(i)
                        started_sims.add(i)
                        env = env.copy()
                        if configure_render is not None:
                            configure_render(env)
                        sim_processes[i] = launch(
                            (command, cwd, env), "sim", i,
                            EASYWAM_WORK_QUEUE=str(work.path),
                            EASYWAM_POLICY_ENDPOINTS=json.dumps(endpoints),
                            EASYWAM_ACTORS=str(env_count),
                        )
                for i, process in list(sim_processes.items()):
                    if process.poll() is not None:
                        terminate_process_groups([process])
                        work.kill_simulators(process.pid)
                        work.recover(process.pid)
                        del sim_processes[i]
                        if process.returncode:
                            logging.error("Simulator host %s exited (%s)", i, process.returncode)
                if not sim_processes and not work.pending():
                    break
                if not sim_processes and len(restarts) == len(hosts):
                    raise RuntimeError(f"Simulator hosts exhausted their restarts; see {log_dir}")
                time.sleep(.1)
            if eval_started is not None:
                elapsed = max(time.monotonic() - eval_started, 1e-6)
                completed = count - work.remaining()
                logging.info(
                    "Evaluation pool finished %d/%d work items in %.1fs (%.2f items/min)",
                    completed, count, elapsed, completed * 60.0 / elapsed,
                )
            if missing := work.remaining():
                raise RuntimeError(f"{missing} work items failed; see {log_dir}")
        finally:
            try:
                terminate_process_groups(sim_processes.values())
                if mps is not None:
                    for process in policy_processes.values():
                        mps.terminate_clients(process.pid)
                terminate_process_groups(policy_processes.values())
            finally:
                work.kill_simulators()
                if mps is not None:
                    mps.stop()


def run_client_pool(jobs, slots, policies, run_job, abort, on_error=None):
    """Schedule evaluators that already launch a subprocess per work item."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    stopping = threading.Event()
    with tempfile.TemporaryDirectory(prefix="easywam-") as directory:
        queue = WorkQueue(Path(directory) / "jobs.db", len(jobs))

        def actor(slot):
            while not stopping.is_set():
                ready = [endpoint for endpoint, process in policies.items() if process.poll() is None]
                if not ready:
                    if queue.pending():
                        raise RuntimeError("All policy replicas exited.")
                    return
                claimed = queue.claim(ready)
                if claimed is None:
                    return
                index, endpoint = claimed
                try:
                    run_job(slot, index, jobs[index], endpoint, policies[endpoint])
                except Exception as error:
                    exhausted = queue.release(index, False)
                    if stopping.is_set():
                        return
                    logging.exception("Work item %s failed", index)
                    if exhausted and on_error is not None:
                        on_error(index, jobs[index], error)
                else:
                    queue.release(index, True)

        with ThreadPoolExecutor(max_workers=len(slots)) as executor:
            futures = [executor.submit(actor, slot) for slot in slots]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                stopping.set()
                abort()
                raise
        if missing := queue.remaining():
            raise RuntimeError(f"{missing} work items failed.")


@contextmanager
def _handle_shutdown_signals():
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    signals = (signal.SIGINT, signal.SIGTERM)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signals = (*signals, signal.SIGHUP)
    previous = {signum: signal.getsignal(signum) for signum in signals}

    def stop(signum, _frame):
        for handled in signals:
            signal.signal(handled, signal.SIG_IGN)
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    try:
        for signum in signals:
            signal.signal(signum, stop)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


@contextmanager
def evaluation_directory(output_dir: Path, cfg, *, check_config: bool = True):
    """Reserve the output directory and verify the config before resuming."""
    import fcntl

    from omegaconf import OmegaConf

    def identity(config):
        values = OmegaConf.to_container(config, resolve=False)
        values.pop("WORKER", None)
        evaluation = values["EVALUATION"]
        for key in ("output_dir", "progress", "timing_enabled", "device"):
            evaluation.pop(key, None)
        multirun = values["MULTIRUN"]
        for key in ("num_gpus", "gpu_ids", "workers_per_gpu", "sim_envs_per_gpu", "policy_num_gpus",
                    "policy_gpu_ids", "env_num_gpus", "env_gpu_ids", "inference_batch_size",
                    "inference_batch_wait_ms", "prompt_cache_size", "create_only", "sim_cpu_threads",
                    "task_file"):
            multirun.pop(key, None)
        return values

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".evaluation.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Evaluation already running in {output_dir}") from error
        saved = output_dir / "manager_config.yaml"
        if check_config and saved.is_file():
            previous = OmegaConf.load(saved)
            planned_only = bool(previous.MULTIRUN.get("create_only", False))
            create_only = bool(cfg.MULTIRUN.get("create_only", False))
            if not planned_only and (create_only or identity(previous) != identity(cfg)):
                raise ValueError(f"Evaluation config differs from {saved}; choose a new output_dir.")
        with _handle_shutdown_signals():
            yield


def filter_hydra_overrides(
    overrides: Sequence[str],
    blocked_keys: Sequence[str] = (),
) -> list[str]:
    blocked = set(blocked_keys)
    return [
        value
        for value in overrides
        if not (
            (key := value.split("=", 1)[0].lstrip("+~")) in blocked
            or key.startswith(("MULTIRUN.", "WORKER.", "hydra."))
        )
    ]


def configure_osmesa_worker_env(env: MutableMapping[str, str]) -> str:
    env["MUJOCO_GL"] = "osmesa"
    env["PYOPENGL_PLATFORM"] = "osmesa"
    return "osmesa"


def configure_egl_worker_env(env: MutableMapping[str, str]) -> str:
    env["MUJOCO_GL"] = "egl"
    env["PYOPENGL_PLATFORM"] = "egl"
    env["MUJOCO_EGL_DEVICE_ID"] = env["CUDA_VISIBLE_DEVICES"]
    return "egl"
