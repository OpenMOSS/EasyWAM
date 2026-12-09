"""Local policy processes and binary transport for simulator observations."""
from __future__ import annotations

import math
import os
import pickle
import signal
import socket
import socketserver
import struct
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def send(stream, value, *, encode=None):
    data = pickle.dumps(value, protocol=4) if encode is None else encode(value)
    stream.write(struct.pack("!I", len(data)))
    stream.write(data)
    stream.flush()


def receive(stream, *, decode=None):
    header = stream.read(4)
    if len(header) != 4:
        raise EOFError("Policy connection closed.")
    size, = struct.unpack("!I", header)
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Incomplete policy response.")
    return pickle.loads(data) if decode is None else decode(data)


MAX_MESSAGE_BYTES = 64 * 1024 * 1024


def _encode(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "buif":
            raise TypeError(f"Unsupported array dtype: {value.dtype}")
        array = np.ascontiguousarray(value)
        return {"__easywam_array__": True, "shape": list(array.shape),
                "dtype": array.dtype.str, "data": array.tobytes()}
    raise TypeError(f"Cannot encode {type(value).__name__}")


def _decode(value):
    if value.get("__easywam_array__") is not True:
        return value
    dtype = np.dtype(value["dtype"])
    shape = value["shape"]
    if (dtype.kind not in "buif" or not isinstance(shape, list) or len(shape) > 6
            or any(type(n) is not int or n < 0 for n in shape)):
        raise ValueError("Invalid array metadata")
    if math.prod(shape) * dtype.itemsize != len(value["data"]):
        raise ValueError("Array byte count does not match shape")
    return np.frombuffer(value["data"], dtype=dtype).reshape(shape).copy()


def pack(value) -> bytes:
    import msgpack

    data = msgpack.packb(value, default=_encode, use_bin_type=True)
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("RPC message too large")
    return data


def unpack(data):
    import msgpack

    if not isinstance(data, bytes) or len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("Expected a bounded binary RPC message")
    return msgpack.unpackb(data, object_hook=_decode, raw=False)


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        import torch

        send(self.wfile, self.server.supports_frames)
        while True:
            try:
                operation, kwargs = receive(self.rfile)
            except EOFError:
                return
            try:
                kwargs["input_image"] = kwargs.pop("input_rgb")
                if kwargs["proprio"] is not None:
                    kwargs["proprio"] = torch.from_numpy(kwargs["proprio"])
                value = self.server.batcher.submit(operation, **kwargs)
                value["action"] = value["action"].detach().cpu().numpy()
            except Exception as error:
                send(self.wfile, (False, f"{type(error).__name__}: {error}"))
            else:
                send(self.wfile, (True, value))


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 128


def _exit_on_terminate(_signum, _frame):
    raise SystemExit


def serve_local_policy(cfg, build_runtime):
    from experiments.batched_inference import DynamicInferenceBatcher

    signal.signal(signal.SIGTERM, _exit_on_terminate)
    runtime = build_runtime(cfg)
    multi = cfg.MULTIRUN
    with DynamicInferenceBatcher(
        runtime.model, max_batch_size=int(multi.inference_batch_size),
        wait_ms=float(multi.inference_batch_wait_ms), prompt_cache_size=int(multi.prompt_cache_size),
    ) as batcher:
        with _Server(os.environ["EASYWAM_POLICY_ENDPOINT"], _Handler, bind_and_activate=False) as server:
            server.batcher = batcher
            server.supports_frames = runtime.model._eval_supports_num_video_frames
            server.server_bind()
            server.server_activate()
            Path(os.environ["EASYWAM_POLICY_ENDPOINT"] + ".ready").touch()
            server.serve_forever()


class RemotePolicy:
    def __init__(self, stream):
        self.stream = stream
        self._eval_supports_num_video_frames = receive(stream)

    def submit(self, operation, **kwargs):
        import torch

        if kwargs["proprio"] is not None:
            kwargs["proprio"] = kwargs["proprio"].detach().numpy()
        send(self.stream, (operation, kwargs))
        success, value = receive(self.stream)
        if not success:
            raise RuntimeError(value)
        value["action"] = torch.from_numpy(value["action"])
        return value


@contextmanager
def connect_policy(endpoint):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(5)
        conn.connect(endpoint)
        conn.settimeout(None)
        with conn.makefile("rwb") as stream:
            yield RemotePolicy(stream)


class PolicyConnectionPool:
    """Reuse persistent Unix socket connections to local policy replicas."""

    def __init__(self) -> None:
        self._connections: dict[str, tuple[socket.socket, object, RemotePolicy]] = {}

    def get(self, endpoint: str) -> RemotePolicy:
        cached = self._connections.get(endpoint)
        if cached is not None:
            return cached[2]
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(5)
            conn.connect(endpoint)
            conn.settimeout(None)
            stream = conn.makefile("rwb")
            policy = RemotePolicy(stream)
        except BaseException:
            conn.close()
            raise
        self._connections[endpoint] = (conn, stream, policy)
        return policy

    def drop(self, endpoint: str) -> None:
        entry = self._connections.pop(endpoint, None)
        if entry is None:
            return
        conn, stream, _ = entry
        try:
            stream.close()
        finally:
            conn.close()

    def close(self) -> None:
        for endpoint in list(self._connections):
            self.drop(endpoint)

    def __enter__(self) -> PolicyConnectionPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
