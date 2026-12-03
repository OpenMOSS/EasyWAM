"""Binary IPC for model inputs on a private Unix socket."""
from __future__ import annotations

import os
import pickle
import signal
import socket
import socketserver
import struct
from contextlib import contextmanager
from pathlib import Path

import torch

from experiments.batched_inference import DynamicInferenceBatcher


def _send(stream, value):
    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!I", len(data)))
    stream.write(data)
    stream.flush()


def _receive(stream):
    header = stream.read(4)
    if len(header) != 4:
        raise EOFError("Policy connection closed.")
    size, = struct.unpack("!I", header)
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Incomplete policy response.")
    return pickle.loads(data)


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        _send(self.wfile, self.server.supports_frames)
        while True:
            try:
                operation, kwargs = _receive(self.rfile)
            except EOFError:
                return
            try:
                for key in ("input_image", "proprio"):
                    if kwargs[key] is not None:
                        kwargs[key] = torch.from_numpy(kwargs[key])
                value = self.server.batcher.submit(operation, **kwargs)
                value["action"] = value["action"].detach().cpu().numpy()
            except Exception as error:
                _send(self.wfile, (False, f"{type(error).__name__}: {error}"))
            else:
                _send(self.wfile, (True, value))


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def _exit_on_terminate(_signum, _frame):
    raise SystemExit


def serve_local_policy(cfg, build_runtime):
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
        self._eval_supports_num_video_frames = _receive(stream)

    def submit(self, operation, **kwargs):
        for key in ("input_image", "proprio"):
            if kwargs[key] is not None:
                kwargs[key] = kwargs[key].detach().numpy()
        _send(self.stream, (operation, kwargs))
        success, value = _receive(self.stream)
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
