"""Connect the native RoboTwin launcher to the local policy socket."""

import importlib.util
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.local_policy import receive, send


class PolicyClient:
    def __init__(self, socket_path):
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(900)
        self.connection.connect(socket_path)
        self.stream = self.connection.makefile("rwb")

    def request(self, operation, payload):
        send(self.stream, (operation, payload))
        success, value = receive(self.stream)
        if not success:
            raise RuntimeError(value)
        return value

    def close(self):
        self.stream.close()
        self.connection.close()


def main():
    launcher = sys.argv.pop(1)
    spec = importlib.util.spec_from_file_location("robotwin_kit_launcher", launcher)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    runtime.PolicySocketClient = PolicyClient
    runtime.main()


if __name__ == "__main__":
    main()
