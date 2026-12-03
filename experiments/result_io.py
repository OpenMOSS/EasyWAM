"""Atomic JSON and JSONL output used by the benchmark managers and workers."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def _atomic_output(path, *, sync):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", encoding="utf-8", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            if sync:
                handle.flush()
                os.fsync(handle.fileno())
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json_atomic(path, payload, *, indent=2, newline=False, sync=True, **options):
    with _atomic_output(path, sync=sync) as handle:
        json.dump(payload, handle, indent=indent, **options)
        if newline:
            handle.write("\n")


def write_jsonl(path, records, *, sort_keys=False):
    with _atomic_output(path, sync=True) as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=sort_keys) + "\n")


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
