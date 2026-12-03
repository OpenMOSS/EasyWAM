"""Shared metadata and persistence helpers for LIBERO-Plus evaluation."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import re
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

from experiments.libero.simulator import LiberoEnvProcess


LIBERO_PLUS_SUITE_COUNTS = {
    "libero_spatial": 2402,
    "libero_object": 2518,
    "libero_goal": 2591,
    "libero_10": 2519,
}

CATEGORY_LABELS = {
    "layout": "Objects Layout",
    "camera": "Camera Viewpoints",
    "robot": "Robot Initial States",
    "language": "Language Instructions",
    "light": "Light Conditions",
    "background": "Background Textures",
    "noise": "Sensor Noise",
}

_CATEGORY_SLUGS = {label.casefold(): slug for slug, label in CATEGORY_LABELS.items()}


@dataclass(frozen=True)
class TaskSpec:
    suite: str
    task_id: int
    task_name: str
    category: str
    category_label: str
    difficulty_level: Optional[int]
    classification_id: int

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TaskSpec":
        return cls(
            suite=str(value["suite"]),
            task_id=int(value["task_id"]),
            task_name=str(value["task_name"]),
            category=str(value["category"]),
            category_label=str(value["category_label"]),
            difficulty_level=(
                None
                if value.get("difficulty_level") is None
                else int(value["difficulty_level"])
            ),
            classification_id=int(value["classification_id"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LiberoPlusCatalog:
    benchmark: Any
    get_libero_path: Any
    classification_path: Path
    tasks_by_suite: dict[str, list[TaskSpec]]


def _libero_config_file() -> Path:
    config_root = Path(
        os.path.expanduser(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero"))
    )
    return config_root / "config.yaml"


def _load_libero_modules() -> tuple[Any, Any]:
    config_file = _libero_config_file()
    if not config_file.is_file():
        raise RuntimeError(
            f"LIBERO config is missing: {config_file}. Install LIBERO-Plus and "
            "initialize its path configuration before running evaluation."
        )
    libero_module = importlib.import_module("libero.libero")
    benchmark_module = importlib.import_module("libero.libero.benchmark")
    return benchmark_module, libero_module.get_libero_path


def instantiate_suite(benchmark: Any, suite_name: str):
    benchmark_dict = benchmark.get_benchmark_dict()
    if suite_name not in benchmark_dict:
        raise ValueError(
            f"Unknown LIBERO-Plus suite {suite_name!r}. "
            f"Available suites: {sorted(benchmark_dict)}"
        )
    with contextlib.redirect_stdout(io.StringIO()):
        return benchmark_dict[suite_name]()


def _validate_libero_paths(get_libero_path: Any) -> None:
    config_file = _libero_config_file()
    with config_file.open("r", encoding="utf-8") as f:
        path_config = yaml.safe_load(f) or {}
    required_keys = {"benchmark_root", "bddl_files", "init_states", "assets"}
    missing_keys = sorted(required_keys - set(path_config))
    if missing_keys:
        raise RuntimeError(
            f"LIBERO config {config_file} is missing keys: {missing_keys}."
        )

    resolved_paths = {key: Path(get_libero_path(key)).expanduser() for key in required_keys}
    missing_paths = [f"{key}={path}" for key, path in resolved_paths.items() if not path.exists()]
    if missing_paths:
        raise RuntimeError("LIBERO-Plus paths do not exist: " + ", ".join(missing_paths))

    assets_root = resolved_paths["assets"]
    extended_assets = [
        "new_objects",
        "scenes",
        "textures",
        "turbosquid_objects",
    ]
    missing_assets = [name for name in extended_assets if not (assets_root / name).exists()]
    if missing_assets:
        raise RuntimeError(
            f"LIBERO-Plus extended assets are incomplete under {assets_root}: "
            f"missing {missing_assets}."
        )


def load_libero_plus_catalog(
    suite_names: Iterable[str],
    *,
    validate_paths: bool = True,
) -> LiberoPlusCatalog:
    requested_suites = list(dict.fromkeys(str(name) for name in suite_names))
    unsupported = sorted(set(requested_suites) - set(LIBERO_PLUS_SUITE_COUNTS))
    if unsupported:
        raise ValueError(
            f"Unsupported LIBERO-Plus suites: {unsupported}. The classified benchmark "
            f"contains only {list(LIBERO_PLUS_SUITE_COUNTS)}."
        )
    if not requested_suites:
        raise ValueError("At least one LIBERO-Plus task suite must be selected.")

    benchmark, get_libero_path = _load_libero_modules()
    if validate_paths:
        _validate_libero_paths(get_libero_path)

    classification_path = Path(benchmark.__file__).resolve().parent / "task_classification.json"
    if not classification_path.is_file():
        raise RuntimeError(
            f"task_classification.json was not found next to the installed benchmark: "
            f"{classification_path}. This does not appear to be LIBERO-Plus."
        )
    with classification_path.open("r", encoding="utf-8") as f:
        classification = json.load(f)

    tasks_by_suite: dict[str, list[TaskSpec]] = {}
    bddl_root = Path(get_libero_path("bddl_files")).expanduser()
    for suite_name in requested_suites:
        expected_count = LIBERO_PLUS_SUITE_COUNTS[suite_name]
        suite = instantiate_suite(benchmark, suite_name)
        if int(suite.n_tasks) != expected_count:
            raise RuntimeError(
                f"Suite {suite_name} contains {suite.n_tasks} tasks; expected "
                f"{expected_count} from LIBERO-Plus. The installed package may be vanilla LIBERO."
            )

        raw_metadata = classification.get(suite_name)
        if not isinstance(raw_metadata, list) or len(raw_metadata) != expected_count:
            raise RuntimeError(
                f"Classification metadata for {suite_name} has "
                f"{0 if raw_metadata is None else len(raw_metadata)} entries; "
                f"expected {expected_count}."
            )
        metadata_by_name = {str(item["name"]): item for item in raw_metadata}
        if len(metadata_by_name) != len(raw_metadata):
            raise RuntimeError(f"Duplicate task names found in {suite_name} classification metadata.")

        suite_specs: list[TaskSpec] = []
        for task_id in range(expected_count):
            task = suite.get_task(task_id)
            task_name = str(task.name)
            metadata = metadata_by_name.get(task_name)
            if metadata is None:
                raise RuntimeError(
                    f"Task {suite_name}:{task_id} ({task_name}) has no classification metadata."
                )
            category_label = str(metadata["category"])
            category = _CATEGORY_SLUGS.get(category_label.casefold())
            if category is None:
                raise RuntimeError(
                    f"Unknown LIBERO-Plus category {category_label!r} for {suite_name}:{task_id}."
                )
            difficulty = metadata.get("difficulty_level")
            if difficulty is not None:
                difficulty = int(difficulty)
                if difficulty not in range(1, 6):
                    raise RuntimeError(
                        f"Invalid difficulty {difficulty} for {suite_name}:{task_id}."
                    )
            bddl_path = bddl_root / task.problem_folder / task.bddl_file
            bddl_source_path = _resolve_bddl_source_path(bddl_path)
            if validate_paths and not bddl_source_path.is_file():
                raise RuntimeError(
                    f"BDDL source file is missing for {suite_name}:{task_id}: "
                    f"task={bddl_path}, source={bddl_source_path}"
                )
            suite_specs.append(
                TaskSpec(
                    suite=suite_name,
                    task_id=task_id,
                    task_name=task_name,
                    category=category,
                    category_label=category_label,
                    difficulty_level=difficulty,
                    classification_id=int(metadata["id"]),
                )
            )
        tasks_by_suite[suite_name] = suite_specs

    return LiberoPlusCatalog(
        benchmark=benchmark,
        get_libero_path=get_libero_path,
        classification_path=classification_path,
        tasks_by_suite=tasks_by_suite,
    )


def select_tasks(
    tasks_by_suite: dict[str, list[TaskSpec]],
    *,
    categories: Optional[Iterable[str]] = None,
    difficulty_levels: Optional[Iterable[int]] = None,
    task_ids: Optional[Iterable[int]] = None,
) -> list[TaskSpec]:
    category_filter = None
    if categories is not None:
        category_filter = {str(value).strip().lower() for value in categories}
        unknown = sorted(category_filter - set(CATEGORY_LABELS))
        if unknown:
            raise ValueError(
                f"Unknown category slugs: {unknown}. Expected values from {list(CATEGORY_LABELS)}."
            )

    difficulty_filter = None
    if difficulty_levels is not None:
        difficulty_filter = {int(value) for value in difficulty_levels}
        invalid = sorted(difficulty_filter - set(range(1, 6)))
        if invalid:
            raise ValueError(f"Invalid difficulty levels: {invalid}. Expected values 1 through 5.")

    task_id_filter = None if task_ids is None else {int(value) for value in task_ids}
    if task_id_filter is not None and any(value < 0 for value in task_id_filter):
        raise ValueError("Task IDs must be zero-based non-negative integers.")

    selected: list[TaskSpec] = []
    for suite_name, suite_tasks in tasks_by_suite.items():
        if task_id_filter is not None:
            out_of_range = sorted(value for value in task_id_filter if value >= len(suite_tasks))
            if out_of_range:
                raise ValueError(
                    f"Task IDs out of range for {suite_name} ({len(suite_tasks)} tasks): "
                    f"{out_of_range}"
                )
        for task in suite_tasks:
            if category_filter is not None and task.category not in category_filter:
                continue
            if difficulty_filter is not None and task.difficulty_level not in difficulty_filter:
                continue
            if task_id_filter is not None and task.task_id not in task_id_filter:
                continue
            selected.append(task)
    if not selected:
        raise ValueError("LIBERO-Plus task filters selected zero tasks.")
    return selected


def read_task_jsonl(path: Path) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                tasks.append(TaskSpec.from_dict(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"Invalid task record at {path}:{line_number}") from exc
    return tasks


def _resolve_bddl_source_path(task_bddl_path: Path) -> Path:
    """Resolve a virtual LIBERO-Plus task path to the BDDL that defines it."""
    if task_bddl_path.is_file():
        return task_bddl_path

    filename = task_bddl_path.name
    if "_view_" in filename and "_initstate_" in filename:
        source_filename = filename.split("_view_", 1)[0] + ".bddl"
        return task_bddl_path.with_name(source_filename)
    return task_bddl_path


_NUMBER_PATTERN = r"-?\d+(?:\.\d+)?"
_LIBERO_PLUS_METADATA_SUFFIX_PATTERNS = (
    re.compile(
        rf"\s+view(?:\s+{_NUMBER_PATTERN}){{5}}"
        rf"\s+initstate\s+\d+(?:\s+noise\s+\d+)?$",
        re.IGNORECASE,
    ),
    re.compile(r"\s+(?:table|tb|light|add)\s+\d+$", re.IGNORECASE),
    re.compile(r"\s+level\d+\s+sample\d+$", re.IGNORECASE),
)


def strip_libero_plus_metadata(task_language: str) -> str:
    """Remove only LIBERO-Plus perturbation metadata appended to task language."""
    for pattern in _LIBERO_PLUS_METADATA_SUFFIX_PATTERNS:
        cleaned_language, substitutions = pattern.subn("", task_language)
        if substitutions:
            return cleaned_language
    return task_language




def get_libero_path(name):
    from libero.libero import get_libero_path as resolve_path

    return resolve_path(name)


def get_libero_env(task, resolution, seed, *, prompt_source="task_language"):
    """Initializes and returns the LIBERO environment, along with the task description."""
    supported_prompt_sources = {
        "task_language",
        "task_language_without_metadata",
        "environment_language",
    }
    if prompt_source not in supported_prompt_sources:
        raise ValueError(
            "Unsupported LIBERO prompt source: "
            f"{prompt_source!r}. Expected one of {sorted(supported_prompt_sources)}."
        )
    task_bddl_path = (
        Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env_args = {
        "bddl_file_name": str(task_bddl_path),
        "camera_heights": resolution,
        "camera_widths": resolution,
        "hard_reset": False,
    }
    env = LiberoEnvProcess(
        env_args,
        seed,
        task_label=f"{task.problem_folder}:{task.bddl_file}",
    )
    if prompt_source == "task_language":
        task_description = str(task.language)
    elif prompt_source == "task_language_without_metadata":
        task_description = strip_libero_plus_metadata(str(task.language))
    else:
        task_description = env.language_instruction
    return env, task_description

def get_max_steps(
    task_suite_name: str,
    configured_max_steps: Optional[int] = None,
) -> int:
    if configured_max_steps is not None:
        max_steps = int(configured_max_steps)
        if max_steps <= 0:
            raise ValueError(f"EVALUATION.max_steps must be positive, got {max_steps}")
        return max_steps
    suite_steps = {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }
    if task_suite_name not in suite_steps:
        raise ValueError(f"Unknown task suite: {task_suite_name}")
    return suite_steps[task_suite_name]
