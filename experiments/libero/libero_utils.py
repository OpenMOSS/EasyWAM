"""Utils for evaluating policies in LIBERO simulation environments."""

import re
from pathlib import Path


from experiments.libero.simulator import LiberoEnvProcess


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
    configured_max_steps: int | None = None,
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
