"""Launch native RoboDojo with explicit layout selection and terminal step counts."""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType


POLICY_MODULE = "XPolicyLab.policy.easywam_policy.deploy"
REPLACEMENTS = {
    "env.seed_manager.seed_manager": (
        ("from copy import deepcopy\n", "from copy import deepcopy\nimport json\n"),
        (
            "        all_layout_ids = list(range(len(matching_files)))\n",
            """        all_layout_ids = list(range(len(matching_files)))
        selected = json.loads(os.environ["ROBODOJO_LAYOUT_IDS"])
        if not selected or sorted(set(selected)) != selected or any(
            type(layout) is not int or layout not in all_layout_ids for layout in selected
        ):
            raise ValueError("Invalid RoboDojo layout IDs")
        all_layout_ids = selected
""",
        ),
    ),
    "src.eval_client.eval_env": (
        (
            '                    "score": episode_score,\n',
            '                    "score": episode_score,\n'
            '                    "roboscope_steps": int(self.take_action_cnt[env_idx]),\n',
        ),
        (
            "                    self._stream_vision(env_idx, data[env_idx])\n",
            "                    if os.environ.get('EASYWAM_ROBODOJO_SAVE_VIDEO') == '1':\n"
            "                        self._stream_vision(env_idx, data[env_idx])\n",
        ),
    ),
}


def evaluator_source(root, module):
    path = root.joinpath(*module.split(".")).with_suffix(".py")
    source = path.read_text(encoding="utf-8")
    for before, after in REPLACEMENTS[module]:
        if source.count(before) != 1:
            raise RuntimeError(f"RoboDojo source differs from the expected evaluator near {before.strip()!r}.")
        source = source.replace(before, after, 1)
    return compile(source, str(path), "exec")


class EvaluatorModules(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, root):
        self.root = root

    def find_spec(self, fullname, path=None, target=None):
        if fullname in REPLACEMENTS:
            file = self.root.joinpath(*fullname.split(".")).with_suffix(".py")
            return importlib.util.spec_from_file_location(fullname, file, loader=self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        exec(evaluator_source(self.root, module.__name__), module.__dict__)


def main_source(main_path):
    source = main_path.read_text(encoding="utf-8")
    setup = "def _eval_batch_from_deploy(policy_name):\n"
    if source.count(setup) != 1:
        raise RuntimeError(f"Unexpected RoboDojo policy configuration loader in {main_path}")
    source = source.replace(setup, setup + '    if policy_name == "easywam_policy":\n        return True\n')
    return compile(source, str(main_path), "exec")


def eval_one_episode(TASK_ENV, model_client):
    save_video = os.environ.get("EASYWAM_ROBODOJO_SAVE_VIDEO") == "1"
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        actions = model_client.call(func_name="get_action")
        for index, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end():
                break
            if save_video and index + 1 < len(actions):
                TASK_ENV.get_obs()


def eval_one_episode_batch(TASK_ENV, model_client):
    save_video = os.environ.get("EASYWAM_ROBODOJO_SAVE_VIDEO") == "1"
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        indices = TASK_ENV.get_running_env_idx_list()
        if not indices:
            break
        model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(indices))
        chunks = model_client.call(func_name="get_action_batch", obs=indices)
        if len(chunks) != len(indices) or not chunks or not chunks[0]:
            raise ValueError("Policy returned an invalid action batch.")
        if any(len(chunk) != len(chunks[0]) for chunk in chunks):
            raise ValueError("Policy returned unequal action chunk lengths.")
        for step in range(len(chunks[0])):
            TASK_ENV.take_action_batch([chunk[step] for chunk in chunks], indices)
            if TASK_ENV.is_episode_end():
                break
            running = set(TASK_ENV.get_running_env_idx_list())
            active = [offset for offset, index in enumerate(indices) if index in running]
            indices = [indices[offset] for offset in active]
            chunks = [chunks[offset] for offset in active]
            if not indices:
                break
            if save_video and step + 1 < len(chunks[0]):
                TASK_ENV.get_obs_batch(indices)


def main():
    adapter = ModuleType(POLICY_MODULE)
    adapter.eval_one_episode = eval_one_episode
    adapter.eval_one_episode_batch = eval_one_episode_batch
    sys.modules[POLICY_MODULE] = adapter
    root = Path.cwd()
    sys.meta_path.insert(0, EvaluatorModules(root))
    main_path = root / os.environ["EASYWAM_ROBODOJO_EVAL_SCRIPT"]
    # Keep the wrapper in argv when the native client restarts through execv.
    exec(main_source(main_path),
         {"__name__": "__main__", "__file__": str(main_path)})


if __name__ == "__main__":
    main()
