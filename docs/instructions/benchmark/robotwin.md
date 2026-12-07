# RoboTwin evaluation

[中文](robotwin_zh.md) | [Benchmark index](README.md) | [Data and training](../data/robotwin.md)

The manager uses `third_party/RoboTwin` and the active Python interpreter by default. Use `EVALUATION.robotwin_root` and `EVALUATION.sim_python` to select another local simulator runtime.

Evaluation uses the checked-in `experiments/robotwin/scene_manifest.json` by default. The file includes the seeds and `unseen` instructions for both suites.

Set `CHECKPOINT` to the weights file and start evaluation. The manager looks for training statistics above the checkpoint. Use `EVALUATION.dataset_stats_path` to specify them explicitly.

```bash
python experiments/robotwin/run_robotwin_manager.py ckpt="$CHECKPOINT"
```

By default, evaluation covers 50 tasks with 100 episodes each in `demo_clean` and `demo_randomized`. Evaluation uses the prepared seeds and instructions, schedules each episode independently, and scores it with the native task step limit. Use a new `EVALUATION.output_dir` for the first run with prepared scenes. Reuse that directory to skip completed episodes when resuming.

For a small run, append `EVALUATION.task_name=adjust_bottle EVALUATION.eval_num_episodes=2 MULTIRUN.num_gpus=1` to the evaluation command. To select one suite, also pass `'MULTIRUN.task_configs=[demo_clean]'` or `'MULTIRUN.task_configs=[demo_randomized]'`.

To screen and export a scene manifest with the local simulator, run:

```bash
python experiments/robotwin/run_robotwin_manager.py MULTIRUN.create_only=true
```

The default export is `evaluate_results/robotwin/scene_manifests/0/scene_manifest.json`. The numbered directory is `EVALUATION.scene_seed`, and `EVALUATION.scene_manifest_dir` sets its root. A new export reuses previously screened scenes and replaces the file with the selected suites, tasks, and episode count.

Pass the exported file to evaluation:

```bash
python experiments/robotwin/run_robotwin_manager.py ckpt="$CHECKPOINT" \
  EVALUATION.scene_manifest_file=evaluate_results/robotwin/scene_manifests/0/scene_manifest.json
```

`MULTIRUN.workers_per_gpu` sets model replicas per GPU, `MULTIRUN.sim_envs_per_gpu` sets simulator processes per GPU, and `MULTIRUN.inference_batch_size` sets the largest model batch. `EVALUATION.replan_steps` controls how many predicted actions are executed before the next policy call.

Each simulator claims up to five episodes from the same suite and task, reuses the planner within the packet, and saves each episode separately. Simulators can send requests to any ready policy worker. `MULTIRUN.sim_cpu_threads` defaults to one CPU thread per simulator. Set it to `null` to inherit the runtime settings. Use `EVALUATION.timing_enabled=true` to log scene setup time and planner reuse.
