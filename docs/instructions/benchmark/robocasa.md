# RoboCasa365 evaluation

[中文](robocasa_zh.md) | [Benchmark index](README.md) | [Data and training](../data/robocasa.md)

Prepare the RoboCasa v1.0.1 simulator with the EGL cleanup and deterministic scenario-sampling patches. EasyWAM launches the simulator with its own Python interpreter.

```bash
roboscope build robocasa365 "$PWD/third_party/roboscope-runtime/robocasa365"
```

```bash
python experiments/robocasa/run_robocasa_manager.py \
  task=robocasa_easywam_mot_wan22 ckpt="$CHECKPOINT"
```

Set `EVALUATION.robocasa_runtime` to use another prepared runtime and `EVALUATION.dataset_stats_path` to use a specific training statistics file.

The default evaluates 50 episodes per task in the `pretrain` scene split, across the 18 atomic seen, 16 composite seen and 16 composite unseen tasks. Each task uses the v1.0.1 horizon. Five simulator slots retain their individual native reset streams. At each eight-action boundary, the worker applies the native group stop condition using the oldest of the two most recent success flags. Each episode is scored by whether it ever succeeded.

For a reduced run, set `EVALUATION.task_name=CloseBlenderLid`, `EVALUATION.num_trials=5`, `MULTIRUN.num_gpus=1`, `MULTIRUN.workers_per_gpu=1` and `MULTIRUN.sim_envs_per_gpu=5`. `num_trials` and `sim_envs_per_gpu` are multiples of five. `MULTIRUN.create_only=true` writes the episode manifest without loading simulator or model. Videos are disabled by default.

The manager writes one terminal record per episode in `episodes/`, with task and task-set summaries. Reusing the same output directory replays interrupted tasks from their first group to recover the same five scenario streams.
