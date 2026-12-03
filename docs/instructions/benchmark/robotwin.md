# RoboTwin evaluation

[中文](robotwin_zh.md) | [Benchmark index](README.md) | [Data and training](../data/robotwin.md)

Prepare the pinned RoboTwin simulator and its v3 input archive. EasyWAM verifies the simulator revision and archive before evaluation.

```bash
roboscope build robotwin "$PWD/third_party/roboscope-runtime/robotwin"
```

Run EasyWAM from its own Python environment. Set `CHECKPOINT` to the model weights. Set `EVALUATION.dataset_stats_path` when the training statistics are outside the checkpoint directory tree.

```bash
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_easywam_mot_wan22 ckpt="$CHECKPOINT"
```

Use `EVALUATION.robotwin_runtime` to select a different prepared runtime directory. The default evaluates 50 tasks with 100 episodes each in `demo_clean` and `demo_randomized`, using each task's native action limit. The manifest and each terminal result are saved under `EVALUATION.output_dir`. The same directory resumes unfinished episodes.

For a small run, append `EVALUATION.task_name=adjust_bottle`, `EVALUATION.eval_num_episodes=1`, and `'MULTIRUN.task_configs=[demo_clean]'`. Add `MULTIRUN.create_only=true` to generate the selected episode manifest before loading a model. Each persistent simulator calls the policy at action chunk boundaries. The simulator also skips unused cameras and preserves the native observation cadence for randomized lighting and other simulator readers.

`MULTIRUN.workers_per_gpu` sets model replicas per GPU, `MULTIRUN.sim_envs_per_gpu` sets simulator processes per GPU, and `MULTIRUN.inference_batch_size` sets the largest model batch. `EVALUATION.replan_steps` controls how many predicted actions are executed before the next policy call.
