# RoboCasa365 测评

[English](robocasa.md) | [测评索引](README.md) | [数据与训练](../data/robocasa_zh.md)

先准备带 EGL 清理和固定场景采样补丁的 RoboCasa v1.0.1 仿真环境。EasyWAM 用独立解释器启动仿真。

```bash
roboscope build robocasa365 "$PWD/third_party/roboscope-runtime/robocasa365"
```

```bash
python experiments/robocasa/run_robocasa_manager.py \
  task=robocasa_easywam_mot_wan22 ckpt="$CHECKPOINT"
```

可用 `EVALUATION.robocasa_runtime` 指定另一个已构建的运行时，用 `EVALUATION.dataset_stats_path` 指定训练统计文件。

默认在 `pretrain` 场景评测 50 个任务，每任务 50 个 episode。任务分为 18 个 atomic seen、16 个 composite seen 和 16 个 composite unseen。每个任务使用 v1.0.1 的步数上限。五个环境各自延续原生 reset 序列，每执行八步同步检查一次。组结束条件使用最近两步中的第一步成功标记。每个 episode 只要曾成功就记为成功。

小规模运行可设 `EVALUATION.task_name=CloseBlenderLid`、`EVALUATION.num_trials=5`、`MULTIRUN.num_gpus=1`、`MULTIRUN.workers_per_gpu=1` 和 `MULTIRUN.sim_envs_per_gpu=5`。`num_trials` 和 `sim_envs_per_gpu` 按五个环境一组设置。`MULTIRUN.create_only=true` 只生成清单。默认关闭视频。

每个 episode 的终态写入 `episodes/`，并生成任务和任务集汇总。重用同一个输出目录时，未完成任务从第一组重放，以恢复五个环境的场景序列。
