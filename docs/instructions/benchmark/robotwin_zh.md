# RoboTwin 测评

[English](robotwin.md) | [测评索引](README.md) | [数据与训练](../data/robotwin_zh.md)

先准备固定版本的 RoboTwin 仿真环境和 v3 输入归档。EasyWAM 启动测评前会校验仿真源码提交和归档。

```bash
roboscope build robotwin "$PWD/third_party/roboscope-runtime/robotwin"
```

在 EasyWAM 的 Python 环境中运行。将 `CHECKPOINT` 设为权重文件。如果训练统计文件不在 checkpoint 的上级目录中，指定 `EVALUATION.dataset_stats_path`。

```bash
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_easywam_mot_wan22 ckpt="$CHECKPOINT"
```

可用 `EVALUATION.robotwin_runtime` 指定已构建的运行时目录。默认评测 `demo_clean` 和 `demo_randomized`，每组 50 个任务，每任务 100 个 episode。步数上限由原生任务文件给出。清单和逐 episode 终态保存在 `EVALUATION.output_dir`。重用该目录可从未完成的 episode 继续。

小规模验证可追加 `EVALUATION.task_name=adjust_bottle`、`EVALUATION.eval_num_episodes=1` 和 `'MULTIRUN.task_configs=[demo_clean]'`。加上 `MULTIRUN.create_only=true` 可先生成清单。常驻仿真进程在动作块用完后请求模型。仿真侧会跳过未使用的相机，并保留随机光照等仿真逻辑需要的观测频率。

`MULTIRUN.workers_per_gpu` 控制每张卡上的模型副本数，`MULTIRUN.sim_envs_per_gpu` 控制每张卡上的仿真进程数，`MULTIRUN.inference_batch_size` 设置模型最大 batch。`EVALUATION.replan_steps` 控制每次推理后连续执行的动作数。
