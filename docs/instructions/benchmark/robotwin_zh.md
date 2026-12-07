# RoboTwin 测评

[English](robotwin.md) | [测评索引](README.md) | [数据与训练](../data/robotwin_zh.md)

默认使用 `third_party/RoboTwin` 和当前 Python 解释器。可通过 `EVALUATION.robotwin_root` 和 `EVALUATION.sim_python` 指定其他本地运行时。

默认直接使用仓库内的 `experiments/robotwin/scene_manifest.json`。清单已包含两套场景的种子和指令，两套都使用 `unseen` 指令。

将 `CHECKPOINT` 设为权重文件，再启动测评。统计文件默认从 checkpoint 的上级目录查找，也可通过 `EVALUATION.dataset_stats_path` 指定。

```bash
python experiments/robotwin/run_robotwin_manager.py ckpt="$CHECKPOINT"
```

默认覆盖 `demo_clean` 和 `demo_randomized`，每套 50 个任务，每任务 100 个 episode。正式测评直接使用清单中的种子和指令，每个 episode 独立调度并按原生步数上限评分。用同一个 `EVALUATION.output_dir` 续跑会跳过已完成的 episode。首次使用准备好的场景时请使用新的输出目录。

小规模验证时，可追加 `EVALUATION.task_name=adjust_bottle EVALUATION.eval_num_episodes=2 MULTIRUN.num_gpus=1`。只测一套时追加 `'MULTIRUN.task_configs=[demo_clean]'` 或 `'MULTIRUN.task_configs=[demo_randomized]'`。

如需更换测评场景，先用本地运行时筛选并导出清单：

```bash
python experiments/robotwin/run_robotwin_manager.py MULTIRUN.create_only=true
```

默认导出到 `evaluate_results/robotwin/scene_manifests/0/scene_manifest.json`。目录中的 `0` 对应 `EVALUATION.scene_seed`，根目录可以用 `EVALUATION.scene_manifest_dir` 修改。清单只包含所选套件、任务和 episode；重复运行会复用已筛选的场景，并更新同一路径下的导出文件。

正式测评时用 `EVALUATION.scene_manifest_file` 指向导出的文件。例如：

```bash
python experiments/robotwin/run_robotwin_manager.py ckpt="$CHECKPOINT" \
  EVALUATION.scene_manifest_file=evaluate_results/robotwin/scene_manifests/0/scene_manifest.json
```

`MULTIRUN.workers_per_gpu` 控制每张卡上的模型副本数，`MULTIRUN.sim_envs_per_gpu` 控制每张卡上的仿真进程数，`MULTIRUN.inference_batch_size` 设置模型最大 batch。`EVALUATION.replan_steps` 控制每次推理后连续执行的动作数。

仿真按同一套件和任务每包领取最多 5 个 episode，包内复用规划器并逐 episode 保存。仿真请求可以交给任意已就绪的模型 worker。`MULTIRUN.sim_cpu_threads` 默认把每个仿真进程的 CPU 线程限制为 1，设为 `null` 可沿用运行环境设置。打开 `EVALUATION.timing_enabled=true` 后，native 日志会记录场景初始化耗时和规划器复用情况。
