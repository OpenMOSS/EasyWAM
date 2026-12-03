# RoboDojo 评测指南

[English](robodojo.md) | [Benchmark 索引](README_zh.md) | [数据与训练指南](../data/robodojo_zh.md) | [返回项目 README](../../../README_zh.md)

RoboDojo 使用 固定的评测布局。标准和随机变体分别汇总，每任务包含 25 或 50 个 episode。

## 安装

克隆官方仓库和子模块，并按[官方安装说明](https://github.com/RoboDojo-Benchmark/RoboDojo)准备 Isaac Sim 环境与资源：

```bash
git clone --recurse-submodules https://github.com/RoboDojo-Benchmark/RoboDojo.git third_party/RoboDojo
git -C third_party/RoboDojo checkout 08b7ee46034c3d0c8a389b2b7bfc138f4d55ee4d
git -C third_party/RoboDojo submodule update --init --recursive
(cd third_party/RoboDojo && bash scripts/install.sh)
(cd third_party/RoboDojo && bash scripts/init_assets.sh)
(cd third_party/RoboDojo && bash scripts/robodojo.sh doctor)
```

在 EasyWAM Python 环境启动 manager。仿真客户端默认使用单独的 `RoboDojo` conda 环境。仿真直接从 EasyWAM 项目目录加载策略适配器。

## 评测

运行完整测评：

```bash
python experiments/robodojo/run_robodojo_manager.py \
  task=robodojo_easywam_mot_wan22 \
  ckpt=<path/to/checkpoint.pt> \
  EVALUATION.dataset_stats_path=./data/robodojo-lerobot-v3.0/dataset_stats.json
```

只生成所选任务与种子清单、不加载 checkpoint 或启动 Isaac Sim，可设置 `MULTIRUN.create_only=true`。manager 默认将全部所选任务写入输出目录的 `tasks.jsonl`，也可用 `MULTIRUN.task_file=<path>` 指定路径；正式运行时会根据已有结果另生成仅包含待评任务的 worker 清单。

```bash
python experiments/robodojo/run_robodojo_manager.py \
  EVALUATION.task_name=cover_blocks \
  MULTIRUN.create_only=true
```

默认在 8 张 GPU 上各加载一份模型，并各运行一个 Isaac Sim 进程。每个仿真进程绑定指定的物理 GPU，进程内使用 CUDA 设备 0。`MULTIRUN.sim_envs_per_gpu` 控制每个仿真进程请求的环境数，默认 10。`_random` 任务仍由 RoboDojo 限制上限。XPolicyLab 适配器开启进程内批量环境，同一模型 worker 也会动态合并多个客户端的推理请求。可根据显存调整 `MULTIRUN.inference_batch_size`、`MULTIRUN.inference_batch_wait_ms` 和 `MULTIRUN.sim_envs_per_gpu`。

`EVALUATION.eval_script` 指定仿真评估脚本，可使用相对于仿真仓库根目录的路径或绝对路径。

模型与仿真使用不同 GPU 池：

```bash
python experiments/robodojo/run_robodojo_manager.py \
  task=robodojo_easywam_mot_wan22 ckpt=<path/to/checkpoint.pt> \
  MULTIRUN.policy_num_gpus=2 'MULTIRUN.policy_gpu_ids=[0,1]' \
  MULTIRUN.env_num_gpus=4 'MULTIRUN.env_gpu_ids=[2,3,4,5]'
```

单任务单局连通性检查：

```bash
python experiments/robodojo/run_robodojo_manager.py \
  task=robodojo_easywam_mot_wan22 ckpt=<path/to/checkpoint.pt> \
  EVALUATION.task_name=cover_blocks \
  EVALUATION.eval_num_episodes=1 MULTIRUN.num_gpus=1
```


评测按 `arx_x5` 与 `arx_x5_randomized` 两个 suite 运行，固定使用 seed 1。每个布局独立记录步数、成功和得分。默认关闭视频，`EVALUATION.save_video=true` 可开启。
