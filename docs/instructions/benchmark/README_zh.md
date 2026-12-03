# Benchmark 文档索引

[English](README.md) | [文档总索引](../../README_zh.md) | [返回项目 README](../../../README_zh.md)

本分区说明仿真环境准备、checkpoint 评测、动态推理 batch、结果输出和断点续评。训练数据准备统一放在[数据文档](../data/README_zh.md)中。

不同 Backbone 的已发布指标统一汇总在 [Benchmark 结果](../../results/result_zh.md)中（[English](../../results/result.md)）。

| Benchmark | 评测范围 | 文档 |
| --- | --- | --- |
| VLABench | 官方固定 track 1/2/3/4/6 | [准备与评测](vlabench_zh.md) |
| LIBERO | 标准四 suite 评测 | [准备与评测](libero_zh.md) |
| LIBERO-Pro | 官方已发布的四类泛化测评 | [准备与评测](libero_pro_zh.md) |
| LIBERO-Plus | 使用 LIBERO checkpoint 的鲁棒性评测 | [准备与评测](libero_plus_zh.md) |
| RoboTwin | Clean 与 randomized 评测 | [准备与评测](robotwin_zh.md) |
| RoboDojo | 官方 42-task 仿真评测 | [准备与评测](robodojo_zh.md) |
| RoboCasa365 | 官方 50-task Human300 评测 | [准备与评测](robocasa_zh.md) |

每个 benchmark 目录都包含 manager、worker、基准工具和 `result_utils.py`。各自需要的模型服务和独立仿真入口放在对应目录下。LIBERO 系列共用的仿真和 rollout 放在 `experiments/libero/`。

## 并发配置

七套 manager 都用 `MULTIRUN.workers_per_gpu` 设置每张 GPU 的模型副本数，用 `MULTIRUN.sim_envs_per_gpu` 设置每张 GPU 的仿真环境数。两项独立，仿真环境从共享队列动态领取工作项，可共用模型推理服务。RoboDojo 每张仿真卡运行一个 Isaac Sim 工作项，`sim_envs_per_gpu` 控制其中的向量环境数，默认值为 10。

## 重新汇总已有结果

续评和重新汇总使用当前 manager 生成的结果。从旧测评流程切换时，请使用新的输出目录。在项目根目录运行以下命令即可重新生成 JSON 和 CSV 报表。

- LIBERO、LIBERO-Plus、LIBERO-Pro 使用 `python -m experiments.<benchmark>.result_utils --output_dir <目录>`，其中 `<benchmark>` 为 `libero`、`libero_plus` 或 `libero_pro`。
- RoboCasa365 使用 `python -m experiments.robocasa.result_utils <目录>`，并可追加 `--split` 或 `--expected-episodes`。

## 推理 Tensor 类型与维度约定

`infer_action`、`infer_joint`、`infer` 接收一张已归一化的浮点 RGB 图像 `[3,H,W]` 或 `[1,3,H,W]`。单样本入口只进行一次维度转换，返回 CPU float32 动作 `[A,Da]`，解码视频为 `list[PIL.Image]`。缓存文本可使用 `[L,Dc]`/`[L]`，也可带大小为 1 的 batch 维。

`infer_action_batch`、`infer_joint_batch` 要求 image `[B,3,H,W]`、context `[B,L,Dc]`、bool context_mask `[B,L]`；启用状态时，proprio 为 `[B,Ds]`。在线 prompt 必须是包含 B 个字符串的序列。Hidden、Unified 还接收显式状态序列 `[B,S,Ds]`，维持原有推理时使用首个状态的行为。B=1 也必须带 batch 维，不再将二维状态隐式猜成状态历史。

批量动作固定为 CPU float32 `[B,A,Da]`，解码视频固定为 `list[list[PIL.Image]]`，B=1 时同样如此。支持 `decode_video` 的接口在关闭视频解码时省略 video 字段。单请求队列保存 `[3,H,W]` 图像和 `[Ds]` 状态，统一堆叠后交给模型，再按固定输出格式拆分。Wan 和 Cosmos 的视频 VAE 编解码接收五维批量 Tensor。FLUX.2 的图像 VAE 接收四维批量 Tensor。策略会将选中的首末帧展开到图像 batch，编码后恢复时间维。

Wan head 内部时间 embedding 固定为 `[B,Q,D]`，共享时间条件使用 `Q=1`；Cosmos 时间特征接收入口规范化后的 `[B,T]`。视频 VAE 的 scale 为两个逐通道 `[z_dim]` Tensor；self-attention 只准备一次 RoPE，供 Q/K 共用。`ContinuousFlowMatchScheduler.training_weight` 保持输入 timestep 的形状，B=1 的批量输入也返回 `[1]`。
