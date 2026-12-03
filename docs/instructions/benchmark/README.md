# Benchmark Guides

[中文](README_zh.md) | [Documentation index](../../README.md) | [Back to project README](../../../README.md)

This section covers simulator preparation, checkpoint evaluation, dynamic inference batching, result output, and resume behavior. Training-data preparation is kept in the [data guides](../data/README.md).

Published metrics across backbones are collected in the [benchmark results](../../results/result.md) ([中文](../../results/result_zh.md)).

| Benchmark | Evaluation scope | Guide |
| --- | --- | --- |
| VLABench | Fixed official tracks 1/2/3/4/6 | [Setup and evaluation](vlabench.md) |
| LIBERO | Standard four-suite evaluation | [Setup and evaluation](libero.md) |
| LIBERO-Pro | Four published generalization dimensions | [Setup and evaluation](libero_pro.md) |
| LIBERO-Plus | Robustness evaluation with LIBERO checkpoints | [Setup and evaluation](libero_plus.md) |
| RoboTwin | Clean and randomized evaluation | [Setup and evaluation](robotwin.md) |
| RoboDojo | Official 42-task simulation evaluation | [Setup and evaluation](robodojo.md) |
| RoboCasa365 | Official 50-task Human300 evaluation | [Setup and evaluation](robocasa.md) |

Each benchmark has a manager, a worker, benchmark-specific helpers, and `result_utils.py`. Model servers and standalone simulator entrypoints live beside the benchmark that uses them. The shared LIBERO simulator and rollout live under `experiments/libero/`.

## Evaluation concurrency

All seven managers use `MULTIRUN.workers_per_gpu` for model replicas per GPU and `MULTIRUN.sim_envs_per_gpu` for simulator environments per GPU. The two limits are independent. Simulators share policy servers and save one terminal result per episode. RoboDojo runs one Isaac Sim work item per simulator GPU. Its `sim_envs_per_gpu` sets the number of vector environments in that process and defaults to 10.

## Regenerate reports from existing results

Use results produced by the current managers for resuming and regenerating reports. Start a new output directory when switching from an older evaluation workflow. Run these commands from the project root to regenerate the JSON and CSV reports.

- LIBERO, LIBERO-Plus, and LIBERO-Pro use `python -m experiments.<benchmark>.result_utils --output_dir <directory>`. Replace `<benchmark>` with `libero`, `libero_plus`, or `libero_pro`.
- RoboCasa365 uses `python -m experiments.robocasa.result_utils <directory>`, with optional `--split` and `--expected-episodes`.

## Inference tensor contracts

`infer_action`, `infer_joint`, and `infer` accept one normalized floating-point RGB image `[3,H,W]` or `[1,3,H,W]`. These single-sample entrypoints normalize input dimensions once and return CPU float32 actions `[A,Da]`; decoded video is `list[PIL.Image]`. Cached text may be `[L,Dc]`/`[L]` or include a batch dimension of size one.

`infer_action_batch` and `infer_joint_batch` require image `[B,3,H,W]`, context `[B,L,Dc]`, bool context_mask `[B,L]`, and proprio `[B,Ds]` when enabled. Online prompts must be a sequence of `B` strings. Hidden and Unified also accept explicit state sequences `[B,S,Ds]` and retain their existing use of the first state for inference. Batch size one still requires the batch dimension; a two-dimensional state sequence is not inferred from `B=1`.

Batch actions are CPU float32 `[B,A,Da]`; decoded videos are `list[list[PIL.Image]]`, including when `B=1`. For APIs supporting `decode_video=false`, disabling video decoding omits the video key. Single-request queues store images `[3,H,W]` and states `[Ds]`, stack them for the model, then split the fixed batch result. Wan and Cosmos video VAEs accept five-dimensional batch tensors for encoding and decoding. FLUX.2 uses an image VAE with four-dimensional batch tensors. The policy flattens the selected first and last frames into the image batch and restores the time axis after encoding.

Internal Wan head time embeddings use `[B,Q,D]`, with `Q=1` for a shared time condition. Cosmos time features receive `[B,T]` after entrypoint normalization. Video VAE scale parameters are two per-channel tensors `[z_dim]`; self-attention prepares RoPE factors once for both Q and K. `ContinuousFlowMatchScheduler.training_weight` preserves the input timestep shape, including `[1]` for a batch of size one.
