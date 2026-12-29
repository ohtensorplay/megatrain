<div align="center">
  <img src="brand/assets/github-banner-1280x320.png" alt="megaTrain — Training in motion. TrainRuntime for TensorPlay Mega" width="1000">

  <p><strong><a href="https://www.tensorplay.cn/zh-CN/">TensorPlay Mega</a> 生态的通用训练运行时（<code>TrainRuntime</code>）。</strong><br><sub>轻装上阵，直抵前沿。</sub></p>

  <p>
    <a href="https://www.tensorplay.cn/zh-CN/projects/megatrain">官网</a> ·
    <a href="https://www.tensorplay.cn/docs/">文档</a> ·
    <a href="https://mega.tensorplay.cn/">MegaHub</a> ·
    <a href="#边界与生态分层">边界</a> ·
    <a href="#安装">安装</a> ·
    <a href="#组合式并行计划-parallelplan">并行计划</a> ·
    <a href="#视觉模型训练-cnnswinvit">视觉训练</a> ·
    <a href="#参与开发">参与开发</a> ·
    <a href="./CONTRIBUTING.md">贡献指南</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/python-%E2%89%A53.12-23347A?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
    <a href="https://www.tensorplay.cn/zh-CN/"><img src="https://img.shields.io/badge/ecosystem-TensorPlay%20Mega-23347A?style=flat-square" alt="TensorPlay Mega"></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-23347A?style=flat-square" alt="License: Apache-2.0"></a>
  </p>
</div>

---

**megaTrain** 是 **TensorPlay Mega 生态**的 Layer 1 训练运行时（`TrainRuntime`）：把“怎么训练”（单一规范执行器 `StepExecutor`、组合式 `ParallelPlan`、1F1B 流水线、AMP/GradScaler、梯度裁剪、EMA、核心 DCP + HF `safetensors` 检查点）与“训练什么模型和目标”（LLM / MoE / VLM / CNN / Swin / ViT / 具身 VLA / CUA / 物理神经算子 / 对齐 / RL）彻底解耦。

- `megaTrain` 依赖 Layer 0 [TensorPlay](https://github.com/bluemoon-o2/TensorPlay)、Plane 0.5 [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) 与 Layer 2 [megaModel](https://github.com/ohtensorplay/megamodel)（`mega_spec` / `mega_models`），与推理网关和 RL 控制面保持零循环依赖。
- [megaRL](https://github.com/ohtensorplay/megarl) 直接复用 `megaTrain` 的规范 `StepExecutor`、对齐损失（DPO/ORPO/SimPO/KTO/APO）与变长微批打包，不再维护重复的训练循环。
- 前向、反向、优化器、分布式检查点与校验和均为完整生产实现。

## 边界与生态分层

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/megatrain-arch-zh-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/megatrain-arch-zh-light.png">
    <img src="./docs/images/architecture/megatrain-arch-zh-light.png" alt="megaTrain 通用训练运行时架构" width="100%">
  </picture>
</p>

| 层级 | 仓库 | 职责 |
| --- | --- | --- |
| **Layer 0** | [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | 张量运行时、`tensorplay.ops.mega`（13 个规范算子）、`tp.accelerator.Graph()`、Stax 编译器、`DeviceMesh`/`DTensor`/FSDP2/DCP、`tensorplay.vision`（Hub v2 TOML）、`tensorplay.serve.GraphRuntime` |
| **Plane 0.5** | [megaControlPlane](https://github.com/ohtensorplay/megacontrolplane) + [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) | 共享 Rust 控制面网关/路由/Radix 缓存 + 跨语言指标、日志与 `tp_observability.search` 证据锁 |
| **Layer 1 (`TrainRuntime`)** | **megaTrain（本仓库）** | 规范 `StepExecutor`、组合式 `ParallelPlan`（DDP/FSDP2/HSDP/TP/CP/PP-1F1B/EP/Domain/ZeRO-1）、核心 DCP + HF `safetensors` 检查点、LLM/VLM/CNN/Swin/ViT/LoRA/对齐训练 |
| **Layer 1 (`TokenRuntime` / `OrchestrationRuntime`)** | [MegaInfer](https://github.com/ohtensorplay/megainfer) · [megaRL](https://github.com/ohtensorplay/megarl) | 连续批处理有状态 KV 推理运行时；异步 RL 编排运行时（复用 `megaTrain.StepExecutor`） |
| **Layer 2** | [megaModel](https://github.com/ohtensorplay/megamodel) | 纯标准库配置契约 `mega_spec` + 通用模块化 `mega_models`（LLM/Vision/Diffusion/Embodied/Physics/CUA） |
| **Layer 3** | [megaRecipe](https://github.com/ohtensorplay/megarecipe) | 领域工作流与论文配方（Diffusion、Embodied、Physics、CUA、dLLM、RL 环境） |

## 安装

```bash
python -m pip install -e ".[test]" --extra-index-url https://download.tensorplay.cn/simple
```

## 预训练 / SFT 与规范 `StepExecutor`

`BaseTrainer` 内部由唯一的规范执行器 [`StepExecutor`](src/megatrain/executor.py) 驱动所有训练步（AMP autocast、微批 `no_sync` 梯度累积、`GradScaler`、全局梯度裁剪、`optimizer.step()`、LR scheduler、EMA 与可插拔 `loss_fn`），同时供 `megaTrain` 与 `megaRL` 直接调用：

```python
from megatrain import BaseTrainer, ParallelPlan, TrainerConfig, TrainSample

samples = [
    TrainSample(token_ids=[...], loss_mask=[0, 0, 1, 1, ...]),  # 1 = 目标 token
]
trainer = BaseTrainer(
    model,
    TrainerConfig(
        device="cuda",
        learning_rate=1e-5,
        gradient_accumulation_steps=4,
        max_grad_norm=1.0,
        amp=True,
        amp_dtype="bfloat16",
        parallel_plan=ParallelPlan(dp_mode="fsdp-blocks"),
        seed=42,
        checkpoint_dir="ckpt",
    ),
    scheduler=warmup_cosine_scheduler,
)
for metrics in trainer.fit(
    samples, max_tokens=8192, alignment=16, epochs=3, checkpoint_every=100
):
    log(metrics)
```

`TrainSample.loss_mask` 标记**目标 token**（prompt/padding 为 0）。长文档按 `max_tokens` 与 `alignment`（CP/TP 可用 `2 * CP * TP`）切窗并按 token 预算打包，生成 `cu_seqlens` 供 varlen attention 使用。

## 组合式并行计划（`ParallelPlan`）

`megaTrain` 使用正交、声明式的 [`ParallelPlan`](src/megatrain/parallel.py) 在单一 N 维 `DeviceMesh` 上自由组合各并行轴（替代旧版硬编码并行字符串枚举），`BaseTrainer` 在构造优化器前完成布局转换：

| 轴 / 参数 | 语义 |
| --- | --- |
| `dp` / `dp_mode` | 数据并行轴与归约模式：`none`、`ddp`、`fsdp`、`fsdp-blocks`（逐块 `fully_shard` 重叠通信与计算）、`hsdp`（二维 `(replicate, shard)`） |
| `tp` / `tp_plan` / `sequence_parallel` | 张量并行与可选序列并行；`tp_plan` 描述模块名称模式到 `"vocab"` / `("qkv", num_heads)` / `"column"` / `"row"` 的映射 |
| `cp` | 上下文并行：每个 Rank 仅前向局部序列块，注意力调用 `tensorplay.nn.parallel.context_parallel_attention` |
| `pp` / `pp_schedule` / `pp_split_spec` / `pp_devices` | 流水线并行：直接对接 [`PipelineRunner`](src/megatrain/pipeline.py) 与 `StagePlacement`，支持 `1f1b` 与 `gpipe` 调度 |
| `ep` | 专家并行：配合 [`megatrain/moe.py`](src/megatrain/moe.py) 按 `num_experts / ep` 切分专家，自动排除 rank-local 专家参数出非专家归约组 |
| `domain` | 空间/几何域并行（用于高维物理场与空间张量并行） |
| `zero_optimizer` | 在 DP 轴启用 ZeRO-1 优化器状态分片（与无 DP 轴的纯 EP 互斥） |
| `sparse_grad_embeddings` | 大词表 `nn.Embedding` 行级稀疏梯度归约 |

所有轴均可正交组合（如 `DP × CP × TP`、`FSDP × TP`、`DP × EP`、`PP × DP × TP`、`CP × TP × EP`）：

```python
from megatrain import BaseTrainer, ParallelPlan, TrainerConfig

plan = ParallelPlan(
    dp_mode="fsdp-blocks",
    tp=2,
    cp=2,
    pp=2,
    pp_schedule="1f1b",
    sequence_parallel=True,
    tp_plan={
        "tok": "vocab",
        "blocks.*.qkv": ("qkv", 8),
        "blocks.*.proj": "row",
        "blocks.*.fc1": "column",
        "blocks.*.fc2": "row",
    },
)
trainer = BaseTrainer(model, TrainerConfig(device="cuda", parallel_plan=plan))
```

词表分片输出头（`tp.nn.parallel.VocabParallelHead`）属于模型布局，配合 `sft_loss_vocab_parallel` 使用：

```python
from megatrain import BaseTrainer, ParallelPlan, TrainerConfig, sft_loss_vocab_parallel

trainer = BaseTrainer(
    model,  # model.head = tp.nn.parallel.VocabParallelHead(hidden, vocab)
    TrainerConfig(
        device="cuda",
        parallel_plan=ParallelPlan(dp_mode="ddp", sparse_grad_embeddings=True),
    ),
)
trainer.train_step(batch, loss_fn=sft_loss_vocab_parallel, loss_kwargs={"head": model.head})
```

## 视觉模型训练（CNN / Swin / ViT）

[`megatrain.vision`](src/megatrain/vision.py) 将 `tensorplay.vision.models`（ResNet、ConvNeXt、Swin v1/v2、ViT、MobileNet、EfficientNet 等）作为一等公民接入 `BaseTrainer.for_vision(...)`，复用同一套 `StepExecutor`、`ParallelPlan`、AMP、EMA 与 DCP 检查点，无需任何样板胶水代码：

```python
from megatrain import BaseTrainer, TrainerConfig, VisionBatch, build_vision_model

model = build_vision_model("swin_t", num_classes=1000)
trainer = BaseTrainer.for_vision(
    model,
    TrainerConfig(device="cuda", learning_rate=3e-4, amp=True, amp_dtype="bfloat16"),
    label_smoothing=0.1,
)
metrics = trainer.train_step(VisionBatch(images=pixel_values, targets=labels))
```

也支持直接传入 `(images, targets)` 元组或 `{"images": ..., "targets": ...}` / `{"pixel_values": ..., "labels": ...}` 字典，由 `VisionBatchAdapter` 自动完成切片与设备搬运。

## 自定义目标、融合 CE 与偏好对齐

- **标准 SFT / 蒸馏目标**：`loss_fn(logits, tensor_batch, **kwargs) -> (loss, diagnostics)`，`sft_loss` 支持 next-token CE 与可选冻结 teacher 的 KL 蒸馏（`k1` / `k2` / `k3` / `low_var_kl`）。
- **融合输出头 CE**：`sft_loss_with_head(hidden, batch, head_weight=...)` 将词表投影折入交叉熵计算，避免物化完整 `[tokens, vocab]` 中间梯度缓冲，显著降低单步显存峰值。
- **偏好对齐（`megatrain.alignment`）**：内置 DPO、cDPO、IPO、ORPO、SimPO、KTO 与 APO 损失及偏好批处理；`megaRL` 的 DPO 更新直接复用此实现。
- **Qwen4 MoE / PLE / MTP**：[`models/qwen4.py`](src/megatrain/models/qwen4.py) 与 [`models/mtp.py`](src/megatrain/models/mtp.py) 支持 3:1 GatedDeltaNet + 稀疏注意力、4 流超连接、CPU 卸载分片 PLE 大表（`ple_cpu_offload=True`）及多 Token 预测头（`MultiTokenPredictionHead` + `mtp_sft_loss`）。
- **LoRA / DoRA / QLoRA**：[`megatrain/lora/`](src/megatrain/lora/) 提供 NF4 量化基座（基于 Layer 0 `tensorplay.ops.mega.dequantize_nf4`）、LoRA/DoRA 变体与权重合并。

## 分布式检查点（DCP）与 HF `safetensors` 双向 I/O

[`megatrain.checkpoint`](src/megatrain/checkpoint.py) 全面采用核心 `tensorplay.distributed.checkpoint`（DCP）存储分布式训练状态，同时提供标准双向 Hugging Face `safetensors` 导出与加载：

```python
# 原子发布 DCP 检查点（含 SHA-256 manifest、优化器、scheduler、RNG 与额外元数据）
trainer.save_checkpoint("ckpt/step-100", extra={"epoch": 1})
state = trainer.load_checkpoint("ckpt/LATEST")

# 双向 Hugging Face safetensors 导出 / 加载
from megatrain.checkpoint import export_hf_safetensors, load_hf_safetensors
export_hf_safetensors(model, "export/model.safetensors")
load_hf_safetensors(model, "export/model.safetensors")
```

检查点支持原子发布、`LATEST` 指针、按 mtime 裁剪，以及 `checkpoint_artifacts` / `load_checkpoint_artifacts` 扩展钩子（供 `megaRL` 将 critic 等附加模块纳入同一 SHA-256 manifest 校验）。

## 领域模型接入（Layer 2 `megaModel`）

多模态 VLM、具身 VLA / 世界模型、CUA 2.0、扩散与物理神经算子的模型结构和纯标准库配置契约统一来自 Layer 2 [`megaModel`](https://github.com/ohtensorplay/megamodel)（`mega_spec` + `mega_models`），零推理运行时或第三方仿真器依赖：

- **具身智能训练**（[`devdocs/embodied-training.md`](devdocs/embodied-training.md)）：`megatrain.models.generic_vla` 复用 `mega_models.embodied`（`UniversalVLAModel`、`UniversalWorldModel`、`ActionConditionedJEPA`、`AsymmetricActorCritic`），配合 `megatrain.embodied_data` 的多形态打包、RTC 延迟增强与 `EmbodimentNormStats` manifest 摘要锁。
- **CUA 2.0 多模态 SFT**（[`devdocs/cua-training.md`](devdocs/cua-training.md)）：`megatrain.models.generic_cua` 与 `megatrain.cua_data` 复用 `mega_spec.cua` 与 `GenericMultimodalLMForTraining`，提供严格零梯度的视觉/观测掩码、滑动视觉窗口、坐标精度加权与 `CoordinateSpaceSpec` SHA-256 摘要锁。
- **物理神经算子 / 扩散 / 多模态**：`models/generic_physics.py`、`models/generic_diffusion.py`、`models/generic_multimodal.py` 均直接组合 `mega_models` 对应模块。

## 离线可搜索调优与证据锁（`megatrain.search`）

`megatrain.search` 委托 Plane 0.5 `tp_observability.search`（[`tensorplay-observability`](https://github.com/ohtensorplay/tensorplay-observability)），将训练配方离线搜索与生产确定性加载彻底解耦：

- `TrainingRecipeSpace`：声明 `TrainerConfig` 可搜索旋钮并校验合法约束；
- `TrainingBlackBoxVerifier`：从同一初始权重快照与固定种子运行真实 `BaseTrainer.train_step()`，执行有限值、数值稳定、峰值显存上限与静默 GPU 门禁校验；
- `TrainingSearchSession`：复用 `tp_observability.search.EvidenceSearch` 将候选写入防篡改 `trials.jsonl`，输出 token 预算化 `agent_feedback()` 摘要，并通过 `seal_lock()` 封存胜者到 `evidence.lock.json`；
- `load_locked_trainer_config`：生产训练启动时校验 `evidence.lock.json` 的 SHA-256 摘要及硬件/模型/负载指纹，零在线搜索确定性加载配置；
- CLI：`python -m megatrain.search {inspect-space, summarize-ledger, verify-lock}`。

## 生产能力总览

| 能力 | 位置 |
| --- | --- |
| 规范单步执行器（AMP、GradScaler、microbatch `no_sync`、裁剪、EMA） | `src/megatrain/executor.py`, `trainer.py` |
| 组合式 N-D `ParallelPlan`（DDP/FSDP2/HSDP/TP/CP/PP/EP/Domain/ZeRO-1） | `src/megatrain/parallel.py`, `pipeline.py`, `moe.py` |
| 核心 DCP 分布式检查点 + 双向 HF `safetensors` I/O + SHA-256 manifest | `src/megatrain/checkpoint.py` |
| 一等 CNN / Swin / ViT 视觉训练（`BaseTrainer.for_vision`） | `src/megatrain/vision.py` |
| 偏好对齐（DPO/cDPO/IPO/ORPO/SimPO/KTO/APO）与融合 CE / KL | `src/megatrain/alignment.py`, `losses.py`, `kl.py` |
| AdamW / StatelessAdam、LoRA / DoRA / QLoRA | `src/megatrain/stateless_adam.py`, `lora/` |
| token-budget 打包、长文档切窗、varlen `cu_seqlens` | `src/megatrain/batch.py` |
| 离线配方搜索与 `evidence.lock.json` 确定性加载（委托 `tp_observability.search`） | `src/megatrain/search.py` |

## 测试与开发

```bash
make check        # lint + 格式检查 + license header + 单元测试（无卡时自动跳过 GPU 项）
make hooks        # 安装 pre-commit 与 commit-msg 钩子
make bench-guard  # 检查当前 GPU 是否安静到可计时
```

性能基准方法与实测记录见 [`devdocs/performance.md`](devdocs/performance.md)；与 `megaRL` 的集成约定见 [`devdocs/megarl-integration.md`](devdocs/megarl-integration.md)；仓库协作与 DCO 签名规则（`git commit -s`）见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

## 生态链接

- [TensorPlay 官网](https://www.tensorplay.cn/zh-CN/) · [megaTrain 项目页](https://www.tensorplay.cn/zh-CN/projects/megatrain) · [文档](https://www.tensorplay.cn/docs/) · [MegaHub](https://mega.tensorplay.cn/)
- [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) · [megaControlPlane](https://github.com/ohtensorplay/megacontrolplane) · [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) · [MegaInfer](https://github.com/ohtensorplay/megainfer) · [megaRL](https://github.com/ohtensorplay/megarl) · [megaModel](https://github.com/ohtensorplay/megamodel) · [megaRecipe](https://github.com/ohtensorplay/megarecipe)
