<div align="center">
  <img src="brand/assets/github-banner-1280x320.png" alt="megaTrain — Training in motion. A general training core by TensorPlay" width="1000">

  <p><strong><a href="https://www.tensorplay.cn/zh-CN/">TensorPlay Mega</a> 生态的通用训练内核。</strong><br><sub>轻装上阵，直抵前沿。</sub></p>

  <p>
    <a href="https://www.tensorplay.cn/zh-CN/projects/megatrain">官网</a> ·
    <a href="https://www.tensorplay.cn/docs/">文档</a> ·
    <a href="https://mega.tensorplay.cn/">MegaHub</a> ·
    <a href="#边界">边界</a> ·
    <a href="#安装">安装</a> ·
    <a href="#并行策略">并行策略</a> ·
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

**megaTrain** 是 **TensorPlay Mega 生态**的通用训练内核：把“怎么训练”（优化器、FSDP、编译、梯度累积、AMP、梯度裁剪、checkpoint/恢复）从“训练什么目标”（预训练 CE、SFT、蒸馏、RL 策略梯度）中清晰解耦。

- `megaTrain` 只依赖 [TensorPlay](https://github.com/bluemoon-o2/TensorPlay)，不知道 rollout、reward、policy version 的存在。
- [megaRL](https://github.com/ohtensorplay/megarl) 等后训练框架依赖 `megaTrain`，在其上实现 RL 算法与异步控制面。
- 前向、反向、优化器与 checksum 校验均为完整实现；CPU 上的 tiny 模型仅用于确定性单元测试。

## 边界

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/megatrain-arch-zh-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/megatrain-arch-zh-light.png">
    <img src="./docs/images/architecture/megatrain-arch-zh-light.png" alt="megaTrain 通用训练内核架构" width="100%">
  </picture>
</p>

| 层 | 负责 |
| --- | --- |
| **megaTrain**（本仓库） | 优化器、DDP/FSDP/HSDP/TP×DP/ZeRO、compile、AMP、梯度裁剪、microbatch 累积、打包、checkpoint/RNG/恢复、通用 CE/KL 目标 |
| [megaRL](https://github.com/ohtensorplay/megarl) | GRPO/PPO/DAPO/蒸馏/DPO 算法实现、陈旧度、奖励、异步控制器、Rust 控制面与权重织物 |
| [MegaInfer](https://github.com/ohtensorplay/megainfer) | 连续批处理、分页与前缀 KV 缓存、量化推理、服务网关 |
| [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | 张量运行时、算子、autograd、编译器与多硬件设备插件 |

## 安装

```bash
python -m pip install -e ".[test]" --extra-index-url https://download.tensorplay.cn/simple
```

## 预训练 / SFT

```python
from megatrain import BaseTrainer, TrainerConfig, TrainSample, collate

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
        fsdp=True,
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

`TrainSample.loss_mask` 标记**目标 token**：prompt/padding 为 0。长文档按 `max_tokens` 和 `alignment`（CP/TP 训练可用 `2 * CP * TP`）切窗后按 token 预算打包，`cu_seqlens` 供 varlen attention 使用。

## 并行策略

并行是 `TrainerConfig` 的一部分，`BaseTrainer` 在构造优化器之前完成布局转换，因此优化器看到的就是最终参数对象。

| `parallel` | 机制 |
| --- | --- |
| `none` | 单进程，不建进程组。 |
| `independent` | 进程组存在但不做任何归约，用来隔离多 Rank 同机争用。 |
| `ddp` | 副本参数 + 分桶梯度 all-reduce；支持 `ddp_bucket_mb`、`ddp_gradient_as_bucket_view`、`ddp_broadcast_buffers`。 |
| `fsdp` | 整模型 `fully_shard`。 |
| `fsdp-blocks` | 逐 block + root 的 `fully_shard`，让 all-gather / reduce-scatter 与邻块计算重叠。 |
| `hsdp` | 二维 `(replicate, shard)` mesh；`parallel_replicate_size` 控制复制轴。 |
| `tp` | 纯张量并行，`parallel_tp_size` 必须等于 world size。 |
| `tp-dp` | TP 轴 + 剩余 Rank 上的 DDP（TP × DP）。 |
| `cp` | 纯上下文并行，`parallel_cp_size` 必须等于 world size：每个 Rank 持有连续的一段序列，注意力跨组 all-gather K/V。 |
| `cp-dp` | 上下文并行 × 数据并行：CP 在内轴切序列，剩余 Rank 跑不同样例。 |
| `ep` | 纯专家并行：`parallel_ep_size` 必须等于 world size。token 在组内复制，专家按 `num_experts / ep_size` 切给各 Rank；块内做输出 all-reduce、router 权重梯度求和与输入梯度求和。纯 `ep` 不包 DDP：非专家层在相同数据、相同参数下梯度已经完整。 |
| `ep-dp` | 专家并行 × 数据并行：专家沿 EP 轴切分，剩余 Rank 在 DP 轴跑不同样例。专家参数沿 DP 轴复制并正常归约，非专家参数照常 DDP。 |

专家并行的 MoE 块在 `megatrain/moe.py`（模型块属于训练侧，不放进 TensorPlay 的分片变换层）。专家权重是 rank-local 的，必须排除在 DP 归约之外，`expert_sharded_parameter_names` 负责报告这组名字；`zero_optimizer` 与纯 `ep` 互斥，因为 ZeRO-1 会跨持有不同专家的 Rank 切分优化器状态。`ep-dp` 下专家的 DP 副本各自完整，仍可正常使用 ZeRO-1。

模型用名称计划描述 TP 布局：`parallel_tp_plan={...}`，或在模型上暴露 `tp_plan` 属性/方法。`tok` 的 `"vocab"`、注意力投影的 `("qkv", num_heads)`、MLP 的 `"column"`/`"row"` 都由 `tensorplay.nn.parallel` 提供。TP 分片的梯度在 TP 组内已经完整，DP 轴只负责 token 维的普通归约，因此 `tp-dp` 不需要忽略任何参数。

```python
trainer = BaseTrainer(
    model,
    TrainerConfig(
        device="cuda",
        parallel="tp",
        parallel_tp_size=2,
        parallel_tp_plan={
            "tok": "vocab",
            "blocks.*.qkv": ("qkv", 8),
            "blocks.*.proj": "row",
            "blocks.*.fc1": "column",
            "blocks.*.fc2": "row",
        },
    ),
)
```

`parallel_tp_sequence=True` 在 `tp` / `tp-dp` 上叠加**序列并行**：残差流按序列轴切分，Column 层计算前 all-gather、Row 层把部分和与 reduce-scatter 合成一步，token/position embedding 只保留本 Rank 的位置。模型需在复制型输出头之前调用 `tensorplay.nn.parallel.gather_sequence(x, group, reduce_grad=False)`（`bench/scale.py` 的 GPT 已演示）。

`parallel_cp_size>1` 时 trainer 在模型上写入 `cp_group` / `cp_size` / `cp_rank`，并让模型自己切序列：每个 Rank 只在前向里处理 `sequence / cp_size` 个 token，位置 id 要带全局偏移。注意力调用 `tensorplay.nn.parallel.context_parallel_attention(q, k, v, cp_group, is_causal=True)`，它 all-gather 组内 K/V，并给本地 query 施加带块偏移的因果掩码；反向把 K/V 梯度 reduce-scatter 回各自的块。参数在两个轴上仍完全复制，梯度按整 world 做一次普通 DDP 归约即可，因为 CP 与 DP 的 token 互不重叠。序列被切块后，每块最后一个 token 不作为该块内部的下一 token 目标，这与逐块计算 loss 的实现一致。

另外两个开关与并行正交：

- `zero_optimizer=True`：在 DP 组上做 ZeRO-1，优化器状态降到 `1 / dp_size`，代价是每步一次参数 all-gather；在无 P2P 的双卡主机上它比 DDP 慢，但显存占用显著下降。
- `sparse_grad_embeddings=True`：大 embedding 表按被触达的行做稀疏归约，未触达行在两边都是零，所以归约是精确的。

词表分片输出头是一种**模型布局**，不是并行策略：head 的权重按词表行分给各 Rank，每步只交换 hidden 与每 token 的 max/sum。用 `sft_loss_vocab_parallel` 训练它：

```python
from megatrain import sft_loss_vocab_parallel

trainer = BaseTrainer(
    model,  # model.head = tp.nn.parallel.VocabParallelHead(hidden, vocab)
    TrainerConfig(device="cuda", parallel="ddp", sparse_grad_embeddings=True),
)
trainer.train_step(batch, loss_fn=sft_loss_vocab_parallel, loss_kwargs={"head": model.head})
```

`VocabParallelHead` 由模型构造（可传 `group=` 指定词表分片组）；trainer 在 `ddp` 下自动把该权重移出梯度归约，与 `fsdp`/`hsdp` 组合会直接报错，因为那会把同一个头二次分片。

## 自定义目标

`loss_fn(logits, tensor_batch, **kwargs) -> (loss, diagnostics)`：

```python
from megatrain import BaseTrainer, sft_loss

metrics = trainer.train_step(
    batch,
    loss_fn=sft_loss,
    loss_kwargs={"distill_coef": 0.1, "kl_type": "k3"},
    aux={"teacher_logprobs": teacher_logps},  # 逐行张量按 microbatch 自动切片
)
```

`sft_loss_with_head(hidden, batch, head_weight=...)` 是同一目标、但把 vocab 投影折进 loss 的版本：投影写出的 `[tokens, vocab]` logits 只分配一次，随后的 CE 反向直接把它当作梯度缓冲复用（不再有 fp32 上采样 / `log_softmax` 输出），同结构实测 **1.239×**（bf16 权重）/ 1.233×（fp32 权重 + bf16 autocast）、step 峰值 **−2.0 GiB**，loss 与参考实现一致（[`devdocs/performance.md`](devdocs/performance.md) §4.6）。它需要模型返回 hidden 而不是 logits，其余掩码/归一化/诊断与 `sft_loss` 完全一致。

`sft_loss` 默认是 shifted next-token CE；传入冻结 teacher 的 per-token logprobs 后加上 `coef * KL(student || teacher)`。RL 框架可注入自己的 `policy_loss`，并通过 `tensor_batch_cls` / `_slice_batch` / `_keep_tokens` 钩子携带额外字段和定义归一化单位，而无需复制训练循环。另有 `_needs_auto_teacher`（按目标决定是否自动跑 teacher）与 `checkpoint_artifacts` / `load_checkpoint_artifacts`（把 critic 等额外张量纳入同一 manifest 的 checksum 与裁剪）。

## 恢复

```python
state = trainer.load_checkpoint("ckpt/LATEST")  # 校验 SHA-256 后恢复权重/优化器/scheduler/RNG
```

checkpoint 为原子发布 + `LATEST` 指针 + 按 mtime 裁剪；`extra` sidecar 与任意 manifest 字段（如 RL 侧的 `version`、`reward_stats`）原样保留。

## 生产特性

| 能力 | 位置 |
| --- | --- |
| AdamW / StatelessAdam、可注入优化器 | `trainer.py`, `stateless_adam.py` |
| DDP / FSDP / HSDP / 张量并行 × 数据并行 / ZeRO-1 | `trainer.py` |
| FSDP `fully_shard` + `no_sync` 累积、`tp.compile`（fixed-shape/dynamic）、fused AdamW | `trainer.py` |
| AMP autocast + GradScaler | `trainer.py` |
| 全局梯度裁剪 + `train/grad_norm` 遥测 | `trainer.py` |
| LR scheduler 逐步 + 状态入 checkpoint | `trainer.py` |
| token-budget 打包、长文档切窗、varlen 边界 | `batch.py` |
| MEGA 权重/优化器序列化、SHA-256、RNG、原子发布 | `trainer.py` |
| RL 侧扩展钩子（batch 类型 / 切片 / 归一化 / teacher / checkpoint artifacts） | `trainer.py` |

## 测试

```bash
make check        # lint + 格式检查 + license header + 94 个单测（GPU 项自动跳过）
make hooks        # 安装 pre-commit 与 commit-msg 钩子
make bench-guard  # 打印当前 GPU 是否安静到可以计时
```

仓库约定（提交信息、DCO 签名、benchmark 证据规则、PR 模板）见
[`CONTRIBUTING.md`](CONTRIBUTING.md)；CI 与 `make check` 跑的是同一组命令。

若本机 `import tensorplay` 报 `libnccl.so.2` 缺失，从 pip 包里推导 NCCL 路径再设置 `LD_LIBRARY_PATH`，不要写死任何本机路径：

```bash
SP=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia
export LD_LIBRARY_PATH=$SP/nccl/lib:$SP/cu13/lib:$LD_LIBRARY_PATH
```

各机器的私有路径与上游检出 commit 只记在 `devdocs/local/`（被 git 忽略）。

## 性能

训练核心微基准（需 CUDA）：

```bash
python bench/bench_step.py --device cuda --steps 50 --seq 4096 \
  --batch 4 --dim 4096 --vocab 128000 --accum 4 --amp
```

A/B 脚本：`python bench/ab_gpu.py --steps 12 --seq 1024 --batch 4 --dim 1024 --vocab 65536 --accum 2`。

**与 Megatron-Core + Transformer Engine 的同模型 head-to-head**（同 160.46M 参数 GPT、同 bf16、同 token 预算、dropout=0，RTX 3090 单卡，12 step × 3 次中位数；TE 2.21.0 已装并确认走 cuDNN `FusedAttention`）：

```bash
python bench/compare.py --steps 12 --repeat 3 --preset bf16 --min-free-mib 20000
```

表中标着 **TP 本地补丁** 的那一行需要本仓库对 TensorPlay 源码的改动（见 [`devdocs/performance.md`](devdocs/performance.md) §4.6；本机补丁细节在未入库的 `devdocs/local/`）；
upstream 1.3.0 的 `linear_cross_entropy` 是参考实现，没有这个收益。

| 栈 | 配置 | tokens/s | step ms | step 峰值 MiB |
|---|---|---:|---:|---:|
| Megatron-Core | bf16 + TE | 66,956 | 61.17 | 2,769 |
| Megatron-Core | **bf16 + TE + FusedAdam（厂商最强配）** | **70,254** | 58.30 | 3,377 |
| TensorPlay | bf16 + 同一套 math attention | 68,589 | 59.72 | 4,647 |
| TensorPlay | bf16 + SDPA | 77,490 | 52.86 | 4,280 |
| TensorPlay | bf16 + SDPA + `tp.compile` + fused AdamW（原生产配置） | 85,124 | 48.12 | 3,070 |
| **TensorPlay** | **bf16 + SDPA + 融合 CE + fused AdamW（当前最佳，TP 本地补丁）** | **97,791** | **41.89** | **2,232** |
| Megatron-Core | fp32 | 27,294 | 150.07 | 4,077 |
| TensorPlay | fp32 + math attention | **31,211** | 131.24 | 5,710 |

- **bf16 行全部来自同一个安静窗口**（`bench/compare.py --preset bf16`，12 step × 3 reps）：
  当前最佳 **1.461×**（vs Megatron+TE）/ **1.392×**（vs Megatron+TE+`FusedAdam`）；原生产配置 1.271× / 1.212×。

本仓库**当前最佳**的 TensorPlay-only 拆解（bf16 权重，2026-11-26 同窗口、3 reps、`bench/fused_ce.sh`；含编译 trunk 的参考 CE 基线）——`compare.py` 整轮复现了其中 97,791 / 97,761 两行：

| TensorPlay 配置（bf16 权重，160.46M） | tok/s | step ms | step 峰值 MiB |
|---|---:|---:|---:|
| 参考 CE + `tp.compile` + fused AdamW（原生产配置） | 84,542 | 48.45 | 3,070 |
| 参考 CE，eager + fused AdamW | 78,264 | 52.33 | 4,280 |
| **融合 CE，eager + fused AdamW（现最佳，推荐）** | **96,935** | 42.25 | **2,232** |
| 参考 CE，编译 trunk + 编译区外 eager loss + fused AdamW | 77,464 | 52.88 | 4,707 |
| 融合 CE + 编译 trunk + fused AdamW | 97,292 | 42.10 | 2,659 |

- **融合 CE（TP 本地补丁，§4.6）**：bf16-权重档（与上表同配置）同窗口 A/B —— 参考 CE 78,264 → 融合 CE **96,935** tok/s = **1.239×**，step 峰值 4,280 → **2,232 MiB（−2.0 GiB）**；编译 trunk 布局下 77,464 → 97,292 = **1.256×**，同样省 2,048 MiB。对原生产配置（84,542，整步 compile）是 **1.147×**（推荐行 96,935）/ **1.151×**（编译 trunk 行 97,292），峰值 3,070 → **2,232 MiB**（推荐行，已低于 Megatron+TE 的 2,769）。loss 与参考一致（11.21086 vs 11.21085）。fp32-权重 + autocast 档同样测得 1.233×，两档一致。
- **`tp.compile` 在融合之后就不划算了**：整步编译 84,542 的增益几乎全来自编译 CE 那几个逐元素算子；CE 融合后，只编译 trunk（77,464）并不比不编译（78,264）快，compile 与不 compile 的融合配置区间重叠（97,292 vs 96,935）却多占 427 MiB。
- **跨栈是同窗口数字**（不再是跨窗口推算）：`bench/compare.py --preset bf16` 把 Megatron 与 TensorPlay 的全部 bf16 行放在一个安静窗口里跑完 —— 融合 CE **97,791** 对 MG+TE 66,956 = **1.461×**、对 MG+TE+FusedAdam 70,254 = **1.392×**；编译 trunk 版 97,761 与之在噪声内。
- 同算术（math attention）vs Megatron+TE+`FusedAdam`：**0.976×** —— 优势来自融合 attention kernel + 图执行，而不是训练循环；fp32 下快 1.144×。
- 显存：原生产路径 3,070 MiB vs TE 2,769 MiB（+301 MiB）；融合 CE 后 **2,659 / 2,232 MiB**（已低于 TE），且同结构对参考 CE 是 **−2.0 GiB**。
- fused AdamW 在 160M 单步内是噪声（±0.4%），保留它是因为厂商最佳实践、且在累积/大 batch 下占比更高。

放大到 474.07M 参数、seq 2048（`--seq 2048 --batch 2 --hidden 2048 --layers 4 --heads 16`）：Megatron+TE 23,555（+`FusedAdam` 24,719）tok/s，TensorPlay SDPA+compile+fused 26,719 tok/s → **1.134× / 1.081×**；同算术是 0.835×。规模越大，融合 kernel 的相对收益越大，但"最强对最强"只剩 8%。**融合 CE** 在 474M 同窗口内是 26,823 → **27,866** tok/s（**1.039×**）、step 峰值 6,703 → **5,607 MiB**（−1.1 GiB）——CE 在 474M 单步里占比更小，所以收益从 160M 的 15.1% 降到 3.9%；跨窗口对 Megatron 则约 1.13× / 1.18×。

**等有效 batch 16**（TensorPlay `batch 4 × accum 4 + compile` vs Megatron `batch 16 + TE + FusedAdam`）：88,251 vs 78,584 tok/s → **1.123×**，而 step 显存 **3,070 vs 8,851 MiB（2.9× 更省）**；累积不复制激活。

推荐的**当前最佳**配置（对应 **96,935–97,791 tok/s / 2,232 MiB** 那两行 —— 同配置、两个安静窗口；数字来自 `bench/tp_gpt_bench.py` 的循环，`BaseTrainer` 另有簿记开销，见 `devdocs/performance.md` §1；需要打过 CE 补丁的 TensorPlay）：

```python
policy = policy.to(tp.bfloat16)          # bf16 权重
cfg = TrainerConfig(
    device="cuda",
    amp=True, amp_dtype="bfloat16",      # 只开 autocast：LN/CE 保持 fp32（与 Megatron 同精度）
    compile_policy=False,                # CE 融合后 compile 只剩噪声且多占 427 MiB
    fused_optimizer=True,                # CUDA only；厂商最佳实践
    gradient_accumulation_steps=1,       # 设 4 可把有效 batch ×4
)
trainer = BaseTrainer(policy, cfg)
# policy(...) 返回 hidden（不接输出头），head 归 loss 管：投影只写一次 logits 缓冲。
trainer.train_step(
    batch,
    loss_fn=sft_loss_with_head,
    loss_kwargs={"head_weight": policy.head.weight},
)
```

若只用 upstream TensorPlay（没有本仓库的 CE 补丁），则回到 `loss_fn=sft_loss` + `compile_policy=True`，
即 85,124 tok/s / 3,070 MiB：融合 CE 的那 15%（1.461×/1.392× 里的一部分）与约 0.8 GiB 都来自那个补丁。

要保留 fp32 master 权重则是 `amp=True` + 不 cast 模型（71,171 tok/s，1.032×）——更稳但更慢，二者别混。

**哪些旋钮真的有用**（160.46M、batch 4、同窗口 3 次中位数，完整矩阵见 [`bench/results/opt_sweep.md`](bench/results/opt_sweep.md)；本表是 **fp32 权重 + bf16 autocast** 档，bf16-权重档见上一节）：

| 旋钮 | tok/s | vs 基线 | 判定 |
|---|---:|---:|---|
| 基线（SDPA，不编译） | 77,299 | — | 参照 |
| `tp.compile(dynamic=False)` | 84,645 | **+9.5%** | ✅ 唯一显著正向 |
| `mode=max-autotune` / `fullgraph=True` | 84,075 / 84,297 | +8.8% / +9.1% | 与 `reduce-overhead` 等价 |
| `compile` + fused AdamW | 84,701 | +9.6% | 噪声内（+0.07%） |
| 整步 CUDA Graph + fused AdamW | 78,377 | +1.4% | ❌ 不如 compile，且与 compile 互斥 |
| `accum=4` + compile | 88,183 | +14.1% | ✅ 但有效 batch ×4 |
| **融合 CE**（`F.linear_cross_entropy`，重写了 TP 源码） | **88,839** | **+14.9%** | ✅ 最大单项；同结构 A/B 1.233×，step 峰值 −2.0 GiB（§4.6） |

- `F.linear_cross_entropy` 在 upstream TensorPlay 1.3 里是**参考实现**（内部仍物化 `[tokens, vocab]` logits），不省显存也不加速。本仓库**改写了 TP 源码**（`tensorplay/nn/_fused_ce.py`，Triton 原地 CE）后它才真的融合：同结构 1.233×、step 峰值 −2.0 GiB、loss 与 fp32 参考一致。它只能 eager 应用（`tp.compile` 捕获会冻结 kernel 的 per-row 缓冲）；而融合之后 compile 本来就只剩噪声（同档 97,292 vs 96,935，且多占 427 MiB），所以本尺寸下 `compile_policy` 可以直接关掉，见 [`devdocs/performance.md`](devdocs/performance.md) §4.6。
- 唯一还能再挤出 ~4% 的是把 CE 从 fp32 降到 bf16（88,056 tok/s，固定 seed 探针 89,192），但它改变 loss 轨迹（10 步后 11.1875 vs 11.2169），而 Megatron 用 fp32 CE，所以**不纳入 headline**。证据：[`bench/results/opt_accum_precision.md`](bench/results/opt_accum_precision.md)。

> 更早版本用"未装 TE"的回退路径做过对比并得到 1.33×；该数据已**作废**，只保留在 [`devdocs/performance.md`](devdocs/performance.md) 的 4.3 附录，用于说明为什么必须先装 TE。TE 安装证据见 [`bench/results/te_install.md`](bench/results/te_install.md)；Bridge/NeMo-RL 在 Python 3.13 装不上的硬原因见 [`bench/results/nvidia_stack_install.md`](bench/results/nvidia_stack_install.md)。

优化项、指标体系与**实测结果**见 [`devdocs/performance.md`](devdocs/performance.md)，原始输出见 [`bench/results/compare_te.md`](bench/results/compare_te.md)。RTX 3090 单卡 A/B：AMP bf16（无 GradScaler）约 2.24× 吞吐、显存 −1.1 GiB；固定 shape 下 `tp.compile(dynamic=False)` 是正优化（+9.5%），`dynamic=True` 才是负优化，已做成 `compile_policy`/`compile_dynamic`；fused AdamW 做成 `fused_optimizer`。对标源码的版本与 commit 只记在本机私有笔记 `devdocs/local/`（不入库）。融合 CE kernel 已实现并实测（§4.6，本地 TP 补丁）；张量并行 × 数据并行、ZeRO-1 与 1F1B 流水线驱动已落地；上下文并行（`cp` / `cp-dp`，all-gather K/V）已落地；专家并行（`ep` / `ep-dp`）已落地并在 Qwen4 形态 MoE 上做了 2 Rank 对拍与双卡基准；CP×TP×EP 的完整 3D 组合尚未实现。

### 1→2 卡扩展（RTX 5090 ×2）

`bench/scale.py` 按"每 GPU 固定 4×1024 token、全局 batch 随卡数翻倍"计分；`bench/scaling_suite.py` 驱动配置矩阵，`bench/tp_numerics.py` 在 2 Rank 上把 TP 的各分片梯度与稠密参考逐片对拍。

```bash
python -m tensorplay.distributed.run --nproc-per-node 2 bench/scale.py \
  --parallel tp --steps 12 --warmup 3
python bench/scaling_suite.py --gpus 2 --modes none ddp zero tp tp-sp cp vocab
```

共享主机上 GPU 有不可见租户，表中数字是**同 cell 交错重复 3 轮取最小 step 中位数**（无争用近似），几何为 bf16、2 层、hidden 1024、8 头、vocab 65536：

| 配置 | 1 卡 step | 2 卡 step | 1→2 加速比 | 2 卡吞吐 |
|---|---:|---:|---:|---:|
| torch 原生 DDP | 18.712 ms | 27.892 ms | **1.342×** | 293.7k tok/s |
| megaTrain DDP | 17.057 ms | 30.482 ms | 1.119× | 268.7k tok/s |
| megaTrain DDP + ZeRO-1 | — | 36.872 ms | — | 222.2k tok/s |
| 词表分片头（`vocab-dense`） | — | 28.114 ms | — | 291.4k tok/s |
| **词表分片头 + 行稀疏 embedding（`vocab`）** | 18.802 ms | **22.950 ms** | **1.639×** | **357.0k tok/s** |
| **纯张量并行（`tp`）** | 17.057 ms | **21.871 ms** | **1.560×** | **374.6k tok/s** |

- 对 torch 原生 DDP 的**绝对吞吐**：`vocab` **+21.5%**，纯 TP **+27.5%**；同策略加速比 1.342× → 1.639× / 1.560×。
- 这台机器禁用了 P2P、无 NVLink，allreduce 走主机，无法与计算重叠。收益来自**减少通信字节**：词表分片把 `vocab × hidden` 权重移出归约，只交换 hidden 与每 token 归一化；行稀疏 embedding 只发被触达的行。纯 TP 则把每 Rank 的计算量减半。
- ZeRO-1 在这里更慢是预期的：它用一次参数 all-gather 换 `1 / dp_size` 的优化器状态，定位是显存，不是吞吐。
- **序列并行（`--tp-sequence`）** 在本几何下是 26.405 ms / 309.4k tok/s、峰值 2,201 MiB：残差与 LayerNorm 的激活按序列切分，但每层多出的 all-gather / reduce-scatter 在这台无 P2P 的主机上超过显存收益（同几何纯 TP 峰值 2,221 MiB，差异可忽略）。它的价值在长序列与更大模型，而不是这台机器的短序列吞吐。
- **上下文并行（`--parallel cp`）** 在本几何下是 30.301 ms / 270.4k tok/s、峰值 2,471 MiB。它把残差与 MLP 的激活降到一半，但注意力要走带显式因果掩码的路径，并每层 all-gather 一次 K/V；在没有 P2P 的主机上这部分通信比省下的显存更贵。它的定位是单卡放不下的长序列，而不是短序列吞吐。

### Qwen4 形态 MoE + 专家并行（RTX 5090 ×2）

`bench/qwen4_train.py` 用发布版 Qwen4 的 block 结构跑真实训练步：单机把 40 层缩到 4 层（仍保持 3 层 gated delta net : 1 层稀疏注意力的分组）、hidden 512、8 查询头 / 2 KV 头、head_dim 128、256 个路由专家（top-8）+ 1 个共享专家、专家宽度 128（gated SwiGLU）、4 条 hyper-connection 残差流、partial rotary 0.25。线性注意力用 chunked gated delta rule（块内三角逆用重复平方，log₂(chunk) 次矩阵乘）；Qwen4 的稀疏注意力把 indexer 冻结，硬 top-k 选块不带梯度，序列长度不超过 `budget + ratio - 1` 时退化为精确因果注意力。

**PLE 与 MTP 对齐**：`megatrain/models/qwen4.py` 与 `megatrain/models/mtp.py` 已实现与 `MegaInfer` 推理逐位对齐的逐层 n-gram 词法嵌入（`Qwen4PerLayerLexicalEmbedding`）与多 Token 预测头（`MultiTokenPredictionHead` + `mtp_sft_loss`）。针对单卡训练（如 `Qwen4-35B-A3B` 约 40 GB BF16 / 20 GB FP8 的冻结 n-gram 大表），默认支持 `ple_cpu_offload=True` 将分片大表常驻 CPU（0 字节 GPU 显存占用）并仅将当前批次聚拢出的 `[batch, seq, ple_embed_dim]` 切片按需转换到设备参与可微分的投影/门控/膨胀因果卷积；小表亦支持 `trainable_ple=True`。MTP 支持共享 `head.weight` 的融合交叉熵（零词表参数复制）及独立 `draft_lm_head` / `mtp.safetensors` 加载，并严格按 `1 + k` 位移同步隔离 prompt（`loss_mask == 0`）与 padding。下方 2× RTX 5090 吞吐基准测自核心 4 层 MoE 主干（`ple_layer_ids=()`、无 MTP 头）。

```bash
# 语料是本地 Python 标准库源码首尾拼接（约 8 MB，目标 0–255 字节直出）；
# 它只保证有可学的字节分布，不代表真实文本的收敛质量。
# 单卡稠密（256 个专家全在一张卡上）
python bench/qwen4_train.py --corpus corpus.txt --parallel none \
  --steps 10 --warmup 4 --batch 4 --seq 256
# 2 卡 DDP：batch 按 Rank 切开，专家复制
python -m tensorplay.distributed.run --nproc-per-node 2 bench/qwen4_train.py \
  --corpus corpus.txt --parallel ddp --ep-size 1 --steps 10 --warmup 4 --batch 4 --seq 256
# 2 卡纯专家并行：token 复制，128 个专家 / Rank
python -m tensorplay.distributed.run --nproc-per-node 2 bench/qwen4_train.py \
  --corpus corpus.txt --parallel ep --ep-size 2 --steps 10 --warmup 4 --batch 4 --seq 256
```

RTX 5090 ×2，同机交错重复 3 轮、取 step 中位数：

![Qwen4 形态 MoE：step、吞吐、峰值显存与每 Rank 参数](bench/results/qwen4_ep_5090.svg)

| 配置 | step ms | tokens/s | 峰值 MiB | 每 Rank 参数 |
|---|---:|---:|---:|---:|
| 单卡，稠密 256 专家 | 610.8 | 1,676 | 4,885 | 220.2M |
| DDP ×2，稠密 256 专家 | 638.4 | 3,208（全局；1,604 / Rank） | 5,711 | 220.2M |
| **专家并行 EP=2** | **324.1** | **3,159** | **3,302** | **119.5M** |

- EP 把 step 压到单卡的 **1.88×**、DDP 的 **1.97×**；峰值显存是单卡的 **0.68×**，每 Rank 只持有 119.5M 参数。同样显存下 EP 能装下约 2 倍的专家。
- 本几何下 EP 与 DDP 的全局吞吐接近（3,159 vs 3,208 tok/s），差别在显存与模型容量：DDP 的每个 Rank 仍要放下全部 256 个专家，EP 只放一半。
- 数学正确性有 2 Rank 全参数对拍：`bench/qwen4_numerics.py` 让每个 Rank 构造稠密 8 专家模型与 EP=2 的 4 专家模型，比较前向 logits、loss 和 65 个梯度（阈值 3e-4），输出 `QWEN4_NUMERICS_OK`。DDP 的专家参数归约边界由 `tests/test_moe.py` 与 trainer 的排除集合覆盖。
- 路由是 softmax + top-k 重归一，没有 aux loss、capacity factor 或 token drop；专家循环逐专家扫全 batch，代价随本地专家数线性增长，是教学级 dispatch（生产实现会按目标专家排序 token）。`router_aux_loss_coef` 仍在 checkpoint 契约里，但本训练 forward 不产生该辅助损失。
- 只测训练步吞吐与数值一致性，未做长时间收敛验证；loss 曲线只用于确认训练在动，不作为精度结论。
- `ep-dp` 在 2 Rank 上的数据轴路径（`--ep-size 1`，即专家不切分、纯 DDP 归约）已跑通；真正的二维组合 `EP=2 × DP=2` 需要 4 Rank，本机未实跑。

### CIFAR-10 ResNet-18（对 InfiniTrain / torch）

`bench/cifar_resnet.py` 用同一份 `cifar10_train.bin`、同一个 CIFAR ResNet-18（3×3 stem、无 maxpool）、同一种配置（bs=128、FP32、3×32×32、SGD momentum 0.9 / wd 5e-4）测训练步。`--mode compute` 预载固定 batch，隔离数据管线；`--mode data` 走真实的 pad-4 随机裁剪 + 水平翻转，并用生产者线程把主机增强藏在设备步之后。

```bash
python bench/cifar_resnet.py --data cifar10_train.bin \
  --mode compute --cudnn-benchmark --steps 40 --warmup 10
```

RTX 5090 单卡，同机交错重复 3 轮、取 step 中位数（共享主机有不可见租户）：

![CIFAR-10 ResNet-18：训练步、吞吐与峰值显存](bench/results/cifar_resnet_5090.svg)

| 框架 | 模式 | step ms | img/s | 峰值 MiB |
|---|---|---:|---:|---:|
| **TensorPlay** | compute + cuDNN autotune | **9.11** | **14,053** | **960** |
| InfiniTrain | compute | 9.41 | 13,606 | — |
| torch | synthetic | 9.64 | 13,272 | 2,362 |
| TensorPlay | data + 增强 | 9.90 | 12,935 | 962 |
| InfiniTrain | 20 epoch 端到端（其日志） | 9.98 | 11,719 最终 / 12,848 最佳 epoch | 11,701 |

- compute 对 compute：TensorPlay 比 InfiniTrain **快 3.3%**、比 torch **快 5.8%**，峰值显存约为 torch 的 41%。
- 端到端（含数据增强）TensorPlay 12.9k img/s，高于 InfiniTrain 20 epoch 的最终 11.7k，接近其最佳 epoch 12.85k。
- `--cudnn-benchmark` 在本几何下约值 2–3%；`--channels-last` 反而更慢（`AdaptiveAvgPool2d`/flatten 的布局转换吃掉了卷积收益），默认不开。
- 图与表都由 `bench/results/cifar_resnet_5090.json` 生成：`python bench/plot_cifar_resnet.py` 输出 SVG，原始 step 中位数和几何记录在同名 JSON 里。

## 参与开发

| 设施 | 位置 |
| --- | --- |
| 贡献指南（环境、测试规则、benchmark 证据纪律、提交约定） | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| 安全报告（私有渠道与范围） | [`SECURITY.md`](SECURITY.md) |
| PR 模板（`What and why` / `Evidence` / `Checklist` + 自审勾选） | [`.github/pull_request_template.md`](.github/pull_request_template.md) |
| Issue 模板（bug / feature，均要求命令与环境） | [`.github/ISSUE_TEMPLATE`](.github/ISSUE_TEMPLATE) |
| 提交校验器（Conventional Commits + `bench` 类型 + DCO） | [`tools/commit_schema.py`](tools/commit_schema.py) |
| PR 描述校验器（缺 Evidence 即失败） | [`tools/check_pr_body.py`](tools/check_pr_body.py) |
| 公开目录校验器（禁本机路径与私有检出目录名） | [`tools/check_public.py`](tools/check_public.py) |
| 本地/CI 统一入口 | `make check`、`.github/workflows/ci.yml`、`policy.yml` |

提交必须带 `Signed-off-by`（`git commit -s`）：commit-msg 钩子和 `policy.yml` 都会检查。

## 具身智能训练（VLA / World Model）

`megatrain.models.generic_vla` 直接复用 `megainfer.contracts.embodied_modules` 的 SSOT 模块（`GenericVLAForTraining`、`GenericWorldModelForTraining`、`AsymmetricActorCritic`），不引入第三方机器人框架或服务运行时依赖：

- `megatrain.embodied_data` 提供 `EmbodiedSample`、`ActionChunkBatch`、`collate_embodied`（多形态维度填充、二值 `action_mask`、RTC 延迟抖动 `delay_steps`）、`compute_embodiment_norm_stats`、零依赖 `load_embodied_jsonl` 与可选 `pyarrow` Parquet 读取器。
- `embodiment_stats_manifest_payload` / `verify_embodiment_stats_manifest` 将 `EmbodimentNormStats` 与 SHA-256 摘要写入 checkpoint manifest，保证训练、RL 后训练与部署共享同一物理尺度。

## 新一代 CUA 2.0 训练（GUI Grounding & 多轮桌面/浏览器 SFT）

`megatrain.models.generic_cua` 与 `megatrain.cua_data` 直接复用 `GenericMultimodalLMForTraining` 与 `megainfer.contracts.cua` 的 SSOT 契约，零桌面/浏览器驱动依赖（详见 [`devdocs/cua-training.md`](devdocs/cua-training.md)）：

- `collate_cua_episodes` 构造多轮交错图文序列、严格零梯度的视觉/观测掩码、滑动视觉窗口驱逐（`max_active_frames` + `pin_initial_frame`）与坐标 token 精度加权（`coord_token_weight`），配合 `cua_sft_loss`、`jitter_screen_geometry` 分辨率抖动与零依赖 `load_cua_jsonl`；
- `cua_coord_spec_manifest_payload` / `verify_cua_coord_spec_manifest` 将 `CoordinateSpaceSpec` SHA-256 摘要锁定进 checkpoint manifest，消除训练、RL 与推理间的坐标漂移。

## 离线可搜索调优与证据锁（`megatrain.search`）

面向 Agent 驱动的离线调优闭环（`kern-train` 范式），`megatrain.search` 仅导入纯标准库 `megainfer.contracts.search`（不依赖推理运行时），将训练配方搜索与生产执行彻底解耦：

- `TrainingRecipeSpace`：声明 `TrainerConfig` 可搜索旋钮并校验合法约束（如 `compile_dynamic` 需开启 `compile_policy`、`zero_optimizer` 与纯 `ep` 互斥等）；
- `TrainingBlackBoxVerifier`：从同一初始权重快照和固定随机种子运行真实 `BaseTrainer.train_step()`，做有限值、loss/grad 数值对齐、峰值显存上限与 `check_gpu_quiet` 静默 GPU 门禁校验；
- `TrainingSearchSession`：把每次候选写入防篡改 `trials.jsonl`（自动投影到 `tensorplay-observability` 指标），输出 token 预算化的 `agent_feedback()` 摘要，并通过 `seal_lock()` 封存胜者到 `evidence.lock.json`；
- `load_locked_trainer_config`：生产训练启动时校验 `evidence.lock.json` 的 SHA-256 摘要与硬件/模型/负载指纹，零在线搜索确定性加载 `TrainerConfig`；
- CLI：`python -m megatrain.search {inspect-space, summarize-ledger, verify-lock}`。

## 与 megaRL 集成

见 [`devdocs/megarl-integration.md`](devdocs/megarl-integration.md)。

## 生态链接

- [TensorPlay 官网](https://www.tensorplay.cn/zh-CN/) · [megaTrain 项目页](https://www.tensorplay.cn/zh-CN/projects/megatrain) · [文档](https://www.tensorplay.cn/docs/) · [MegaHub](https://mega.tensorplay.cn/)
- [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) · [MegaInfer](https://github.com/ohtensorplay/megainfer) · [megaRL](https://github.com/ohtensorplay/megarl) · [ohtensorplay 组织](https://github.com/ohtensorplay)

## 验证状态

CPU 单元测试覆盖数值正确性、累积一致性、裁剪、scheduler、打包、checksum、恢复与 checkpoint artifacts（111 个，GPU 项在无卡时自动跳过）；新增的单秩 TP 测试要求分片模型与稠密参考的前向、loss 和全部梯度一致。GPU 侧做了 **RTX 3090 单卡、同模型/同 dtype/同 token 预算** 的 head-to-head（含已安装的 Megatron-Core + Transformer Engine），以及 RTX 5090 ×2 的 1→2 扩展测量；TP 的数学正确性另有 2 Rank 分片对拍（`bench/tp_numerics.py`），CP 的数学正确性有 2 Rank 全参数对拍（`bench/cp_numerics.py`），专家并行的数学正确性有 2 Rank 全参数对拍（`bench/qwen4_numerics.py`）与双卡训练步基准。多卡长时间收敛、设备插件与端到端 RL 吞吐尚未验证；上下文并行已有 2 Rank 前向/梯度对拍（`bench/cp_numerics.py`）与双卡基准；Qwen4 形态的 MoE 训练栈已能跑通前向/反向、EP=2 训练步以及与推理逐位对齐的 PLE（含 CPU 卸载分片表）和 MTP 多步预测损失（CPU 单测覆盖），但大规模长训练收敛仍未验证；CIFAR-10 ResNet-18 训练步有 RTX 5090 同机对拍（`bench/cifar_resnet.py`），compute 步比 InfiniTrain 快 3.3%、比 torch 快 5.8%，但长训练收敛精度尚未验证，不应据此宣称整体性能。融合 CE 的数值与显存结论有独立测试（`tests/test_fused_ce.py`）和 TP 侧 CUDA 测试（`test/nn/test_nn_functional.py`）。
