# Qwen3-4B Prefill 性能提升指南

> 日期：2026-12-15  
> 目标硬件：AMD RX 7900 XTX（gfx1100，96 CU，24 GiB，BF16 稠密理论峰值约 123 TFLOPS）  
> 范围：BF16 推理 prefill；基于当前 `t0-gpu` 实现和本轮实测，不修改实现代码。  
> 定位：这是 Qwen3-4B 的**下一阶段**路线图，不重复 0.6B 已经完成的异步化、融合 GEMM、QK-norm+RoPE 等历史优化。

---

## 1. 结论先行

1. **Qwen3-4B 可以在 24 GiB 的 RX 7900 XTX 上跑通**。本轮已实测 M=32–512 的 prefill；当前显存下 M=1024/2048/4096 需要单独验证，尤其是长上下文 activation 和 KV cache 会明显抬高 OOM 风险。
2. **4B 的 MFU 比 0.6B 高，但绝对延迟更高**：
   - 4B 在 M=256 达到本轮最高 MFU：**90.71 ms，20.73 TFLOPS，MFU≈16.85%**；
   - 4B 在 M=512：**191.42 ms，19.85 TFLOPS，MFU≈16.13%**；
   - 0.6B 在 M=512：约 **46.51 ms，10.36 TFLOPS，MFU≈8.43%**；
   - 4B 的 MFU 约为 0.6B 的 **1.9 倍**，但绝对延迟约为 **4.1 倍**。也就是说，换 4B 并不会让单请求更快，但计算密度更高、GEMM 优化空间更大。
3. **当前综合 MFU 只有约 16–17%，说明理论算力还有约 5/6 没有转化为有效吞吐**。但“MFU 低”本身不是根因，必须拆成 GEMM 效率、层间同步、中间张量流量、显存压力和 attention 时间占比来看。
4. **下一步优先级不是先大改 attention，而是先修正测量、再调 GEMM、再减同步和融合中间步骤**：
   - **P0-1**：修 benchmark warmup 和统计口径，补真实 GPU profiling（否则无法判断优化是否有效）；
   - **P0-2**：针对 4B 的 4 个投影形状和不同 M 档做 shape-aware GEMM 配置选择；
   - **P0-3**：把“每层一次 `wait_idle()`”尝试合并为 2–4 层一个 async epoch，同时审计 BufferPool 峰值显存；
   - **P1**：融合 `split_qkv + QK-norm + RoPE + KV 写入`，设计 `residual-add + RMSNorm` 融合内核，评估 GateUp 中间结果 BF16 化；
   - **P2**：释放 f32 原始权重、共享 tied embedding/lm_head BF16 buffer，之后再考虑长上下文 attention、批处理/变长 attention 和最后一层裁剪。
5. **4B 在 M≤1024 时，线性投影占全部 FLOPs 的 96% 以上**；attention 在 M=512 只占约 2.04%，M=1024 约 3.99%。因此短/中上下文先把线性 GEMM 和层间流水线做好；M≥2048 后 attention 占比才逐步上升到 7.7%–14.3%，此时再重点优化 flash prefill。

**阶段目标（M=512，稳态中位数，需在 P0 修正后重新确认基线）**：

- P0 完成后：约 **150–165 ms**（相对当前 191.4 ms 提升约 15%–22%）；
- P1 完成后：约 **120–145 ms**，对应有效 MFU 约 **21%–26%**；
- 中期目标：把 4B 综合 MFU 稳定推进到 **20%–25%**，再根据真实 GEMM 上限评估 30%+ 是否可达。

---

## 2. Qwen3-4B 配置、实测基线与 FLOPs 口径

### 2.1 实际模型配置

来自 `/mnt/public/models/Qwen3-4B/config.json`：

| 项目 | 数值 |
|---|---:|
| `num_hidden_layers` | 36 |
| `hidden_size` | 2560 |
| `num_attention_heads` | 32 |
| `num_key_value_heads` | 8（GQA ratio=4） |
| `head_dim` | 128 |
| Q 投影维度 `q_dim` | 32 × 128 = 4096 |
| KV 投影维度 `kv_dim` | 8 × 128 = 1024 |
| `intermediate_size` | **9728** |
| `vocab_size` | 151936 |
| `tie_word_embeddings` | true |
| 实际 safetensors 参数量 | 4,022,468,096 |

参数拆分：

- 36 层线性层参数：约 **3,633,315,840**；
- 36 层 norm 参数（attn norm、ffn norm、q_norm、k_norm）：约 193,536；
- embedding：388,956,160；
- final norm：2,560。

> **配置漂移提醒**：`src/ignis/nn/config.rs::qwen3_4b()` 和 `docs/Qwen3_推理引擎_架构与实现.md` 里仍写着 `intermediate_size=12288`，而实际 `/mnt/public/models/Qwen3-4B/config.json` 是 **9728**。运行时 loader 从 `config.json` 读取，所以真实推理使用的是 9728。本文所有 FLOPs、显存和 GEMM 形状都按 9728 计算；写单测或估算时不要沿用 12288。

### 2.2 本轮实测基线

复测命令（在 `t0-gpu` 目录执行）：

```bash
./target/release/examples/qwen3_prefill_bench \
  --model-path /mnt/public/models/Qwen3-4B \
  --lengths 32,64,128,256,512 \
  --max-seq-len 512 --repeats 3
```

结果（热缓存，3 次取最佳；MFU 分母取 123 TFLOPS）：

| M | 延迟 ms | tok/s | TFLOPS | MFU@123T |
|---:|---:|---:|---:|---:|
| 32 | 26.23 | 1220.0 | 8.91 | 7.24% |
| 64 | 32.38 | 1976.5 | 14.42 | 11.73% |
| 128 | 50.37 | 2541.2 | 18.58 | 15.10% |
| 256 | **90.71** | **2822.2** | **20.73** | **16.85%** |
| 512 | 191.42 | 2674.7 | 19.85 | 16.13% |

说明：

- 抖动约 3%–5%；历史记录中 M=256 约 90.13 ms / MFU 16.96%，M=512 约 191.44 ms / MFU 16.13%，与本轮一致。
- 峰值 MFU 出现在 **M≈256**；M=512 相对线性放大略慢（2×90.71=181.42 ms，实际 191.42 ms，多出约 10 ms），与 attention 二次项增长、GEMM tile 效率和层间开销都有关，需要用 P0 的真实拆解确认。
- 这些数字是当前 benchmark 的 best-of-3，**不是严格稳态中位数**；首次编译、冷启动和稳态需要分开测。

### 2.3 与 Qwen3-0.6B 对照

0.6B 本轮复测：

| M | 延迟 ms | tok/s |
|---:|---:|---:|
| 256 | 23.50 | 10894.3 |
| 512 | 46.51 | 11008.3 |

之前完整数据中 0.6B 在 M=512 约 10.36 TFLOPS / MFU 8.43%。结论：

- 4B 每个 token 的线性计算量和权重规模更大，单次 GEMM 更容易填满 tile，因此 MFU 更高（约 1.9×）；
- 4B 绝对延迟约 4.1×，且权重常驻约 21.75 GiB，显存压力远大于 0.6B；
- 所以 4B 更适合优先优化 GEMM、减少同步和中间流量；0.6B 的瓶颈更多在调度和权重带宽。

### 2.4 FLOPs、MFU 公式与 attention 占比

把 prefill 期间实际执行的有效模型 FLOPs 定义为：

```text
C_pre(M) [GFLOP]
  = 7.26663168 * M
  + 0.000294912 * M * (M + 1)
  + 0.77791232
```

三项含义：

1. **36 层全部线性投影**：`2 × 3,633,315,840 × M / 1e9 = 7.26663168 * M` GFLOP；
2. **36 层 causal attention 的 QK + PV**：`2 × 36 × 32 × 128 × M(M+1) / 1e9 = 0.000294912 × M(M+1)` GFLOP；
3. **最后一 token 的 lm_head**：`2 × 2560 × 151936 / 1e9 = 0.77791232` GFLOP。当前实现只对最后一个 token 做 final RMSNorm 和 lm_head，所以这是常数项。

MFU：

```text
MFU = C_pre(M) / (latency_seconds × 123e12) × 100%
```

attention FLOPs 占比：

| M | 线性投影 GFLOP | Attention GFLOP | 总 GFLOP | Attention 占比 |
|---:|---:|---:|---:|---:|
| 128 | 930.91 | 4.87 | 935.78 | 0.52% |
| 256 | 1861.04 | 19.40 | 1880.44 | 1.03% |
| 512 | 3721.29 | 77.46 | 3798.75 | **2.04%** |
| 1024 | 7441.81 | 309.54 | 7751.35 | **3.99%** |
| 2048 | 14882.84 | 1237.55 | 16120.39 | **7.68%** |
| 4096 | 29764.90 | 4949.01 | 34713.91 | **14.26%** |

**重要区分**：上表是 FLOPs 占比，不是实测时间占比。如果 attention kernel 的吞吐远低于 GEMM，它在 M=512 的实际时间占比可能明显高于 2%。因此：

- 在拿到真实 per-kernel 时间前，不能断言 attention 一定可以忽略；
- 但可以确定：M≤1024 时，即使 attention 占用较高，优先修复 GEMM 和层间同步的收益上限仍更大；
- M≥2048 后，attention 的二次项开始显著，必须单独验收 flash prefill 优化。

另外，MFU 按“有效模型 FLOPs”计算，不包含 GEMM 为对齐 tile 做的 padding 计算。4B 的 32/64/128/256/512 这些长度在 64×64 tile 下基本没有 M padding 浪费，但引入 128-row tile 时要注意 M=64 这类长度会浪费一半 M 计算。

---

## 3. 当前 Prefill 路径与同步语义

### 3.1 端到端路径

`src/ignis/nn/model.rs::forward_prefill` 当前执行顺序：

1. GPU embedding gather，得到 `h: [M, 2560] f32`；
2. 逐 36 层调用 `TransformerLayer::forward_inference`；
3. 最后只取最后一个 token 的 hidden，做 final RMSNorm → BF16，再跑 `lm_head`；
4. `kv_cache.advance_by(M)`。

### 3.2 每层执行图

`src/ignis/nn/transformer.rs::forward_inference_inner` 中，4B prefill 每层大致包含以下 GPU 操作：

| 阶段 | 操作 | 中间精度/输出 | 说明 |
|---|---|---|---|
| Attn norm | `rmsnorm_to_bf16` | BF16 `[M_pad, 2560]` | 与 QKV GEMM 衔接 |
| QKV 投影 | 融合 QKV GEMM | f32 `[M_pad, 6144]` | `M×2560×6144` |
| QKV 拆分 | `split_qkv` | f32 Q/K/V | 3 个独立 buffer |
| QK norm + RoPE | `qk_norm_rope_forward` ×2 | f32 Q、K | Q 和 K 分别一个 kernel |
| KV cache | `append_many_async` | f32 KV cache | 依赖 AQL 队列顺序 |
| Attention | `flash_attention_prefill_to_bf16` | BF16 `[M_pad, 4096]` | 当前 W32 内核 |
| Wo 投影 | Wo GEMM | f32 `[M_pad, 2560]` | `M×4096×2560` |
| Residual 1 | `add(x, wo_out)` | f32 `x2` | 有单独 kernel |
| FFN norm | `rmsnorm_to_bf16` | BF16 `[M_pad, 2560]` | 读取 `x2` |
| Gate+Up | 融合 GateUp GEMM | f32 `[M_pad, 19456]` | `M×2560×19456` |
| SiLU | `silu_gate_fused_to_bf16` | BF16 `[M_pad, 9728]` | 读取 Gate 和 Up |
| Down 投影 | Down GEMM | f32 `[M_pad, 2560]` | `M×9728×2560` |
| Residual 2 | `add(x2, down_out)` | f32 `h_next` | 有单独 kernel |

每层约 13–15 个 GPU 操作（取决于 KV 写入是否拆成多次 copy），36 层合计约 500 个左右的操作。相比 0.6B 历史阶段已经削减了大量 dispatch，但仍有明显的中间张量往返和层间等待。

### 3.3 4B 四个主投影形状与当前配置选择

`src/ignis/ops/bf16_matmul.rs::select_config_for` 当前逻辑：

```text
if m <= 16 && n >= 8192 && k >= 512 && k % 32 == 0:
    64x64_k32
else if m <= 32:
    32x64_k16
else:
    64x64_k16
```

4B 投影形状：

| 投影 | M × K × N | 当前 M=64..512 使用的配置 | 备注 |
|---|---|---|---|
| QKV | M × 2560 × 6144 | `64x64_k16` | 融合 Q/K/V，N=6144 |
| Wo | M × 4096 × 2560 | `64x64_k16` | 输入来自 attention BF16 |
| GateUp | M × 2560 × 19456 | `64x64_k16` | 中间结果最大：M=512 时 f32 约 39.8 MB |
| Down | M × 9728 × 2560 | `64x64_k16` | K 最大 |
| lm_head | 1 × 2560 × 151936 | `64x64_k32` | 仅最后 token，特殊小 M/宽 N 分支 |

事实与风险：

- M≥64 时，4B 的四个主要投影**全部落到 `64x64_k16`**，没有按投影形状、K 长度或 M 档做区分；
- 4B 的 K（2560、4096、9728）和 N（6144、2560、19456、2560）都能被 64/128 整除，因此切换常见 k16/k32/k64 tile 时**不需要重排权重布局**（但实现上仍需检查 `k % tile_k`、`n % tile_n` 和 `m_pad_for` 的一致性）；
- `64x64_k16` 是当前能跑通的基线，不一定是 4B 的最优配置。历史 4096³ 调优显示 `128x64_k32` 约 99.2 TFLOPS、`64x64_k32` 约 87.3 TFLOPS，提示更大的 K tile 和 M tile 可能有效，但必须按 4B 的实际形状重新实测。

### 3.4 同步与 BufferPool 语义

- `forward_inference` 中 `let use_defer = x.shape()[0] >= 1;`，因此 prefill 和 decode 都启用了 defer sync；
- 每层开头 `begin_defer_sync()`，层末 `end_defer_sync()`；`end_defer_sync()` 内部调用 `queue.wait_idle()`，所以当前是 **36 个层间同步点**，不是整模型一次同步；
- 层内各 kernel 之间没有 `wait_idle()`，依靠 AQL 队列顺序保证依赖；
- `BufferPoolInner::recycle_raw` 在 async epoch 期间把释放的 buffer 放进 `pending`，直到 `wait_idle()` 后 `set_async(false)` 才 `flush_pending()` 并可复用。

含义：

1. 层内 CPU/GPU 可以 overlap，但层与层之间 CPU 必须等 GPU 完成，存在 GPU drain/refill 间隙；
2. 如果把 2–4 层放进同一个 defer epoch，所有这 2–4 层内被释放的中间 buffer 都会留在 `pending` 中，**峰值显存随 epoch 层数近似线性增长**；
3. 当前 24 GiB 卡常驻权重约 21.75 GiB，剩余空间很小，所以跨层合并必须先做显存审计，不能直接把 36 层全放进一个 epoch。

---

## 4. 测量与观测：先修 P0

### 4.1 当前 benchmark 的四个问题

`examples/qwen3_prefill_bench.rs` 当前存在以下测量问题：

1. **warmup 只跑 1 token**：`corpus[..1]` 走的是 `seq_len == 1` 分支，不会预热 prefill 专用的 `split_qkv`、`qk_norm_rope`、`flash_attention_prefill_to_bf16`、`silu_gate_fused_to_bf16`，也不会预热 M≥64 使用的 GEMM tile；
2. **只输出 best-of-3**：没有 min/median/p90/stddev，无法判断抖动，也不能区分首次冷启动和稳态；
3. **没有区分 cold-start 与 steady-state**：首次为目标长度运行时的 kernel 编译时间可能污染计时；历史 profile 中曾出现约 24.755 ms 的首次编译；
4. **没有记录峰值显存和编译耗时**：而 4B 的显存余量非常小，优化后是否 OOM 与性能同样重要。

### 4.2 当前 profiler 不能直接用于 GPU 时间归因

- `src/profiler/op_profiler.rs` 中 `gpu_ns` 默认为 0；
- `src/profiler/gpu_timestamp.rs` 目前是占位实现，`GpuTimestamp` 没有真实硬件时间戳，`estimate_gpu_ns(cpu_ns)` 只是 `cpu_ns.saturating_sub(2000)`，假设每次 dispatch 开销约 2 μs；
- 在 defer_sync epoch 内，CPU scope 时间主要反映参数构造、AQL 提交和 CPU 侧开销，不反映 GPU kernel 执行时间；
- 因此**不要把当前 profiler 报告或 Chrome trace 的“GPU 轨道”当作真实 GPU kernel 时间占比**。

### 4.3 P0-1：必须先补齐的测量能力

建议把 benchmark 改成以下口径：

- **Warmup**：先按 `max(lengths)` 完整跑 `forward_prefill` 至少 2 次，并 `wait_idle()`；或者对每个目标长度各预热至少 2 次。预热必须走 `seq_len > 1` 的真实 prefill 路径；
- **输出统计**：每个 M 输出 `cold_ms`（首次运行，含首次编译/首次触碰）、`min_ms`、`median_ms`、`p90_ms`、`stddev`、`tok/s`、`TFLOPS`、`MFU`、`peak_vram`；
- **反复次数**：稳态至少 7 次，建议 10 次；需要区分冷启动时单独用 `--cold-start` 模式；
- **正确性校验**：输出或记录 top-1/top-10 token 和 logits 摘要，确保性能优化没有改变结果；
- **真实 kernel 时间归因**：两条路线任选或结合：
  - 快速路线：对代表性 M（至少 64/128/256/512）做 per-op 或 per-layer 隔离同步测时，标注为 “isolated op time”，并扣除空队列开销；
  - 精确路线：实现真实 GPU 时间戳（例如 `s_getreg SHADER_CYCLES` 加墙钟频率校准），或对代表性 GEMM/attention 内核使用 `gfx_profiler` 采集硬件 counter。注意 `SHADER_CYCLES` 是 shader clock，必须换算成 ns，且时间戳读写本身有开销；不能把单个 kernel 的 counter 结果直接外推成整模型结论。
- **验收标准**：重复运行变异系数小于 5%；拆解出的 kernel 时间 + 层间空隙之和与端到端时间的偏差在 5%–10% 以内；任何优化前后都使用同一套测量口径。

---

## 5. 核心瓶颈排序

| 排名 | 优先级 | 瓶颈 | 证据 | 影响 | 下一步 |
|---:|---|---|---|---|---|
| 1 | P0 | 测量口径不可信 | warmup 只跑 1 token；best-of-3；`gpu_ns` 为占位值 | 无法可靠判断优化收益，容易追逐噪声或错误归因 | 先做 P0-1 |
| 2 | P0 | GEMM 配置未按 4B 形状调优 | M≥64 时 QKV/Wo/GateUp/Down 全部用 `64x64_k16` | M≤1024 时线性投影占 >96% FLOPs，是最大可优化面 | 做 P0-2 shape-aware autotune |
| 3 | P0 | 36 个层间 `wait_idle()` | 每层 `begin/end_defer_sync`，层间 GPU drain/refill | 限制跨层 CPU/GPU overlap，增加层间空泡 | 做 P0-3，先试 2–4 层一组 |
| 4 | P1 | 中间张量与 kernel 碎片 | `split_qkv` + 2 个 QK norm/RoPE + KV copy；独立 residual add + RMSNorm；GateUp f32 中间结果大 | 增加 launch 数和 GMEM 读写；M=512 时 GateUp f32 约 39.8 MB/层 | 做 P1-1、P1-2、P1-3 |
| 5 | P2 | 24 GiB 显存被权重挤压 | f32 master + BF16 cache + 重复 tied lm_head，常驻约 21.75 GiB | 限制 defer epoch、批处理、长上下文和工作区复用，容易 OOM | 做 P2-1 释放 f32 权重、共享 buffer |
| 6 | P2 | 长上下文 attention | 当前 W32 内核无 KV tiling、无 WMMA、无 GQA K/V 复用 | M≤1024 时 FLOPs 占比低；M≥2048 时升至 7.7%–14.3%，且 GQA ratio=4 会重复读 KV | 先用 profiler 确认时间占比，再做 P2-2 |

---

## 6. 优化路线图

### 6.1 P0-2：4B Shape-Aware GEMM 配置调优

**目标**：为 4 个主投影和不同 M 档建立一张确定性的 GEMM 配置查找表，替代当前“M≥64 一律 `64x64_k16`”的粗粒度策略。

**建议先测的 M 档**：32、64、128、256、512、1024。实际阈值可以按半档细分（例如 48/96/192/384），但最终运行时只查表，不做在线 autotune。

**所有投影都按同一方法测**：

| 投影 | M × K × N | 主要特征 |
|---|---|---|
| QKV | M × 2560 × 6144 | K 中等，N 中等 |
| Wo | M × 4096 × 2560 | K 较长，N 较小 |
| GateUp | M × 2560 × 19456 | N 很大，输出中间结果最大 |
| Down | M × 9728 × 2560 | K 最大，算术强度高 |

**当前代码可直接测试的安全候选（以 `GemmConfig` 构造器为准）**：

| 配置 | `estimated_vgprs()` 约值 | `lds_total()` | 适用方向 |
|---|---:|---:|---|
| `32x64_k16` | 133 | 6 KiB | 当前 M≤32 基线 |
| `32x64_k32` | 145 | 12 KiB | 小 M，更深的 K unroll |
| `32x128_k16` | 205 | 10 KiB | 小 M、宽 N |
| `64x64_k16` | 177 | 8 KiB | 当前 M≥64 基线 |
| `64x64_k32` | 193 | 16 KiB | M=64+，优先验证 |
| `64x64_k64` | 225 | 32 KiB | K 较长形状，优先验证 |
| `128x64_k16` | 173 | 12 KiB | M≥128，较高 M 密度 |
| `128x64_k32` | 185 | 24 KiB | M≥128，优先验证 |

**必须先过滤的不可行配置**：

- `64x128_k16` 当前 `estimated_vgprs()` 约 **281**，超过 GFX1100 的 **256 VGPR** 硬上限；
- `128x128_k16` 当前 `estimated_vgprs()` 约 **273**，同样超限；
- `generate()` 会对超限配置直接 `panic!`，而当前 `sweep_configs()` 仍包含 `64x128_k16`。因此 autotune 脚本/驱动必须先调用 `cfg.is_feasible()` 并跳过不可行项。若确实想使用 128×128，需要先实现 `n_col_passes=2` 或降低寄存器占用，再做编译和数值验证，不能直接当作现成候选。

**实现要求**：

1. 把 `select_config_for` 升级为按 `(投影类型, M)` 查表，或提供等价的 `select_projection_config(kind, m, k, n)`；
2. `m_pad_for` 必须和实际 GEMM 使用同一份选择逻辑，避免 `rmsnorm_to_bf16` 写入的 padded stride 与 GEMM 期望的 `m_pad` 不一致；
3. 4B 的 K/N 均能被 64 整除，当前 `upload_padded_bf16` 的 `tile_n=64, tile_k=16` 不会产生 padding；但引入 k32/k64 后仍要检查 `k % tile_k == 0` 和 `n % tile_n == 0`，并在 loader 中保持权重布局（`[N_pad, K_pad]`，K 连续）与 GEMM 参数一致；
4. 优先使用离线 sweep 生成确定性查找表，不在服务路径运行时 autotune；
5. 首轮明确**禁用 `split_k > 1`**。历史 `split_k` 路径存在 `y_split_stride=0`、Y 缓冲不足、无 reduction 内核三个问题，曾导致 GPU hang；
6. 每个候选配置都要经过：编译、VGPR/LDS 检查、数值对比、100–1000 次稳定性压力测试，避免出现 GPU reset/queue poison。

**预期收益与验收**：

- 这是 P0 阶段最大的单项优化来源；目标使 M=512 从 191.4 ms 降到 150–165 ms，M=256 从 90.7 ms 降到 70–80 ms；
- 选择某个配置时要求相对次优配置在 median 上有稳定优势（例如 >3%），避免被 3%–5% 抖动误导；
- M=32/64 不允许因为使用更大的 M tile 而明显回退（注意 128-row tile 在 M=64 时会浪费一半 M 计算）；
- GEMM 数学结果只允许归约顺序导致的微小舍入差，不能改变 top-1/top-10 或超出既定 logits 误差门限。

### 6.2 P0-3：从“每层同步”改为“2–4 层一组同步”

**现状**：`forward_inference` 内部对每层执行 `begin_defer_sync()` / `end_defer_sync()`，36 层共 36 次 `wait_idle()`。层内已经异步，但层与层之间没有 overlap。

**建议方案**：

1. 把 defer epoch 的所有权上移到 `Model::forward_prefill`，或给 `forward_inference` 增加“调用方已有 defer epoch”的内部入口；
2. 先实现 `layers_per_epoch = 2`，验证正确性和显存，再试 4；decode 路径保持现有行为，不要一起改；
3. 每个 epoch 结束后 `end_defer_sync()`，等待该组所有 kernel 完成并 flush BufferPool pending；
4. 不能让所有 36 层共用一个 epoch：BufferPool 在 epoch 内不会复用 pending buffer，层数越多峰值显存越高；
5. 显存核算至少覆盖：权重常驻、KV cache、每个 epoch 的 pending activation、GEMM 输出、QKV/Q/K/V、attention scratch、以及驱动保留空间；
6. 检查 AQL 队列容量与超时处理，确保 2–4 层约 30–60 个 dispatch 不会导致 ring overflow。

**风险**：

- 跨层 ref 生命周期如果管理错误，可能出现“buffer 提前复用导致静默错值”，比崩溃更难查；
- 层数越多，pending 显存线性增长；M=2048/4096 时单个 GateUp f32 buffer 就很大，不能在未释放 f32 权重前启用深层 epoch；
- 与 split-K、WGP 大 LDS 实验不要同时混在一个 PR 里，保证 A/B 可归因。

**预期收益与验收**：

- 取决于每层边界的 drain/refill 和 CPU 提交开销，预期端到端 **2%–8%**，叠加在 GEMM 调优之上；
- 必须在 M=32/64/128/256/512 下逐点对比 per-layer 基线，且重复运行结果一致；
- 记录峰值显存，不允许 OOM；如果 4 层 epoch 显存过高，就按 M 动态限制 epoch 层数。

### 6.3 P1-1：融合 `split_qkv + QK-norm + RoPE + KV 写入`

**当前路径**（每层）：

```text
QKV GEMM → f32 [M, 6144]
  → split_qkv → q/k/v 三个 f32 buffer
  → qk_norm_rope_forward(q)
  → qk_norm_rope_forward(k)
  → append_many_async(k, v) 写入 KV cache
```

这包含 4 个左右的额外 kernel 和多次全量 GMEM 往返。4B 的 Q/K/V 头布局刚好都是 `head_dim=128`，非常适合做头级融合：

- Q 区：32 heads × 128；
- K 区：8 heads × 128；
- V 区：8 heads × 128；
- 每个 head 恰好 128 个连续 f32，可由一个 WG=32 的 wave 按每 lane 4 个元素处理。

**推荐分两步落地**：

1. **第一步（低风险）**：新增融合 kernel，直接读取 QKV GEMM 的 f32 结果，对 Q/K 做 per-head RMSNorm + RoPE，输出 `q_rot` 和 `k_rot`（保持现有 f32 布局），V 直接复制到 V buffer；替换 `split_qkv` + 两个 `qk_norm_rope_forward`，KV 写入仍沿用 `append_many_async`；
2. **第二步（高收益）**：让融合 kernel 直接把 K_rot 和 V 写到当前层的 KV cache 目标地址（`write_pos..write_pos+M`），同时只把 Q_rot 写到供 flash attention 读取的 Q buffer，进一步消掉 V 中间 buffer 和 `append_many_async` 的搬运。

**正确性要点**：

- QK-norm 是对每个 head 的 128 维做 RMSNorm，gamma 分别为 `q_norm_gamma` / `k_norm_gamma`；
- RoPE 使用缓存 cos/sin 表，支持 `pos_offset`（prefill 从 `write_pos` 开始）；
- K/V cache 布局为 `[layer, 2, max_seq_len, num_kv_heads, head_dim]`，写入地址必须与 `k_offset` / `v_offset` 一致；
- 写入 KV cache 的 kernel 与后续 flash attention 之间依赖同队列 AQL 顺序，不能再额外加同步；
- 对 M=32/64/128/256/512，逐元素对比 Q/K/V、KV cache 内容和最终 logits。

**预期收益**：减少约 3–4 个 kernel/层，并显著减少 QKV/QK 中间 buffer 的写入和读取；端到端目标为个位数百分比提升（约 3%–8%），具体以 profiler 为准。

### 6.4 P1-2：设计“Residual Add + RMSNorm”融合内核

**当前路径**（每层两次）：

```text
x2 = add(x, wo_out)                         # f32 [M, 2560]
h2_bf16 = rmsnorm_to_bf16(x2, ffn_gamma)    # bf16 [M_pad, 2560]

h_next = add(x2, down_out)                  # f32 [M, 2560]
# 下一层再执行 rmsnorm_to_bf16(h_next, attn_gamma)
```

可以融合成一个两输出内核：

```text
输入：x (f32), proj_out (f32), gamma (f32), eps
计算：s = x + proj_out
      rstd = rsqrt(mean(s^2) + eps)
输出：residual_out = s (f32，保留给下一残差)
      norm_out_bf16 = bf16(s * rstd * gamma) (按 GEMM m_pad 布局)
```

这样一轮 attention 或 FFN 可以少一次单独的 `add` 和一次 `rmsnorm_to_bf16` 读取，并减少 `s` 的一次全量 GMEM 往返。跨层整合后，下一层可以直接同时拿到 `residual_out` 和已归一化的 BF16 输入。

> **语义陷阱（必须强调）**：现有 `src/t0/rmsnorm_kernels.rs::build_rmsnorm_residual_add` 计算的是  
> `y = x + x * rstd * weight`，也就是 **`x + rmsnorm(x)`**，  
> **不是** transformer 需要的 `rmsnorm(x + proj_out)`。  
> 不能直接复用这个内核来做 residual-add + next RMSNorm；必须新写内核，并用 CPU reference 明确验证 `s = x + proj_out` 后再归一化。

**最后一层的特殊处理**：`forward_prefill` 最后只取最后一个 token 做 final RMSNorm 和 lm_head，因此最后一层的 Down 输出不需要对全部 M 行保留 residual；可以只融合最后一个 token 的 add + final RMSNorm。这属于 P2 的进一步裁剪，先不要和通用融合内核混在一起。

**预期收益与验收**：每层减少 2 个左右 kernel，M=512 时每层减少约 20 MB 级 activation 往返；端到端目标约 2%–6%。验收要求 fused 输出与当前两步路径在 f32 residual 上严格一致（max abs diff 仅由归约顺序决定），BF16 norm 输出和最终 logits 不退化。

### 6.5 P1-3：评估 GateUp 中间结果 BF16 化

GateUp 是 4B 最大的中间张量：

```text
f32 GateUp 大小 = M × 19456 × 4 bytes
M=512  → 39.85 MB / 层
M=2048 → 159.38 MB / 层
M=4096 → 318.77 MB / 层
```

当前路径是 GateUp GEMM 写 f32，再由 `silu_gate_fused_to_bf16` 读取 f32、写 BF16。可评估的方案：

1. **保守方案**：让 GateUp GEMM 的 epilogue 直接写 BF16，`silu` 内核改为 BF16 输入、BF16 输出；GateUp 写入和读取流量减半；
2. **进一步方案**：改造 Gate/Up GEMM 为同一 WG 同时计算匹配的 Gate 和 Up 列，在 epilogue 内做 SiLU 并直接输出 BF16；复杂度较高，但如果带宽成为主要瓶颈，收益更彻底；
3. **不要**在未做精度评估的情况下把 residual stream（Wo/Down 输出）改成 BF16；残差链对舍入误差更敏感。

**验收门槛**：在固定评测文本上与当前 f32 GateUp 路径对比 logits、top-1/top-10、困惑度；若精度退化超过约定门限则回退。由于 M=512 时该优化主要节省的是带宽而不是 FLOPs，优先在 P0/P1 前两项之后做，预期只有小个位数百分比收益。

### 6.6 P2-1：释放 f32 原始权重，共享 tied embedding/lm_head

这是 4B 在 24 GiB 卡上继续做深流水线和批处理的**高优先级前置条件**。当前 loader 同时保留：

| 常驻项 | 大小 |
|---|---:|
| 36 层 7 个 Linear 的 f32 master 权重 | **13.535 GiB** |
| 36 层线性层的 BF16 融合/缓存权重（QKV、GateUp、Wo、Down） | **6.768 GiB** |
| embedding BF16 表 | **0.7245 GiB** |
| tied lm_head 的另一份 padded BF16 表 | **0.7245 GiB** |
| **权重合计** | **约 21.75 GiB** |

KV cache（f32）：

| `max_seq_len` | KV cache |
|---:|---:|
| 512 | 144 MiB |
| 1024 | 288 MiB |
| 2048 | 576 MiB |
| 4096 | 1.125 GiB |

在 24 GiB 卡上，权重 + KV 已经接近上限，留给 activation、GEMM 输出、attention scratch、BufferPool pending 和驱动保留的空间非常有限。尤其 M≥2048 时，单个 GateUp 中间 buffer 就达到 159–319 MB，很难再承受深层 defer epoch 或多个并发请求。

**建议**：

1. 在 inference-only 模式中，确保 7 个 Linear 的 BF16 cache 全部构建完毕后，释放 f32 `Linear.weight`；
2. 释放后权重约降到 **8.2 GiB**；如果同时共享 tied embedding/lm_head 的 BF16 表，可再降到约 **7.5 GiB**；
3. 保留一个显式开关（例如 `T0_KEEP_F32_WEIGHTS=1`）用于调试；`T0_PRECISE=1`、训练和动态权重更新路径仍依赖 f32，必须在加载时明确拒绝/走另一条路径，不能默默读取已释放 buffer；
4. tied 的 embedding 和 lm_head 在 4B 上都是 `[151936, 2560]` BF16，且 `151936 % 64 == 0`、`2560 % 16 == 0`，当前 `upload_padded_bf16` 不会加 padding，因此可以评估共享同一个 `Arc<GpuBuffer>`；共享前必须验证 `lm_head` 的 `[N, K]` 访问约定与 embedding `[vocab, hidden]` 完全一致；
5. 释放 f32 权重后，再重新评估 P0-3 的 epoch 层数、M=2048/4096 是否可跑，以及多请求 batching 的显存预算。

### 6.7 P2-2：长上下文 Flash Prefill Attention 优化

当前 `src/t0/flash_attn_kernels.rs::build_flash_attn_prefill_w32_bf16` 的特征：

- 针对 `head_dim=128` 特化；
- WG=32，单 wave 处理一个 `(seq_row, head)`；
- grid 为 `(n_heads * 32, seq_len, 1)`；
- 每 lane 持有 4 个元素，使用 4 个累加器 + max + sum；
- KV loop 内没有 LDS/barrier，但每个 KV 位置做一次 `wave_reduce_sum`；
- 无 KV tiling、无 WMMA、无多 Q tile 复用；
- GQA ratio=4 时，4 个 Q head 独立读取同一个 KV head 的 K/V，存在 4× 冗余读取。

优化顺序建议：

1. **先测真实时间占比**：如果 M=512 时 attention 时间占比已经超过 10%–15%，提前把 attention 优化纳入 P1；否则按计划放到 M≥2048；
2. **GQA K/V 复用**：让一个 WG 或一组 WG 同时处理同一个 KV head 对应的 4 个 Q head，K/V 只加载一次；注意寄存器压力（4 个 Q head 的累加器会显著增加 VGPR），可以先做 2-head 复用或通过 LDS 共享 K/V；
3. **Q-row tiling**：一个 WG 处理多个 query row，复用同一段 KV 到寄存器/LDS，减少 K/V 重复读取；需要正确处理 causal mask；
4. **WMMA QK/PV + KV tile in LDS**：用 WMMA 计算 QK 和 PV，在线 softmax 使用 f32 累加；这是长上下文的主要吞吐提升手段；
5. **长序列并行归约**：对 M≥2048/4096，可把 KV 维切块给多个 WG，再通过第二个 reduction kernel 合并 partial softmax；短 M 下拆分开销不划算，必须设置阈值。

**验收**：f32 累加下的 attention 数值与当前实现一致（softmax 最大值平移、causal mask、GQA 映射均需覆盖）；M=512 不因优化回退；M=2048/4096 端到端和 attention 单独计时都要有收益。

### 6.8 P2-3：多请求批处理 / 变长 Prefill

只有在完成 P0 和 P2-1（释放 f32 权重）后，才建议做真正的多请求 batching。需要注意：

- 当前 `flash_attention_prefill_to_bf16` 假设单个请求从 `pos` 开始的因果序列；
- **不能把多个请求的 token 直接拼接成一个 M 交给当前 attention**，否则会发生跨请求注意力泄漏；
- 需要引入 varlen/segment mask 或逐请求调用 attention，并在 QKV/KV cache 布局上支持每个请求独立的 `pos`；
- batching 的主要收益出现在 M=32–128 这类当前 MFU 只有 7%–12% 的短 prompt，目标是提升总吞吐而不是单请求延迟。

---

## 7. 推荐实施顺序与阶段目标

### 7.1 PR / 任务拆分顺序

| 顺序 | 任务 | 依赖 | 主要产物 |
|---:|---|---|---|
| 1 | P0-1 benchmark + profiling | 无 | 可信的 cold/steady 基线、per-op/per-kernel 归因、VRAM 记录 |
| 2 | P0-2 4B GEMM 配置表 | P0-1 | shape-aware 配置选择、可行性过滤、稳定性测试 |
| 3 | P0-3 2→4 层 defer epoch | P0-1、显存审计 | 减少层间同步，保持数值一致 |
| 4 | P1-1 split+QK-norm+RoPE 融合 | P0 基线 | 减少 3–4 个 kernel/层，验证 Q/K/V 与 logits |
| 5 | P1-2 residual-add + RMSNorm 融合 | P1-1 | 新内核，明确计算 `rmsnorm(x + proj_out)` |
| 6 | P1-3 GateUp BF16 中间结果实验 | P0-1 profiler | 精度/带宽对照，决定是否合入 |
| 7 | P2-1 释放 f32 权重 + 共享 tied buffer | P0/P1 稳定 | 权重降至约 7.5–8.2 GiB，解锁深层流水线和长上下文 |
| 8 | P2-2 长上下文 attention | 真实 attention 时间占比 | GQA K/V 复用、WMMA、KV tiling/归约 |
| 9 | P2-3 多请求批处理 | P2-1、varlen attention | 提升短 prompt 总吞吐 |

**可选 P2-4：最后一层裁剪**：当前 `forward_prefill` 对 36 层全部计算所有 M 个 token，最后只使用最后一个 token 的 logits。对最后一层，可以只对全部 token 计算 K/V，对最后一个 token 计算 Q、attention、Wo、GateUp、Down，从而省掉最后一层前面 token 的 Q/attention/FFN 计算。预计收益约 1/36 层级计算（短上下文约 1%–3%，长上下文更高），但需要混合 M 的 GEMM/attention 特化路径，复杂度较高，放在 P2 后段。

### 7.2 阶段目标

以下目标是工程目标，不是未经实测的承诺；P0-1 修正测量后需要重新确认基线。

| 阶段 | 关键动作 | M=256 目标 | M=512 目标 | 验收重点 |
|---|---|---|---:|---|
| 基线 | 当前实现 | 90.71 ms / 16.85% MFU | 191.42 ms / 16.13% MFU | 热缓存 best-of-3，仅作起点 |
| P0 | 测量修正 + GEMM 配置表 + 2–4 层同步 | 72–80 ms | 150–165 ms | 稳态中位数、无回退、无 OOM、无 GPU hang |
| P1 | QKV 融合 + residual/RMSNorm 融合 + 可选 BF16 中间 | 58–70 ms | 120–145 ms | MFU 约 21%–26%，logits 不回退 |
| P2 | 释放 f32 权重 + 共享 buffer + attention/长上下文 | — | 目标 100–120 ms（需视 GEMM 上限） | M≥2048 单独验收，显存可支撑更长上下文/批处理 |

**最终判断标准**：不要只看单次 best latency。每个阶段都要同时满足：稳态 median 提升、p90 不恶化、VRAM 不超预算、长时间压力测试无 hang、top-1/top-10 和 logits 在门限内。

---

## 8. 风险清单与防回归要求

1. **异步 buffer 生命周期**：BufferPool 在 async epoch 期间只把释放的 buffer 放入 `pending`，直到 wait 后才复用。跨层合并 epoch 会增加 pending 显存；任何“提前复用/手动 free”都可能造成静默数值错误。
2. **split-K 禁用**：历史 split-K 存在 `y_split_stride=0`、Y 缓冲不足、无 reduction 三个 bug，已触发 GPU hang。首轮调优不要启用 `split_k > 1`；如果未来重做，必须先完成 reduction、缓冲区尺寸和单元测试。
3. **GFX1100 256 VGPR 上限**：`64x128_k16` 和 `128x128_k16` 按当前 `estimated_vgprs()` 已超限，`generate()` 会 panic。所有配置必须先 `is_feasible()` 检查；不要直接遍历 `sweep_configs()`。
4. **WGP / 大 LDS / CWSR 历史兼容性**：历史 WGP 模式（尤其结合 CWSR 或大 LDS）曾触发 page fault 和 MODE1 reset。当前能运行的配置不要和新的激进 WGP/LDS 改动混在一起；每次只改一个变量，并做长时间稳定性测试。
5. **24 GiB 显存**：当前权重常驻约 21.75 GiB，长上下文、深 epoch、批处理、BF16 中间实验都可能触发 OOM。任何优化都要记录峰值显存，不能只看速度。
6. **数值与精度**：QKV 融合、residual+RMSNorm 融合、BF16 中间结果、attention 重排都可能改变舍入路径。必须有 CPU reference、当前引擎对照和 HF 参考；出现 NaN/Inf 或 top-1 变化要立即阻断。
7. **Profiler 误判**：当前 `gpu_ns` 是占位值，不是真实 GPU 时间。不要用当前 profiler 的 GPU 轨道做容量规划或优化排序；以 P0-1 的真实测量结果为准。
8. **Benchmark 环境**：固定模型路径、config hash、代码版本、GPU 时钟/温度和其他 KFD 进程状态；至少跑 7–10 次并报告中位数/p90，避免把 3%–5% 的抖动当成提升。

---

## 9. 关键源码索引

| 文件/函数 | 作用 |
|---|---|
| `src/ignis/nn/model.rs::forward_prefill` | prefill 端到端入口，只对最后 token 计算 lm_head |
| `src/ignis/nn/transformer.rs::forward_inference` / `forward_inference_inner` | 每层融合 QKV/GateUp、attention、residual 与 defer sync |
| `src/ignis/ops/bf16_matmul.rs::select_config_for` / `m_pad_for` | 当前 GEMM 配置选择和 M padding |
| `src/t0/gemm_gen.rs::GemmConfig` / `sweep_configs` | tile 配置、VGPR 估算、生成器 |
| `src/t0/flash_attn_kernels.rs::build_flash_attn_prefill_w32_bf16` | 当前 W32 flash prefill attention |
| `src/ignis/ops/prefill.rs::split_qkv` | QKV 拆分内核 |
| `src/ignis/ops/rope.rs::qk_norm_rope_forward` | 融合 QK-norm + RoPE 单 head 路径 |
| `src/t0/rmsnorm_kernels.rs::build_rmsnorm_residual_add` | 注意其语义为 `x + rmsnorm(x)`，不能直接用于 `rmsnorm(x + proj_out)` |
| `examples/qwen3_prefill_bench.rs` | 当前 benchmark；需修 warmup 与统计输出 |
| `src/profiler/op_profiler.rs` / `src/profiler/gpu_timestamp.rs` | 当前 profiler 的占位 GPU timing 实现 |
| `src/kfd/mod.rs::BufferPoolInner` | async epoch pending buffer 管理 |
| `src/ignis/safetensors.rs` | f32 master、BF16 融合权重、tied lm_head 的加载与显存占用 |
| `src/ignis/nn/config.rs::qwen3_4b` | 预设配置；`intermediate_size` 仍为 12288，注意与实际 config.json 漂移 |

---

## 10. 一句话总结

**Qwen3-4B 已经可以在 24 GiB 的 RX 7900 XTX 上跑通，当前 M=256 峰值约 16.9% MFU、M=512 约 16.1% MFU；下一步应先用真实 profiling 固化基线，再按“4B shape-aware GEMM 调优 → 2–4 层异步合并 → QKV/Residual 融合 → 释放 f32 权重 → 长上下文 attention”的顺序推进，目标先把 M=512 推进到 150 ms 以内，再把 MFU 提升到 20%–25%。**
