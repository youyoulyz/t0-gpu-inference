# Qwen3 Prefill 性能改进计划

## 日期
2026-10-11

## 结论先行

Qwen3-0.6B prefill 的瓶颈**不在 GEMM 算力**（0.9 GFLOP/token，64-token prompt 纯计算 <2ms），而在两处：

1. **短/中 prompt（≤512 tok）**：调度框架开销。每个 op 都是「submit → CPU 自旋等 read_ptr」的完全同步模式（`src/ignis/gpu_context.rs:385-386`），一次 prefill 约 **600-750 次 dispatch**，GPU 与 CPU 互相空转，kernel 间隙无法 overlap。
2. **长 context（>512 tok）**：flash prefill kernel 本身。逐 KV 位置串行 online softmax（`src/t0/flash_attn_kernels.rs:238-271`），无 KV tiling、无 WMMA，工作量 O(M²/head) 且每位置一次 WG reduce + 6 次 LDS 读写 + barrier。

以下按优先级给出改进项。

---

## 改进项总览

| # | 优先级 | 改进项 | 位置 | 预期收益 | 工程量 |
|---|:---:|---|---|---|:---:|
| 1 | P0 | prefill 路径异步化（dispatch_async + 每层同步） | `nn/transformer.rs` / `gpu_context.rs` | 短 prompt 3-5×，中 prompt 2-3× | 中 |
| 2 | P0 | prefill 移植 decode 的融合（QKV / gate-up / rmsnorm→bf16） | `nn/transformer.rs:300-303,445-448` | 每层 −8~10 dispatch | 中 |
| 3 | P0 | 删除 GEMM 输出缓冲冗余 `zero()` | `ops/bf16_matmul.rs:211,250,355` | 省 ~90MB PCIe 写 / 64-tok prefill | 小 |
| 4 | P1 | gamma f32 化只在 load 阶段做一次 | `ops/rmsnorm.rs:349` / `ops/qk_norm.rs:57` | 消 112 次 wait_idle+D2H+H2D / prefill | 小 |
| 5 | P1 | example 调试块加 `--debug-embed` 门控 | `examples/qwen3_infer.rs:61-92` | demo prefill 时间 ÷2 | 小 |
| 6 | P1 | prefill KV 写入改用 `append_many_batch` | `nn/transformer.rs:380` / `kv_cache.rs:385` | 28 次 sync → 1 次 | 小 |
| 7 | P2 | WMMA 分块 flash attention prefill | `t0/flash_attn_kernels.rs` | 长 context attention 5-10× | 大 |
| 8 | P2 | 采样去 594KB/token 全量 D2H（GPU top-k 归约） | `ops/argmax.rs:105` | decode 每 token −1 次大拷贝 | 中 |
| 9 | P2 | 修复 prefill embedding gather kernel（SSA 标量 pid 问题） | `nn/embedding.rs:90-92` | 消除 prefill/decode 不对称 | 中 |

---

## 现状成本模型（改进前基线）

Qwen3-0.6B：hidden=1024，q_dim=2048，kv_dim=1024，ffn_dim=3072，28 层。

每层 prefill 的 dispatch 计数（M = seq_len，M>32 时 GEMM tile 64×64）：

| 阶段 | op | dispatch 数 |
|---|---|---:|
| RMSNorm(attn) | rmsnorm + gamma 重转换（wait_idle+D2H+H2D） | 1 (+同步) |
| QKV 投影 | 3 × (f32→bf16 转换 + GEMM + unpad) + 3 × `zero()` | 9-12 |
| QK-norm | 2 × (kernel + gamma 重转换) | 2 (+同步) |
| RoPE | 2 | 2 |
| KV cache 写入 | memcpy + `synchronize()` | 1 + 同步 |
| Flash prefill | 1（causal 已裁剪，✓） | 1 |
| O 投影 + residual | 3-4 + 1 + `zero()` | 4-5 |
| RMSNorm(ffn) + gate/up | 1 (+同步) + 2×(转换+GEMM+unpad) + 2×`zero()` | 7-8 |
| SiLU + down + residual | 1 + 3-4 + 1 + `zero()` | 5-6 |
| **每层小计** | | **~24-32** |

×28 层 + final norm + LM head ≈ **700-900 次 dispatch**，其中每次同步 dispatch 的 CPU 侧开销（AQL 打包 + doorbell + read_ptr 回写轮询）约 5-20μs，即纯框架开销 **5-18ms** —— 与短 prompt 的纯计算时间（1-2ms）同量级甚至更大。

decode 路径已有对应优化（QKV 融合 `transformer.rs:276-295`、gate/up 融合 `:424-444`、rmsnorm→bf16 `:279`、silu→bf16 `:453`），prefill 全部未复用 —— 这是最容易拿走的一块。

## 逐项说明

### 1. P0 — prefill 异步化

**问题**：`gpu_context.rs:385-386` 默认路径每个 kernel `submit()` 后立即 `wait_idle()`。`defer_sync` 机制存在（`transformer.rs:264` 的 `use_defer = false && seq_len == 1` 被硬关死），`dispatch_async`（`gpu_context.rs:439`）也现成可用，但推理主路径从未启用。

**方案**：
- prefill 每层内连续 kernel 用 `dispatch_async`，层末（或每 4 层）一次 `wait_idle()`；
- 或复用 `defer_sync` 开关：prefill 入口 `begin_defer_sync()`、出口 `end_defer_sync()`（`transformer.rs:265-268` 已有调用样例）。

**关键风险（必须先做）**：异步后**输出缓冲生命周期**成为正确性问题。BufferPool 按 2 的幂 sub_region 切分（`kfd/mod.rs:1098`），若下一 kernel 复用了上一 kernel 尚未写完的 buffer 会静默错。需要：
- 审计 `alloc_f32` 的 LRU 回收策略（`gpu_context.rs:592`）是否会回收 in-flight buffer；
- 热点 buffer（每层 h/q/k/v/gate/up）改 double-buffering，或保守方案：只异步化「无 buffer 依赖歧义」的连续 op（如 rmsnorm→QKV 转换→GEMM 链），先拿 50% 收益验证正确性再扩大。

**为什么 defer 被关死需要调查**：commit 历史里有 GPU hang / VA 回收的多次根因记录（`docs/tile_ir_GPU_Hang_RootCause.md`、`docs/Autotuner_VA回收根因修复_实验记录.md`），`use_defer=false` 很可能就是某次 hang 的临时止血。启用前先在 `T0_DEBUG=1` 下跑通 per-layer 对比（`transformer.rs:305-328` 已有逐层 dump 设施）。

**验证**：`qwen3_infer --profile-json` 出 Chrome trace 对比 kernel 间隙；logits 对 HuggingFace 参考（现有 per-op `to_f32_vec` 对比流程）max_err 不回归；语义测试 "The capital of France is" greedy 输出不变。

### 2. P0 — prefill 复用 decode 融合

**问题**：`transformer.rs:300-303` prefill 走 `wq/wk/wv.forward` 三次独立 GEMM；`:445-448` gate/up 独立。而 decode 路径的融合权重（`wqkv_bf16` / `wgu_bf16`，`transformer.rs:59-60`）**load 阶段就已构建好**（`set_wqkv_bf16`/`set_wgu_bf16`），prefill 完全可以直接用。

**方案**：
- QKV：prefill 调 `matmul_with_bf16_x(&h_bf16, wqkv_bf16, M, 1024, 4096)`，M 需 pad 到 64 的倍数（`select_config` M>32 → tile 64×64）；h_bf16 由 `rmsnorm_to_bf16`（`ops/rmsnorm.rs:650`，现只支持 M=1）扩展为通用 M 版；
- gate/up 同理（M, 1024, 6144）；
- 预期每层从 ~24-32 降到 ~14-18 dispatch。

**注意**：`rmsnorm_to_bf16` 现在按 M=1 的 pad 布局写（`transformer.rs:279-282` 传 `1, dim`），泛化到 M 时需同步改 `matmul_with_bf16_x` 的 m_pad 约定，避免 padding 行错位。

**验证**：每层 Q/K/V/gate/up 输出与现路径逐元素对比（复用 `transformer.rs` dbg dump），max_err < 1e-4（bf16 精度内）。

### 3. P0 — 删除冗余 `zero()`

**问题**：`bf16_matmul.rs:211-212`（`matmul_with_wt_bf16`）、`:250-251`（`matmul_with_bf16_x`）、`:355-356`（`dispatch_gemm_forward`）在 GEMM 前用 CPU 经 BAR 对 m_pad×n_pad 输出缓冲整块写零。64-token prefill 每层输出合计 ≈3MB，28 层 ≈ **90MB PCIe 写**。

**为什么可以删**：GEMM grid 按 `[m_pad, n_pad]` 全区域发射（`compute_grid_auto` + build_kernargs 传 n_pad 防越界，`bf16_matmul.rs:358-364`），每个输出字节都会被写。当前 `select_config`（`bf16_matmul.rs:289-298`）**不使用 split_k**，无累加读初始值。

**方案**：删除三处 `zero()`；若未来引入 split_k atomic 累加，改为按 `cfg.split_k > 1` 条件执行，避免再次踩 `docs/tile_ir_benchmark_实验记录.md` 记录的越界/未初始化坑。

**验证**：GEMM 正确性测试套件（`test_tile_ir_correctness`、`examples/test_gemm_correctness`）全 PASS；跑一次推理确认无语义回归。

### 4. P1 — gamma 只在 load 时转 f32

**问题**：safetensors 以 bf16 加载权重，而 RMSNorm/QK-norm kernel 读 f32 gamma。`rmsnorm.rs:349-358`、`qk_norm.rs:57-66`、`rmsnorm_to_bf16`（`rmsnorm.rs:665`）在**每次调用**都 `to_f32_vec()`（内部 `wait_idle` + D2H）再 `upload_f32`（H2D）。每层 4 次 × 28 层 = 112 次往返。

**方案**：`load_qwen3_into_model`（`ops/safetensors.rs:358`）加载时把所有 `*_norm.weight` 直接以 f32 buffer 存入模型（`Qwen3Config` 的 gamma 字段改持 f32 Tensor），推理路径删除 dtype 检查分支。gamma 推理期不变，这是纯浪费。

**验证**：`cpu_qk_norm`/`cpu_rmsnorm` 参考对比不变；prefill 总耗时 −(0.3~1ms)。

### 5. P1 — example 调试块加门控

**问题**：`examples/qwen3_infer.rs:61-92` 无条件再跑一遍完整 prefill（独立 KV cache）只为打印 top-10 logits，demo 的 prefill 计时因此翻倍，且误导性能数据。

**方案**：移入 `--debug-logits` flag 后才执行。

### 6. P1 — KV 写入批量化

**问题**：`transformer.rs:380` 每层调 `append_many`，其末尾 `synchronize()`（`kv_cache.rs:362`）导致 28 次独立 sync。`kv_cache.rs:385` 的 `append_many_batch` 已存在（注释明确写 "optimal prefill path"），但推理主路径没接。

**方案**：prefill 改为收集 28 层 K/V 后一次 `append_many_batch` + 一次 `wait_idle()`。需要把 K/V 张量暂存 28 份（28×2×M×1024×4B，M=512 时 ≈117MB，在 24GB VRAM 内可接受；或配合改进 1 在每层异步 submit 后层末统一等待，省掉暂存）。

**验证**：KV cache 内容与现路径逐元素一致（`read_k_layer`/`read_v_layer`，见 `ops/attention.rs:971-972` 用法）。

### 7. P2 — WMMA 分块 flash prefill

**问题**：`flash_attn_kernels.rs:205-283` grid = (head, query_row) 一对一，内层 `for_range(0, causal_end, 1)` 逐 KV 位置迭代：每位置 2 次 global 向量 load（K、V 各 512B/head）+ `wg_reduce_sum`（多趟 LDS）+ 6 次 LDS 读写 + barrier。M=512 时总 KV 流量 ≈ 8192 WG × ~256 平均迭代 × 1KB ≈ 2GB，且 LDS/barrier 密度极高。

**方案**：标准 tiled flash：query 按 64 行 tile、KV 按 64 位置 tile，tile 内 QK 用 WMMA（bf16，复用 gemm_gen 的 tile 基础设施），PV 用 WMMA；online softmax 在 tile 边界修正（现有 online 逻辑 `:255-269` 可保留，粒度从 1 位置 → 64 位置）。decode kernel 已验证 WMMA 路径可用（`build_flash_attn_decode_bf16`）。

**前置条件**：改进 1-6 完成后再做 —— 短 prompt 下它不是瓶颈，避免在错误的测量基准上评估。

**验证**：现有 `cpu_flash_attn_prefill` 参考（`flash_attn_kernels.rs:299`）+ `test_gpu_flash_attn_prefill_*` 系列，max_err 阈值对齐 decode 的 1e-4；M ∈ {64, 256, 512, 1024, 2048} 扫描对比新旧 kernel 耗时。

### 8. P2 — 采样避免全量 D2H

**问题**：`argmax.rs:101-166` 非 greedy（README 默认 T=0.7）每 token 下载全部 151936 logits（~594KB）到 CPU 做 softmax+top-p+采样。计算本身 trivial，代价是每 token 一次大 D2H 同步拷贝，序列化流水线。

**方案**（按收益排序）：
- 最小改动：GPU kernel 先算 top-64（复用 argmax_reduce 的分块归约框架，`argmax.rs:175`），CPU 只对 64 个 logit 做温度/softmax/top-p —— D2H 从 594KB 降到 ~1KB。top-p 截断落在 top-64 外的概率对 0.6B 模型可忽略，但需在文档中标注该近似；
- 严格版：GPU 全量 top-k + 归一化，CPU 只做最后一次随机数比较。

### 9. P2 — 修复 prefill embedding gather

**问题**：`embedding.rs:90-92` 注释写明 GPU gather kernel 有 "SSA compile issue with scalar program_id indices"，导致 prefill 走 `forward_cpu`（冷启动还会 622MB D2H 拉全表）。decode（M=1）走 GPU。

**方案**：参照 flash decode 的 workaround 思路（`flash_attention_decode_修复报告.md` 的 `(pid + tid - tid)` 强制 VGPR），把 gather kernel 的 pid 索引改走 VGPR 比较/算术路径，先 `#[cfg(test)]` 编译级验证再上 GPU 正确性对比。

---

## 明确不做（避免误修）

| 项 | 原因 |
|---|---|
| 优化 GEMM 算力 | 0.6B 的 prefill GEMM 太小，算力不是瓶颈；GEMM 效率优化对 2048³+ 基准（已有 105 TF）有意义，对推理无感 |
| flash prefill 的 causal 裁剪 | 已实现（`flash_attn_kernels.rs:237`），不是 2× 浪费 |
| VRAM 分配开销 | `alloc_f32` 走 BufferPool 2 的幂缓存 + sub_region（`gpu_context.rs:592`），无 per-op ioctl |
| tokenize/detokenize 上 GPU | 必须 CPU，成本可忽略 |

## 执行顺序与验收

```
阶段 1（1 天内，低风险纯收益）:  3 → 4 → 5
阶段 2（2-3 天，核心改造）:      1 → 2 → 6   （1 先小规模验证 buffer 生命周期）
阶段 3（按需）:                  8, 9
阶段 4（长 context 需求出现后）: 7
```

每阶段验收标准：

1. **正确性**：per-op GPU vs CPU 参考 max_err 不回归（现有 `to_f32_vec` 对比流程）；greedy 语义测试（"The capital of France is" × 50 tok）输出稳定；
2. **性能**：`qwen3_infer --profile-json` 出 trace，prefill tok/s 在 M ∈ {16, 64, 256, 512, 2048} 上逐档记录，改动前后同机同条件对比；
3. **回归**：`test_tile_ir_correctness`、`test_gemm_correctness`、flash attention GPU 测试套件全 PASS（`--test-threads=1`）。

目标（阶段 1+2 完成后）：64-token prefill 从当前估计的 ~15-30ms 降到 **5ms 以内**，decode 不受影响。

## 相关文档

- [[Qwen3_推理引擎_架构与实现]] — 推理流水线架构
- [[flash_attention_decode_修复报告]] — decode flash kernel 修复（含 T0 标量比较 bug workaround，改进 9 可参考）
- [[tile_ir_GPU_Hang_RootCause]] / [[Autotuner_VA回收根因修复_实验记录]] — 异步化（改进 1）前的必读风险记录
- [[GPU_BufferPool_LRU缓存_实验记录]] — 改进 1 的 buffer 生命周期审计依据
---

## 实施结果（2026-12-15）

> 状态：计划项已全部落地或等价解决；Qwen3-0.6B prefill + decode 均完成端到端实测与 HF 参考对比。

### 最终性能（Qwen3-0.6B, RX 7900 XTX, `qwen3_prefill_bench`, 3 次取最佳）

| prompt 长度 | 优化前基线* | 改动后 prefill | tok/s | 加速 |
|---:|---:|---:|---:|---:|
| 5 | ~100 ms (43 tok/s) | 9.85 ms | 508 | ~10× |
| 32 | — | 10.09 ms | 3171 | — |
| 64 | ~? (原计划目标 5 ms) | 12.31 ms | 5197 | — |
| 128 | — | 15.12 ms | 8467 | — |
| 256 | — | 23.11 ms | 11075 | — |
| 512 | 384.4 ms (1332 tok/s) | 46.45 ms | 11022 | ~8.3× |
| 1024 | 768.3 ms (1333 tok/s) | 130.54 ms | 7844 | ~5.9× |

*注：512/1024 的基线为阶段 1（buffer pool / 删 zero / 新 loader / GPU embedding）之后、融合+异步+新 flash 内核之前的实测值；5-token 基线为最初 `qwen3_infer` 实测（~100ms / 43 tok/s）。*

Decode：greedy 10.1–10.7 ms/tok（~93–99 tok/s），T=0.7/top-p 15.7 ms/tok；此前约 69.7 ms/tok。
模型加载：~3 min → ~5 s。

### 计划项落地情况

| # | 项 | 状态 | 实现 |
|---|---|:---:|---|
| 1 | prefill 异步化 | ✅ | `forward_inference` 拆为 wrapper+inner，per-layer `begin_defer_sync`/`end_defer_sync`（decode 同样启用）。配合 BufferPool async epoch 防止 in-flight buffer 被复用 |
| 2 | prefill 复用 decode 融合 | ✅ | 融合 QKV GEMM + `split_qkv_prefill`；融合 gate/up GEMM + `silu_gate_fused_to_bf16`；flash prefill / decode 直接输出 bf16；`rmsnorm_to_bf16` 泛化到任意 rows |
| 3 | 删除 GEMM 冗余 zero | ✅ | `matmul_with_bf16_x` / `matmul_with_wt_bf16` / `dispatch_gemm_forward` 用 `alloc_f32_uninit`；并扩展清理 add/split/embedding 及 padding-conditional zero |
| 4 | gamma f32 化 | ✅（已在 loader 实现） | 新 loader 保持 norm gamma 载入即 f32；推理路径不再做 dtype 转换 |
| 5 | example 调试块门控 | ✅ | `examples/qwen3_infer.rs` 增加 `--debug-logits`（默认跳过 debug prefill） |
| 6 | KV 写入批量化 | ✅（等价实现） | prefill 用 `append_many_async` 移除每层 `synchronize()`（依赖 AQL barrier 顺序 + 层末 wait）；decode `append_at_pos` 的 memcpy 在 defer epoch 内异步提交 |
| 7 | WMMA 分块 flash prefill | ✅（等价方案） | 未改 WMMA，改为 WG=32 单 wave 内核 + 寄存器携带 4 累加器/max/sum：为 BlockDSL/TileSSA 增加多累加器循环（`for_range_accs` / `ForAccs*`），每 KV 位置仅一次 wave reduce、零 LDS/barrier；head_dim=128 特化 |
| 8 | 采样去全量 D2H | ✅（等价方案） | 发现 host 读 VRAM BAR 仅 ~10.8 MB/s，新增 GTT 中转 + GPU memcpy 的 `read_bytes_fast`/`read_f32`（GTT CPU 读 ~13.5 GB/s）；非 greedy 采样每 token 594KB 读回由 ~55ms 降至 <1ms |
| 9 | 修复 prefill embedding gather | ✅ | 新增 `emb_gather_bf16_batch`（批量 GPU gather，pid 强制 VGPR 规避 SSA 标量索引问题），prefill 不再走 `forward_cpu` 全表 D2H |

### 额外关键优化（不在原计划内）

- **模型加载器 CPU 直读**：`load_qwen3_into_model` 改为从 safetensors 文件字节直接构造 f32 转置权重 / 融合 bf16 权重的单次上传，消除原来 1.4GB GPU→CPU 慢读（10.8 MB/s）。
- **BufferPool 真正接线**：`GpuBuffer` 增加 pool recycling；`runtime.alloc*` 的中间 buffer Drop 时回收而非每 op 3 个 KFD ioctl；async epoch 下延迟回收。
- **融合 QK-norm + RoPE**：预计算 cos/sin 表（`[max_pos, 2*half_dim]` f32，缓存在 `GpuRuntime.rope_tables`），新增 WG=32 单 wave 融合内核（head_dim=128），替代 qk_norm + rope 共 4 次 dispatch；qk_norm+rope 由 ~47ms 降至 ~1.7ms（L=512 sync profile）。
- **lm_head / 小 M GEMM 配置**：形状感知 `select_config_for`：lm_head 等小 M 宽 N 形状用 `64x64_k32`（~2.3× 提速）；M≤32 用 `32x64_k16`；final norm 只算最后一个 token 并融合到 lm_head GEMM。
- **多 GPU 环境兼容**：当前机器存在第二张 GPU（Navi 48，KFD node 2）时 `AMDKFD_IOC_RUNTIME_ENABLE` 会因该卡 MES 无响应超时；改为 best-effort 继续执行（目标卡 AQL dispatch 正常）。同时修复 Rust 1.99 下 `open` FFI 变参签名编译错误。

### 正确性验证

- 5-token prompt：引擎 top-10 logits 与 HuggingFace `transformers` (f32 CPU, Qwen3-0.6B) 完全一致，数值差 ~0.01（bf16 舍入/归约顺序）。
- 79-token prompt（触发 `m_pad=128` padding 路径）：top-10 token id 与顺序和 HF 完全一致，max logit 16.8214 vs HF 16.8200。
- 20-token greedy 生成："Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China" 与 HF 逐字一致。
- CPU 参考/编译测试：`cpu_qk_norm` (4)、`cpu_attention` (6)、`cpu_sample` (9)、`test_rope` (11, 修复了 GPU 测试缺失 rope_theta kernarg 的旧问题)、`test_kv_cache_read` (3)、`compiles` (41) 全部 PASS；新增 `test_embedding_gather_bf16_batch_compiles`、`test_flash_attn_prefill_w32_bf16_compiles`、`test_qk_norm_rope_compiles` PASS；GPU `test_gpu_flash_attn_prefill` (2)、`test_gpu_flash_attn_decode` (2) PASS。

### 剩余可做（后续）

- 超长 context（M ≥ 1024）时 flash prefill 的 O(M²) 仍占主导；若需继续提速，按原计划 #7 做 KV 分块 + WMMA（或 KV chunk 并行 + 二次归约）。
- decode 每 token 4 次 GEMM 仍为 memory-bound（权重 ~1.2GB/token），可考虑 decode 专用小 M 权重预取 / 更大 tile / 量化的后续工作。
- 新融合内核目前以端到端 HF 对齐 + 编译测试验证；可补独立 GPU 数值单测。
