# Qwen3-4B prefill 的 GQA 优化

在 RX 7900 XTX（gfx1100）上，BF16 输出路径对 32 个 Q 头、8 个 KV 头、head_dim=128 且本次查询长度至少 512 的输入启用分组内核。设置 `T0_FA_BASELINE=1` 可恢复旧路径。其他形状和 decode 沿用原调度。

每个 wave32 处理同一行内共享 KV 的 4 个 Q 头。每次迭代只读一份 FP32 K 和 V，4 个头各自维护在线 softmax 的最大值、分母和加权和。保留原来的点积归约顺序与 `pos + row + 1` 因果边界，无额外全局缓冲区。每个 KV 头的读取指令数下降到原来的四分之一，实际显存流量还取决于缓存命中率。计算复杂度仍为二次方。

## Qwen3-4B 实测

对照 [P0 基线](../qwen3-4b-p0/README.md)。端到端为稳态中位数，FA 为 36 层分段计时之和，单位均为 ms。32 至 1024 取 10 次，2048 和 4096 取 3 次。

| token | 原端到端 | 新端到端 | 加速比 | 原 FA | 新 FA |
|---:|---:|---:|---:|---:|---:|
| 32 | 26.25 | 26.29 | 1.00× | 2.107 | 2.118 |
| 64 | 30.72 | 30.63 | 1.00× | 3.89 | 3.904 |
| 128 | 41.13 | 41.30 | 1.00× | 7.515 | 7.524 |
| 256 | 72.85 | 72.64 | 1.00× | 19.83 | 19.796 |
| 512 | 169.03 | 143.26 | 1.18× | 65.529 | 41.438 |
| 1024 | 448.36 | 315.73 | 1.42× | 266.377 | 132.952 |
| 2048 | 1653.33 | 979.90 | 1.69× | — | — |
| 4096 | 6065.87 | 3081.69 | 1.97× | — | — |

[常规长度](prefill.txt)和[长上下文](long.txt)的 8 组 logits 哈希和 top 10 均与 P0 一致。常规长度每组额外校验 10 次完整 logits，长上下文仅比较首末两次。另在 [512 和 1024](stress.txt) 各额外校验 15 次。4096 的设备显存峰值仍为 10472 MiB。[0.6B 冒烟测试](smoke.txt)走原路径。

## 验证方法

[单层微基准](sweep.txt)用固定种子的 FP32 输入，heads 表示单个 wave 负责的查询头数，1 为旧内核。每组预热 4 次，取 11 次同步 dispatch 的主机耗时中位数。每个输出与旧内核做全量 BF16 字节比较，并用 CPU FP64 直接 softmax 抽查 3 个位置。7 组输入均通过，包括非零起始位置。256 token 时分组更慢，384 时有小幅收益，保守选择从 512 开启。

空缓存编译生成的 4 头内核与整模实测使用的缓存文件逐字节一致。1024 token 的 4 头内核另做 200 次完整输出回读，每次均与原始内核一致。编译日志有分配前虚拟寄存器编号超限提示，最终反汇编中单个 VGPR 操作数的最高编号为 v106。

初版将每个头的指数计算与加权累加紧挨着生成，单次比较通过，但固定输入反复运行时偶发连续 32 个 BF16 值不同。最终版先算各头的 softmax 系数，再加载 V，最后更新各头累加器。这个顺序在本机通过重复检查，尚未证明底层原因。编译器对无符号 arange >= 0 的 FP32 读取和 BF16 写入省去冗余掩码操作，非零下界仍保留掩码。

## 复现

在 `t0-gpu` 目录运行以下命令。端到端时间不含模型加载。分段计时包含主机提交与等待开销，不能直接相加作为端到端耗时。

```bash
cargo test --features rocm --lib -- w32_kernel_tests test_block_to_ssa_full_wave_memory_masks
cargo build --release --features rocm --example fa_sweep --example qwen3_prefill_bench
HOME="$(mktemp -d)" T0_FA_CHECKS=200 target/release/examples/fa_sweep
bench=target/release/examples/qwen3_prefill_bench
model=/mnt/public/models/Qwen3-4B
T0_CHECK_REPEATS=1 "$bench" --model-path "$model" --max-seq-len 1024 \
  --lengths 32,64,128,256,512,1024 --profile --repeats 10
T0_CHECK_REPEATS=1 "$bench" --model-path "$model" --max-seq-len 1024 \
  --lengths 512,1024 --profile --repeats 15
"$bench" --model-path "$model" --max-seq-len 4096 --lengths 2048,4096 --repeats 3
"$bench" --model-path /mnt/public/models/Qwen3-0.6B --max-seq-len 512 --lengths 512 --repeats 3
```

## 已知问题（与本优化无关）

2026-12-16 独立复跑本套件：空缓存编译的 4 头内核与整模缓存文件再次逐字节一致，4B 全部 8 个
长度哈希、T0_CHECK_REPEATS 重复校验及 ~300 次额外比较全部通过。最后一条 0.6B 冒烟命令约 5%
概率触发 `unstable logits at M=512`：这是 committed HEAD 上同样复现的先存非决定性问题（M=512
特异，M≤256 为 0/900），与 FA GQA 优化无关，详见
[Qwen3_0.6B_prefill非决定性_调查记录](../Qwen3_0.6B_prefill非决定性_调查记录.md)。
冒烟失败时先复跑确认，不要归因于 FA 改动。
