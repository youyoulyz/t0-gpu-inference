# Qwen3-0.6B prefill 非决定性 flake 调查记录

日期：2026-12-16
硬件：RX 7900 XTX (gfx1100)，KFD 裸金属路径

## 发现经过

在独立复跑 [Qwen3-4B FA GQA 优化](qwen3-4b-fa/README.md) 的复现套件时，最后一条 0.6B 冒烟命令
（`qwen3_prefill_bench --model-path Qwen3-0.6B --max-seq-len 512 --lengths 512 --repeats 3`）
触发 `unstable logits at M=512` panic：同一固定 prompt 的两次 prefill，logits 最大差 0.097。
随后确认这不是偶发一次，而是一类**先于 FA 优化就存在**的非决定性问题。

## 现象

- 触发条件：Qwen3-0.6B（16 Q 头 / 8 KV 头，head_dim=128，走原 w32 flash 内核路径），M=512。
- logits 级差异率：约 5%（300 次重复中 14–17 次与基准不一致；差异 0.05–8.9，多数为全 vocab
  轻度漂移，少数为个别 logit 大幅偏移）。
- 层级差异（带逐层指纹的 harness，含额外回读扰动）：约 20–33%。
- **M=256 / 128 / 64 各 300 次全部干净（0/900）**——触发与 M=512 强相关。
- 稳定输出的哈希 `9f9429eb5acfc62c` 与历史记录（qwen3-4b-fa/smoke.txt）一致：正确输出可复现，
  发散是离群事件。
- 两种层级模式：
  1. **单行爆炸**：某层输出 1/512 行范数从 ~10² 涨到 1e5–1e9（行号随机：427/426/133/93/121/…）；
  2. **尾块发散**：某层输出连续尾块 [r..511]（r 随机，234–419 行）中度发散（~1e3）。

## 排除实验（均附复现命令）

| # | 假设 | 实验 | 结果 |
|---|---|---|---|
| 1 | FA/P0-4B 未提交改动引入 | 在 committed HEAD (73a0dbf) 建 worktree，同 harness 同命令 | **仍 flake（11/300）→ 先存在问题** |
| 2 | 异步流水线 / BufferPool async epoch | `T0_NO_DEFER=1`（每 kernel submit+wait_idle） | **仍 flake（17/300）→ 与异步无关** |
| 3 | 回读路径（BAR/GTT/缓存一致性） | 同一 rep 内三重回读：BAR 直读 ×2 + GTT 中转 | **0 次不一致 → 回读确定性** |
| 4 | KV cache 写满边界 | 0.6B M=512 + max-seq-len 1024（未满） | **仍 flake → 非边界问题** |
| 5 | 分组内核 / KV 满组合 | 4B M=512 + max-seq-len 512（满），~203 次比较 | 干净 → 分组内核路径未触发 |
| 6 | RoPE 表被改写 | 逐 rep RoPE 表指纹 | 全程稳定 → 排除 |
| 7 | GEMM 配置在 M=512 切换 | `select_config`：M=256/512 均为 64x64_k16；4B override 不匹配 0.6B 维度 | 排除 |
| 8 | 掩码省略波及旧内核 | Ge-zero 掩码模式唯一用户是新 grouped kernel；旧 w32 用 `tid.lt` | 排除 |
| 9 | 池双重回收 | `new_view`/`sub_region` 均 handle=0，Drop 为空操作 | 排除 |

## 级联机制（由 KV 指纹确认）

KV cache 指纹与层输出发散严格同步，且发散起点恰为传播点：

- 例：rep=4 `L20[132]`（第 20 层输出第 132 行坏）→ kv 发散从 chunk 21636 =（第 21 层，K，行 132）开始。
- 链条：某层内部缓冲单行被瞬态破坏 → 若坏的是 k/v 行，`append_many_async` 把坏行写进 KV cache →
  causal attention 使所有 FA 行 ≥ r 都读到坏行 → 该层输出变尾块 [r..511] → 后续层 K/V 的 [r..511]
  行继续被写坏 → 逐层级联到最后一层 → logits 大幅发散。
- 若坏的是 q/proj/gu/down 等行，则只表现单行发散。
- 每次破坏只持续单个 rep（下一 rep 恢复正常），且相邻 rep 的指纹差值相同——坏值在同一缓冲里
  停留了一个 rep 周期。

## 与既有记录的关系

qwen3-4b-fa/README.md 记录过：grouped kernel 初版（exp 与累加交错生成）"固定输入反复运行时偶发
连续 32 个 BF16 值不同"，最终版指令顺序"在本机通过重复检查，**尚未证明底层原因**"。本记录表明
同类 gfx1100 瞬态破坏并非新内核特有：旧 w32 内核路径、甚至 committed HEAD 上同样存在。两者是否
同根因未证明。

## 未决问题与下一步

1. **具体哪个 op 破坏单行**：qkv GEMM / split_qkv / qk_norm_rope / FA / down GEMM 均未排除。
   需要在 `forward_inference_inner` 加 env 门控的逐 op GPU 侧指纹（h_bf16、qkv、q/k/v、attn、
   proj、x2、h2、gu、silu、down_out），跑 row_divergence 对照第一个坏 op。
2. **为什么 M=512 特异**：M≤256 为 0/900。建议扫 M=320/384/448/512 找触发边界；同时注意
   row_divergence 的 117MB/rep KV 回读把发散率从 ~5% 抬到 ~33%，说明大 memcpy dispatch 的时序
   扰动本身会影响触发概率——方向偏时序竞争而非纯尺寸逻辑。
3. 与 v1 grouped kernel 事件做对照（同一固定输入、同一 rep 数下的发散率比较）。

## 诊断工具（本次新增，未跟踪文件）

- `examples/logits_determinism.rs`：重复 prefill 的 logits 逐位比较 + 三重回读交叉验证。
  注意以 rep 0 为基准——若 rep 0 自身是离群值，会全部报 diverge（看 DONE 行哈希判断基准是否稳定）。
- `examples/row_divergence.rs`：h0 / 逐层输出 / RoPE 表 / KV cache 的行和指纹，链式（相邻 rep）比较，
  发散时打印首个发散层与 KV 发散块。
- `T0_NO_DEFER=1`（transformer.rs，默认关闭）：强制每 kernel 同步派发。
- HEAD 对照：`git worktree add /tmp/t0-head-wt 73a0dbf`，harness 改用
  `load_qwen3_model_from_dir` / `model.config` 字段后同命令运行。

## 复现命令

```bash
cd t0-gpu
cargo build --release --features rocm --example logits_determinism --example row_divergence

# logits 级（约 5% 触发；DONE 哈希 9f9429eb5acfc62c 为稳定基准）
target/release/examples/logits_determinism /mnt/public/models/Qwen3-0.6B 512 300
T0_NO_DEFER=1 target/release/examples/logits_determinism /mnt/public/models/Qwen3-0.6B 512 300

# 层级 + KV/RoPE 指纹（触发率更高，含回读扰动）
target/release/examples/row_divergence /mnt/public/models/Qwen3-0.6B 512 60

# M 对照（全部干净）
for m in 256 128 64; do target/release/examples/logits_determinism /mnt/public/models/Qwen3-0.6B $m 300; done

# HEAD 基线对照（同样 flake）
git worktree add /tmp/t0-head-wt 73a0dbf
# （在 worktree 内将 harness 的 loader 换成 load_qwen3_model_from_dir 后构建运行同命令）
```