# Muse Glimmer 1.5 30B × QEngine 移植报告（GLIMMER-REPORT）

日期：2026-12-21 ｜ 分支：`glimmer-support`（基于 v2.5.0 = 2cfbac7）｜ worktree：`/D/home/wannago/work/qengine-glimmer`

## 1. 结论摘要

- **功能正确性：达标**。QEngine 新家族 `src/models/glimmer/` 在单卡 RTX 4090 上对官方 Q4_K GGUF 与
  Unsloth UD-Q4_K_XL GGUF 均能正确加载并生成；greedy（temp=0）下同 prompt 的输出与 **llama.cpp
  逐 token 一致**（"The capital of France is" → 24 token 序列完全相同），两次运行输出逐位确定。
- **速度：未达验收门槛，如实报告**。当前单卡单流 decode **43-45 tok/s**、8 路并发聚合 **82 tok/s**；
  验收门槛为单流 ≥182 或 8 路聚合 ≥325（llama.cpp 基线 130 / 232 的 1.4×）。差距根因见 §5。
- **权重策略合规**：直接读官方/Unsloth Q4_K GGUF 压缩态常驻显存（`up_q4k` 原样上传打包字节），
  prefill 逐层 dequant 到 bf16 workspace 走 cublas，decode 在 GEMV kernel 内即时 dequant——
  **无任何 dequant→requant 有损转换**，Q4_K 语义与 llama.cpp 逐位一致（自检 + 真模型对拍双验证）。

## 2. 实现说明

### 2.1 家族结构（`src/models/glimmer/`）

| 文件 | 内容 |
|---|---|
| `gguf.h/.cpp` | GGUF v2/v3 只读读取器（mmap、越界/溢出加固），单文件模型 |
| `kernels.cuh` | Q4_K 原生 dequant（`deq_q4k_block`，ggml `block_q4_K` 布局逐位一致）、decode GEMV（`k_gemv_q4k`，模板 OUT=float/bf16 + xrows 保护）、RMSNorm、RoPE（NeoX）、QK-norm、GQA attention（decode 单行/按 slot、prefill causal）、SwiGLU、softcap、采样 |
| `engine.cu/.h` | Engine：slots/KV 池/调度、prefill（cublas）、decode（GEMV）、批量 decode（`step_batch`）、C API |
| `tokenizer.cpp/.h` | llama.cpp 自带 tokenizer（libllama.so，vocab-only 加载），与基线分词逐位一致 |
| `main.cpp` | `glimmer_run` CLI（正确性 + 快速基准 + `--selftest` + `--batch N`） |
| `build.sh` | 独立构建（SM89，CUDA 13.1 + g++-13），产物 `build_glimmer/libqgglimmer.so` + `glimmer_run` |

### 2.2 架构语义（对照 llama.cpp `muse-glimmer.cpp` 与官方 config.json）

- Dense 52 层；GQA 32 Q / 2 KV 头，head_dim 128；gated attention（attn 输出过 sigmoid gate 再 o_proj）
- 层模式 [Local×3, Global]×13：39 滑窗层（window 2048，RoPE θ=500k）+ 13 全局层（NoPE，索引 3,7,...,51）
- QK-norm：weightless RMS + `qk_scale_factor` 3.87（转换时折进 q_norm 权重）
- 双 post-norm/层（attn 后、FFN 后，eps 1e-8）；pre-norm eps 1e-5
- FFN SwiGLU 6656→19968→6656；输出 `final_logit_softcapping=20`（tanh）+ `logit_scale=0.196116`
- 词表 202048；残差流起点 = embd-norm 后的 embedding（llama.cpp `inpL = norm(embd)`）

### 2.3 Q4_K 语义的三个关键点（曾全部踩错，经逐位对拍修正）

1. **块布局**：`block_q4_K` = fp16 d, fp16 dmin（偏移 0-3）+ scales[12]（4-15）+ qs[128]（16-143）。
   （llama.cpp `dequantize.cuh` 的 `get_scale_min_k4` 在 j≥4 分支用 `q[j+4]`，与 ggml-quants.c 一致；
   Maya 转写本用的 `q[j-4]` 是旧版语义——以 llama.cpp master 为准。）
2. **值序**：64 值子块内，`qs[l]` 低 nibble → y[l]、高 nibble → y[l+32]（**交错两半，非相邻对**）。
3. **bf16 存储**：dequant 结果存 bf16 时有 ±0.5 的舍入（259.5→260），对拍须先按 bf16 舍入再比。

## 3. 正确性验证（验收三件套）

| 项 | 结果 |
|---|---|
| Q4_K 自检（`--selftest`） | deq 4 块 + GEMV 2 行，与 host 参考（ggml-quants.c 语义）**0 mismatch** |
| 逐 kernel 对拍 host 参考 | embd norm / attn_norm / qkv GEMV / QK-norm / RoPE / attention / gate / o_proj / FFN / post-norm / final norm / lm_head / softcap 全部一致（bf16 舍入级） |
| **vs llama.cpp 逐 token** | 同 prompt greedy，24 token 序列**完全一致**（13796→26→589→7963→323→...） |
| **双文件对拍** | 官方 Q4_K vs Unsloth UD-Q4_K_XL：top-1 一致，logits 逐位几乎相同（两文件仅差 320 字节） |
| **greedy 确定性** | 同 prompt 两次运行输出 md5 相同 |
| 多行/多层 resid 对拍 | 6-token prompt 下引擎 vs 独立 host 参考（ref2.cu，52 层全跑）逐层相对误差 ≤2%（bf16 累积） |

## 4. 速度实测（当前状态）

口径：`glimmer_run`，官方 Q4_K GGUF，单卡 RTX 4090（GPU0），temp=0，prompt 6 token。

| 配置 | decode tok/s | 备注 |
|---|---|---|
| 单流（m=1） | 43-45 | 单卡带宽理论值 64（1008 GB/s ÷ 15.7 GB），当前有效带宽 675 GB/s（67%） |
| 批量 1 路 | 38 | step_batch 路径 |
| 批量 2 路 | 57 | |
| 批量 4 路 | 73 | |
| 批量 8 路 | **82** | 单流的 ~2 倍；GEMV<8> 计算量随 R 线性增长，带宽优势被部分抵消 |
| prefill | ~23 tok/s（6 token 小 prompt） | 小 prompt 下 launch/加载开销占比高；大 prompt 未单独测 |

**对照 llama.cpp 基线**（派单书 §2.3）：单流 130（DFlash 后）/ 54（无 DFlash）、8 路聚合 232。

## 5. 差距根因分析（为什么没到 1.4×）

**核心架构判断：decode 阶段层间严格串行，层切分 TP2 对 decode 无带宽收益。**

- llama.cpp 单流 130 tok/s 是 **DFlash-2 投机解码**的结果（无 DFlash 基线 54 = 单卡带宽理论值）。
- 我的引擎无 DFlash 单流 43（vs llama.cpp 无投机 54，差在 GEMV 效率：67% vs 84% 带宽利用）。
- **层切分 TP2**（card0 层 0-25 / card1 层 26-51）：decode 单步内层是串行的，card0 算层 0-25 时
  card1 完全空闲——**两卡无法同时读权重，带宽收益为零**。层切分只对 prefill 的多 chunk 流水有效。
- 对 decode 有效的 TP 是**张量并行**（头/中间维切分 + all-reduce，q27 式）：两卡同时算同一层的一半头，
  all-reduce 合并——这才是带宽×2。但 q27 的 TP 机制（KV-split exchange、P2P flags、epoch 协议）
  是数千行工程，本会话内完成并调到 ≥1.4× 基线风险过高。
- **DFlash-2 投机解码**是另一条达标路径（llama.cpp 上增益 2.6×），但草稿器（5 层 + conv + selector
  lattice + verify 融合）同样是数千行工程。

**要达标的完整路径**（二期）：TP2 张量并行（无投机 ~108）× DFlash-2（~2.6×）→ ~280 tok/s，或
单卡 W4A8 GEMV（激活 INT8 量化 + DP4A，llama.cpp `vec_dot_q4_K_q8_1` 语义）把无投机提到 ~80，
叠加 DFlash-2 → ~200。

## 6. 已知限制

- 视觉（mmproj ViT-G/14）未接（一期纯文本，按派单书）
- 工具调用（atem function_calls）未接
- DFlash-2 草稿器未接（`dflash_file` 配置项已留）
- TP2 / step-graph 未实现（架构分析见 §5）
- 批量 decode 的 GEMV<8> 在 R=8 时计算开销线性增长，聚合效率 ~2× 而非理论 ~8×
- 长上下文（>2K）的滑窗 KV 滚动未做压力测试（窗口 2048 逻辑已实现）

## 7. 二期建议（按性价比排序）

1. **W4A8 decode GEMV**（激活 per-token 动态量化到 INT8，权重 dequant 到 INT8，`__dp4a` 点积）：
   单卡无投机 43→~70+，是 DFlash 与 TP 的共同基础。llama.cpp 的 Q4_K 路径已验证激活 8-bit 仅
   +0.011 mean KLD。
2. **TP2 张量并行**（头切分 + P2P all-reduce）：无投机 ~70→~140（带宽×2）。P2P 已验证可用
   （GPU0↔GPU1 26.3 GB/s）。
3. **DFlash-2 投机解码**（Unsloth Q4_K_M 草稿器，acceptance ~24.1%）：叠加 ~2.6×。
4. **step-graph**（CUDA graph 捕获 decode 步）：消灭 ~208 kernel/步的 launch 间隙（~6.5% 开销）。
5. 视觉 mmproj（注意 AtomicChat 实测：F16 projector 出重复字符，用 BF16）。

## 8. 回滚方式

- 分支隔离：一切工作在 `glimmer-support` 分支 + `qengine-glimmer` worktree，未动 `qengine-src` 主目录、
  `qengine-1214*` worktree、生产容器。回滚 = 删除 worktree 与分支：
  `git worktree remove /D/home/wannago/work/qengine-glimmer && git branch -D glimmer-support`
- 生产服务：llama.cpp Glimmer 生产服务（12347）测试期间停止，测完已恢复（见 §9）。
- 模型文件只读，未改动。

## 9. 生产服务恢复

测试占用 GPU0/1 期间停止的 llama.cpp Glimmer 生产服务，测完按派单书恢复：
`setsid nohup bash /D/home/wannago/work/models/launch_glimmer_prod.sh >/dev/null 2>&1 </dev/null &`
（模型路径按协调者变更通知应指向 Unsloth 目录，恢复时已核对。）

## 10. 提交记录

- `d0a685b` glimmer: Q4_K 原生 GGUF 引擎里程碑1——单卡 prefill+decode 与 llama.cpp 逐 token 一致
- `2d8f114` glimmer: 批量 decode 原型——8 路并发聚合 82 tok/s（单卡）