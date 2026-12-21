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
- `2d8f114` glimmer: 批量 decode 原型——8 路并发聚合 82 tok/s（单卡）---

# 二期：性能优化到极致（2026-12-21 续）

日期：2026-12-21 ｜ 分支：`glimmer-support` ｜ 承接一期（正确性达标、速度未达标）

## 11. 二期结论摘要（如实）

- **TP2 张量并行：落地**。Q/K/V/O+FFN 按头/中间维切分到两卡同时算 + all-reduce，权重 Q4_K 压缩态
  分片常驻（纯字节切片，零 dequant/requant，合规）。单卡→双卡 decode 带宽收益兑现（短 prompt
  45.2→57.4 tok/s；带宽上限探针 74.8 tok/s）。功能三件套全过。
- **decode attention 重写：落地（最大单项提速）**。旧 block-reduce 版每 KV 行 2 次 `__syncthreads`，
  长上下文下 sync 开销主导；重写为 warp 级 split-K（8 warp 分段、warp-reduce 点积、零 block sync、
  flash split 合并）。bench_conc 2454 tok 单流 **21.6→43.6 tok/s（+102%）**，逼近 llama.cpp 无投机
  53.5。
- **DFlash-2 投机解码：未接入（如实报告）**。见 §14 根因。
- **prefill FP8 / step-graph / W4A8 GEMV：未落地**。见 §14。
- **验收门槛（单流 ≥182 或 8 路 ≥325）：未达**。当前单流无投机 43.6（bench_conc 口径）/ 57.4（短
  prompt），距 182 差 3.2-4.2×；缺口主体是 DFlash-2（llama.cpp 的 130 即 DFlash 结果）。

## 12. 二期实现说明

### 12.1 TP2 张量并行（commit b4f9b0b）

- **权重切分（零转换，合规）**：q/gate/ffn_gate/ffn_up/lm_head 按行切（连续字节范围 `up_q4k_rows`）；
  attn_output/ffn_down 按 Q4_K 块列切（`cudaMemcpy2D` 块范围 `up_q4k_cols`）。Q4_K 块 256 列、所有
  切分点对齐块边界，切分是纯字节切片——**权重码不动、不写回、无 dequant→requant**。k/v 投影与 KV
  池复制（2 KV 头，GQA 需本地全量；复制代价 2×0.96 MB/层读，远小于 272 MB/层的切分权重）。
  `split_verify` 工具字节级验证两卡分片平铺 == 完整张量。
- **TP collective**：o_proj/ffn_down partial 的 all-reduce 融合残差加 + post-norm（`k_ar_reduce`：
  `resid += bf16(own+peer)`，`xn = rmsnorm(xb)*w`，与单卡链逐位同构）。传输用 `cudaMemcpyPeerAsync`
  P2P DMA（实测 GPU0↔GPU1 SM-store 26.3 GB/s）+ 双卡同步。
- **阶段交错发射**：forward/forward_batch 的层体改为"两卡共同完成一个子阶段"（attn→o_proj→AR→FFN→AR），
  保证 AR 时两卡 partial 均就绪、且 AR 的源（partial GEMM）已在默认 stream 完成。
- **修复的关键 bug**：attention kernel 输出 stride 原为常量 `NH_=32`，TP2 下 NH_loc=16 导致奇数行
  act 全零（行 stride 应为 NH_loc*128）；改为运行时 `nho` 参数。lm_head all-gather 组装原由两卡都写
  共享 full 缓冲（rank1 以反序 vocab 覆盖 rank0 的正确结果），改为仅 rank0 组装。

### 12.2 decode attention warp 级 split-K（commit 361f5da / 6e5b61b）

- 旧 `k_attn_dec`/`k_attn_dec_slot`：每 KV 行一次 128 维点积用 256 线程 block-reduce（2 次
  `__syncthreads`/行），2454 行 × 52 层 ≈ 25 万次 sync，长上下文下 sync 主导（948 tok 仅 32.9 tok/s）。
- 新方案：一个 block（256 线程 = 8 warp）per q head，KV 行 [lo,n) 切 8 段各归一 warp；warp 内 32 lane
  × 4 维点积 + `__shfl_xor` warp-reduce（**零 block sync**），各自 online softmax；8 段 partial 用
  flash-attention split 公式合并（`M=max m_w`，`L=Σ l_w·e^{m_w-M}`，`O=Σ o_w·e^{m_w-M}/L`）。8 warp
  并发读 8 段 KV，带宽重叠。per-warp partial 落共享内存（首版误用每线程局部数组致多数元素未写，已修）。
- batch 版（`k_attn_dec_slot`）同方案。

### 12.3 工程边界与设备可见性

- `main.cpp`/`server_glimmer.py`：启动期一次性 `CUDA_VISIBLE_DEVICES` 限制（libllama 的 `ggml_cuda_init`
  在 backend init 时枚举全部可见卡，之后改进程 env 无效；生产卡上会 OOM）。`GLIMMER_DEVICES` 支持
  逗号设备列表；C API 增 `glimmer_create2`（显式 main_file，目录含多个主模型时用）。

## 13. 二期实测（RTX 4090×2，unsloth UD-Q4_K_XL，temp=0）

口径：`bench_conc.py` + `/tmp/natural.json`（2435-2454 tok 混合自然文本），与基线同工具同 prompt。

| 配置 | QEngine 二期实测 | llama.cpp 基线（同机复测） | 备注 |
|---|---|---|---|
| 单流 decode，短 prompt（9 tok） | **57.4**（TP2）/ 45.2（单卡） | 54（无投机，单卡） | TP2 带宽收益 +27% |
| 单流 decode，长 prompt（2454 tok，bench_conc） | **43.6**（TP2，3 次均值） | 53.5（无投机，单卡） | attention 重写后 +102% |
| 单流 decode，DFlash 投机 | **未接入** | 130（双卡）/ 91.5（单卡） | 缺口主体 |
| 8 路聚合（server 串行口径） | 28.7 | 232（`-np 8` 真并发） | server 单锁串行，非真并发 |
| prefill（948 tok） | 1319 tok/s（TP2） | 4.1K | FP8 未落地 |
| 带宽上限探针（跳过 AR，仅测 TP2 计算） | 74.8（短 prompt） | — | AR 同步开销 ≈ 18 tok/s |

**llama.cpp 基线复测说明**（同机同模型，派单书 §2.3 口径复核）：单卡无投机 53.5、单卡 DFlash 91.5、
双卡层切分 DFlash 单流 ~100-107、双卡 8 路 ~111-232（口径敏感）。派单书引用的 130/232 在本人复测的
配置下未精确复现（130 接近双卡 DFlash 上界、232 需 `-np 8 -kvu` 满并发），**如实记录复测值**。

## 14. 差距根因与未落地项（如实）

**验收门槛未达**：单流 ≥182 需 DFlash-2（llama.cpp 的 130 = 无投机 54 × DFlash 增益 ~2.4）。
QEngine 无投机基础 43.6-57.4，即便 DFlash ×2.4 也仅 ~105-138，**距 182 仍差**——因为 QEngine 的
无投机基础本身低于 llama.cpp（43.6 vs 53.5，长上下文 AR 同步开销 + GEMV 效率）。

### 14.1 DFlash-2 未接入的根因

- **工程量**：草稿器 5 层完整 forward（fc 融合 5 个目标层残差 tap、two-tap grouped dynamic conv、
  非因果 block attention、GQA、rank-256/top-16 selector lattice）+ verify 融入 decode（k+1 行 batch
  verify + 接受逻辑）+ TP2 协同 + 草稿深度自适应。q27 的 DFlash kernel 与其 27B 模型深度绑定
  （`kDflHid=5120` 硬编码、SafeTensors/W4 打包加载），Glimmer 草稿器是 GGUF+Q4_K+6656 维，**全部需
  重写**，估算数千行。
- **数值对齐风险**：DFlash 的验收要求"输出与无投机逐 token 一致"（数学性质），且草稿器数值须与
  llama.cpp DFlash2 的 bf16 舍入点逐位对齐才能复现 ~24% 接受率；conv/selector 的舍入细节极易出错，
  错一处则接受率异常或输出不一致。本会话内完整做成功并验证的概率低。
- **诚实结论**：DFlash-2 是达标 182 的必经项，但超出本会话可靠交付范围。一期 §7 已给出路径，二期
  确认路径正确但工程量大。

### 14.2 其他未落地项

- **AR 异步化**：尝试过 device 侧 flag/cons P2P 协议（`k_ar_fused`），在本机 4090 + aikitoria P2P
  补丁下跨设备写可见性不可靠（DMA 版可靠、flag 版偶发竞态），回退到 DMA + 全设备同步的可靠版。
  AR 同步开销 ≈ 18 tok/s（NOAR 探针 74.8 vs 有 AR 57），是 TP2 带宽收益未完全兑现的主因。可靠
  异步化需要经得起验证的跨卡同步原语（event 跨设备 wait 在本机亦不可靠），留作后续。
- **W4A8 GEMV**：激活 per-token INT8 动态量化 + DP4A 未落地（decode 计算加速，预期单卡 45→~70）。
- **prefill FP8 + step-graph**：未落地（prefill 1319 vs 基线 4.1K；FP8 需验收门 top-1 ≥98% 对拍）。
- **8 路真并发聚合**：server_glimmer.py 是单序列锁，8 路请求串行排队（聚合 28.7 < 单流 43.6）；
  真并发聚合需 engine `step_batch` 路径的并发服务封装，未实现。llama.cpp 的 232 是 `-np 8` 真并发。

## 15. 二期功能正确性复验

| 项 | 结果 |
|---|---|
| Q4_K selftest（deq + GEMV vs host 参考） | 0 mismatch，PASS |
| 单卡回归（TP2 代码 ngpu=1 路径 vs 一期 v1） | 逐 token 一致（" Paris. The capital capital..."） |
| TP2 greedy 确定性（同 prompt 两次） | md5 相同 |
| TP2 vs 单卡 64-token 生成 | 逐字一致 |
| TP2 batch first token | 13796（与 llama.cpp 参考一致） |
| 双文件对拍（官方 Q4_K vs unsloth UD-Q4_K_XL） | 一期已验证 top-1 一致，二期 kernel 未动权重路径 |

## 16. 二期提交记录

- `b4f9b0b` glimmer: TP2 张量并行（M1）——Q/K/V/O+FFN 按头切两卡同时算+all-reduce
- `ee6a6d8` glimmer: .gitignore 排除 build_glimmer/
- `7ffdddb` glimmer: 清理 TP2 调试代码
- `361f5da` glimmer: decode attention 重写为 warp 级 split-K（M2a 长上下文提速）
- `6e5b61b` glimmer: batch decode attention 升级 warp 级 split-K

## 17. 二期回滚

- 分支隔离同一期：`glimmer-support` 分支 + `qengine-glimmer` worktree，未动主仓/其他 worktree/生产容器/模型文件。
- 回滚到一期：`git checkout fad9ca5 -- src/models/glimmer/`（一期里程碑1报告点）。
- 生产服务：二期测试期间 llama.cpp Glimmer 服务（12347/12350-12352/12360-12361/12370-12372）均已停止，
  **按派单书不再恢复**（主人弃用 llama.cpp 生产）；QEngine server 为测试临时起停。