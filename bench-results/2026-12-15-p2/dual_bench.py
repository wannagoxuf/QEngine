#!/usr/bin/env python3
"""双激活（方案3 阶段2 / P2-A）首测工装 —— 单流基线 vs 驻留双流交替。

用途：在**停产后的容器里**跑一次（与 nc4_bench 同一纪律：nonce 打头、每轮重启容器、只看同一进程内相对值）。
它直接用 ctypes 调 libqdsv4.so 的 dual API（不走 HTTP），因为双激活是引擎级、不是请求级。

指标与口径：
  1) single   ：一条序列，prefill L 个合成 token，decode K 步（DSpark 按 create 参数），tok/s。
  2) dual-alt ：两条序列各 prefill 同一 prompt（slot0/slot1），然后严格交替 dual_step(0)/dual_step(1)，
                聚合 tok/s；同时把 slot0 的 token 流与 single 的前 K 步逐 token 对拍（正确性）。
  3) 回退路径 ：dual_begin/dual_prefill/dual_step 的负码原样打印（-2 = CtxNoRoom → 调度回退时间切片，
                不许 500）。

跑法（示例；--create 用与现役容器相同的引擎参数串，从 docker inspect 的 Cmd/env 里抄）：
  docker run --rm --gpus all -v /D/home/wannago/work/nc4-exp:/bench:ro IMAGE \
      python3 /bench/dual_bench.py --lib /app/server/libqdsv4.so \
      --create "--gguf /models/Maya-S --ctx 1048576 --dspark 1 --archive-gib 32" \
      --len 4096 --tokens 64

注意：
  - 两条序列各占 K/V 池的一半（1M 池 ≈ 每序列 512K 位置）：--len 别超过池的一半。
  - dual 只支持 greedy：脚本先 set_sampling(temp=0)；采样请求会被 -7 拒绝（调度回退）。
  - 本工装只量"驻留 + 交替"（当前引擎的 pass 仍是串行的）；真重叠（独立缓冲/流）在 P2-B。
"""
import argparse
import ctypes
import sys
import time


def bind(L):
    L.dsv4_create.argtypes = [ctypes.c_char_p]
    L.dsv4_create.restype = ctypes.c_void_p
    L.dsv4_max_ctx.argtypes = [ctypes.c_void_p]
    L.dsv4_max_ctx.restype = ctypes.c_int
    sig = {
        "dsv4_start": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)],
        "dsv4_step": [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int],
        "dsv4_reset": [ctypes.c_void_p],
        "dsv4_dual_begin": [ctypes.c_void_p],
        "dsv4_dual_end": [ctypes.c_void_p],
        "dsv4_dual_prefill": [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                              ctypes.POINTER(ctypes.c_int)],
        "dsv4_dual_step": [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int],
        "dsv4_dual_drop": [ctypes.c_void_p, ctypes.c_int],
        "dsv4_dual_pos": [ctypes.c_void_p, ctypes.c_int],
        "dsv4_set_sampling": [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float,
                              ctypes.c_ulonglong],
    }
    for f, a in sig.items():
        getattr(L, f).argtypes = a
        getattr(L, f).restype = ctypes.c_int


def make_ids(n, seed):
    # 确定性合成 token（只测吞吐/对拍；不做语义校验）。避开 0/1 等特殊 id 的极端用法。
    return [(seed * 37 + i * 13) % 100000 + 100 for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="/app/server/libqdsv4.so")
    ap.add_argument("--create", required=True, help="dsv4_create 的参数串（与现役容器相同）")
    ap.add_argument("--len", type=int, default=4096, help="每条序列的 prompt token 数")
    ap.add_argument("--tokens", type=int, default=64, help="每条序列的 decode 步数")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()

    L = ctypes.CDLL(a.lib)
    # 先把 dual 符号核一遍：旧 .so（未含 P2-A-4）会给出一句清楚的报错，而不是半路 AttributeError
    need = ["dsv4_dual_begin", "dsv4_dual_prefill", "dsv4_dual_step", "dsv4_dual_drop", "dsv4_dual_pos",
            "dsv4_dual_used", "dsv4_dual_end"]
    missing = [f for f in need if not hasattr(L, f)]
    if missing:
        sys.exit(f"libqdsv4.so 缺 dual 符号: {missing}（先用当前源码 `bash src/dsv4/build.sh` 重建 LIB=1 版本）")
    bind(L)
    h = L.dsv4_create(a.create.encode())
    if not h:
        sys.exit("dsv4_create failed")
    max_ctx = L.dsv4_max_ctx(h)
    out = (ctypes.c_int * 32)()
    ids = make_ids(a.len, a.seed)
    arr = (ctypes.c_int * len(ids))(*ids)
    reuse = ctypes.c_int(0)

    L.dsv4_set_sampling(h, 0.0, 1.0, 0, 0.0, a.seed)   # greedy（dual 的硬条件）

    # ---- 1) 单流基线（同一 prompt）
    t0 = time.perf_counter()
    first = L.dsv4_start(h, arr, len(ids), ctypes.byref(reuse))
    t1 = time.perf_counter()
    if first < 0:
        sys.exit(f"start failed: {first}")
    print(f"single prefill {a.len} tok: {t1 - t0:.3f}s, first={first}, reused={reuse.value}")
    single_toks = []
    t0 = time.perf_counter()
    for _ in range(a.tokens):
        n = L.dsv4_step(h, out, 32)
        if n < 0:
            sys.exit(f"single step code {n}")
        single_toks.extend(out[i] for i in range(n))
        if n == 0:
            break
    t1 = time.perf_counter()
    dt = t1 - t0
    single_rate = len(single_toks) / dt
    print(f"single: {len(single_toks)} tok / {dt:.3f}s = {single_rate:.2f} tok/s")
    L.dsv4_reset(h)

    # ---- 2) 双激活：两条序列驻留、严格交替
    r = L.dsv4_dual_begin(h)
    print(f"dual_begin -> {r}   (-4 graph on / -6 a sequence held / -1 non-ring)")
    if r != 0:
        print("DUAL_UNAVAILABLE（调度应回退时间切片）")
        return
    dual_ok = True
    for s in (0, 1):
        # C 签名：int dsv4_dual_prefill(void* p, int slot, const int* ids, int n, int* reuse_out)
        # → token 用**返回值**，reused 走指针；别按元组解包（restype 已设 c_int）
        t = L.dsv4_dual_prefill(h, s, arr, len(ids), ctypes.byref(reuse))
        ru = reuse.value
        print(f"dual_prefill slot{s} -> {t} (reused {ru})")
        if t < 0:
            dual_ok = False
            print("DUAL_PREFILL_FALLBACK（-2 = CtxNoRoom / -11 非环 / -13 驻留环 / -18 槽有活序列）")
            break
    if dual_ok:
        dual_toks = [[], []]
        t0 = time.perf_counter()
        for _ in range(a.tokens):
            for s in (0, 1):
                # C 签名：int dsv4_dual_step(void* p, int slot, int* out, int cap) → token 数走返回值
                code = L.dsv4_dual_step(h, s, out, 32)
                if code < 0:
                    print(f"dual_step slot{s} code {code}")
                    dual_ok = False
                    break
                dual_toks[s].extend(out[i] for i in range(code))
            if not dual_ok:
                break
        t1 = time.perf_counter()
        dt = t1 - t0
        tot = len(dual_toks[0]) + len(dual_toks[1])
        print(f"dual-alt: slot0 {len(dual_toks[0])} tok, slot1 {len(dual_toks[1])} tok, "
              f"total {tot} / {dt:.3f}s = {tot / dt:.2f} tok/s "
              f"(= {tot / dt / single_rate:.3f}x single)")
        # 正确性：slot0 的 token 流应与单流一致（DSpark 接受数一致 → 逐 token 相同）
        m = min(len(dual_toks[0]), len(single_toks))
        same = dual_toks[0][:m] == single_toks[:m]
        print(f"slot0 vs single: {m} tok compared, {'IDENTICAL' if same else 'DIFF'}"
              f"{'' if same else '  <-- 不许上线'}")
        if not same:
            for i in range(m):
                if dual_toks[0][i] != single_toks[i]:
                    print(f"  first diff at {i}: dual={dual_toks[0][i]} single={single_toks[i]}")
                    break
    for s in (0, 1):
        L.dsv4_dual_drop(h, s)
    print(f"dual_end -> {L.dsv4_dual_end(h)}")


if __name__ == "__main__":
    main()
