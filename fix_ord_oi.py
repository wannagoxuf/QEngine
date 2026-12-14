#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修复 dsv4.cu:7504 的 ord[] 聚合初始化错误：
   int ord[NCMAX] = {-1, -1, -1, oi}, no = 0;   （oi 硬编码在下标 3，NC=3 时 jj 循环读到 -1 → cards[-1] 崩溃）
改为与原版语义一致的显式填充：
   int ord[NCMAX] = {}, no = 0;
   <fill loop 不动>
   ord[no] = oi;    ← 在 fill 循环之后插入（no 此时 == NC-1）
"""
import re
import sys

P = "/D/home/wannago/work/qengine-src-dsv4nc4/src/dsv4/dsv4.cu"
s = open(P, encoding="utf-8").read()

OLD = ("int ord[NCMAX] = {-1, -1, -1, oi}, no = 0;   // the other cards first (theirs is the larger share)\n"
       "    for (int j = 0; j < NC; j++)\n"
       "        if (j != oi) ord[no++] = j;\n")
NEW = ("int ord[NCMAX] = {}, no = 0;   // the other cards first (theirs is the larger share), the owner last\n"
       "    for (int j = 0; j < NC; j++)\n"
       "        if (j != oi) ord[no++] = j;\n"
       "    ord[no] = oi;   // [dsv4-nc4-fix] 原版 oi 固定在 ord[NC-1]；聚合初始化写死下标 3 对 NC=3 是越界\n")

if OLD in s:
    s = s.replace(OLD, NEW, 1)
    open(P, "w", encoding="utf-8").write(s)
    print("fixed: ord[] owner-last restored")
elif NEW in s:
    print("already fixed")
else:
    raise SystemExit("pattern not found — inspect manually")

# 同类模式全库扫：聚合初始化里含 oi 的、以及 NC 相关的固定下标写法
for pat, tag in [(r"=\s*\{[^}]*oi[^}]*\}\s*[,;]", "aggregate-init containing oi"),
                 (r"\[-1\]", "literal -1 index")]:
    hits = [(i + 1, ln.strip()[:110]) for i, ln in enumerate(s.splitlines()) if re.search(pat, ln)]
    print(f"[scan {tag}] {len(hits)} 处")
    for ln, txt in hits:
        print(f"  L{ln}: {txt}")
