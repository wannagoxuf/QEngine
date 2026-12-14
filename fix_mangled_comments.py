#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扫描并修复 NC=4 分叉里"行尾注释被吞并"的编译错误（v2：散文子串匹配 + 全量可疑行输出）。

判定：分叉某行形如 `<代码>: <散文>`（代码后直接跟冒号+英文散文），且该散文在原文件的
      注释文本里出现过 —— 即注释符 // 被改写脚本吃掉。
修复：在散文前插入 "   // "。
用法：python3 fix_mangled_comments.py <repo> [--apply] [--list-all]
"""
import difflib
import os
import re
import sys

REPO = sys.argv[1] if len(sys.argv) > 1 else "/D/home/wannago/work/qengine-src-dsv4nc4"
APPLY = "--apply" in sys.argv
LIST_ALL = "--list-all" in sys.argv
ORIG = "/D/home/wannago/work/qengine-src"
FILES = ["src/dsv4/dsv4.cu", "src/dsv4/dsv4.h", "src/dsv4/dsv4_kernels.cuh"]

SUSPECT = re.compile(r"^(\s*[^/]*?[;{})\s])(:\s+[A-Za-z][A-Za-z0-9 ,'\-()./]*)$")


def comment_blob():
    parts = []
    for f in FILES:
        p = os.path.join(ORIG, f)
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                idx = ln.find("//")
                if idx >= 0:
                    parts.append(ln[idx + 2:].strip())
    return "\n".join(parts)


def scan(path, blob):
    op = os.path.join(ORIG, path)
    np_ = os.path.join(REPO, path)
    if not (os.path.exists(op) and os.path.exists(np_)):
        print(f"[skip] {path}")
        return 0, []
    with open(op, "r", encoding="utf-8", errors="replace") as f:
        old = f.readlines()
    with open(np_, "r", encoding="utf-8", errors="replace") as f:
        new = f.readlines()
    hits, suspects = [], []
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        for j in range(j1, j2):
            line = new[j].rstrip("\n")
            m = SUSPECT.match(line)
            if not m:
                continue
            prose = m.group(2).lstrip(": ").strip()
            rec = (j + 1, line, prose)
            suspects.append(rec)
            if prose and prose in blob:
                hits.append(rec)
    print(f"[scan] {path}: 命中 {len(hits)} 处（可疑形态共 {len(suspects)}）")
    for ln, line, prose in hits:
        print(f"  ★ L{ln}: {line.strip()[:120]}")
    if LIST_ALL:
        for ln, line, prose in suspects:
            if (ln, line, prose) not in hits:
                print(f"  ? L{ln}: {line.strip()[:120]}")
    if hits and APPLY:
        out = []
        hitmap = {ln: prose for ln, _, prose in hits}
        for i, line in enumerate(new, 1):
            if i in hitmap:
                prose = hitmap[i]
                raw = line.rstrip("\n")
                idx = raw.rindex(prose)
                head = raw[:idx].rstrip()
                line = f"{head}   // {prose}\n"
                print(f"  ✓ L{i} 已修复")
            out.append(line)
        with open(np_, "w", encoding="utf-8") as f:
            f.writelines(out)
    return len(hits), suspects


if __name__ == "__main__":
    blob = comment_blob()
    print(f"[blob] 原注释文本 {len(blob)} 字符")
    total = 0
    for f in FILES:
        n, _ = scan(f, blob)
        total += n
    print(f"[done] 共 {total} 处；APPLY={APPLY}")
