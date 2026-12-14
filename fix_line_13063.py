#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 dsv4.cu:13063 精确修回原貌：
   for (int k = 0; k < (int)E->cards.size(); k++) {:   // success unless ...
-> for (int k = 0; k < (int)E->cards.size(); k++) {   // never recorded: success unless ...
只改前缀，避开含撇号的整行替换。
"""
P = "/D/home/wannago/work/qengine-src-dsv4nc4/src/dsv4/dsv4.cu"
OLD = "k++) {:   // success unless that card"
NEW = "k++) {   // never recorded: success unless that card"

s = open(P, encoding="utf-8").read()
if OLD in s:
    s = s.replace(OLD, NEW, 1)
    open(P, "w", encoding="utf-8").write(s)
    print("fixed")
elif NEW in s:
    print("already fixed")
else:
    raise SystemExit("pattern not found — check line 13063 manually")
