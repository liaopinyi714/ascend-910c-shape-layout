#!/usr/bin/env python3
"""跨进程复跑 stride 对照（交错执行顺序），记录首轮与稳态。

用法（服务器 bench/t1 目录）:
  source ~/Ascend/ascend-toolkit/set_env.sh
  python3 bmm_repeat.py [rounds]
输出: bmm_repeat_20261211.csv
"""
import csv
import re
import subprocess
import sys

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
STRIDES = [4032, 4096, 4160]
ORDERS = [
    [4032, 4096, 4160],
    [4160, 4032, 4096],
    [4096, 4160, 4032],
    [4032, 4096, 4160],
    [4160, 4032, 4096],
]

rows = []
for r in range(ROUNDS):
    order = ORDERS[r % len(ORDERS)]
    for st in order:
        out = subprocess.run(
            ["./bmm_bench", "4032", "5", "512", "4096", "16", str(st)],
            capture_output=True, text=True).stdout
        m = re.search(r"median_ms=([\d.]+) first_ms=([\d.]+) steady_ms=([\d.]+)", out)
        if not m:
            print("parse fail:", out[-200:])
            continue
        rows.append({"round": r + 1, "order_pos": order.index(st) + 1, "stride": st,
                     "median_ms": m.group(1), "first_ms": m.group(2), "steady_ms": m.group(3)})

with open("bmm_repeat_20261211.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["round", "order_pos", "stride", "median_ms", "first_ms", "steady_ms"])
    w.writeheader()
    w.writerows(rows)
print(f"rows={len(rows)} -> bmm_repeat_20261211.csv")
