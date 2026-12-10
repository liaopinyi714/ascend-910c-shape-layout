#!/usr/bin/env python3
"""MobileNetV2 真实调用轨迹：torch_npu + torch.profiler，记录每个 Conv2d 的
输入/权重形状、NPU 时间与占比，重点找 C_out=96 的 14x14 阶段。

运行（服务器）：
  source ~/Ascend/ascend-toolkit/set_env.sh
  PYTHONHOME=/usr TORCH_DEVICE_BACKEND_AUTOLOAD=0 /usr/bin/python3.12 mobilenetv2_trace.py
"""
import csv
import torch
import torch_npu
import torchvision
from torchvision.models import mobilenet_v2

torch.npu.set_device(0)
model = mobilenet_v2(weights=None).eval().to("npu")
x = torch.randn(1, 3, 224, 224).to("npu")

shapes = []
def _hook(m, inp, out):
    shapes.append((tuple(inp[0].shape), tuple(m.weight.shape)))
for m in model.modules():
    if isinstance(m, torch.nn.Conv2d):
        m.register_forward_hook(_hook)

for _ in range(3):
    model(x)
torch.npu.synchronize()

try:
    from torch.profiler import profile, ProfilerActivity
    activities = [ProfilerActivity.CPU, ProfilerActivity.NPU]
except AttributeError:
    profile = torch_npu.profiler.profile
    ProfilerActivity = torch_npu.profiler.ProfilerActivity
    activities = [ProfilerActivity.CPU, ProfilerActivity.NPU]

import time
torch.npu.synchronize()
_t0 = time.perf_counter()
for _ in range(10):
    model(x)
torch.npu.synchronize()
_t1 = time.perf_counter()
print(f"model_ms_per_iter={( _t1 - _t0) / 10 * 1000:.3f}")

shapes.clear()
with profile(activities=activities) as prof:
    model(x)
    torch.npu.synchronize()

import json

prof.export_chrome_trace("/tmp/mnv2_trace.json")
data = json.load(open("/tmp/mnv2_trace.json"))
evs = [e for e in data if e.get("ph") == "X" and "Conv2dWithFlag" in str(e.get("name", ""))]
evs.sort(key=lambda e: float(e.get("ts", 0)))
rows = []
for (inp, w), e in zip(shapes, evs):
    rows.append({
        "op": e.get("name", ""),
        "input_shape": str(inp),
        "weight_shape": str(w),
        "npu_time_us": round(float(e.get("dur", 0.0)), 3),
    })

total = sum(r["npu_time_us"] for r in rows)
print(f"conv_events={len(rows)} conv_total_us={total:.1f}")
print(f"{'input':28s} {'weight':24s} {'npu_us':>10s} {'pct':>7s}")
for r in rows:
    pct = 100.0 * r["npu_time_us"] / total if total else 0.0
    print(f"{r['input_shape']:28s} {r['weight_shape']:24s} {r['npu_time_us']:10.1f} {pct:6.1f}%")

with open("mobilenetv2_npu_trace_20261211.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["op", "input_shape", "weight_shape", "npu_time_us"])
    w.writeheader()
    w.writerows(rows)

# 96 通道阶段汇总
def _first_dim(shape_str):
    m = __import__("re").search(r"\((\d+)", shape_str)
    return int(m.group(1)) if m else -1

c96 = [r for r in rows if _first_dim(r["weight_shape"]) == 96]
c96_sum = sum(r["npu_time_us"] for r in c96)
print(f"\nC_out=96 convs: {len(c96)} total_us={c96_sum:.1f} "
      f"pct_of_conv={100.0*c96_sum/total if total else 0:.1f}%")
for r in c96:
    print("  ", r)
