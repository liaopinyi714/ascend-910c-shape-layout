#!/usr/bin/env python3
"""从跨算子 msprof op_summary 提取 mac/mte2/fix/aiv 分项中位数（按 OP Type 分组）。

背景：stage_crossop_v34.csv 只有 dur/aiv/fix/mix，缺少 mac 与 mte2，无法判断
BMM/GMM/Conv 的 N 非对齐罚金落在哪个管线。op_summary 里有 aic_mac_time /
aic_mte2_time / aic_fixpipe_time / aiv_*；Conv 一次 15 行（Conv2D 3 + TransData 9 +
MemSet 3），必须按 OP Type 分组，否则会把辅助算子混进 Conv2D 本体。

统计口径：逐调用中位数、按 (Task ID, Task Start, Task Duration) 去重。

用法:
    python3 extract_crossop_parts.py <results_root> <out_csv>
例:
    python3 extract_crossop_parts.py ~/910c/bench/auto/results stage_crossop_parts_v34.csv
"""
import csv
import glob
import os
import statistics
import sys

PREFIXES = ("msprof_bmm_", "msprof_gmmbig_", "msprof_conv3_", "msprof_al_bmm_", "msprof_mm_", "msprof_bmm_stride_", "msprof_bmm_indep_", "msprof_conv_mobilenetv2_", "msprof_bmm_wide_")
COLS = {
    "dur_us": "Task Duration(us)",
    "mac_us": "aic_mac_time(us)",
    "mte2_us": "aic_mte2_time(us)",
    "fix_us": "aic_fixpipe_time(us)",
    "aiv_us": "aiv_time(us)",
    "aiv_mte2_us": "aiv_mte2_time(us)",
    "aiv_mte3_us": "aiv_mte3_time(us)",
}


def latest_summary(run_dir):
    files = glob.glob(os.path.join(run_dir, "*", "mindstudio_profiler_output", "op_summary_*.csv"))
    return sorted(files)[-1] if files else None


def med(rows, col):
    vals = []
    for r in rows:
        v = (r.get(col) or "").strip()
        if v and v.replace(".", "", 1).isdigit():
            vals.append(float(v))
    return round(statistics.median(vals), 2) if vals else ""


def one_run(run_dir):
    f = latest_summary(run_dir)
    if not f:
        return []
    rows = list(csv.DictReader(open(f, encoding="utf-8", errors="ignore")))
    seen, uniq = set(), []
    for r in rows:
        key = (r.get("Task ID"), r.get("Task Start Time(us)"), r.get("Task Duration(us)"))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    by_type = {}
    for r in uniq:
        by_type.setdefault(r.get("OP Type", ""), []).append(r)
    out = []
    for op_type, rs in sorted(by_type.items()):
        rec = {"run": os.path.basename(run_dir.rstrip("/")), "op_type": op_type, "n_calls": len(rs)}
        for k, col in COLS.items():
            rec[k] = med(rs, col)
        out.append(rec)
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    root, out_csv = sys.argv[1], sys.argv[2]
    runs = [d for d in glob.glob(os.path.join(root, "msprof_*")) if os.path.isdir(d)
            and os.path.basename(d).startswith(PREFIXES)]
    rows = []
    for d in sorted(runs):
        rows += one_run(d)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "op_type", "n_calls"] + list(COLS))
        w.writeheader()
        w.writerows(rows)
    print(f"runs={len(runs)} rows={len(rows)} -> {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())