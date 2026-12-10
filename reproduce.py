#!/usr/bin/env python3
"""Recompute the main shape, stride, reuse, and padding results from archived data."""

import csv
import io
import tarfile
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "bench" / "auto" / "results"
TIMING = ROOT / "bench" / "t1" / "results"
START = "Task Start Time(us)"
DURATION = "Task Duration(us)"
OPERATOR = "OP Type"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_profiles(filename):
    """Read the latest operator summary for each run in an archive."""
    with tarfile.open(PROFILE / filename) as archive:
        exports = defaultdict(list)
        for member in archive.getmembers():
            if member.isfile() and Path(member.name).name.startswith("op_summary_"):
                exports[member.name.split("/", 1)[0]].append(member)
        for run, members in sorted(exports.items()):
            latest = max(members, key=lambda member: member.name)
            with archive.extractfile(latest) as raw:
                rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
                unique = {
                    (row["Task ID"], row[START], row[DURATION]): row for row in rows
                }
            yield run, sorted(unique.values(), key=lambda row: Decimal(row[START]))


def task_calls(rows, operators):
    """Match the observed tasks to calls using the benchmark's submission order."""
    width = len(operators)
    if len(rows) % width:
        raise ValueError("Incomplete profiled call")
    for first in range(0, len(rows), width):
        call = rows[first:first + width]
        if tuple(row[OPERATOR] for row in call) != operators:
            raise ValueError(f"Unexpected operator sequence in profiled call {first // width + 1}")
        yield tuple(Decimal(row[DURATION]) for row in call)


def decrease(original, new):
    return (original - new) / original * 100


def report_shape():
    sweep = {int(row["n"]): row for row in read_csv(PROFILE / "stage_bmm_aligned_v34.csv")}
    smaller, reference = sweep[4032], sweep[4096]
    n4032, n4096 = (Decimal(row["dur_us"]) for row in (smaller, reference))
    print(f"Contiguous BMM N=4096 to 4032: {n4096:.2f} to {n4032:.2f} us "
          f"({-decrease(n4096, n4032):+.1f}%)")
    print(f"  Blocks: {reference['blocks']} / {smaller['blocks']}. "
          f"Tiling keys: {reference['tiling_key']} / {smaller['tiling_key']}.")


def report_stride():
    stem = "msprof_bmm_stride_N4032_"
    by_pitch = {
        int(run.removeprefix(stem).split("_", 1)[0]): rows
        for run, rows in read_profiles("raw_indep_20261211.tar.gz")
        if run.startswith(stem)
    }
    baseline = median(call[0] for call in task_calls(by_pitch[4032], ("BatchMatMulV2",)))
    print(f"Fixed N=4032: compact control {baseline:.2f} us")
    for pitch in (4096, 4160):
        calls = list(task_calls(by_pitch[pitch], ("Slice", "BatchMatMulV2")))
        copy, bmm = sorted(calls, key=sum)[len(calls) // 2]
        increase = copy + bmm - baseline
        print(f"  Pitch {pitch}: +{increase:.2f} us = {copy:.2f} us Slice "
              f"+ {bmm - baseline:.2f} us BMM "
              f"(Slice share: {copy / increase * 100:.1f}%)")


def report_chain():
    [(_, profile)] = read_profiles("raw_chain_20261211.tar.gz")
    with_slice = ("Slice", "BatchMatMulV2", "SoftmaxV2")
    compact = ("BatchMatMulV2", "SoftmaxV2")
    # Two initial Cast calls and one warm-up of each path precede the timed calls.
    timed = (profile[10:16], profile[16:22], profile[22:26])
    if len(profile) != 26:
        raise ValueError("Unexpected number of tasks in the chain profile")
    rows = read_csv(TIMING / "bmm_chain_v3_20261211.csv")
    print("BMM–Softmax (ms)")
    median_device = []
    for path, tasks, operators in zip(("p1", "p2", "p3"), timed, (with_slice, with_slice, compact)):
        task_sum = median(sum(call) for call in task_calls(tasks, operators)) / 1000
        device = [Decimal(row[path + "_dev"]) for row in rows]
        host = [Decimal(row[path + "_host"]) for row in rows]
        residual = median(h - d for h, d in zip(host, device))
        median_device.append(median(device))
        print(f"  {path.upper()}: task sum {task_sum:.3f}, device {median(device):.3f}, "
              f"host {median(host):.3f}, paired residual {residual:.3f}")
    print(f"  P3 device-event reduction: {decrease(median_device[0], median_device[2]):.1f}%")


def report_padding():
    paths = defaultdict(list)
    for row in read_csv(TIMING / "bmm_pad_fair_repeat_20261211.csv"):
        paths[row["path"], int(row["round"])].append(
            (Decimal(row["dev_ms"]), Decimal(row["host_ms"]))
        )
    by_path = defaultdict(list)
    for (path, _), rows in sorted(paths.items()):
        by_path[path].append(tuple(median(t) for t in zip(*rows)))
    original = median(device for device, _ in by_path["A"])
    print("Padding (ms)")
    for path, rounds in sorted(by_path.items()):
        device, host = (median(t) for t in zip(*rounds))
        print(f"  {path}: device {device:.3f}, host {host:.3f}, "
              f"device-event reduction vs. A {decrease(original, device):.1f}%")


if __name__ == "__main__":
    report_shape()
    report_stride()
    report_chain()
    report_padding()
