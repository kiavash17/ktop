#!/usr/bin/env python3
"""
Check ktop's bottleneck thresholds against recorded runs.

    python3 calibrate.py ~/.local/state/ktop/*.jsonl

A threshold is only meaningful if real samples fall on both sides of it.
This reads sample logs, prints the distribution of each metric, and says
for every threshold whether the data supports it, sits in a sparse band
(good: few samples are near the decision boundary), or never separates
anything (no evidence either way -- that workload was never run).

It deliberately does not rewrite thresholds. Moving one without a
workload that exercises it would be guessing with extra steps.
"""

import collections
import glob
import json
import sys

import importlib.machinery
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load_ktop():
    loader = importlib.machinery.SourceFileLoader("ktop", os.path.join(HERE, "ktop"))
    spec = importlib.util.spec_from_loader("ktop", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)

    return module


def read(paths):
    rows = []

    for pattern in paths:
        for path in sorted(glob.glob(pattern)):
            try:
                with open(path) as handle:
                    for line in handle:
                        record = json.loads(line)

                        if not record.get("event") and "smact" in record:
                            rows.append(record)
            except (OSError, ValueError):
                continue

    return rows


def quantiles(values):
    ordered = sorted(v for v in values if v is not None)

    if not ordered:
        return None

    def at(fraction):
        return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]

    return ordered[0], at(0.1), at(0.5), at(0.9), ordered[-1]


def near(values, threshold, width):
    """
    Fraction of samples within +/- width of the threshold.

    Kept tight on purpose: the question is whether nudging the threshold
    would flip many verdicts, not whether samples are vaguely nearby. A
    wide band counts a spike at zero as "near" a threshold of 5, which
    is exactly backwards -- those are the least ambiguous samples there
    are.
    """
    values = [v for v in values if v is not None]

    if not values:
        return None

    close = sum(1 for v in values if abs(v - threshold) <= width)

    return 100.0 * close / len(values)


def report(rows, k):
    print(f"{len(rows)} samples (~{len(rows) / 60:.0f} min)\n")

    series = {
        "smact": [r.get("smact") for r in rows],
        "smocc": [r.get("smocc") for r in rows],
        "tensor": [r.get("tensor") for r in rows],
        "dram": [r.get("dram") for r in rows],
        "fp32": [r.get("fp32") for r in rows],
        "cpu_max": [r.get("cpu_max_pct") for r in rows],
    }

    print("distributions")

    for name, values in series.items():
        q = quantiles(values)

        if q:
            print(f"  {name:8} min {q[0]:6.1f}  p10 {q[1]:6.1f}  "
                  f"p50 {q[2]:6.1f}  p90 {q[3]:6.1f}  max {q[4]:6.1f}")

    checks = [
        ("SMACT_IDLE", k.SMACT_IDLE, series["smact"]),
        ("SMACT_LOW", k.SMACT_LOW, series["smact"]),
        ("SMACT_BUSY", k.SMACT_BUSY, series["smact"]),
        ("SMOCC_LOW", k.SMOCC_LOW, series["smocc"]),
        ("TENSOR_BOUND", k.TENSOR_BOUND, series["tensor"]),
        ("TENSOR_IDLE", k.TENSOR_IDLE, series["tensor"]),
        ("DRAM_BOUND", k.DRAM_BOUND, series["dram"]),
        ("FP32_BUSY", k.FP32_BUSY, series["fp32"]),
        ("CORE_PINNED", k.CORE_PINNED, series["cpu_max"]),
    ]

    print("\nthresholds")

    for name, threshold, values in checks:
        clean = [v for v in values if v is not None]

        if not clean:
            print(f"  {name:13} {threshold:5.1f}  no data")
            continue

        above = sum(1 for v in clean if v >= threshold)
        share = 100.0 * above / len(clean)
        crowding = near(clean, threshold, 2.0)

        if above == 0:
            note = "NEVER CROSSED -- no workload exercised this"
        elif above == len(clean):
            note = "ALWAYS CROSSED -- separates nothing here"
        elif crowding is not None and crowding > 10:
            note = f"CROWDED -- {crowding:.0f}% of samples within +/-2"
        else:
            note = f"ok -- {share:.0f}% above, {crowding:.0f}% within +/-2"

        print(f"  {name:13} {threshold:5.1f}  {note}")

    print("\nverdicts fired")
    counts = collections.Counter(r["verdict"] for r in rows)

    for verdict, n in counts.most_common():
        print(f"  {verdict:20} {100 * n // len(rows):3d}%  ({n})")

    missing = [
        v for v in k.VERDICT_RESOURCE
        if v not in counts
    ]

    if missing:
        print("\nnever fired (thresholds unvalidated): " + ", ".join(missing))


def main(argv):
    paths = argv[1:] or [os.path.expanduser("~/.local/state/ktop/*.jsonl")]
    rows = read(paths)

    if not rows:
        print("no samples found in: " + " ".join(paths), file=sys.stderr)
        return 1

    report(rows, load_ktop())

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
