#!/usr/bin/env python3
"""Summarize a gpu_monitor.sh CSV per GPU: busy-time clock, power, temperature, throttle reasons.

    python monitor_summary.py out.csv [--busy 50] [--from 12:03:00 --to 12:05:30] [--cap 100]

"Busy" samples are those with utilization >= --busy percent; their average SM clock is the number to
quote next to a timing. Clock-event reason bits (nvidia-smi): 0x1 idle, 0x4 software power cap,
0x20 software thermal slowdown, 0x40 hardware thermal slowdown, 0x8/0x80 hardware slowdown or brake.

It also lists power-bound stretches: utilization >= 90% while the card is at its power cap (the driver
reports power capping, or power.draw >= 93% of power.limit; pass --cap for CSVs without that column).
Match them to your stage timeline. In a power-bound stage time follows energy: rank levers by work
removed (bytes, ops, fp16 -> int8), and prove any overlap or concurrency lever in the full run, since it
saves no energy and the clock drops to give the time back.
"""
import argparse
import csv
from collections import defaultdict

REASONS = {0x4: "power cap", 0x20: "sw thermal", 0x40: "hw thermal", 0x8: "hw slowdown", 0x80: "hw power brake"}


def num(v):
    try:
        return float(v.strip().split()[0])
    except (ValueError, IndexError):
        return None


def secs(ts):
    """'HH:MM:SS[.fff]' (the last token of an nvidia-smi timestamp) -> seconds since midnight."""
    try:
        h, m, sec = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)
    except ValueError:
        return None


def power_bound_stretches(rs, col, reason_col, cap, min_secs):
    """Runs of samples at the power cap with utilization >= 90%, allowing two-sample gaps."""
    lim_col = col.get("power.limit")
    flags = []
    for r in rs:
        util = num(r[col["utilization.gpu"]]) or 0
        pw = num(r[col["power.draw"]])
        lim = num(r[lim_col]) if lim_col is not None else cap
        capped = False
        if reason_col is not None:
            try:
                capped = bool(int(r[reason_col].strip(), 16) & 0x4)
            except ValueError:
                pass
        if lim and pw is not None and pw >= 0.93 * lim:
            capped = True
        flags.append(util >= 90 and capped)
    out, start, gap = [], None, 0
    for i, f in enumerate(flags + [False] * 3):
        if f:
            if start is None:
                start = i
            last, gap = i, 0
        elif start is not None:
            gap += 1
            if gap > 2:
                t0 = secs(rs[start][col["timestamp"]].strip().split()[-1])
                t1 = secs(rs[last][col["timestamp"]].strip().split()[-1])
                if t0 is not None and t1 is not None and t1 - t0 >= min_secs:
                    out.append((rs[start][col["timestamp"]].strip().split()[-1][:8],
                                rs[last][col["timestamp"]].strip().split()[-1][:8], t1 - t0))
                start, gap = None, 0
    return out, sum(flags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--busy", type=float, default=50.0, help="utilization %% that counts as busy")
    ap.add_argument("--from", dest="t_from", help="first timestamp to include (substring compare, HH:MM:SS)")
    ap.add_argument("--to", dest="t_to")
    ap.add_argument("--cap", type=float, help="power cap in W, for CSVs without a power.limit column")
    ap.add_argument("--min-secs", type=float, default=5.0, help="shortest power-bound stretch to list")
    a = ap.parse_args()
    rows = list(csv.reader(open(a.csv)))
    head = [h.strip().split(" [")[0] for h in rows[0]]
    col = {h: i for i, h in enumerate(head)}
    reason_col = col.get("clocks_event_reasons.active", col.get("clocks_throttle_reasons.active"))
    per = defaultdict(list)
    for r in rows[1:]:
        if len(r) < len(head):
            continue
        ts = r[col["timestamp"]].strip().split()[-1]
        if (a.t_from and ts < a.t_from) or (a.t_to and ts > a.t_to):
            continue
        per[r[col["index"]].strip()].append(r)
    for gpu, rs in sorted(per.items()):
        util = [num(r[col["utilization.gpu"]]) or 0 for r in rs]
        busy = [r for r, u in zip(rs, util) if u >= a.busy]
        clk = [num(r[col["clocks.current.sm"]] if "clocks.current.sm" in col else r[col["clocks.sm"]]) for r in busy]
        clk = [c for c in clk if c is not None]
        temp = [num(r[col["temperature.gpu"]]) for r in rs]
        pw = [num(r[col["power.draw"]]) for r in rs]
        line = f"GPU {gpu}: {len(rs)} samples, {len(busy)} busy"
        if clk:
            line += f", busy SM clock avg {sum(clk) / len(clk):.0f} (min {min(clk):.0f}, max {max(clk):.0f}) MHz"
        line += f", temperature {min(t for t in temp if t is not None):.0f}-{max(t for t in temp if t is not None):.0f} C"
        line += f", power max {max(p for p in pw if p is not None):.0f} W"
        print(line)
        if reason_col is not None and busy:
            counts = defaultdict(int)
            for r in busy:
                try:
                    bits = int(r[reason_col].strip(), 16)
                except ValueError:
                    continue
                for bit, name in REASONS.items():
                    if bits & bit:
                        counts[name] += 1
            if counts:
                print("   busy samples limited by: " + ", ".join(f"{k} {v / len(busy):.0%}" for k, v in counts.items()))
        stretches, n_pb = power_bound_stretches(rs, col, reason_col, a.cap, a.min_secs)
        if busy:
            print(f"   power-bound: {n_pb / len(busy):.0%} of busy samples at the cap with utilization >= 90%")
        for t0, t1, d in stretches[:12]:
            print(f"     {t0}-{t1}  {d:.0f} s")
        if len(stretches) > 12:
            print(f"     ... {len(stretches) - 12} more")


if __name__ == "__main__":
    main()
