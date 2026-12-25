#!/usr/bin/env python3
"""Summarize a gpu_monitor.sh CSV per GPU: busy-time clock, power, temperature, throttle reasons.

    python monitor_summary.py out.csv [--busy 50] [--from 12:03:00 --to 12:05:30]

"Busy" samples are those with utilization >= --busy percent; their average SM clock is the number to
quote next to a timing. Clock-event reason bits (nvidia-smi): 0x1 idle, 0x4 software power cap,
0x20 software thermal slowdown, 0x40 hardware thermal slowdown, 0x8/0x80 hardware slowdown or brake.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--busy", type=float, default=50.0, help="utilization %% that counts as busy")
    ap.add_argument("--from", dest="t_from", help="first timestamp to include (substring compare, HH:MM:SS)")
    ap.add_argument("--to", dest="t_to")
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


if __name__ == "__main__":
    main()
