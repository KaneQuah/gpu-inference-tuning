#!/usr/bin/env python3
"""Interleaved A/B timing of GPU callables, with the SM clock sampled during each call.

Why: under a power or thermal limit the clock drifts with temperature, so variants timed one after
another (all of A, then all of B) compare a cool card with a warm one. This runs the variants in
rotating order, round after round, in one process, and reports the median, the min, and the average
SM clock seen during each variant's calls.

Library use:

    from ab_timer import ab_time, print_table
    res = ab_time({"stock": lambda: f_stock(x), "fused": lambda: f_fused(x)}, reps=7)
    print_table(res)

Each callable may return a tensor (or a tuple/list whose first element is one); with check=True the
max |difference| and the relative (Frobenius) error against the first variant's output are
reported, so a speedup that broke the result shows up beside its timing. Put the reference path
(stock, or fp32) first.

Demo: python ab_timer.py --demo   (fp32 vs fp16 matmul on the current card)

Needs PyTorch with CUDA. The clock comes from NVML (pip install nvidia-ml-py) when available,
otherwise from polling nvidia-smi; without either, the clock column is left empty.
"""
from __future__ import annotations

import argparse
import statistics
import subprocess
import threading
import time

import torch


class ClockSampler:
    """Background thread sampling SM clock, power and temperature of one GPU."""

    def __init__(self, device: int | None = None, period_s: float = 0.05):
        dev = torch.cuda.current_device() if device is None else device
        self.uuid = "GPU-" + str(torch.cuda.get_device_properties(dev).uuid)
        self.period = period_s
        self.samples: list[tuple[float, float, float, float]] = []  # (t, sm MHz, W, C)
        self._stop = threading.Event()
        self._read = self._nvml_reader() or self._smi_reader()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _nvml_reader(self):
        try:
            import pynvml  # nvidia-ml-py
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByUUID(self.uuid)
        except Exception:
            return None

        def read():
            return (float(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)),
                    pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
                    float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)))
        return read

    def _smi_reader(self):
        cmd = ["nvidia-smi", "-i", self.uuid, "--query-gpu=clocks.sm,power.draw,temperature.gpu",
               "--format=csv,noheader,nounits"]
        try:
            subprocess.run(cmd, capture_output=True, check=True, timeout=5)
        except Exception:
            return None
        self.period = max(self.period, 0.2)  # each call takes tens of ms

        def read():
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
            return tuple(float(v) for v in out.strip().split(", ")[:3])
        return read

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append((time.perf_counter(), *self._read()))
            except Exception:
                pass
            self._stop.wait(self.period)

    def __enter__(self):
        if self._read is not None:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def mean_clock(self, t0: float, t1: float) -> float | None:
        """Mean SM clock sampled during [t0, t1]; for calls shorter than the sampling period, the
        sample nearest the call's midpoint (if within two periods)."""
        vals = [c for t, c, _, _ in self.samples if t0 <= t <= t1]
        if vals:
            return statistics.fmean(vals)
        mid = 0.5 * (t0 + t1)
        near = min(self.samples, key=lambda s: abs(s[0] - mid), default=None)
        return near[1] if near and abs(near[0] - mid) <= 2 * self.period else None

    def summary(self) -> str:
        if not self.samples:
            return "clock: not sampled (no NVML or nvidia-smi)"
        clk = [s[1] for s in self.samples]
        pw = [s[2] for s in self.samples]
        tc = [s[3] for s in self.samples]
        return (f"clock {min(clk):.0f}-{max(clk):.0f} MHz, power max {max(pw):.0f} W, "
                f"temperature {min(tc):.0f}-{max(tc):.0f} C")


def _first_tensor(out):
    if isinstance(out, (tuple, list)) and out:
        out = out[0]
    return out if torch.is_tensor(out) else None


def ab_time(variants: dict, reps: int = 7, warmup: int = 1, check: bool = True,
            device: int | None = None, pause_s: float = 0.0) -> dict:
    """Time each callable `reps` times, interleaved, rotating the order every round."""
    names = list(variants)
    ref = None
    diffs = {}
    for name in names:  # warm-up: JIT, autotuning, allocator growth, handles
        out = None
        for _ in range(warmup):
            out = variants[name]()
        torch.cuda.synchronize()
        t = _first_tensor(out)
        if check and t is not None:
            if ref is None:
                ref = t.detach().float().clone()
            elif t.shape == ref.shape:
                d = t.detach().float() - ref
                diffs[name] = (d.abs().max().item(), (d.norm() / ref.norm().clamp_min(1e-30)).item())
        del out
    times = {n: [] for n in names}
    clocks = {n: [] for n in names}
    with ClockSampler(device) as cs:
        for r in range(reps):
            order = names[r % len(names):] + names[:r % len(names)]
            for name in order:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                variants[name]()
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                times[name].append(t1 - t0)
                c = cs.mean_clock(t0, t1)
                if c is not None:
                    clocks[name].append(c)
                if pause_s:
                    time.sleep(pause_s)
        monitor = cs.summary()
    return {"names": names, "times": times, "clocks": clocks, "diffs": diffs, "monitor": monitor}


def print_table(res: dict, unit: str = "ms") -> None:
    scale = {"s": 1.0, "ms": 1e3, "us": 1e6}[unit]
    names, times = res["names"], res["times"]
    base = statistics.median(times[names[0]])
    w = max(len(n) for n in names)
    print(f"{'variant':<{w}}  {'median':>10}  {'min':>10}  {'speed':>7}  {'clock':>9}  vs first: max|diff|, rel")
    for n in names:
        med, mn = statistics.median(times[n]), min(times[n])
        clk = f"{statistics.fmean(res['clocks'][n]):.0f} MHz" if res["clocks"][n] else "-"
        d = res["diffs"].get(n)
        d = "" if n == names[0] else ("-" if d is None else f"{d[0]:.2e}, {d[1]:.2e}")
        print(f"{n:<{w}}  {med * scale:>8.3f}{unit:>2}  {mn * scale:>8.3f}{unit:>2}  "
              f"{base / med:>6.3f}x  {clk:>9}  {d}")
    print(res["monitor"])


def _demo(n: int, reps: int) -> None:
    torch.manual_seed(0)
    a32 = torch.randn(n, n, device="cuda")
    b32 = torch.randn(n, n, device="cuda")
    a16, b16 = a32.half(), b32.half()
    res = ab_time({"fp32 matmul": lambda: a32 @ b32,
                   "fp16 matmul": lambda: a16 @ b16}, reps=reps)
    print(f"{torch.cuda.get_device_name()}, {n}x{n}x{n}")
    print_table(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="time fp32 against fp16 matmul")
    ap.add_argument("-n", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=9)
    args = ap.parse_args()
    if args.demo:
        _demo(args.n, args.reps)
    else:
        ap.print_help()
