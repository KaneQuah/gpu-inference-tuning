#!/usr/bin/env python3
"""Profile only the steady-state calls of one function, and group its GPU time by kernel family per card.

Why: profiling a whole script charges one-off setup (tables, host copies, autotuning, allocator
growth) to the code you care about, and a project's own labelled timers lag its code. This wraps one
callable, or a method on a class, skips the warm-up calls, profiles the next few, and divides by the
number of calls profiled.

Library use:

    from kernel_profile import KernelProfiler
    kp = KernelProfiler(warmup=1, calls=3, devices=[0, 1])
    kp.patch(MyBlock, "forward")        # or: fn = kp.wrap(fn)
    run_the_workload()                  # must call the patched function at least warmup + calls times
    kp.report()

Families come from kernel names: collectives, attention, GEMM, copies, elementwise / reductions, and
"other" (your own kernels show there by name). Pass families=[("name", regex), ...] to change them;
the first match wins. report() also lists the largest kernels and the aten ops with the most GPU time,
with their input shapes, so a category that grew can be traced to the op that launched it.

Demo: python kernel_profile.py --demo [--cards 2]

Needs PyTorch with CUDA. The PyTorch profiler needs no admin rights, unlike Nsight Compute.
"""
from __future__ import annotations

import argparse
import functools
import re
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

FAMILIES = [
    ("collectives", r"nccl|all_?reduce|reduce_?scatter|all_?gather"),
    ("attention", r"flash|fmha|attention|attn|sdpa"),
    ("GEMM", r"gemm|xmma|cutlass|cublas|int_mm|s1688|h1688|i8816|imma|hmma"),
    ("copies", r"memcpy|memset|copy|cat_?array|transpose"),
    ("elementwise / reductions", r"elementwise|vectorized|unrolled|reduce|norm|softmax|index|gather|scatter"),
]


def _dev_time(e) -> float:
    """GPU time of a profiler event or key average, in microseconds (name differs across torch versions)."""
    return float(getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0.0) or 0.0)


class KernelProfiler:
    def __init__(self, warmup: int = 1, calls: int = 3, devices: list[int] | None = None,
                 families: list[tuple[str, str]] | None = None):
        self.warmup, self.calls = warmup, calls
        self.devices = devices
        self.families = [(n, re.compile(p, re.I)) for n, p in (families or FAMILIES)]
        self.n = 0
        self.prof = None
        self.done = False

    def _sync(self) -> None:
        for d in (self.devices if self.devices is not None else [torch.cuda.current_device()]):
            torch.cuda.synchronize(d)

    def wrap(self, fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            self.n += 1
            if self.n == self.warmup + 1:
                self._sync()
                self.prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True)
                self.prof.__enter__()
            out = fn(*args, **kwargs)
            if self.n == self.warmup + self.calls:
                self._sync()
                self.prof.__exit__(None, None, None)
                self.done = True
            return out
        return wrapped

    def patch(self, owner, name: str) -> None:
        """Replace owner.name (a function, or a method on a class) with the profiled wrapper."""
        setattr(owner, name, self.wrap(getattr(owner, name)))

    def family(self, kernel_name: str) -> str:
        for name, rx in self.families:
            if rx.search(kernel_name):
                return name
        return "other"

    def report(self, top: int = 12, min_ms: float = 0.05) -> None:
        if not self.done:
            print(f"kernel_profile: the wrapped function ran {self.n} times; it needs "
                  f"{self.warmup + self.calls} (warmup {self.warmup} + calls {self.calls}).")
            return
        c = self.calls
        per_dev = defaultdict(float)
        fam = defaultdict(float)
        kern = defaultdict(float)
        for e in self.prof.events():
            if e.device_type.name != "CUDA":
                continue
            t = _dev_time(e)
            d = e.device_index
            per_dev[d] += t
            fam[(d, self.family(e.name))] += t
            kern[(d, e.name[:110])] += t
        print(f"{c} calls profiled after {self.warmup} warm-up; GPU time per call: "
              + ", ".join(f"cuda:{d} {t / 1e3 / c:.2f} ms" for d, t in sorted(per_dev.items())))
        for d in sorted(per_dev):
            tot = per_dev[d] or 1.0
            print(f"cuda:{d} by family (ms per call, share):")
            for (dd, f), t in sorted(fam.items(), key=lambda x: -x[1]):
                if dd == d:
                    print(f"  {t / 1e3 / c:8.2f}  {t / tot:4.0%}  {f}")
            print(f"cuda:{d} largest kernels (ms per call):")
            rows = [(t, n) for (dd, n), t in kern.items() if dd == d and t / 1e3 / c >= min_ms]
            for t, n in sorted(rows, reverse=True)[:top]:
                print(f"  {t / 1e3 / c:8.2f}  [{self.family(n)}] {n}")
        print("aten ops with the most GPU time (all cards, ms per call, inclusive of nested ops; calls per call; input shapes):")
        ka = self.prof.key_averages(group_by_input_shape=True)
        shown = 0
        for k in sorted(ka, key=lambda k: -_dev_time(k)):
            if not k.key.startswith("aten::") or _dev_time(k) / 1e3 / c < min_ms:
                continue
            print(f"  {_dev_time(k) / 1e3 / c:8.2f}  x{k.count / c:<5.1f} {k.key}  {str(k.input_shapes)[:90]}")
            shown += 1
            if shown >= top:
                break


def _demo(cards: int) -> None:
    devs = list(range(cards))
    xs = [torch.randn(4096, 4096, device=f"cuda:{d}", dtype=torch.half) for d in devs]
    ws = [torch.randn(4096, 4096, device=f"cuda:{d}", dtype=torch.half) for d in devs]

    def step():
        outs = [torch.softmax(torch.nn.functional.layer_norm(x @ w, (4096,)), -1) for x, w in zip(xs, ws)]
        if cards > 1:
            outs[1].add_(outs[0].to(outs[1].device))  # a peer copy, as a stand-in for a collective
        return outs

    kp = KernelProfiler(warmup=2, calls=3, devices=devs)
    step = kp.wrap(step)
    for _ in range(6):  # more calls than warmup + calls: the extra ones are not profiled
        step()
    print(f"{torch.cuda.get_device_name()} x{cards}: fp16 4096^3 matmul + layer_norm + softmax per card")
    kp.report(top=6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="profile a small fp16 block on one or more cards")
    ap.add_argument("--cards", type=int, default=1)
    args = ap.parse_args()
    if args.demo:
        _demo(args.cards)
    else:
        ap.print_help()
