#!/usr/bin/env python3
"""Time every stage of a pipeline, GPU-synchronized, and print a timeline.

Why: the first decision in a tuning project is where the time goes, across the whole pipeline
(loads, text encoding, each sampler or decode step, file output), not only inside the model.

    from stage_timer import Stages
    st = Stages()                       # st = Stages(sync=False) on a CPU-only run

    with st("text encode"):
        cond = encode(prompt)
    for i in range(steps):
        with st("denoise step"):        # repeated labels are summed and counted
            x = step(x, cond)

    # time a framework's own functions without editing it (loads, unloads, conditioning):
    st.wrap(some_module, "load_models_gpu", "model load")

    st.report()                         # table + text timeline
    st.save("stages.json")              # raw intervals, for plotting

Nested stages are allowed; the timeline shows each interval at its start offset. Wrapping adds a
cuda synchronize before and after the wrapped call, so it changes overlap: use it to find where time
goes, then remove it for the final timing.
"""
from __future__ import annotations

import functools
import json
import time
from collections import OrderedDict
from contextlib import contextmanager

try:
    import torch
except ImportError:  # CPU-only use
    torch = None


class Stages:
    def __init__(self, sync: bool = True):
        self.sync = sync and torch is not None and torch.cuda.is_available()
        self.t0 = time.perf_counter()
        self.intervals: list[tuple[str, float, float, int]] = []  # (label, start, end, depth)
        self._depth = 0

    def _now(self) -> float:
        if self.sync:
            torch.cuda.synchronize()
        return time.perf_counter() - self.t0

    @contextmanager
    def __call__(self, label: str):
        start = self._now()
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            self.intervals.append((label, start, self._now(), self._depth))

    def wrap(self, obj, attr: str, label: str | None = None):
        """Replace obj.attr with a timed version (returns the original, to restore later)."""
        orig = getattr(obj, attr)
        lab = label or attr

        @functools.wraps(orig)
        def timed(*a, **k):
            with self(lab):
                return orig(*a, **k)
        setattr(obj, attr, timed)
        return orig

    def totals(self) -> "OrderedDict[str, tuple[float, int]]":
        out: "OrderedDict[str, list]" = OrderedDict()
        for label, s, e, _ in sorted(self.intervals, key=lambda iv: iv[1]):
            tot = out.setdefault(label, [0.0, 0])
            tot[0] += e - s
            tot[1] += 1
        return OrderedDict((k, (v[0], v[1])) for k, v in out.items())

    def report(self, width: int = 60) -> None:
        if not self.intervals:
            print("no stages recorded")
            return
        end = max(e for _, _, e, _ in self.intervals)
        top = sum(e - s for _, s, e, d in self.intervals if d == 0)
        print(f"{'stage':<28} {'total s':>9} {'calls':>6} {'share':>7}")
        for label, (tot, n) in self.totals().items():
            print(f"{label:<28} {tot:>9.2f} {n:>6} {tot / end:>6.1%}")
        print(f"{'(wall, first start to last end)':<28} {end:>9.2f}  top-level stages cover {top / end:.0%}")
        print("\ntimeline (each row one interval; # = busy)")
        merged: "OrderedDict[str, list[tuple[float, float]]]" = OrderedDict()
        for label, s, e, _ in sorted(self.intervals, key=lambda iv: iv[1]):
            merged.setdefault(label, []).append((s, e))
        for label, spans in merged.items():
            row = [" "] * width
            for s, e in spans:
                a = int(s / end * (width - 1))
                b = max(a, int(e / end * (width - 1)))
                for i in range(a, b + 1):
                    row[i] = "#"
            print(f"{label[:28]:<28} |{''.join(row)}|")
        print(f"{'':<28}  0{'':>{width - 8}}{end:>6.1f} s")

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump([{"label": l, "start": s, "end": e, "depth": d} for l, s, e, d in self.intervals], f, indent=1)


if __name__ == "__main__":
    st = Stages(sync=False)
    with st("load"):
        time.sleep(0.3)
    with st("encode"):
        time.sleep(0.2)
    for _ in range(4):
        with st("step"):
            time.sleep(0.15)
    with st("decode"):
        time.sleep(0.4)
    st.report()
