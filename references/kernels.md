# Writing and tuning kernels on older GPUs

For when a stage is far from its ceiling and library kernels don't help: they are missing for your architecture, fall back to slow paths, or leave elementwise work unfused.

## Contents

1. Decide whether a kernel is the lever
2. Fusion: elementwise chains are memory traffic
3. Fuse the quantization into the producer
4. Rounding order and accuracy gates
5. Finding the bottleneck without a profiler (ablation)
6. Launch order and L2 reuse
7. Occupancy, registers, barriers and waits
8. Testing kernels
9. Integration patterns
10. Iterating on one kernel

## 1. Decide whether a kernel is the lever

- Compute the stage's ceiling: FLOPs over peak, bytes over bandwidth. A 256-channel transformer stage is short-GEMM territory, where the elementwise passes between the GEMMs can cost more than the GEMMs.
- Look for an existing kernel first, including in forks that target your architecture. The int8 GEMM in the video port was another project's sm_75 CUTLASS kernel, loaded through `ctypes` without torch extensions.
- Check the library's architecture gates. Many "slow on old cards" problems are a fast kernel that exists but is never selected.

## 2. Fusion: elementwise chains are memory traffic

An ATen chain such as `rms_norm → mul(1 + scale) → add(shift) → quantize` reads and writes the whole tensor at every step. One kernel that does it all reads once and writes once.

Video-port examples, at a [14080, 4096] activation:

| chain | ATen | fused |
|---|---|---|
| adaLN + int8 quantize | 6.97 ms | 1.82 ms |
| bias + gelu + int8 quantize | 9.03 ms | 1.09 ms |
| q/k RMSNorm + RoPE in the attention layout | 15.75 ms | 2.43 ms |

Patterns that worked:

- **One warp per row** for row-wise ops (norms, row quantization). The row stays in registers: for C ≤ 2048 channels that is ≤ 64 floats per lane. Reduce with `__shfl_xor_sync`, then write once.
- **Wide rows fall back to a two-pass loop** (max pass, then write pass) when they don't fit in registers. Few rows usually have that width.
- **Compute in fp32, round once** when storing fp16. A fused kernel is then closer to an fp64 reference than the stock chain that rounds after every step.
- **Fold layout changes into the kernel that already touches the data.** Write q/k in the attention kernel's layout. Keep q, k and v in one buffer, written by a single GEMM, that the attention kernel reads by strides and can overwrite in place, which needs each CTA to read its own queries before writing its own outputs.

## 3. Fuse the quantization into the producer

An int8 GEMM needs int8 activations with scales. A separate quantize pass reads the fp16 activations and writes int8: at short-K shapes that pass costs as much as the int8 GEMM saves (VAE tile 2.80 → 2.71 s).

Instead, let the kernel that produces the activations write int8 rows plus a per-row scale directly. For an RMSNorm, the row is already in registers, so the absmax is one more warp reduction. Do the same for SiLU × up before a down projection. With that, the same int8 GEMMs gave 2.91 → 2.56 s.

Rules that held:

- **Quantize from the fp32 values,** not from an fp16-rounded copy.
- **Match the GEMM's expected scale convention exactly** (`s = max|x| / 127`, `q = round(x / s)`). Test the fused output against fp64 quantized the same way: scales within 1e-5, values never more than one level apart.
- **Leave a linear in fp16 if its input has no producer kernel you control.** Examples: attention output, external context. A standalone quantize pass would eat the gain.
- **Quantize weights at load,** cache them while the model is resident, and drop them when it is offloaded. A cache that outlives offloading holds VRAM nobody accounts for.

## 4. Rounding order and accuracy gates

- **Gate relative to the path you replace.** Measure stock fp16 against an fp32/fp64 reference, then require the new kernel to be within a stated factor (1.05-1.5×) of it, on real inputs.
- **Residual adds are sensitive.** Adding a branch into the residual inside the GEMM (`addmm_(x, …)`, bias deferred) rounds twice at the residual's magnitude. Together with cuBLAS fp16 split-K reduction (`allow_fp16_reduced_precision_reduction`, on by default), blocks reached 1.2-1.6× the stock error. Computing the branch, then `x += branch` as stock does, matched stock exactly, at ~4% of the speed.
- **fp16 output stores in CUTLASS epilogues:** one kernel's fp32 store path was wrong for two tile shapes. Test every tile configuration you can select, not just the default.
- **Quantized kernels need a whole-output check too:** dB from fp32, perplexity, or task accuracy. Then say how that error compares with the floors downstream (codec, tiling, sampler divergence).

## 5. Finding the bottleneck without a profiler (ablation)

Profiler counters (`ncu`) often need admin rights (`RmProfilingAdminOnly=1`). Ablation works without them:

1. Add compile-time switches that each remove one part of the kernel: global loads, the mask, the exponentials, half the QKᵀ products, half the PV products. Results are wrong; only the timing matters.
2. Build each variant as a separate binary (cubin or .so) and load all of them in one process.
3. Time them interleaved with the original at the real shapes, sampling the clock (`scripts/ab_timer.py`).
4. The speedup from removing a part bounds that part's cost.

Real example (fp16 tensor-core 3-D neighborhood attention, 11³ window, Turing, 100 W cap):

| variant | speed | clock |
|---|---|---|
| original | 1.00 | 930 MHz |
| no K/V global loads after the first chunk | 1.37× | 1140 MHz |
| same load instructions, served from L1 | 1.23× | 1215 MHz |
| half the QKᵀ products | 1.10× | |
| half the PV products | 1.09× | |
| no exponentials | 1.06× | |

Two lessons from that run:

- **Keep the control flow realistic.** The first "no loads" variant also froze the key coordinates, so three of four warps skipped every chunk, and it read 2.3×. Remove the cost, not the work.
- **Watch the clock column.** Removing memory traffic raised the clock by 200-300 MHz under the power cap. Traffic was costing power as well as latency.

## 6. Launch order and L2 reuse

When neighbouring blocks share inputs (windowed attention, convolutions, stencils), the order the hardware launches them decides whether the shared data is still in L2:

- Default row-major orders put neighbours along the slowest axis many waves apart, long after L2 has evicted their data.
- A grouped order, like Triton's GROUP_M for GEMM tiles applied per axis, keeps neighbours in every axis resident together. It is a permutation of the blocks, so results are bit-identical.
- In the attention kernel above, t-blocks in pairs and h-blocks in eights gave 1.065-1.10× across runs. Other group sizes gave 1.03-1.07×; heads innermost gave 0.78×.
- Turn it on only where the overlap is large. With small windows (3×5×5) the same order cost ~2%.
- Estimate first: resident CTAs × bytes each streams, against the L2 size (4 MiB on a T10). If the working set is far larger whatever the order, the gain is limited.

## 7. Occupancy, registers, barriers and waits

- FlashAttention-style kernels on sm_75 use ~230-250 registers per thread, which allows 2 CTAs of 4 warps per SM.
- **More CTAs per SM** (forcing 168 registers, with a small spill) gave the same speed.
- **Bigger CTAs** (8 warps, 128 queries, 36% fewer key loads per query) were slower (0.94×), even with a higher clock: one CTA per SM means every `__syncthreads` stalls the whole SM. Two CTAs let one compute while the other waits.
- **No `cp.async` before sm_80.** Global-to-shared copies go through registers, and prefetch registers compete with accumulators. Double-buffered shared memory with one barrier per chunk is the next step there, if two CTAs still fit (use swizzled rows instead of padding to save space).
- **Turing has `ex2.approx.f16x2`.** For softmax probabilities that end up in fp16 anyway it is a candidate, but it gave nothing where the kernel was load-bound.

**Small decode kernels mostly wait.** With few rows, a block spends its time on memory latency and on the slowest other block. Two changes took about a quarter to a third off P100 kernels that were already tuned (from [404 Engine](https://github.com/junkgpulab/404-engine), MIT; numbers in the [P100 case study](case-study-llm-serving-p100.md#4-second-pass-hiding-memory-latency)):

- **Load early.** Weight addresses don't depend on the input's values, so request the next weights into registers while the current ones are in use, and before the input has arrived.
- **Replace grid barriers with marked words.** Fill the result buffer with a NaN pattern the arithmetic never produces. Consumers poll the words they need. Stages can then share one launch, and early blocks move on.
- **Guard it:** a bounded poll that traps, a real volatile load inside the loop (check the generated code), results rewritten if they carry the marker's bits, and a stress test with changing launch sizes. All blocks must be resident at once, or a waiting block can hold the SM that its producer needs.

## 8. Testing kernels

- **Each kernel against an fp64 reference,** printed next to the stock op's error on the same inputs.
- **Every shape class:** edge blocks, windows larger than the axis, causal variants, single elements, the sizes your model actually uses.
- **Identity tests:** strided input against contiguous copies (bit-identical); reordered launches against the original (bit-identical); multi-card against single-card (bit-identical).
- **Real blocks from the real model:** fused against stock fp16, both against the fp32 block, with a gate.
- **One end-to-end unit** (a decode tile, a block, a prompt), with PSNR or perplexity against the reference.
- **Time in the same test,** so a regression in speed shows up with the accuracy.
- **Check that a fast result did real work.** Generate fresh inputs for every timed trial; after timing, re-randomize the inputs in place and require the output to match the reference again. This catches a kernel that cached a result, skipped work for repeated inputs, or read stale memory. An agent writing kernels finds such shortcuts by accident. Look hard at any speedup over 10× against a tuned library op. (Both checks are from AKO4ALL, https://github.com/TongmingLAIC/AKO4ALL.)

## 9. Integration patterns

- **Load kernels with the driver API or `ctypes`** (cubin or shared library) when torch extensions are awkward to build for old architectures. It also makes A/B tests of variant binaries trivial.
- **Patch the module's forward inside a context manager,** with a refcount for nesting. Check dtype, device, architecture, shapes and that the library loaded, and fall back to the stock forward otherwise.
- **Expose a node or config flag,** default off until verified, then turned on in the example config.
- **Document the result as a table in the repo** (kernel: before, after, error vs reference), including the failed variants.
- **To ship a kernel for others to install,** Hugging Face's kernel-builder builds ABI-stable wheels for several architectures, publishes them to the Hub, and has patterns for loading kernels into diffusers and transformers (its cuda-kernels skill, Apache-2.0, https://github.com/huggingface/kernels/tree/main/kernel-builder/skills/cuda-kernels). Its T4 guide is generic; for the kernel itself, use the measured Turing notes here.

## 10. Iterating on one kernel

Once the stage breakdown has picked a kernel, the inner loop is short and benefits from discipline. AKO4ALL (https://github.com/TongmingLAIC/AKO4ALL) is a skill for exactly this loop; the rules worth keeping:

- **Commit the baseline,** then treat each edit plus benchmark as one try: log a line (what changed, time, correct or not) and commit, failed tries included.
- **Keep the input regime fixed** for the whole run (shapes, dtypes, real captured inputs), so tries compare.
- **Stall rule:** after three tries in a row under 3% better than the best, stop tuning that idea. Re-profile or re-run the ablation, then pick a different direction.
- **Stop** at an iteration budget, at a floor you can show (bytes over bandwidth, the ablation's bound), or after three directions are exhausted.
- **Restore the best try exactly** from its commit, and re-run the full benchmark and accuracy test on it before integrating.
