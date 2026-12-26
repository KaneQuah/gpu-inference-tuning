# Measuring without fooling yourself

Most wrong conclusions in a tuning project come from measurement, not from code. These are the traps that cost real time in the two T10 ports, with the fix for each.

## Contents

1. Clocks drift: pair your measurements
2. Power caps couple speed to everything
3. Synchronize, warm up, and time the right thing
4. Real inputs, not random ones
5. Compare at the right layer
6. Speed benchmarks must check the output
7. Noise floors for whole runs
8. Nondeterminism you did not add
9. Claims that look like facts

## 1. Clocks drift: pair your measurements

Under a power or thermal limit, the SM clock follows temperature. The same fp16 VAE tile took 2.82 s at the start of a script and 3.34 s at the end. Two passively cooled cards passed 80 °C within five minutes of continuous load even at 100 W. Warm cards read prompts ~13% slower than cool ones.

- **Interleave variants in one process:** A, B, C, A, B, C, … Report the median and min, and sample the SM clock during each timing (`nvidia-smi --query-gpu=clocks.sm` or NVML). `scripts/ab_timer.py` does this.
- **Never compare runs minutes apart** unless you also compare their average clocks. For whole pipelines, log clocks, power and temperature for the run (`scripts/gpu_monitor.sh`) and quote the busy-time average SM clock next to the result.
- **Normalize with care.** Time × clock is a rough check, not a correction: memory-bound work does not scale with SM clock.
- **When two cards disagree, look at their history.** A two-card decode looked imbalanced (busy 11.5 vs 9.0 s). Per-card temperature and clock plots showed that the test had run its one-card reference on the second card just before, heating it to 77 °C. In real runs the cards were balanced.

## 2. Power caps couple speed to everything

At a fixed power cap, anything that uses power lowers the clock for everything else:

- DRAM traffic costs clock. Attention-kernel builds with less key/value traffic ran 200-300 MHz faster on the same card. A change that cuts bytes can win twice: less waiting, and a higher clock.
- int8 matmul draws less power than fp16 at the same throughput, so it sustained a higher clock (735 vs 585 MHz).
- Short benchmarks don't reach steady power. Bursts of a few hundred milliseconds run with headroom the full run won't have, so they overstate levers that overlap work. Confirm those in the full run (`hardware.md` §4).
- A faster kernel can make the next stage slower, because the card heats sooner. Compare the stage you changed, and look at the others for collateral effects.

## 3. Synchronize, warm up, and time the right thing

- Call `torch.cuda.synchronize()` (or record CUDA events) around every timed region. Asynchronous launches otherwise move time into the next region.
- Run each variant once before timing. The first call pays for JIT compilation, autotuning, cuBLAS handle creation and allocator growth.
- Time at the real shapes. GEMM tile choice, attention block choice and occupancy all change with shape. The best int8 GEMM tile for one shape was the worst for another.
- When a pipeline stage is a mix of things, split it: linears, attention, collectives, elementwise ops. The elementwise share is usually what nobody looked at.
- Profile only steady-state calls, and confirm categories from kernel names (`hardware.md` §7).
- **Split generation speed into tokens per step × steps per second.** With drafting, tok/s hides which one moved. An engine that was slower overall had the same step time as its rival at equal width; the gap was in its draft passes.
- **To compare engines, trace them unmodified.** A small CUPTI library loaded through `CUDA_INJECTION64_PATH` records every kernel and copy without a rebuild. Give each moment to one part so the parts add up to wall time, and check that traced speed is close to untraced. CUPTI timed only the last 1 MiB of large copies on Pascal, so check those against bytes over link speed.
- Sanity-check a microbenchmark against its hardware limit before trusting it. A peer-copy benchmark ran at half the link's speed because both directions were issued on one stream, and for a while the ledger said copy engines lost to NCCL.

## 4. Real inputs, not random ones

- **Activations.** Random latents drove a VAE decoder's activations harder than real ones: int8 GEMMs gave 50 dB from fp32 on a random latent and 64 dB on a real one. Quantization error, outlier channels and overflow all depend on the real distribution.
- **Attention.** A kernel benchmarked on random keys showed a key-count limit (24,576) past which tensor cores lost. On real prompts neighbouring rows share keys, and tensor cores won at every length.
- **Fresh prompts for every timed run.** A benchmark that sent each prompt twice made one engine look up to 2× faster the second time. A fixed seed let a multi-agent test reuse the cache its previous run had filled.
- **Prompts.** Speed of speculative decoding, caches and routing depends on the text. Benchmark on the workload you will serve: edits, long documents, chats.
- **Capture once, reuse.** Save real intermediate tensors from one run (`torch.save`) and run microbenchmarks and accuracy tests on them. Keep a random case as well, but don't let it set thresholds alone.

## 5. Compare at the right layer

- **Lossy encoders hide or amplify differences.** SaveVideo's H.264 at CRF 18 turned frames 77 dB apart in float into mp4s 44.5 dB apart: 2.9% of 8-bit values flip, and the encoder makes different choices. Compare decoded float frames (or 8-bit frames before encoding), never two mp4s.
- **Audio vocoders are often nondeterministic** (cuDNN transposed convolutions), and AAC turns 2e-5 differences into codec noise. Compare video frames for "same take" checks.
- **Perplexity only tests the prompt path.** Decode kernels, KV caches written during generation and drafting all need decode-time checks. Generate greedy text, re-read it as a prompt and count disagreements. Edit tasks against a known answer also work.
- **"Same take" for generative pipelines.** After a numerical change the sampler diverges (pose, expression), so whole-clip PSNR against the old output is low (~18-22 dB) even when quality is equal. Check the component instead (block error, tile dB vs fp32), and look at the clip for quality.
- **Tiling is its own error source.** Any tiling of a large-receptive-field decoder was ~40 dB from an untiled decode, far more than fp16 or int8 changes. Know which error dominates before spending effort on a smaller one.

## 6. Speed benchmarks must check the output

A drafting bug produced "!!!!" for long prompts, and the drafter predicted it perfectly: record acceptance, record tok/s. Make every speed benchmark validate its output (non-empty, no repeats, plausible text, or a known answer) and print a loud BAD OUTPUT line.

## 7. Noise floors for whole runs

- Whole-pipeline times moved ±1-3 s (±2-3%) between runs of the same settings. Don't attribute a gain smaller than that without stage timings that show where it came from.
- Model-load times vary with the page cache and host memory pressure. A 1.2 s difference in text-encoder load showed up as "gain" in one run.
- **Check the host before every whole run, and record it with the result:** load average, `/proc/pressure/io` and `/proc/pressure/memory`, other processes' disk reads (`/proc/<pid>/io`), free memory. A driver build running in the background made one baseline 13% slow (the decode's CPU tail 0.3 → 8 s). Another service streaming ~1 GB/s from the same NVMe cut model reads to a quarter.
- **Page-cache state is part of a cold measurement.** A cold load took 7.0 s from disk and 2.9 s with the file still cached, and only the cached case ran the host out of memory. Record which model files are cached, and drop them on purpose before cold runs (`posix_fadvise(POSIX_FADV_DONTNEED)` per file, or the cgroup's `memory.reclaim`), so every cold time includes the disk read.
- For anything sampled (LLM outputs at temperature > 0, quality scores), run n ≥ 5 and report the spread. A 15-point spread on byte-identical prompts was observed in one scoring benchmark.

## 8. Nondeterminism you did not add

Some differences between runs come from the stack, not from your change: cuDNN algorithm choice, atomics in reductions, split-K GEMM reductions, NCCL ordering. When a check fails, first rerun the old path twice and see whether it agrees with itself.

## 9. Claims that look like facts

- **A green suite is a claim.** Tests written by the developer inherit the developer's input shapes. Run one real sample through the real path, from the real artefact, before calling a feature done, and keep that case in the suite.
- **"Blocked" is a claim.** Name the single missing thing, then do everything that remains possible without it: static checks, a fake credential to reach the boundary, the planning half of a user-run step. When whole runs are blocked (by the host, say), keep going with microbenchmarks at real shapes and accuracy gates, and queue the end-to-end runs.
- **"One clean run" proves nothing for intermittent problems.** A memory-pressure fix looked good on one load in four by luck. Repeat until the failure rate is clear.
