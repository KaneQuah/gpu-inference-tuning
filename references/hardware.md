# Hardware: what older cards have, lack, and do under limits

## Contents

1. Architecture feature table
2. What "use the hardware" means per generation
3. Software stacks that silently skip your card
4. Power caps and cooling
5. PCIe, switches and multi-card topology
6. Host RAM, page cache and disks
7. Profiling on locked-down or old setups
8. Inventory checklist

## 1. Architecture feature table

| arch | sm | examples | fast fp16 math | tensor cores | int8 path | bf16 | notes |
|---|---|---|---|---|---|---|---|
| Pascal | 6.0 | P100 | yes, half2 at 2× fp32 | none | no DP4A | no | HBM2; fp16 cuBLAS with fp16 accumulation is the fast path |
| Pascal | 6.1 | P40, P4, GTX 10xx | no (1/64 rate) | none | DP4A (4×int8 dot) | no | compute in fp32 or int8, never fp16 |
| Volta | 7.0 | V100, Titan V | yes | fp16 (mma.m8n8k4) | DP4A | no | |
| Turing | 7.5 | T4, T10, RTX 20xx, Quadro RTX | yes | fp16 (m16n8k8), int8, int4 | int8 tensor cores (~2× fp16) | no | 64 KB shared memory per SM; no `cp.async` |
| Ampere | 8.0 / 8.6 | A100 / A10, A40, RTX 30xx | yes | + bf16, tf32, sparsity | int8 tensor cores | yes | `cp.async`; most modern kernels target this as the minimum |
| Ada | 8.9 | L4, L40, RTX 40xx | yes | + fp8 | | yes | |

Check your card's real numbers instead of datasheets. Peak TFLOPS assume boost clocks that a capped card never holds. Measured under a 100 W cap on a T10:

- cuBLAS fp16 reached ~30 TFLOPS.
- `torch._int_mm` int8 reached 68-70 TOPS.
- Sustained, fp16 ran at 585 MHz and 100 W, int8 at 735 MHz and 75 W.
- Per MHz, which is the figure to keep: int8 ~87 GOPS/MHz, fp16 ~50 GFLOPS/MHz. A GEMM loop holds a lower clock than GEMMs mixed with memory-bound kernels, so inside a real block the int8 GEMMs reached ~100 TOPS against the loop's 63. For a stage's ceiling, multiply the per-MHz figure by that stage's busy clock.

## 2. What "use the hardware" means per generation

The point of moving to a newer card is what it adds. A port that stops at "it runs in fp16" leaves that unused.

- **P100 (sm_60).** cuBLAS with `CUBLAS_COMPUTE_16F` (fp16 accumulation) runs at ~2× fp32-accumulate (15-16.6 vs 7.2-8.3 TFLOPS). A video DiT's linears moved to it gave 2.14× on the clip. Guard against fp16 overflow per GEMM.
  - fp16 math helps only where work is compute-bound (prompt/prefill tiles), not in bandwidth-bound decode.
  - BF16 is emulated: keep BF16 weights off cuBLAS paths.
- **P40-class (sm_61).** fp16 is unusable. Use fp32 or DP4A int8 kernels.
- **V100 (sm_70).** fp16 tensor cores, no int8 tensor cores.
- **T4/T10 (sm_75).** int8 tensor cores are the headline. Linears, attention and expert GEMMs in int8 with per-token or per-row activation scales gave the largest single gains in both ports.
  - No bf16: run bf16 models in fp16 and check for overflow, where outlier rows need scaling.
  - Some kernels are built for sm_80+ only (FlashAttention-2, many fused attention and norm kernels, `cp.async` pipelines), so expect to write or port a few.
- **Anything with less VRAM than the model.** The levers become placement: experts or layers in pinned host RAM with a VRAM cache, KV cache in RAM with a hot cache, layer splits across cards. See the LLM serving catalogue.

## 3. Software stacks that silently skip your card

The most common reason an old card is "slow": the fast path exists but is never taken.

- **Architecture checks written for one generation.** `capability >= (8, 0)`, `major == 6`, `major < 7` and similar send unlisted cards to slow generic paths (often Triton or eager PyTorch).
  - In the LLM port, checks written for Pascal sent sm_75 to slow Triton attention. With Triton attention, Q8_0 models read at 90-180 tok/s; with the right kernels, thousands.
  - When a number looks bad, profile and look at the kernel names first.
- **Prebuilt wheels without your architecture.** A kernel package built for sm_80+ fails with "no kernel image is available", or a framework catches the error and falls back. Check with `cuobjdump --list-elf <lib>.so` or by calling the op directly.
- **Toolkits that dropped your card.** CUDA 13 removed Maxwell, Pascal and Volta from nvcc and cuBLAS. Driver branch 580 is the last for them. For those cards, pin a 12.x toolkit for every build (CMake `CUDAToolkit_ROOT`, `CUDA_HOME`), or a build links the new cuBLAS and fails at runtime.
- **Framework defaults tuned for new cards.** Examples from the video port:
  - ComfyUI ran text encoders with fp32 activations;
  - on cards without bf16 it moved the encoder's output to RAM and projected it on the CPU;
  - its dynamic VRAM allocator crashed with a multi-card node.
  Read what the framework does on your architecture, not what it does on the developer's.
- **Libraries that disable themselves.** A fused-kernel backend was off under one CUDA major version, so its "fused" ops ran as chains of eager PyTorch ops.

## 4. Power caps and cooling

- **Clock follows temperature and power.** Passively cooled datacenter cards in a desktop case passed 80 °C within five minutes even at 100 W. Warm cards ran 5-13% slower. Benchmarks need cool-down pauses, and production speed should be quoted for sustained load.
- **Memory traffic costs clock under a cap.** Kernels with less DRAM traffic ran 200-300 MHz faster on the same card. Cutting bytes pays twice.
- **int8 draws less power than fp16** for the same work, so it holds higher clocks.
- **Find the stages that sit at the cap, and rank their levers by work removed.** A stage whose power stays at the cap with utilization near 100% throughout is power-bound: its time follows the energy it uses. Fewer bytes, fewer ops and fp16 → int8 all pay there. Overlap and concurrency save no energy, so the clock drops and takes the time back. A copy-engine all-reduce was bit-identical and 3-10% faster per block in a short benchmark, and 0.3-0.75% faster per step in the real clip, where the denoise stages sat at 100 W the whole time. Short benchmarks run in bursts too brief to reach steady power, so prove any overlap lever in the full run. `scripts/monitor_summary.py` lists the power-bound stretches of a run.
- **Application clocks** gave nothing on cards that sit at their power cap anyway.
- **Two "identical" cards differ.** One idled 9 °C warmer and ran 80-100 MHz slower while sampling, because of where it sat in the case. Plot both cards' temperature and clock over a run before blaming a split for imbalance.
- **Keep the cap fixed while tuning.** Raising it changes every number, and without more airflow it buys heat, not speed.

## 5. PCIe, switches and multi-card topology

- **Measure link width and generation after every boot or hardware change** (`nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current`, under load since idle links downclock). A card that trained at x4 instead of x16 caps everything that crosses the bus.
- **Switches.** Cards behind one PCIe switch can do peer-to-peer at the switch's internal speed, even with a slow uplink. One older switch card dropped off the bus at Gen3 and froze the host; it was stable at Gen2.
- **Latency vs bandwidth.** A chipset-attached slot doubled small-copy latency (10.3 vs 5.5 µs) at the same bandwidth. That hurts per-token all-reduces more than bulk copies.
- **On consumer boards, check where the second slot goes.** On a B550 board with a Ryzen APU, card 0 trained at 3.0 x8 on the CPU and card 1 at 3.0 x4 behind the chipset, sharing that link with the SSD and network. Two-card tensor parallel still worked well there, once the exchange was rebuilt ([build page](../builds/consumer-am4-2x-p100.md)).
- **Test P2P for correct bytes, not just for speed.** On that board, with the IOMMU on, card-to-card copies returned corrupt data. Compare against a copy through host RAM before trusting it, and turn it off for every engine you benchmark.
- **On a slow link, prefetching may only move the wait.** Fetching keys and values from host RAM on a second stream removed waits of 14-31 ms a layer and saved nothing (4.50 against 4.46 s): other work slowed by as much, probably on the same link.
- **Tensor parallel needs a real link.** Over an x1 link it moves as much as it saves. Over a shared x4 uplink, 2 cards beat 3 and 4 unless sums go peer-to-peer.
- **All-reduce time is often skew, not transfer:** 4.6 µs standalone against ~15.8 µs inside a server, because one card waits for the other. Measure the skew before tuning the protocol.
- **Overlapping communication with compute rarely pays on these cards.** NCCL's kernels take SMs and memory bandwidth from the GEMMs (about a quarter of the time hidden at best). Copy engines avoid that, but on a card at its power cap the overlap still saves no energy, so the clock drops instead (§4). Make the transfer cheaper or fewer, and bound the gain before building anything: skip the collective (wrong output, real timing) and time the block without it. Skipping the large all-reduces took a block from 150 to 128 ms, which cut 5-7 s per-clip estimates to a few seconds.
- **Peer copies: issue them on the source card's stream, both directions at once, and check GB/s each way against the link.** Issued on the destination's stream, the two directions of a swap ran one after the other (6.6 GB/s). On each source card's stream they ran together at 12.9 GB/s each way and beat NCCL (110 MiB in 8.9 against 10.8 ms). Related traps:
  - torch's cross-device `copy_` syncs with both cards' current streams;
  - a raw `cudaMemcpyPeerAsync` on stream 0 lands on whichever card is current;
  - on legacy default streams the two directions serialize.
- **NCCL tuning rarely helps on two cards.** Channels, threads, protocol and buffer size gave nothing; `NCCL_P2P_USE_CUDA_MEMCPY=1` hung.
- **Big-BAR cards and many GPUs can exhaust the BIOS's address space** and hang at POST. Fewer cards, or a BIOS with larger MMIO above 4G, is the fix.

## 6. Host RAM, page cache and disks

Inference pipelines on small-VRAM cards move a lot through host RAM: model weights, offloaded layers, KV caches, text encoders between uses. On a 64 GB host with tens of GB of models, the memory subsystem was a bottleneck several times:

- **Memory-mapped loads under pressure re-read the disk.** A 128 KiB readahead through page faults gave ~2 GB/s off an NVMe that reads 4.6 GiB/s with parallel 16 MiB `pread`s. Under memory pressure, read-ahead pages were evicted before use (27 GB read for 18.4 GiB of weights). Use O_DIRECT parallel reads into reused buffers for large one-shot loads.
- **Transparent huge pages and compaction.** numpy and PyTorch request huge pages for large arrays. Near a memory-cgroup limit, each fault compacts memory, and loads slowed 3× with GBs still free. Watch `compact_stall` and `thp_fault_fallback` in `/proc/vmstat`. Reusing a few buffers avoids it.
- **Pinned (page-locked) RAM** makes host-to-card copies fast and asynchronous. It is also unmovable memory the kernel cannot reclaim. Pin what you reuse (weights reloaded every run, experts read every token), not everything.
- **Don't copy what you already have.** Keep the RAM tensors a model was loaded from and point the weights back at them on unload, rather than copying 24 GB back from the cards.
- **Re-reading the same file twice** (a draft model re-reading the target's weights, GGUF headers parsed per rank) is common. It shows up as load-time memory pressure.
- **Know a cold load's peak RAM.** A mapped checkpoint plus a page-locked copy of it is about twice the model: 52.7 GB for a 24.4 GiB text encoder. Three traps made it worse:
  - a small view into the mapping (a tokenizer's 0.1 GiB) kept the whole 26 GB file resident;
  - long-term page-locking migrates pages first, and the migration needed free memory that freshly read page cache did not give up in time (OOM inside `pin_user_pages`). Drop the file from page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`) before pinning;
  - with the page cache full, a cold load still OOMed the host: ~35 GB of cache sat on the kernel's active list and reclaim did not free it in time. Copying the model in pieces and dropping each piece's file pages did not help. Reclaiming the job's cgroup cache (`memory.reclaim`) before the load did.
- **The page cache does not keep big files between runs on a busy host.** Reading a 22 GB file through it took 7 s against 3.8 s with O_DIRECT, because it was evicted between clips.
- **Keep a RAM guard** that stops a job before the host starts swapping, and log why it stopped. A guard that kills the server while the job still exits 0 hides failures.

## 7. Profiling on locked-down or old setups

- **Nsight Compute** (`ncu`) needs admin rights on many systems (`RmProfilingAdminOnly=1`). Without it, find bottlenecks by ablation (see `kernels.md`).
- **Nsight Systems:** new versions dropped Pascal; an older version still works there.
- **The PyTorch profiler** (kernel names and durations) works without admin rights on every generation here. It is the quickest way to see which kernels actually run and how the time splits between linears, attention and elementwise ops.
- **Profile steady-state calls only.** Wrap the call you care about, start the profiler after the warm-up (calls 2-4, say), and divide by the number of calls. Profiling a whole script charged one-off setup to a block as a 10.7 ms copy that did not exist. `scripts/kernel_profile.py` does this and groups kernel time by family per card.
- **Labels lag code.** A project's labelled benchmark had a 91 ms "rest" row that silently included GEMMs and attention from newer code paths. When a category grows after a change, confirm it from kernel names.
- **Timing hooks** around a framework's own functions (load, unload, conditioning, decode) cover what profilers miss: Python, I/O, allocator and host-side waits.

## 8. Inventory checklist

Fill this in before ranking levers:

```
cards:          model, sm, count, VRAM each, power cap, cooling
features:       fp16 rate, tensor-core types (fp16 / int8 / int4 / bf16 / fp8), cp.async, shared mem per SM
measured peaks: fp16 GEMM TFLOPS, int8 GEMM TOPS, memory GB/s (at the cap, sustained, and per MHz)
links:          PCIe gen x width per card (under load), switch, P2P yes/no, all-reduce latency and GB/s
host:           RAM, free RAM during a run, disk read GB/s (parallel), cgroup limits, other services' disk and memory use
software:       driver, CUDA toolkit used for builds, framework versions, which kernels are sm-gated
```
