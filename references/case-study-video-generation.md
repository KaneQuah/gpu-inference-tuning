# Case study: LTX-2.5 text-to-video on 2× Tesla T10, 220 s → 76 s

A 5 s, 704×1280, 121-frame clip with audio, generated in ComfyUI with a 22B audio-video DiT (distilled, Q8_0 GGUF), two sampling stages (8 + 3 steps), a Gemma-based text encoder and a neighborhood-attention video VAE. The same graph had already been tuned for four Pascal P100s (255 s per clip). The new host had two Tesla T10s: Turing, sm_75, 15 GiB each, capped at 100 W, passively cooled, behind one PCIe switch, with 64 GB of host RAM.

The first pass took the clip to 83.7 s. A second pass, by a fresh session that had only this skill and the project's notes, took it to 75.3-76.7 s cold and 63-64 s warm, and showed why the remaining large ideas could not pay (section 6).

To time the same graph on your own cards, stage by stage: [docs/reproduce-t10.md](https://github.com/KaneQuah/ComfyUI-P100-TensorParallel/blob/t10/docs/reproduce-t10.md) in the port's repository.

## Contents

1. How the work was planned
2. The ladder: every step and its gain
3. The steps in detail, in order
4. What was tried and dropped
5. What generalizes
6. The second pass, with this skill

## 1. How the work was planned

1. **Prior work first.** Other sessions' notes had a partial T10 attempt and the P100 code's assumptions. That found the first blocker before any measurement: comfy_kitchen's fused neighborhood attention needs sm_80, so the fp16 VAE fell back to an eager path.
2. **Port unchanged, then measure.** The P100 path ran as is on the T10s: 220 s. That became the baseline, and its output the reference.
3. **The user set the first priorities.** They chose "int8 and a faster VAE decode first", because the point of the new cards was their int8 tensor cores. The standing instruction became: aim at the hardware features the old cards lacked, and don't stop at fp16.
4. **Stage breakdown with a time graph.** After the first two levers, each stage was timed: text encode, two sampling stages, upscaler, VAE decode, loads, saving. Options were listed per stage next to what was in use, and the ordered list was agreed. Each later round started from a fresh breakdown.
5. **Comparisons the user asked for, at the same settings:**
   - 5 s clip: 4× P100 255 s against 2× T10 93 s at that point.
   - 8 s clip: 2× P100 447 s against 2× T10 133 s.
   These kept the work honest against the old setup.
6. **One lever per commit, pushes only on request.** Every commit message and the results doc carry the before/after numbers, the clocks and the accuracy check.

## 2. The ladder

Whole clip, cold server, same seeds, same prompt:

| step | clip (s) | lever |
|---|---|---|
| P100 path unchanged on T10 | 220 | baseline |
| int8 linears (DiT) | 205 | int8 tensor cores, per-channel weights, per-token activations |
| fp16 VAE | 179 | VAE in fp16; attention still cast to an fp32 kernel |
| tensor-core neighborhood attention | 163 | new fp16 mma kernel for the VAE's 3-D windowed attention |
| fp16 SDPA for DiT attention | 153 | memory-efficient SDPA instead of a GEMM-softmax-GEMM path |
| fp16 launch flags for text encoder and VAE | 149.7 | small modules off bf16 (no bf16 on Turing) |
| per-frame adaLN broadcast | 148.8 | no change for text-to-video; 10% per block for image-to-video |
| int8 attention (DiT video self-attention) | 132.7 | int8 Q/K after a Hadamard rotation |
| fused elementwise kernels | 115.8 | five fused kernels, each including the quantization that follows |
| shard build from block buffers | 109.1 | O_DIRECT parallel reads instead of memmap page faults |
| text encoder layer split | 93.0 | each layer on the card holding it, fp16 linears, no copy-back |
| small levers (padding, connector cache, pinned reload, buffer pool) | 89.7 | found by timing the loader and conditioning calls |
| fused VAE decoder blocks | 86.6 | norms, RoPE, SiLU fused; q/k/v in one buffer |
| int8 VAE decoder GEMMs | 83.7 | quantization fused into the producing kernels |

A second clip in the same server (warm) went 85 → 73 s over the last four steps. The tensor-core attention kernel then got a grouped launch order (1.07-1.10× on its main call). The second pass (section 6) took the clip to 75.3-76.7 s cold and 63.2-64.1 s warm.

## 3. The steps in detail

### int8 linears (220 → 205 s)

- **Measured first:** cuBLAS fp16 ~30 TFLOPS against `torch._int_mm` 68-70 TOPS under the 100 W cap.
- **Built:** a CUTLASS sm_75 int8 GEMM with per-row (token) activation scales and per-column weight scales in the epilogue, loaded without torch extensions. GGUF Q8_0 weights were re-quantized to per-channel int8.
- **Accuracy, on activations captured during a real clip**, per linear against fp64: 16F 0.001-0.003, int8 0.009-0.04. One layer (text-attention queries) had max/rms 52 in its input and 0.16 error, so it stays at 16F through a skip list.
- **The trap:** the GEMM's fp32 output store was wrong for two tile shapes. A test against exact references caught it; the kernel always stores fp16 now.
- **Gain:** a block's linears 119 → 55 ms. The clip gained less, because linears were only part of a block (see the next bottleneck below).

### fp16 VAE and tensor-core neighborhood attention (205 → 163 s)

- **fp16 VAE:** 38.7 s of decode instead of ~60. But attention, cast to an fp32 kernel, was then 68% of a tile.
- **The new kernel:** FlashAttention-2 style with mma.m16n8k8 (fp16 in, fp32 accumulate). A CTA takes a 64-query block and streams the union of its windows in 64-key chunks, with the NATTEN mask per element. Warps skip chunks none of their rows can see.
  - 5.6× the fp32 kernel on the hot call.
  - Error against eager fp32: 2.2e-4, the same as the fp32 kernel rounded to fp16.
- **Gain:** decode 38.7 → 18.2 s.

### Attention (163 → 132.7 s)

- **fp16 SDPA:** memory-efficient SDPA beat a GEMM-softmax-GEMM path at both shapes, and its error was 20× lower (2.8e-4 vs 6e-3).
- **int8 attention:**
  - Video self-attention at 14k tokens: 89 → 28 ms.
  - Error of a block's update against fp32 attention: 6.2e-3, against 3.9e-3 for fp16.
  - Audio attentions in int8 raised their error 30× and saved nothing, so they stayed fp16.
  - The clip gained more than the block benchmark predicted (stage 2 48.5 → 36.4 s), because the cards held higher clocks under the cap.

### Fused elementwise kernels (132.7 → 115.8 s)

- **The bottleneck that int8 exposed:** a profile put ~95 ms of a 215 ms block in ATen elementwise chains, each reading and writing a [14080, 4096] fp32 tensor.
- **Five kernels**, each fused with the int8 quantization or layout change that follows it:
  - adaLN with int8 quantization: 6.97 → 1.82 ms;
  - FFN bias + gelu + quantize: 9.03 → 1.09 ms;
  - all-reduce partial + bias + gate + residual: 4.97 → 1.92 ms;
  - q/k norm + rope in the attention layout: 15.75 → 2.43 ms;
  - head gate + quantize: 1.51 → 0.28 ms.
- **Gain:** block 215 → 153 ms. Error unchanged (6.20e-3 → 6.21e-3).

### Loading and I/O (115.8 → 109.1 s)

- **The problem:** the per-card weight shards were sliced out of the GGUF's memmap, at ~2 GB/s through 128 KiB readahead. During a clip the host was short of memory (the text encoder had just been moved to RAM). Pages read ahead were evicted before use, so 27 GB came off disk for 18.4 GiB of blocks.
- **The fix:** a reader thread reads each block once with O_DIRECT and parallel preads, up to three blocks ahead, into buffers both cards slice from.
- **Gain:** build 11.9 → 5.3 s. Shards byte-identical.

### Text encoder (109.1 → 93.0 s)

- **Three causes of ~29 s on the Gemma encoder:**
  - ComfyUI runs text encoders with fp32 activations, so fp16 weights were cast up and ran without tensor cores. Fix: fp16 inputs with fp32 accumulation, 5-7× faster per GEMM.
  - On cards without bf16, the encoder output was moved to RAM and projected on the CPU (1.3 s). Fix: send the input to the weights' card.
  - Unloading copied 24 GB back to RAM with the cards idle. Fix: keep the RAM tensors the encoder was loaded from and re-point the weights.
- **Plus a layer split:** each layer runs on the card that holds it.
- **Gain:** second encode 5.85 → 1.83 s, first 10.3 → 5.9 s. Conditioning 2.5e-4 from fp32, cosine 1.0.

### Small levers (93.0 → 89.7 s cold, 85 → 77 s warm)

These were found by putting a synchronized timing hook on ComfyUI's load, unload and conditioning calls:

- **Prompt padding:** prompts were left-padded to 1024 tokens; trimming them gives the same output: 1.83 → 0.47 s per encode.
- **Text connectors:** 16 transformer blocks re-ran per prompt per sampler. Caching them across stages and running them in fp16: 3.7 → 0.8 s.
- **Encoder reload:** loading from pageable memory onto one card and then moving modules: 3.4 s. Page-locked RAM copies sent straight to each module's card: 1.1 s.
- **Huge-page compaction:** numpy asks for huge pages on large arrays, and near the memory-cgroup limit each fault compacted memory, slowing the read 4.3 → 12.5 s. Reusing a few anonymous-mmap buffers: 5.2 s.

### VAE decode (89.7 → 83.7 s)

- **Profile of one tile:** the last stage (8 transformer blocks over 1.1M tokens) was 89% of it. About half of that was elementwise passes, the rest attention and GEMMs.
- **Fused blocks:** norms + modulate, q/k norm + RoPE, SiLU × up as kernels, and q/k/v kept in one buffer that the attention kernel reads and overwrites in place. Tile 3.6 → 2.5 s, peak memory 5.1 → 4.4 GiB.
- **Rounding-order trap:** adding the residual inside the GEMM (`addmm_` into x) rounds twice at the residual's magnitude, and cuBLAS's fp16 split-K made it worse: 1.2-1.6× the stock error. Doing the add the stock way matches stock exactly, at ~4% of the speed.
- **int8 decoder GEMMs:** only paid after the producing kernels (the norm and the SiLU) wrote int8 rows with per-row scales. A real tile went from 84.5 to 64.3 dB vs fp32: 0.2 of an 8-bit level RMS, far above the H.264 floor.
- **Tile size:** larger tiles fit only thanks to the fused blocks' lower memory and saved ~0.7 s. Any tiling was ~40 dB from an untiled decode, so tile size is a speed lever, not a quality one.

### Neighborhood-attention kernel tuning (1.07-1.10× on its main call)

- **No profiler counters** without admin rights, so the bottleneck was found by ablation:
  - without K/V loads 1.37× faster;
  - loads served from L1 1.23×;
  - half the QKᵀ products 1.10×;
  - no exponentials 1.06×.
- **Fix:** a grouped launch order (t in pairs, h in eights), so CTAs that share keys are resident together in L2. Bit-identical.
- **Lost:** 128-query CTAs, half-precision exponentials, occupancy changes.

## 4. What was tried and dropped

- **SmoothQuant for the int8 linears:** estimated (every layer ≤ 0.022 error) but not built, since the skip list covered the one bad layer.
- **int8 for the audio attentions:** 30× the error, no time saved.
- **3 CTAs per SM for the attention kernel** (168 registers, small spill): same speed.
- **128-query CTAs** (fewer key loads per query): slower, since one CTA per SM stalls at every barrier.
- **Moving the sampler's non-block weights to a card:** no change; that work is compute-bound.
- **Larger VAE tiles for quality:** no effect; tiling error is set by the decoder's receptive field.
- **ComfyUI's dynamic VRAM:** crashed with an illegal memory access on the first forward of the multi-card node; runs use `--disable-dynamic-vram`.

## 5. What generalizes

- **The model is not the pipeline.** Loads, the text encoder, I/O and the VAE were about half the gains.
- **A hardware feature pays only once its overheads are fused.** int8 GEMMs need the quantization inside the kernel that writes the activations.
- **After each lever the bottleneck moves.** Re-profile; don't follow the original plan blindly.
- **Elementwise chains are memory traffic.** On a power-capped card that traffic also costs clock.
- **Match the stock rounding order where you claim stock accuracy.**
- **Exact levers (caching, I/O, scheduling, launch order) are cheap to verify. Take them.**
- **Compare against the old hardware at the same settings,** so the port's value is a number, not an impression.

## 6. The second pass, with this skill (83.7 → ~76 s cold)

A fresh session that had not seen the first pass followed this skill's loop on the same clip: prior work, inventory, baseline, a stage table with ceilings, the ledger, one lever at a time. Its feedback shaped several sections of this skill.

### Baseline and ceilings

- **The baseline reproduced the record:** 84.6 s cold and 70.3 s warm against 83.7 and 73.1, at the same busy clock (1155 against 1108-1157 MHz). With other host load gone and the text encoder's file dropped from page cache before each cold clip: 80.0 s cold, 67.4 s warm.
- **The first baseline was 13% slow** (94.7 s), because a driver build was running on the host: the decode's CPU tail went from 0.3 to 8 s and the mp4 encode doubled. Later, another service reading ~1 GB/s from the same NVMe cut model reads to a quarter.
- **Peaks measured on these cards at the 100 W cap:**
  - fp16 GEMM 32.5 TFLOPS at ~640 MHz (50.5 GFLOPS/MHz);
  - int8 GEMM 63 TOPS at ~716 MHz (87.4 GOPS/MHz);
  - DRAM 293 GB/s;
  - pinned host-to-card 13 GB/s for one card, 25 GB/s for both;
  - NCCL all-reduce 10.7 GB/s;
  - NVMe 4.1-4.6 GiB/s with parallel O_DIRECT reads.
- **The sustained peak was a floor, not a ceiling.** Inside a block the int8 GEMMs reached ~100 TOPS at 1270-1490 MHz, because GEMMs mixed with memory-bound kernels hold a higher clock than a GEMM loop. The stage table used the per-MHz figure times each stage's busy clock.
- **A stage-2 block, one card, 161 ms of kernels:** NCCL all-reduces 49, int8 GEMMs and the one fp16 linear 38, attention 30, fused kernels 26, leftover ATen ops 17.

### What landed

| lever | measured | accuracy |
|---|---|---|
| fused norm + RoPE for the audio ↔ video cross attentions, the last attention path still on torch ops | block 153 → 147 ms (stage 2), 42.5 → 40 ms (stage 1); ~0.6 s of steps per clip | error against fp32 1.13e-2, the same as stock |
| keep torch's GPU cache through the framework's 31 cache flushes per two-clip run | warm clip 66.0-68.7 → 65.0-66.3 s | exact |
| convert the frames to packed uint8 once and give libx264 frame threads | save 1.96 → 1.0 s | same bytes into the encoder |
| load the VAE in a thread during stage 1 | cold clip 77.9 → 75.8 s | frame hashes match |
| three one-kernel rewrites of leftover work: shard requantization, a small fp32 dequantization, a transposed weight read | shard build 4.7 → 3.8 s; stage-1 steps 2.1 → 2.0 s | bit-identical |
| cold-load memory fix (below) | peak RAM after the text-encoder node 52.7 → 27.7 GB | exact |

Result: **75.3-76.7 s cold, 63.2-64.1 s warm**, against 80.8-83.8 and 68.1-69.2 s at the start of the pass on the same quiet host. Stage 1 went 28.0 → 23.6 s cold, stage 2 25.1 → 24.2 s, and the video decode 11.5 → 11.1 s: the two stages at the power cap barely moved.

### The cold-load crash

Cold clips killed the host (a global OOM) whenever the text encoder's 26 GB file was already in page cache. Two causes:

- **A small view kept a big file alive.** The tokenizer kept its 0.1 GiB of model data as a view of the checkpoint's memory mapping, which kept the whole file mapped and resident beside the encoder's 24.4 GiB of weights. Copying the tokenizer's tensors fixed that.
- **Pinning needs free memory first.** One clip in four still died. Page-locking the 24.4 GiB copy is a long-term pin, and the kernel migrates pages before pinning them. The migration needed free memory that the freshly read page cache did not give up in time (the OOM trace runs through `pin_user_pages`). Dropping the file's page cache before pinning fixed it.

One risk stays open: with the host's page cache full, a cold clip still dies host-wide. The first theory was that the framework's loader, copying the encoder out of its mapping at ~10 GB/s, made the peak. A loader that copied in pieces and dropped each piece's file pages changed nothing, so that theory was wrong. About 35 GB of cache sat on the kernel's active list, and reclaim did not free it in time. Reclaiming the job's cgroup cache (`memory.reclaim`) before each cold clip works; a fix inside the node is still open.

### Why the large levers lost

The NCCL all-reduces were the largest item in the block, so three levers aimed at them were estimated at 5-7 s each. None came through:

- **The stages were power-bound.** Both cards sat at 95-102 W and 97-99% busy through both denoise stages. A copy-engine all-reduce, which uses no SMs, was built anyway. It was bit-identical, and the block went 150 → 145.5 ms and 41 → 37 ms in the benchmark. In the clip, steps went 2.102 → 2.096 s and 8.03 → 7.97 s. The overlap saved no energy, so the clock dropped and took the time back.
- **The bound came too late.** Skipping the large all-reduces (wrong output, real timing) took a block from 150 to 128 ms and from 40 to 31 ms. That capped sequence parallelism at ~1 s and int8 all-reduces at ~0.5 s, so neither was built. Measured first, it would also have saved the copy-engine build.
- **NCCL tuning** (channels, threads, protocol, buffer size) gave nothing, and `NCCL_P2P_USE_CUDA_MEMCPY=1` hung. Finer overlap chunks lost with NCCL, whose kernels slow the compute they overlap about as much as they hide.
- **Kernel work at the cap was not pursued.** The int8 attention kernel ran at ~1.7× its ceiling and the VAE attention could use double buffering, but in a power-bound stage the same MMA work at the same energy gains little.

Also lost or dropped:

- **Starting the shard read early:** 78.6 → 82.9 s cold. Host-side slicing, not the read, bounded the build, and reading ahead competed with the framework's own model loads.
- **Pipelining the shard build** (copy block i+1 while block i requantizes): 0.3 s.
- **Reading the GGUF through the page cache:** 3.8 → 7 s, because the 22 GB file did not stay cached between clips.
- **Keeping the built int8 shards in RAM between clips:** ~3 s per warm clip and exact, but 17.6 GiB more RAM beside the encoder's copy pushed the clip into OOM at a 50 GB cap. Worth it on a host with that much RAM free.
- **SmoothQuant for the one fp16 linear:** its estimated error (0.022) was several times the fp16 path's own (3.3e-3), so it failed the accuracy rule before any build.

### Measurement traps

- **A microbenchmark's own bug decided a lever.** Peer copies issued on the destination card's stream ran the two directions one after the other (6.6 GB/s) instead of together (12.9 GB/s each way). For a while the ledger said copy engines lost to NCCL.
- **Profiling a whole script** charged one-off setup to the block as a 10.7 ms copy that did not exist. Profiling calls 2-4 of the block alone fixed it.
- **A project's own labelled benchmark lagged its code.** A 91 ms "rest" row silently included the fused FFN GEMMs and the int8 attention. Kernel names told the truth.

### What it adds

- **Check whether a stage is power-bound before ranking its levers.** If it is, rank by work removed. Hiding work pays only outside the cap: loads, host waits, encoding.
- **Bound a lever by removing its cost before building it.**
- **Page-cache state and other host load are part of every whole-run measurement,** cold runs above all.
- **A plateau can be shown, not just claimed.** By the end every row in the ledger was measured or ruled out, and the largest remaining lever (~3 s) is blocked by host RAM, not by code.
