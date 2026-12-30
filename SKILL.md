---
name: gpu-inference-tuning
description: >-
  Port ML inference (LLM serving, diffusion and video generation, VAEs, text encoders) to GPUs it was not
  tuned for, then speed it up in measured, accuracy-checked steps. Built for older or constrained NVIDIA
  cards (Pascal, Volta, Turing, power-capped datacenter cards) and multi-card or small-VRAM hosts, where
  stock kernels are missing, fall back to slow paths, or ignore the card's strengths such as fp16 or int8
  tensor cores. Use it whenever someone wants a model to run, or run faster, on particular GPUs, for example
  "it's slow on my P40s", "port this to T4/V100/P100", "use the int8 tensor cores", "where does the time
  go", "speed up the VAE decode or the text encoder", "tune this CUDA kernel" or "why is this card slower
  than it should be", even when they ask for only one optimization, since the method decides which one pays.
license: MIT
---

# GPU inference tuning on hardware nobody tuned for

The method behind two ports to a pair of 100 W Turing cards (Tesla T10, sm_75):

- **A text-to-video pipeline** (LTX-2.5 in ComfyUI) went from 220 s to 76 s per 5 s clip over two passes. On the four Pascal cards it ran on before, the same clip took 255 s.
- **An LLM server** (SGLang with GGUF models) went from 6.5 to 40 tok/s on a model that did not fit on the cards.

Neither came from one big idea. Each was a ladder of 10-15 measured steps, plus as many ideas that were tried, measured and dropped.

The skill is the loop that produced those ladders. Worked examples and lever catalogues live in `references/`. Read the one that matches the job when you reach the step that needs it.

## The loop

```
0. Look for prior work          1. Inventory the hardware        2. Baseline + reference output
        |                                 |                                  |
        +-------------> 3. Time every stage (where does the time go?) <------+
                                          |
                     4. List the options per stage, estimate, rank
                                          |
                   5. One lever: microbench -> implement -> accuracy gate
                                          |
                 6. End-to-end run, paired with the old path -> record
                                          |
                        7. Re-measure (the bottleneck moved) -> 3
```

Agree on the order of steps 4-5 with the person who owns the work. They often know which stage hurts in practice, or which hardware feature they bought the cards for. In the video port the user asked for "int8 and the faster VAE decode first". They were right about int8 being worth it, and the stage breakdown showed the VAE was the second-largest block of time.

### 0. Look for prior work first

Before measuring anything, search for earlier attempts: other branches, old notes, previous chats or issues, forks that target the same cards. Half-finished work often holds the trap you would otherwise hit, such as a kernel that needs sm_80 or a library wheel built without your architecture. The video port started by finding an abandoned attempt and its notes.

### 1. Inventory the hardware and its constraints

Write down, with numbers:

- **Architecture and features.** Compute capability, and which tensor-core types it has: fp16 from sm_70, int8 from sm_75, bf16 and `cp.async` only from sm_80. Note what it lacks, since kernels that assume a feature fail or silently fall back. `references/hardware.md` has a table and the traps.
- **Limits that change speed.** Power cap, cooling, VRAM per card, host RAM, PCIe topology (switch, lanes, peer-to-peer), disk read speed.
- **What the card is good at relative to the last one.** That is the point of porting. On Turing it is int8 tensor cores at about 2× fp16. Under a 100 W cap, sustained int8 matmul held 735 MHz at 75 W while fp16 throttled to 585 MHz at 100 W. A port that stops at fp16 leaves the card's main advantage unused.

Then check the software stack for silent fallbacks. Architecture checks written as `>= 8`, `== 6` or `< 7` send unlisted cards to slow generic paths, and prebuilt wheels may contain no kernels for your sm at all. When a number looks bad, look for those first: profile, and check which kernel names run.

### 2. Get it running unchanged: a baseline and a reference output

Run the stock path end to end with fixed seeds. Keep the output and the timing as the baseline. Also keep a reference output for accuracy: fp32 or fp64 for kernels and blocks, deterministic seeds for whole pipelines. Capture real intermediate inputs (activations, latents, prompts), because later microbenchmarks and accuracy tests should run on them. Random inputs mislead, as covered in `references/measurement.md`.

### 3. Time every stage before deciding anything

Instrument the whole pipeline, not just the model: model loads and unloads, text encoding, every sampler or decode step, VAE decode, file encoding, and the gaps between them. Synchronize the GPU before reading each timer. Draw the result as a time graph, since it decides the order of work. `scripts/stage_timer.py` does the synchronized timing and prints a text timeline. It can also wrap a framework's own functions (model load, unload, conditioning) without editing them.

In the video port this showed that model loads, the text encoder and the VAE together cost as much as the denoiser people wanted to optimize.

For each heavy stage, add a per-block microbenchmark at the real shapes, split by component: linears, attention, collectives, and everything else (norms, elementwise ops, Python). The "everything else" row is routinely a third of the time and invisible in a model-level profile. Use the project's own timers where it has them. Profile only steady-state calls, and confirm each category from kernel names, since labels lag the code (`scripts/kernel_profile.py`).

### 4. List the options per stage, estimate, rank

For every stage, write the options next to what is used now, with:

- **The ceiling.** What would this stage cost if it ran at the card's peak? Use FLOPs over peak, bytes over bandwidth, collective bytes over measured link bandwidth, or disk bytes over read speed. A stage far above its ceiling is a candidate; one near it needs a different algorithm, not tuning. Under a power cap, use throughput per MHz times the stage's busy clock, since a GEMM loop's "sustained peak" can sit below what GEMMs reach inside a real block (`references/hardware.md` §1). For LLM serving, `references/levers-llm-serving.md` §1 has the arithmetic: decode bytes per token (experts, KV and drafting included) and prefill FLOPs.
- **The expected gain** in seconds of the whole run, not percent of the stage. For a lever aimed at one cost, bound it first: remove that cost (wrong output, real timing) and time what is left. No lever on that cost can save more.
- **Whether the stage is power-bound.** Power at the cap with utilization near 100% for the whole stage (`scripts/monitor_summary.py` lists these stretches). There, time follows energy: rank levers by work removed, not work hidden, and prove overlap or concurrency levers in the full run (`references/hardware.md` §4).
- **Whether a small kernel is waiting.** One far from both ceilings (arithmetic and bandwidth), with power well below the cap, is probably waiting on memory latency or on its slowest block. Before tuning its arithmetic, check whether weights can load before the input arrives and whether barriers can go. On a P100 this took about a quarter to a third off kernels that were already tuned (`references/kernels.md` §7).
- **The cost** of the change, and its risk to accuracy.
- **Whether it changes the math.** A lever that leaves values bit-identical (caching, I/O, scheduling, launch order) can be checked exactly. A lever that changes rounding needs an accuracy gate.

Keep these in a lever ledger (`templates/lever-ledger.md`), one row per idea, with its status (adopted, dropped, open) and the measured numbers. The ledger stops you retrying dead ideas and is the most useful thing to hand over.

Rank by seconds saved per unit of effort, but take cheap exact levers in passing. In the video port, four small fixes found by timing ComfyUI's own load, unload and conditioning calls saved 8 s of a warm clip.

### 5. One lever at a time: microbench, implement, gate

1. **Microbench first, at real shapes, before writing the integration.** On int8 tensor cores the VAE decoder's linears took 0.71 s per tile instead of 1.0 s. But the activation-quantize pass they needed took back nearly all of it (tile 2.80 → 2.71 s). The benchmark showed the lever only pays if the quantization is fused into the kernel that produces the activations (2.91 → 2.56 s). Without the microbenchmark this would have shipped as "int8 didn't help".
2. **Define the accuracy gate before the change, relative to the path it replaces.** Measure the old path's error against the fp64/fp32 reference, then require the new one to stay within a stated factor of it. For example "fused block error ≤ 1.5× the stock fp16 block's error vs the fp32 block". Absolute thresholds pulled from the air are either too loose or fail on noise. For quantized paths, also measure the whole output (dB from fp32, perplexity, decode-vs-reread) and say where the error sits against the floors downstream, such as the video encoder.
3. **Test identities where the math should not change.** Two cards against one card bit-identical; a cache against no cache bit-identical; a reordered launch against the original bit-identical. Identities catch integration bugs that tolerances hide.
4. **Keep the stock path as the fallback.** New paths go behind a flag that defaults to off until verified, with a shape and dtype check that falls back to stock for anything unexpected. Turn the flag on in the example config once it passes.
5. **Keep or drop by a rule set in advance.** A change stays only if it beats the old setup measured both just before and just after it (old, new, old), on the metric it targets, and slows nothing else you measure by more than about 3%. Repeat any surprising win before believing it. Three levers in a row inside the noise means the stage has plateaued: write down where it stands against its ceiling and move to another stage. Kernel work is the same in small: after three tries under 3% each, look at the profile or the ablation again and change direction rather than tuning the same idea further.
6. **Commit one lever per commit**, with before/after numbers and conditions in the message. For kernel work, commit every try, failed ones included, so the best one can be restored exactly. Ask before pushing anything that others pull.

`references/kernels.md` covers writing and tuning kernels on these cards. That includes finding the bottleneck by ablation when the profiler needs admin rights, fusing elementwise chains, and rounding-order traps.

### 6. End-to-end, paired, recorded

Run the whole pipeline with the change and without it, close together in time, and record:

- the per-stage timings (from step 3);
- the average SM clock and the temperatures;
- the accuracy check against the reference;
- the result in the docs (a results table: one row per lever with the whole-run time), including what got slower.

Whole-run times swing by a few percent with card temperature under a power cap. Compare stage timings and clocks, not just totals, and attribute a gain only to the stages that changed. In the video port a 2.9 s improvement was 1.2 s of decode plus 1.7 s of model-load noise, and the docs say so.

### 7. Re-measure: the bottleneck moved

After each lever, return to step 3. Each lever exposes the next bottleneck:

- int8 linears made the elementwise chains 95 ms of a 215 ms block, which led to fused kernels.
- The fused kernels made the text encoder the biggest non-sampler stage (29 s), which led to a layer split.
- Then came loader gaps and I/O, then the VAE decode.

Stop a stage when its remaining levers cost more than they save. Say so in the ledger with the estimate.

## Measuring without fooling yourself

Read `references/measurement.md` before the first benchmark. The short version:

- **Pair your measurements.** Interleave A and B in one process (A B A B), report medians, and sample the SM clock with each timing. A run ten minutes later on a warmer card is not a comparison. `scripts/ab_timer.py` does this for PyTorch callables, on one card or several. `scripts/gpu_monitor.sh` logs clocks, power and temperature during a whole run, and `scripts/monitor_summary.py` gives the busy-time clock to quote.
- **Use real inputs.** A random latent put an int8 VAE path at 50 dB; a real one at 64. Random attention keys set a 24k-key limit that real prompts, whose neighbouring rows share keys, never needed.
- **Compare at the right layer.** A 77 dB frame difference becomes ~45 dB after H.264 encoding, and nondeterministic cuDNN audio decodes differ after AAC. Compare decoded frames, not mp4s. For LLMs, perplexity only tests the prompt path. Decode kernels need decode-vs-reread or edit-task checks.
- **Check the output of speed benchmarks.** Garbage text gives perfect draft acceptance and record tok/s.
- **Check the host and the page cache before whole runs.** A background build moved one baseline by 13%, and a model file left in page cache turned a passing cold load into a host-wide OOM.
- **Under a power cap, memory traffic costs clock, and hidden work is not saved work.** Kernel variants with less DRAM traffic ran 200-300 MHz faster on the same card. An overlap that won 3-10% in a short benchmark won under 1% in the full run, where the card sat at its cap.
- **A green test suite and "it's blocked" are both claims.** Run one real sample through the real path before calling a feature done. Before calling a step blocked, push it as far as it goes without the missing piece.

## Lever catalogues

- `references/levers-generation.md`: diffusion, image and video pipelines. Denoiser linears and attention, multi-card splits, text encoders, VAEs, loaders, file I/O.
- `references/levers-llm-serving.md`: LLM serving. Prefill against decode, quantized experts, KV placement, speculative decoding, VRAM budgeting, accuracy checks.
- `references/kernels.md`: writing and tuning kernels. Fusion, quantization fused into producers, rounding order, launch order and L2, occupancy, hiding memory latency, and bottlenecks found by ablation.
- `references/hardware.md`: architecture feature table, power and thermal behaviour, PCIe and host-RAM traps.

## Worked examples

- `references/case-study-video-generation.md`: LTX-2.5 text-to-video on 2× T10, 220 → 76 s in two passes. Every step with its numbers, the order they came in, and what was dropped. The second pass, by a fresh session following this skill, shows where power-bound stages stop the big levers.
- `references/case-study-llm-serving.md`: SGLang with GGUF models on 2× T10. Turing fixes, int8 experts, KV in host RAM with a hot cache, and drafting.
- `references/case-study-llm-serving-p100.md`: the same fork on 2× P100 in a consumer desktop without P2P. Rebuilding the card-to-card exchange, drafting, prompt reading, hiding memory latency in small kernels, and porting from faster engines after tracing them.

## Builds

`builds/` has one page per whole machine, by tier (consumer, workstation, server): parts, link topology, settings and dated results. Look there for a machine like the user's before estimating what theirs can do, and to see which limits come from the platform rather than the card.

## Skills to hand off to

This skill decides what to work on. Three public skills do narrower jobs well; use them (installed, or read from their repositories) at these points:

- **Measuring an LLM server and climbing towards its ceiling** (steps 2, 4 and 6): Sybil Solutions' inference-optimisation skill. It has ceiling arithmetic, a benchmark for any OpenAI-compatible server (`bench.py`: startup, time to first token, single and aggregate decode, cold prefill, needle retrieval, looping-output checks) and a keep-or-drop rule. https://github.com/sybil-solutions/inference-optimisation-skill
- **Iterating on one kernel** (step 5, once the stage breakdown has picked a kernel): AKO4ALL. A per-kernel loop with a commit per try, a stall rule, and checks that a fast kernel did real work. https://github.com/TongmingLAIC/AKO4ALL
- **Packaging a kernel for others to install** (after step 6): Hugging Face's cuda-kernels skill. kernel-builder, publishing to the Hub, and loading kernels into diffusers and transformers. https://github.com/huggingface/kernels/tree/main/kernel-builder/skills/cuda-kernels

Where they differ from this skill, keep this skill's accuracy rule: compare against the replaced path's own error on real inputs, not against a fixed tolerance.

## Reporting

When reporting a result, lead with the whole-run number and its conditions (hardware, clocks, settings), then the per-stage change, then accuracy. Give what was tried and lost, and what is left, ranked. `templates/results-entry.md` has the shape. Keep numbers with their units and conditions. "1.37× faster" means nothing without the shape, the clock, and what it was compared against.
