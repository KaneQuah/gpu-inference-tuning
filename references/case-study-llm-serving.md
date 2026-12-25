# Case study: GGUF LLM serving on 2× Tesla T10

An SGLang fork that serves GGUF models had been built for two Pascal P100s. Its Pascal kernels, KV cache in host RAM, n-gram drafting and scheduling fixes were moved to two Turing T10s: sm_75, 15 GiB each, 100 W cap, one PCIe switch, 64 GB host RAM. Two models mattered:

- **A 35B-A3B MoE** (Qwen-family, Q4_K_XL and IQ3_S). It fits on the two cards.
- **A larger "Flash-Next" MoE** at IQ3_S. It does not fit: about 1 GB of experts per layer for 35-36 layers stays in pinned host RAM.

## Contents

1. Planning
2. The ladder
3. Steps in detail
4. Traps that cost the most time
5. Rejected
6. What generalizes

## 1. Planning

- **Measure first, then decide.** The first job was a table of what already ran and how fast, at 1, 2, 4 and 8 chats, with long prompts and edits. That table set the order.
- **Breadth was the value.** The P100 work had been chasing one specialized single-model engine. On the T10s the fork's strengths were model and quant breadth, KV spill to RAM, long context and several chats, so those were measured as carefully as single-chat speed.
- **Use the new hardware.** The owner's instruction was explicit: target int8 tensor cores, not just fp16, "otherwise stay on the old cards". Every int8 path was then checked for accuracy (perplexity, decode vs re-read).
- **Compare with upstream.** Stock SGLang does not run on sm_75 as installed (its kernel wheel has no sm_75 build), so a patched stock was the comparison for ordinary models.

## 2. The ladder

Flash-Next (the MoE that does not fit), one chat, tok/s writing:

| step | tok/s |
|---|---|
| port as is (Pascal checks route sm_75 to slow Triton paths) | 6.5 |
| Turing fixes (architecture checks, tensor-core kernels where they win) | 17-18 |
| LRU expert cache in VRAM | 27.4 (31.4 with MTP) |
| int8 prompt experts, KV hot spare tuning, staging slots | 33-35 (MTP) |
| eight more levers (pooled expert mapping, scheduling, lookup drafting, key selection, attention) | **39.9**, 46.8 total at 2 chats |

The same levers lifted edits from 33 to 54 tok/s and 14.7k-token reads from 1177 to ~1370 tok/s.

35B-A3B, Q4_K_XL: cold reads at 128k rose from 2100 to 3156 tok/s. Writing at 1 / 4 / 8 chats with MTP went from 118 / 250 / 281 to 118 / 268 / 335 tok/s, ahead of 2× P100 (262 total at 8 chats). One chat stayed slower than on the P100s.

## 3. Steps in detail

### Turing fixes (6.5 → 17-18)

- **Architecture checks** written as `== 6`, `>= 7` and `< 7` for Pascal sent sm_75 to slow Triton paths. A profile that listed the kernel names found them.
- **Kernel choice by measurement on the new card:**
  - FlashInfer attention and sampling for most models; the port's own kernels for the two MoEs.
  - The port's fp16 mat-vec for 1-2 rows only, where it had been used up to 8 on Pascal; cuBLAS wins from 3 rows on Turing.

### Expert cache (17-18 → 27.4)

- **Routing was near uniform**, so a fixed set of "hot" experts was useless. An LRU of recently used experts worked: 40 of 512 per layer caught ~60%.
- **Experts stay in pinned RAM.** Misses are copied into VRAM slots through staging buffers.

### int8 prompt experts

- **The kernel:** GGUF weights and activations converted to int8 on the fly. Scales per 256 columns in gate/up, per 64 in down.
- **Gains:**
  - 35B-A3B 8k prompt: 2724 → 3107 tok/s.
  - Flash-Next 14.7k prompt: 1047 → 1178 tok/s.
  - Perplexity within noise on wiki, prose and code.
- **Extended to IQ3_S:** 3337 vs 2796 tok/s with fp16.
- **Decode was left fp16:** int8 there was slower at every size, with 17× the error.

### Long prompts

- **Key selection** (scoring and a deterministic top-512 in two kernels): 96 → 14 ms a layer on a 131k prompt.
- **Attention on tensor cores, no key limit:** 26.0 → 18.6 ms a layer (fp16 K/V), 20.0 → 9.0 (q8_0 K/V). The old 24,576-key limit came from a benchmark on random keys. Neighbouring rows of real prompts share keys, so tensor cores win at every length.

### Scheduling

- **First tokens:** sent when their prompt chunk ends, and late prompts join the next chunk.
- **Gather wait:** a 20 ms wait before a chunk for Flash-Next, where small chunks cost almost as much as large ones. It was a trade on the 35B (better throughput, later first token for long prompts), so it stays off there.
- **Decode steps between prompt chunks** keep running chats alive while a long document is read.

### VRAM budget

- The KV hot cache takes what is left after a configured spare. Too much spare silently left 8 tokens a layer, and edits fell from 54 to 44 tok/s. The log line with the fitted size became part of every benchmark check.
- With all levers on, 70-140 MB per card stayed free after 58k-token prompts.

## 4. Traps that cost the most time

- **Draft layers numbered from 0.** With experts in RAM and MTP, prompts of 65+ tokens produced "!!!!". The draft model's layer 0 replaced the target's layer 0 in the expert table. The speed benchmark had reported perfect draft acceptance on that garbage. Every benchmark now prints BAD TEXT when the output is degenerate.
- **Heat.** 83 °C after ~5 minutes of continuous load at 100 W. Warm cards read ~13% slower. Benchmarks pause to cool down, and results compare only runs from similar temperatures.
- **Perplexity only tests prompts.** Decode kernels needed decode-vs-reread and edit checks.
- **A RAM guard killed the server while the job reported success.** Grep for the guard's message in every run log.
- **KV routes differ by chunk** (fp16 for the first chunk, q8_0 later, with KV in RAM). A/B switches must reproduce both.

## 5. Rejected

- 5 staging slots; 64-column steps; early expert fetch; lookup width 16.
- int4 tensor cores (accuracy).
- 8192-token chunks on the 35B (3114 vs 3107 tok/s, no gain).
- Turning drafting off above N chats: gated steps were slower than no drafting.
- int8 decode.

## 6. What generalizes

- **Check the kernel names before tuning anything.** Six-fold losses came from architecture gates, not from slow kernels.
- **Prefill and decode want different levers.** int8 helped one and hurt the other.
- **Placement is the lever when the model doesn't fit.** Cache by recency when routing is uniform, and size caches from measured free VRAM with a spare.
- **Benchmark on real inputs** (keys, prompts, routing), **and check the output** of every speed run.
- **Write down the rejected levers with their numbers.** Half the ledger is "tried, lost, here's why".
