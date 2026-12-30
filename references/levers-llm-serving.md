# Lever catalogue: LLM serving on older or smaller GPUs

Options per part of a serving stack, with what each gave in real runs. Most numbers come from a GGUF-serving fork of SGLang on 2× Turing T10 (100 W) and 2-4× Pascal P100, and from llama.cpp on the same cards. Rows marked *AM4* come from a desktop build with two P100s on PCIe 3.0 x8 and x4, no P2P, 175 W ([build page](../builds/consumer-am4-2x-p100.md), [case study](case-study-llm-serving-p100.md)). Models were MoE (Qwen-family 35B-A3B and a larger "Flash-Next" MoE) and dense 8B-27B. Use this after the stage breakdown. Don't apply it top to bottom.

## Contents

1. Ceilings first
2. Know which regime you are in
3. Decode (writing): bandwidth and launches
4. Prefill (reading): compute
5. MoE experts and placement
6. KV cache placement and precision
7. Speculative decoding
8. Multi-card
9. Scheduling and batching
10. VRAM budget
11. Loading
12. Accuracy checks for serving

## 1. Ceilings first

Work out what the hardware allows before tuning, and report progress as a share of it, so a target above the ceiling shows up on the first day. Use bandwidth and GEMM throughput measured at your power cap (a copy kernel and a large GEMM, each sustained for a minute), not datasheet numbers. The arithmetic here is adapted from Sybil Solutions' inference-optimisation skill (MIT, https://github.com/sybil-solutions/inference-optimisation-skill).

- **Decode, one stream.** Add up the bytes read per emitted token:
  - every dense weight: attention, shared experts, norms, the LM head;
  - routed experts: per MoE layer, top_k × bytes per expert;
  - the KV cache: context length × KV bytes per token per full-attention layer × those layers (for sparse attention, only the selected keys);
  - recurrent or linear-attention state, read and written.

  Ceiling (tok/s) = measured bandwidth ÷ bytes per token. With tensor parallel each card reads its share, so add the cards' bandwidth, then add the all-reduce latency × all-reduces per token to the time. On PCIe cards at one stream that latency is often the larger term.
- **Decode, several streams or a draft.** A step with B rows reads the dense weights once, the union of experts the rows route to (up to min(n_experts, B × top_k) per layer), and each stream's own KV. With speculative decoding, add the draft model's bytes × draft length, and divide the step time by the mean accepted length.
- **Prefill.** FLOPs per token ≈ 2 × active parameters + 4 × full-attention layers × heads × head_dim × position (half the prompt length on average). Ceiling = measured GEMM throughput ÷ FLOPs per token. Half the measured peak is a realistic target for whole layers.
- **Time to first token** is at least one forward pass over the prompt. **Startup** is at least weight bytes ÷ disk read speed, plus allocation and JIT or graph builds.
- **KV capacity.** Tokens that fit = (VRAM − weights − state slots − runtime reserve) ÷ KV bytes per token. Compare it with the contexts you must serve before choosing where the KV cache lives.

## 2. Know which regime you are in

- **Decode** (one or a few rows per step) is bound by memory bandwidth and by kernel launches. Precision of the math barely matters; bytes read and kernels launched do.
- **Prefill** (thousands of rows per chunk) is compute-bound. Tensor cores, GEMM efficiency and all-reduce bandwidth matter.
- **The same lever can win in one and lose in the other.** int8 tensor cores gave +14% on 8k prompts (2724 → 3107 tok/s) and also on large-MoE prompts (1047 → 1178). In decode they were slower than fp16, with 17× the error, because one scale per 32 columns forces short int8 sums.
- Measure 1 chat, 2-4 chats and 8+ chats separately. A lever for one chat often loses at eight.

## 3. Decode (writing): bandwidth and launches

| lever | what it gave | notes |
|---|---|---|
| fuse the decode step into fewer launches (whole MoE block in one launch with grid barriers, one-launch recurrent/GDN step, fused residual mix) | MTP 98 → 118-132 tok/s | each kernel costs ~10-15 µs; a verify step had ~1430 of them |
| CUDA graphs for decode | essential in a Python-launching server; nothing in llama.cpp | depends on how expensive launches are in the engine |
| read each weight once for all rows in a step | +14-24% at 2-16 rows | batched and speculative decode put several rows through each layer |
| repack quantized weights at load for aligned, lane-sliced reads | Q8_0 at 94% of bandwidth (1 row) vs 84% stock; IQ experts 2× | same bytes, rearranged so each lane reads only its own values |
| pick the kernel by row count | fp16 custom mat-vec for 1-2 rows, cuBLAS from 3 rows | without it, 8 chats wrote 185.8 instead of 270 tok/s |
| lower-bit quants | not faster per weight | every type cost about 8-9 effective bits per weight in the kernels; Q4_K_XL decoded faster than IQ3_S |
| small kernels with too few blocks | n-gram layer 77 → 13.5 µs on 32 blocks instead of 4 | check the grid size of every kernel under 100 µs |
| fp16 math in decode | ±noise | bandwidth-bound |
| *AM4:* load weights before the input is ready, and pass results through marked words instead of barriers | expert kernel 117-134 → 81-87 µs at 4 rows; writing step -7% | from 404 Engine (MIT). Method and traps: [kernels.md](kernels.md) §7 |
| *AM4:* join combine, mix and the next projections in one launch the same way | 74 → 52 µs at 4 rows; step of 4 tokens 17.8 → 15.5 ms, code +11-13% | 1-4 rows only; nothing for 8-wide edits or four chats |

## 4. Prefill (reading): compute

| lever | what it gave | notes |
|---|---|---|
| int8 tensor cores for expert GEMMs, scales per 256 columns (gate/up) and 64 (down) | +14% (Qwen4 8k), +12% (Flash-Next 14.7k) | perplexity within noise; error ~2e-2 vs fp16 1e-3 |
| grouped-by-expert GEMM with in-tile dequantization | 612 → ~880 tok/s | the same pattern won in three engines |
| bigger prompt chunks where memory allows | 1043 → 1145 tok/s (1024 → 4096) | size the chunk to the memory left; 8192 helped one model and not another |
| attention kernels with no artificial key limit | 26.0 → 18.6 ms a layer at 131k (fp16), 20.0 → 9.0 (q8_0 K/V) | an old limit came from benchmarking on random keys |
| top-k key selection in two kernels instead of torch gemm + topk + sort | 96 → 14 ms a layer at 131k | deterministic top-k |
| llama.cpp: larger micro-batch for prompts (`-ub 4096`) | reading 499 → 621 tok/s; writing ~4% slower | it takes VRAM from the expert cache |
| fuse elementwise epilogues around cuBLAS GEMMs you can't beat | +1.8% on 8k prefill | one pass replaced three torch kernels and two big intermediates |
| *AM4:* fp16-pair kernels on Pascal for prompt experts and 8-bit dense layers | 24k read 1,081 → 1,304 tok/s | no measurable text loss over 65k tokens; sums fold to fp32 every 128 columns |
| *AM4:* free big tensors early so a larger chunk fits | peak 192 → 120 KiB a token; 2,048 → 3,072-token chunks took the first word of a ~5k follow-up at ~110k from 4.46 to 3.85 s | without the memory fix the same chunk size starved the hot cache, and writing fell from 194 to 122 tok/s |
| *AM4:* don't re-encode the whole chat on the CPU every turn | first word 5.22 → 4.46 s at ~110k tokens | invisible in a GPU profile |

## 5. MoE experts and placement

When the model does not fit in VRAM:

| lever | what it gave | notes |
|---|---|---|
| experts of the first N layers in pinned host RAM, LRU cache of recently used experts in VRAM | 6.5 → 27 tok/s (with the Turing fixes); 17-18 without the cache | routing was near uniform: a fixed "hot" set was useless, an LRU of 40 of 512 experts a layer caught ~60% |
| copy a spilled layer into a VRAM slot for prompts, read it in place for decode | 8k prompt 215 → 641 tok/s | one slot is enough |
| place by page from a routing profile | +14% decode | profile on prompts unlike the test prompts |
| llama.cpp: all experts in pinned RAM (`-lm none`) plus a VRAM expert cache (`--moe-cache-mib`) | writing 24 → 33.4 tok/s on a hybrid MoE over 2 cards; pinned RAM alone raised reading 393 → 499 tok/s | the cache needs ~1 GB free per card; pinning ~48 GB left little RAM for anything else on a 64 GB host |
| expert parallelism vs tensor-split experts | depends | EP imbalance cost ~10-14% of expert time |
| early or next-layer expert prefetch into L2 | -2% | don't start |

## 6. KV cache placement and precision

| lever | what it gave | notes |
|---|---|---|
| KV in host RAM as q8_0, with a VRAM hot cache of recent selections | ~3% slower than all-VRAM at 128k; hit rate 99.8 / 95.2 / 92.2% at 32k / 128k / 512k | works when attention reads a sparse selection (59-67% repeat step to step) |
| choose placement automatically | VRAM when it holds the context, else RAM + hot cache | size the hot cache from free VRAM, with a spare |
| pack the selected context per layer for prefill instead of paged reads from RAM | 4-7× | paged prefill makes every query fetch over PCIe |
| KV precision | q8_0 or better | fp8_e5m2 KV measured +0.06-0.14% perplexity and 96.6-98.0% top-1 agreement; set your own floor and keep it |
| KV in RAM, or a hot KV cache, for models with few attention layers | not worth it below several hundred thousand tokens | attention in 8 of 40 layers: 8 KB per token. llama.cpp's KV offload freed 0.25 GB per card and was slower |
| where KV lives barely moves prefill | ~1000 tok/s at 8k in all placements | prefill is compute- and all-reduce-bound |

## 7. Speculative decoding

| lever | what it gave | notes |
|---|---|---|
| MTP head, 1 draft token | +20-35% at 1-2 chats | acceptance ~75-80% at position 1, ~35% beyond; longer chains lost even at high acceptance. In llama.cpp on a hybrid MoE: 1 / 2 / 3 draft tokens gave 36.2 / 34.3 / 31.6 tok/s at 66 / 50 / 38% acceptance |
| n-gram / prompt-lookup drafts on top of MTP, width chosen per step | edits 95 → 167-170 tok/s; 33 → 54 on the big MoE | long drafts only when the reply is repeating earlier text |
| cut-vocabulary draft head (first 80-130k rows) | +2-7% | check acceptance across languages; too small a cut drops tokens |
| drafting with many chats | loses | turning it off above N chats did not pay either: the gated steps were slower than no MTP |
| sampled (probabilistic) acceptance at temperature > 0 | +12-20% in one engine | temperature-0 benchmarks hide it |
| *AM4:* cap the tokens verified per step over all chats (16), not per chat | one-chat edits 109 → ~180 tok/s with 8 chats still allowed | 8 wide at 1-2 chats, 4 at 4, 2 at 8. Reserving 8 chats × 8 tokens left the KV hot cache with 8 tokens a layer, or ran out of memory |
| *AM4:* 3 MTP drafts with one chat, when there is nothing to copy | part of 105 → 127 tok/s, with other kernel changes | contradicts the rows above and below: it won here once an extra verify row was cheap. A fixed 3 (130-137) beat 4 with a probability cut-off (119-122) |
| *AM4:* 1 MTP draft instead of 3 while under 70% of recent drafts were right | prose +1 to +30%, code and edits unchanged | a limit of 80% slowed code by ~6% |
| *AM4:* score only the first 98,304 token ids in the draft head | misses 0.03% of code and 0.14% of English tokens | check the cut applies: an earlier one was compared with one card's share of the matrix and never took effect on two cards |
| sweep draft length for each chat count and context length | on Pascal, 2 MTP steps accepted 2.6-2.8 tokens yet ran 4-25% slower than 1 | judge by tok/s, not acceptance; the best length changes with load |

Benchmark text flatters drafting: greedy long stories accepted 95-100%. Use real chats and edits.

## 8. Multi-card

- **P2P all-reduce** beat NCCL for small decode sums on 4 P100s (+21%). On two cards behind one switch, NCCL was at the link limit for prefill sums.
- **Most in-server all-reduce time was one card waiting for the other.** Measure skew first.
- **Fuse the all-reduce with the next op** (residual mix, RMSNorm) to save launches.
- **No rank may branch on its own GPU event query.** Ranks that pick draft widths from their own timings can disagree and hang the next collective. Let rank 0 decide and broadcast.
- **No P2P? Replace the small all-reduce (*AM4*).** Two cards swapping sequence-tagged 16-byte vectors through shared system RAM took 11.9 µs at 8 KB against NCCL's 22.1, and one-chat writing rose 19.5% (90 → 107 tok/s), five times what the microbenchmark predicted. Bit-identical to NCCL over 447,222 real all-reduces per card. PCIe does not guarantee that a 16-byte store arrives whole, so keep a verify mode and a timeout.
- **For prompts, hide the exchange (*AM4*).** Work that runs row by row (residual mixers, norms) needs only half the rows on each card. Send rows on the copy engines while the other half computes, instead of stopping for an 8 MB all-reduce after every block (4.8 ms through system RAM).
- **More cards behind a shared x4 uplink were slower:** 2 / 3 / 4 cards gave 115 / 110 / 96 tok/s.

## 9. Scheduling and batching

| setting | effect |
|---|---|
| send a finished prompt's first token when its chunk ends, and let prompts that arrive during a chunk join the next | removes a chunk of latency per prompt |
| short gather wait (20 ms) before a prompt chunk, for models where small chunks cost almost as much as large ones | 2 × 500 tokens read 300 → 562 tok/s; costs a lone prompt ~0.03 s |
| interleave K decode steps between prompt chunks | without it a long document froze all chats (0.1 tok/s, 79 s gap); K = 32: 31 tok/s, 1.8 s gap |
| chunk size | sets the longest chat gap (0.9 / 1.7 / 3.2 s at 1024 / 2048 / 4096) |
| *AM4:* K = 16 / 24 / 32 with 8 chats of 60k, each getting 5k new tokens | first word 19.9 / 20.9 / 21.7 s; writing while others read 11.5 / 17.1 / 22.1 tok/s a chat; all done 41.9 / 42.0 / 42.7 s. With 6-8 chats joining and leaving, the first word moved more: 9-10 / 17 / 23-25 s |
| *AM4:* smaller chunks when many chats are active, switched live | works, but 8 chats finished in 45.4 s against 41.9 s for a fixed 3,072 |
| mixed prefill + decode batches | removed the freeze but not the crawl; left off |
| several long prompts at once (llama.cpp) | total reading 6-17% slower than one at a time; the last of four started after 110-119 s |
| prefix (radix) cache | check that it hits: the server's cached-token count should be > 0 on a repeated prefix. Hybrid models may checkpoint state only at request ends, so the first repeat of a long document with a new question read it all again (1M tokens: 1,209 s to first token) |
| *AM4:* send a shared system prompt once, alone, before starting the agents | 8 agents on a 98k prompt: first turn 381 → 178 s, warm-up included. Started together, 2-7 of them each read it in full, because nothing was published until the first answer ended |
| *AM4:* save a hybrid model's state at the fork that prompts share, not at the end of a resent prompt | repeat of an 8-agent turn after eviction: 0% → 73% cached, 69-71 → 22-23 s |

## 10. VRAM budget

On 15-16 GB cards, VRAM is the constraint behind half the settings.

- **State slots can starve the KV pool.** Recurrent-state models reserve slots per request. MTP with the default slot count left 34k KV tokens on 2 cards; 15 slots gave 130k. Read the log's computed token capacity after every change.
- **Find dead VRAM:**
  - a rotary table sized for 1M positions (256 → 32 MB);
  - staging buffers (64 → 8 MB);
  - a flat graph reserve (0.3 GB → 48 MB + 9 MB per row);
  - logprob slices (64 → 16 MB).
  Together these grew a hot cache from 28k to 62k tokens a layer.
- **Leave a spare when a cache takes "all free VRAM".** A prompt-logprob request killed a server whose cache had taken everything at start.
- **Check the fitted size, not the setting.** Too large a spare silently left the hot cache with 8 tokens a layer, and edits fell from 54 to 44 tok/s. Log the fitted size and read it.

## 11. Loading

- A draft model loader re-read the whole 55 GB target file. Large numpy arrays requested huge pages, and the kernel stalled compacting memory with 10 GB free. Fixing both took peak memory pressure from 23-43% to ~1%.
- One clean load proves nothing for intermittent pressure. Repeat it.
- Keep JIT, autotune and CUDA-graph caches on persistent storage and build them before the server starts. The first start after a cache miss can be 2-3× slower, and a copied cache directory may still recompile.

## 12. Accuracy checks for serving

- **A benchmark harness:** Sybil's `bench.py` covers startup, time to first token, single-stream and aggregate decode, cold prefill at several lengths and needle retrieval against any OpenAI-compatible server, and flags looping output and failed requests. Use it, or check that yours covers the same.
- **Perplexity** at several context lengths (2k-window perplexity ending at 24k, 32k, 64k, 127k) tests the prompt path only.
- **Decode vs re-read:** generate greedy text, re-read it as a prompt, and count positions where the prompt pass prefers another token. One disagreement at a near-tie in 2,000 tokens was normal here.
- **Edit tasks with a known answer** catch drafting and KV bugs that perplexity can't.
- **Check the text in every speed benchmark.** A drafting bug produced "!!!!" with perfect acceptance.
- **Restart the server between benchmark lines when drafting from n-grams.** llama.cpp's n-gram lookup keeps what it learned across requests, so a later line drafts from earlier answers.
- **Small prompt sets give false regressions.** 12 prompts showed a repeatable 2% loss that was batch grouping changed by rounding; 64 prompts showed none.
- **Ask enough questions before calling a regression.** One "list ten facts in order" question at 116k scored 7 against 10 for new and old code. Twenty questions each scored 181 and 173 of 200.
- **Check that the test runs the new path.** Requests of 160 tokens were too short for one new kernel and rarely the right width for another, so a clean score said little.
- **KV route consistency:** with KV in RAM a prompt's first chunk may read fp16 K/V and later ones q8_0. A "before" switch must reproduce the old route for both.
