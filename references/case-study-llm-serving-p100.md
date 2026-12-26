# Case study: GGUF LLM serving on 2× Tesla P100 in a desktop

The same SGLang fork as in the [T10 case study](case-study-llm-serving.md), tuned on the hardware it was first written for, but on a consumer board: AM4, one card on PCIe 3.0 x8 from the CPU, the other on x4 through the chipset, 30 GB of usable RAM, 175 W per card, and card-to-card transfers that corrupt data and stay off. The model is a 35B-A3B MoE (Qwen-family, Q4_K_XL) that fits on the two cards with about 1.6 GiB each to spare.

Parts, settings and current results are on the [build page](../builds/consumer-am4-2x-p100.md). This file is how it got there and what was dropped.

## Contents

1. Planning
2. The ladder
3. Steps in detail
4. Traps that cost the most time
5. Rejected
6. What is left
7. What generalizes

## 1. Planning

- **A settings sweep came first, and lost.** Six levers, one server each: no setting beat the launch script. What it did show was the real limits: VRAM for the KV hot cache, and transfers through system RAM.
- **The target was another engine, on the same machine.** Two P100-specific engines, Project Neo and Scream-P100, were faster with one chat. The owner's priority was to match them there, without excusing a one-chat gap with eight-chat wins.
- **Dissect before porting.** A small CUPTI library was loaded into all three unmodified engines (`CUDA_INJECTION64_PATH`), on the same prompts. Every moment on each card was assigned to one part (attention, experts, mixers, exchange, draft, idle), so the parts add up to the step. That gave a list of gaps in ms per step, largest first, with the function in the other engine that closes each.

What the dissection said, one chat writing:

| | tokens per step | ms per step | tok/s |
|---|---|---|---|
| fork (before the later steps) | 3.15 | 24.0 | 131 |
| Neo | 2.88 | 20.8 | 138 |
| Scream | 2.51 | 27.2 | 92 |

At equal width (4 rows) the fork's step already matched Neo's: 23.8 ms each. The gap was in drafting, not in the main kernels: 2.2 ms a step of draft passes. Without the split into tokens per step and ms per step, the work would have gone into the wrong kernels.

## 2. The ladder

One chat unless noted, tok/s. Medians of three fresh prompts or three files.

| state | writing | code edits | reading 24k | 8 chats, total |
|---|---|---|---|---|
| shared-RAM all-reduce, larger hot cache | 108 | 109 | 1,053 | 244 |
| 2 MTP drafts instead of 1 | 112 | 123 | 1,079 | |
| 1 MTP draft, plus up to 7 copied from the prompt | 105 | 179 | 1,081 | |
| 3 MTP drafts when there is nothing to copy, plus kernel work | 127 | 189 | | |
| half-precision prompt kernels | 124 | 198 | 1,304 | |
| overlapped reading, one-kernel block selection, small draft vocabulary, faster mat-vecs | 142 | 229 | 1,681 | 305 |
| expert-kernel accuracy fix, 3,072-token chunks | 139 | 226 | 1,813 | 298 |
| live server, 24 decode steps between chunks | **140** | **225** | | **298** |

Before the first row, a benchmark that repeats its prompts went from 90 to 107 tok/s with one chat when the shared-RAM all-reduce went in (paired runs).

Rows are checkpoints of a moving code base, one server each, so a row's gain belongs to everything merged since the row above. Writing varies by about ±4% between single runs.

## 3. Steps in detail

### All-reduce through shared RAM (+19.5% with one chat)

- **The cost:** without P2P, each small decode all-reduce goes through NCCL's host path. At 8 KB that is 22 µs inside a CUDA graph, about 82 times a step.
- **The replacement:** both cards map one shared-memory buffer. Each thread writes a 16-byte vector, 12 bytes of data plus a sequence tag, into the peer's inbox and spins on its own until the tag arrives. 22.1 → 11.9 µs at 8 KB, 71.6 → 50.9 µs at 64 KB.
- **The gain was five times the estimate.** The microbenchmark predicted 3-4%. In the server it saved 3.5 ms a step. The cause of the extra was not established.
- **Proof it is exact:** 0 differing bits against NCCL in 447,222 real all-reduces per card, and 0 wrong values in 2.8 million stress exchanges. PCIe does not promise that a 16-byte store arrives whole, so this is evidence, not a guarantee. A verify mode that runs NCCL beside it stays in the code, and a timeout traps instead of hanging.
- **Layout decided it.** An 8-byte tagged form was 3-30× slower than NCCL. Data followed by a fence and a flag saved only 5 µs.

### Drafting (edits 109 → ~180-189)

- **Copied drafts for edits.** When the reply repeats the prompt, up to 7 tokens are drafted by lookup. The first attempt crashed or starved the hot cache, because it reserved graph memory for 8 chats × 8 tokens. Capping the tokens per step over all chats at 16 fits the memory that was already reserved: 8 wide for one or two chats, 4 for four, 2 for eight.
- **Three MTP drafts with one chat.** Longer MTP chains lost in other setups. Here a fixed chain of three won once verify steps were cheap per extra row.
- **A small draft vocabulary.** Token ids follow merge order, so rare tokens sit at the end: ids past 98,304 of 248,320 were 0.03% of code tokens and 0.14% of English docs. Each card scores half of the kept ids and sends only its best candidates. The earlier cut never applied on two cards, because it was compared with one card's share of the matrix.

### Prompt reading (1,081 → 1,813 at 24k)

- **Half-precision prompt kernels** for experts and 8-bit dense layers, in fp16 pairs with frequent folds to fp32. Tile layout from Scream-P100 (MIT).
- **Overlapped reading.** Layers that work row by row ran on every row on both cards, then both stopped for an 8 MB all-reduce (4.8 ms). Now each card keeps its own half of the rows, and rows travel on the copy engines while the other half computes. The scheme is Project Neo's (MIT); the code is new.
- **Block selection for sparse attention in one kernel** instead of a chain of sorts, top-k and copies.
- **Bigger chunks, once they fit.** 3,072-token chunks first cut the hot cache to 11,760 tokens and writing from 194 to 122 tok/s in a long chat. The peak came from one block that kept large tensors alive after using them. Freeing them took the buffer from 192 to 120 KiB a token, and 3,072 then fitted with the cache unchanged.

### First word on follow-up turns at ~110k tokens (5.2 → 3.8 s)

- 0.4 s was the CPU re-encoding the whole chat every turn. Encoding only what changed: 5.22 → 4.46 s.
- A short last chunk cost as much as a full one, so fewer, larger chunks helped: 4.46 → 3.85 s.

### Shared prompts and agents

- **A resent prompt was never shared again.** Hybrid models can resume only where a recurrent state was saved. After eviction, each agent's reread saved its state at the end of its own prompt, where no other agent passes. Saving it at the deepest fork took a repeat of eight agents' first turn from 0% cached in 69-71 s to 73% in 22-23 s.
- **Several agents starting at once each read the shared prompt,** because nothing is published until the first answer ends: 2-7 full reads. Sending the shared prompt once by itself first took turn 1 at 98k from 381 to 178 s, with no code change.

## 4. Traps that cost the most time

- **The hot cache starves quietly.** Two levers left it with 8 tokens a layer. The server started, answered correctly, and wrote 10-19% slower.
- **A kernel that passed the text tests failed its own check.** The 3-16 row expert kernel had 1.24-1.63× the error of the reference kernel, against a limit of 1.1×, while text loss over 40,880 tokens showed nothing. The cause was long fp16 sums of quants not centred on zero. Centring them and folding to fp32 every 16 values brought the mean error to 0.68e-3, half the reference kernel's 1.33e-3, for 0-5% of its speed. The slower per-op path it replaces is still more exact (about 0.30e-3).
- **An accuracy test that barely ran the new code.** Its requests were too short for one kernel and rarely the right width for another. Check that the path under test actually runs.
- **One question is not a finding.** The new code put 7 of 10 facts in order at 116k where the original got 10. Twenty questions on each showed no difference (181 against 173 of 200).
- **A shared benchmark seed.** A multi-agent test reused its prompts, so its second run hit (or, with the bug above, missed) a cache the first run had filled.

## 5. Rejected

| lever | result |
|---|---|
| MTP off | -29 / -25 / -14 / -10% at 1 / 2 / 4 / 8 chats |
| 4,096-token chunks, on the starting code | edits -42%, hot cache down to 8 tokens a layer |
| fewer recurrent-state slots (36, 32) | -18% and -21% at 8 chats: the eighth chat has to wait |
| NCCL protocol and channel settings | ±1 µs per small all-reduce |
| hot-cache spare 600 instead of 750 MiB | +2% (noise) for less headroom |
| stopping a draft chain below a probability cut-off | 4 drafts with a cut-off 119-122 tok/s, against 130-137 for a fixed 3 |
| fetching keys and values ahead on a second stream | 4.50 against 4.46 s: the waits went, other work slowed |
| smaller chunks when many chats are active (live switch) | 45.4 against 41.9 s for 8 chats. It works, but fixed 3,072 is better |

## 6. What is left

- **16 tokens per step for edits:** two of three edits ran about 10% faster, but it takes VRAM from the hot cache.
- **Three MTP drafts with 2-4 chats.** Only one chat uses them today. Not measured.
- **A smaller spare** to give the hot cache back what 3,072-token chunks took. Estimated at +8% or more with eight chats writing.
- **Skipping the MTP pass while copying:** about 2% on edits (estimate).

## 7. What generalizes

- **On a consumer board, look at the exchange first.** Settings gained nothing here. Replacing the small all-reduce gave +19.5%.
- **Split speed into tokens per step and ms per step** before choosing between drafting and kernels.
- **Trace a faster engine on your own machine** if there is one. A gap in ms per part, with the function that closes it, beats guessing. Credit what you port and keep its licence.
- **Find what sets the peak before trading memory.** Freeing a few tensors early made a rejected lever (larger chunks) win.
- **A fixed setting can beat an adaptive one.** Measure the switch against the best fixed value at every load, not against the old default.
