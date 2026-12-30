# Case study: GGUF LLM serving on 2× Tesla P100 in a desktop

The same SGLang fork as in the [T10 case study](case-study-llm-serving.md), tuned on the hardware it was first written for, but on a consumer board: AM4, one card on PCIe 3.0 x8 from the CPU, the other on x4 through the chipset, 30 GB of usable RAM, 175 W per card, and card-to-card transfers that corrupt data and stay off. The model is a 35B-A3B MoE (Qwen-family, Q4_K_XL) that fits on the two cards with about 1.6 GiB each to spare.

Parts, settings and current results are on the [build page](../builds/consumer-am4-2x-p100.md). This file is how it got there and what was dropped.

## Contents

1. Planning
2. The ladder
3. Steps in detail
4. Second pass: hiding memory latency
5. Traps that cost the most time
6. Rejected
7. What is left
8. What generalizes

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

## 4. Second pass: hiding memory latency

Three days after the ladder above, the small decode kernels were still the largest part of a writing step. A third P100 engine, [404 Engine](https://github.com/junkgpulab/404-engine) (MIT, read at commit 373bc238), publishes much shorter steps for the same model. It was read, not built or run here. Its fastest path needs card-to-card copies, which this board corrupts, so only the ideas that work without them were ported.

### The insight: the card was waiting, not computing

A decode kernel reads little data per block, so the time goes to waits more than to arithmetic or raw bandwidth. The older kernels waited in two places:

- **On memory, after the input was ready.** Each block took its input, asked for its weights, then sat through the full memory latency.
- **On the slowest block.** A grid barrier or a kernel boundary between two stages holds every block until the last one is done.

Neither wait is needed:

1. **Ask for the weights before the input exists.** Which weights a dense product needs does not depend on its input. Load the next ones into registers while the current ones are in use. For routed experts this holds from the moment the router has picked.
2. **Pass results by data, not by barrier.** Every word of a result buffer starts as a marker value, a NaN pattern that the card's arithmetic never produces. A consumer polls the words it needs and goes on when they have landed. The next launch uses the other half of the buffer while this half is cleared.
3. **Then join the stages.** Without a barrier between them, stages that were separate launches fit in one. Blocks that finish early start on the next stage. The gaps between launches were only about 0.9 µs each here, against 22 µs saved by the joined mixer at 4 rows, so most of the gain must be the start-up and tail inside each kernel. That is an inference: the parts were not timed separately.
4. **Share the work by ticket.** In both kernels, warps draw later pieces of work from a counter, so one that finishes early takes more.

The weights and the formulas stay the same. Only the order of waiting changes.

### What it gave

Both kernels take one block per SM on all 56 SMs. Microseconds on the card, from microbenchmarks; for the experts, "before" is whichever older kernel served that row count:

| kernel | 1 row | 2 rows | 4 rows | 8 rows |
|---|---|---|---|---|
| experts, before | 71-73 | 86-99 | 117-134 | 168-204 |
| experts, streamed | 48-50 | 60-66 | 81-87 | 129-146 |
| combine + mix + recurrent projections, separate | 64 | 73 | 74 | |
| the same, joined | 45 | 48 | 52 | |

In the server, one chat, each change against the code just before it:

| change | writing step | code | file edit | prose |
|---|---|---|---|---|
| streamed experts (1-8 rows) | 19.7-20.0 → 18.4-18.6 ms | 161-177 → 178-185 tok/s | 280 → 306 | 102-109 → 111-115 |
| joined mixer (1-4 rows) | 4 tokens: 17.8 → 15.5 ms; 2 tokens: 12.4 → 10.3 ms | 185-191 → 209-213 | 303 → 305 | texts differ, compare the step times |

One start per setting, median of 6 runs a prompt for the first row and 3 for the second. The two rows used different step measures, so don't chain them. Edits run 8 rows wide, which the joined mixer does not take. Four chats rose from 223 to 250 tok/s with the streamed experts, and gained nothing from the joined mixer.

**Accuracy.** Largest error of the streamed experts against fp32: 2.0-2.2e-4 (older kernels 0.6-1.8e-3). Joined mixer against fp64: 2.1-2.3e-4 (separate kernels 2.7-6.6e-4). 40,000 launches of changing sizes gave the same bits every time. GSM8K with the streamed experts: 99 of the first 100.

### Draft count by accept rate

Also from 404 Engine, and not a kernel change. Three MTP drafts always is wrong for prose, where most miss. The drafter now takes one while under 70% of its recent drafts were right. Four prose prompts went from 115 / 117 / 126 / 95 to 125 / 124 / 128 / 124 tok/s; code and edits did not move. A limit of 80% slowed code by about 6%.

### Together

The merged code, all defaults, one chat: **prose 137-152, code 213-219, file edit 304 tok/s**, with steps of 10.7 / 15.5 / 25.6 ms at 2 / 4 / 8 tokens. Four chats wrote 222 tok/s in total, in a different test from the 250 above. A 29,847-token prompt read at 1,673 tok/s. These prompts are not the ones in section 2, so the two sets of tok/s don't compare.

Against the code before this pass, on the same prompts: two prose prompts 109 / 102 → 152 / 139 tok/s, two code prompts 177 / 161 → 213 / 219, the file edit 280 → 304. The prose texts differ between runs, so part of that gain is luck with drafts.

**The cost is headroom:** free VRAM fell to 12 MiB on one card during the long prompt, with two allocation failures the server recovered from. The code before this pass ran as low. Eight chats with long prompts have not been run on it.

### Doing this safely

- **A missing write hangs the card.** Bound the polling loop and trap when it runs out.
- **Real results can carry the marker's bits.** Rewrite such a value to another NaN before storing it.
- **Check that the poll reads memory.** The compiler moved a volatile-looking load out of the loop, so the block looked at the same old words forever. An inline `ld.volatile` fixed it.
- **Watch the stack.** Indexing the kernel's arguments as an array put 128 bytes on the stack. Plain conditionals brought it to 0.
- **Stress with changing sizes.** Races and stale halves of the buffer show up between launches of different widths, not in one repeated launch.

## 5. Traps that cost the most time

- **The hot cache starves quietly.** Two levers left it with 8 tokens a layer. The server started, answered correctly, and wrote 10-19% slower.
- **A kernel that passed the text tests failed its own check.** The 3-16 row expert kernel had 1.24-1.63× the error of the reference kernel, against a limit of 1.1×, while text loss over 40,880 tokens showed nothing. The cause was long fp16 sums of quants not centred on zero. Centring them and folding to fp32 every 16 values brought the mean error to 0.68e-3, half the reference kernel's 1.33e-3, for 0-5% of its speed. The slower per-op path it replaces is still more exact (about 0.30e-3).
- **An accuracy test that barely ran the new code.** Its requests were too short for one kernel and rarely the right width for another. Check that the path under test actually runs.
- **One question is not a finding.** The new code put 7 of 10 facts in order at 116k where the original got 10. Twenty questions on each showed no difference (181 against 173 of 200).
- **A shared benchmark seed.** A multi-agent test reused its prompts, so its second run hit (or, with the bug above, missed) a cache the first run had filled.

## 6. Rejected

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
| streaming the recurrent step too (second pass) | not built: at most about 2.5% of a step (estimate) |

## 7. What is left

- **16 tokens per step for edits:** two of three edits ran about 10% faster, but it takes VRAM from the hot cache.
- **The second pass on other models.** Both new kernels are written for this model's expert sizes and weight types. Other MoE models on the fork still run their older kernels.
- **Three MTP drafts with 2-4 chats.** Only one chat used them in the ladder. Not measured.
- **A smaller spare** to give the hot cache back what 3,072-token chunks took. Estimated at +8% or more with eight chats writing.
- **Skipping the MTP pass while copying:** about 2% on edits (estimate).

## 8. What generalizes

- **On a consumer board, look at the exchange first.** Settings gained nothing here. Replacing the small all-reduce gave +19.5%.
- **Split speed into tokens per step and ms per step** before choosing between drafting and kernels.
- **Trace a faster engine on your own machine** if there is one. A gap in ms per part, with the function that closes it, beats guessing. Credit what you port and keep its licence.
- **Look for waits before arithmetic in small kernels.** Loading weights before the input arrives and replacing barriers with marked words took about a quarter to a third off kernels that had already been tuned.
- **Find what sets the peak before trading memory.** Freeing a few tensors early made a rejected lever (larger chunks) win.
- **A fixed setting can beat an adaptive one.** Measure the switch against the best fixed value at every load, not against the old default.
