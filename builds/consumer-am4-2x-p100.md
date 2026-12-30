# Consumer build: AM4, 2× Tesla P100, PCIe 3.0 x8 + x4

Two datacenter cards in an ordinary desktop: one on the CPU's lanes, one behind the chipset, no NVLink and no working card-to-card transfers. It serves a 35B-A3B MoE at 128k context to one chat or eight.

**Results as of 26 December 2026:** 140 tok/s writing with one chat, 218-227 tok/s on code edits, 298 tok/s in total with eight short chats.

**Newer code, 30 December 2026 (test copy, other prompts):** 137-152 tok/s on prose, 213-219 on code and 304 on a file edit with one chat. See section 4.

How it got there: [case-study-llm-serving-p100.md](../references/case-study-llm-serving-p100.md).

## Contents

1. Parts
2. How the cards are wired
3. Software and settings
4. Results
5. Against two other P100 engines
6. Accuracy checks
7. What limits this build
8. Changes over time

## 1. Parts

| part | this build |
|---|---|
| CPU | AMD Ryzen 5 3400G, 4 cores / 8 threads |
| Board | Gigabyte B550M DS3H AC R2 (AM4, B550) |
| RAM | 30.8 GiB usable, 2 of 4 slots filled, 8 GiB swap (type and speed not read) |
| GPUs | 2× Tesla P100 PCIe 16 GB (Pascal, sm_60), ECC on |
| Power | 175 W limit per card (default 250 W) |
| Disk | 477 GiB NVMe (Viper VPN100) |

## 2. How the cards are wired

```
Ryzen 5 3400G ──PCIe 3.0 x8── GPU 0
      │
      └── chipset link ── B550 ──PCIe 3.0 x4── GPU 1
                           ├── NVMe SSD
                           └── network
```

- **GPU 1 has half of GPU 0's bandwidth** and shares the chipset's link to the CPU with the SSD and the network.
- **Card-to-card (P2P) transfers are off.** Earlier testing on this machine, with the IOMMU on, found they corrupt data. That has not been re-tested. Everything the cards exchange goes through system RAM.
- **Tensor parallel still pays,** because the exchange was rebuilt for this wiring (section 7).

## 3. Software and settings

- Ubuntu 24.04, kernel 7.0, NVIDIA driver 580.196.07 (the last branch for Pascal), CUDA toolkit 12.9, PyTorch 2.14.1 built for CUDA 12.6.
- An [SGLang fork for Pascal](https://github.com/KaneQuah/sglang-p100). The build measured here is newer than the fork's published branch, so the settings marked * do not exist there yet.
- Model: Qwen4-35B-A3B, UD-Q4_K_XL GGUF. 40 layers, 3 of 4 recurrent (GDN) and 1 of 4 sparse attention, 256 experts with 8 per token, an MTP draft head.

| setting | value | why |
|---|---|---|
| tensor parallel | 2 | the model does not fit on one card |
| context / running requests | 131,072 / 8 | |
| recurrent-state slots | 40 (1.2 GB a card) | 36 slots cost 18% at 8 chats, 32 cost 21% |
| KV cache | 14 GB in system RAM, with a q8_0 hot cache in VRAM | pool of 627,968 tokens over all chats |
| hot-cache spare | 750 MiB | fits 40,440 tokens a layer |
| prompt chunk | 3,072 | sooner first word than 2,048 at every chat count |
| decode steps between chunks | 24 | writing speed against first word, section 4 |
| tokens checked per step* | up to 8 per chat, 16 over all chats | 8 wide for 1-2 chats, 4 for 4, 2 for 8 |
| drafts per step with one chat* | 3 from the MTP head, or up to 7 copied from the prompt | |
| all-reduce up to 64 KB* | through shared system RAM | +19.5% with one chat |
| prompt reading* | each card holds half the rows, exchange hidden behind compute | |

## 4. Results

"Live" is the running server. "Test copy" is the same code and settings on a separate server just before it went live, unless a row says otherwise.

### Short chats

Prompts the server had not seen, median of three, all chats sent at once.

| chats | total tok/s | per chat | source |
|---|---|---|---|
| 1 | 139.8 | 140 | live |
| 2 | 185 | 93 | test copy, 16 steps between chunks |
| 4 | 236 | 59 | test copy, 16 steps between chunks |
| 8 | 298.3 | 37 | live |

Code edits, one chat, three files of 1,270-1,369 tokens: **217.8 / 226.5 / 225.1 tok/s**, all three exactly right (live).

### Reading, one chat (test copy)

| prompt | tok/s |
|---|---|
| 8k | 1,651 (median of 3) |
| 24k | 1,813 (median of 3) |
| 60k | 1,807 (one run) |
| 98.7k, cold | first word after 65.6 s (one run) |

### Follow-up turns in one long chat (test copy)

Chat of 99k-121k tokens, everything but the new text cached:

| new tokens | first word |
|---|---|
| ~5,000 | 3.85 s mean over 12 turns (3.57-4.23) |
| ~2,000 | 2.0 s |
| ~600 | 1.0 s |

### Several long chats (test copy, live settings)

Each chat holds 60k cached tokens and gets about 5,000 new ones. All are sent at the same moment, which is the worst case for the first word. Mean of two or more runs per row.

| chats | first word, mean / slowest | writing per chat while others are read | writing per chat, nobody reading | all replies done |
|---|---|---|---|---|
| 1 | 3.2 / 3.2 s | | 145 tok/s | 5.4 s |
| 2 | 6.0 / 8.0 s | 39.7 tok/s | 90 | 10.9 s |
| 3 | 8.4 / 11.8 s | 24.1 | 64 | 15.8 s |
| 4 | 10.8 / 17.2 s | 20.1 | 52 | 21.3 s |
| 6 | 15.9 / 26.8 s | 17.3 | 33 | 31.5 s |
| 8 | 20.9 / 38.0 s | 17.1 | 25 | 42.0 s |

On the live server, eight chats of 25k-37k tokens finished three turns in 173 s with no errors. Their first words came after 13.0 s and 11.0 s on average in turns 2 and 3.

### Newer kernels, 30 December 2026 (test copy)

After the [second pass](../references/case-study-llm-serving-p100.md#4-second-pass-hiding-memory-latency): streamed expert kernel, joined mixer kernel, draft count by accept rate. The prompts differ from the tables above, so don't read the difference as the gain. All defaults, one server start.

| test | result |
|---|---|
| prose, 1 chat | 137-152 tok/s |
| code, 1 chat | 213-219 tok/s |
| file edit, 1 chat | 304 tok/s |
| 4 chats, second turn, total | 222 tok/s |
| 29,847-token prompt | read at 1,673 tok/s, 3 of 3 planted codes found |
| lowest free VRAM on the two cards | 52 / 12 MiB, 2 allocation failures recovered |

Eight chats and the comparison in section 5 have not been repeated on this code.

## 5. Against two other P100 engines

Same machine, same model files, same prompts, 175 W, P2P off for all three. [Project Neo](https://github.com/JahadTK/Project-Neo) 1.0.0 and [Scream-P100](https://github.com/Megla123/Scream-P100) are engines written for P100s.

| | this build | Neo | Scream |
|---|---|---|---|
| writing, 1 chat, tok/s | **140** | 134 | 91 |
| writing, 2 / 4 / 8 chats, total | **185 / 236 / 298** | 142 / 153 / 158 | 120 / 147 / 170 |
| code edits, tok/s | **218-227** | 199-204 | 123-155 (207 in another run) |
| reading 24k / 60k, tok/s | **1,813 / 1,807** | 1,497 / 1,476 | 1,477 / 1,572 |
| start-up | ~210 s | ~70 s | ~75-85 s |

Read this table with care:

- The Neo and Scream figures are from one or two earlier runs each, not interleaved with this build's.
- Both ran with one-chat settings for the one-chat rows and with four chat slots for the others, so at eight chats four of them wait.
- With P2P off, both run without a path they can use on other boards. This table says nothing about machines where P2P works.
- On follow-up turns near 100k tokens the three are about level (3.6-4.1 s), measured on different chats.

## 6. Accuracy checks

- **Live server:** 10 of 10 facts found and 5 of 5 code edits exact at each of 2k, 32k and 116k tokens. Listing ten facts in order: 10, 8 and 10 of 10. The original code also gets 8 at 32k.
- **Text loss against the code it replaced:** +0.0005 ± 0.0009 per token over 65,408 tokens from 1k to 120k (test copy). No measurable loss.
- **Ordering at ~116k, 20 questions:** 181 of 200 places right against 173 for the original (p = 0.52).
- Not run: a standard benchmark suite, or the full-precision model against this 4-bit file.

## 7. What limits this build

- **The exchange between the cards.** NCCL through system RAM costs 22 µs per 8 KB all-reduce, about 80 times per decode step. A purpose-built exchange through shared RAM costs 12 µs and gave +19.5% with one chat. For prompts, an 8 MB all-reduce takes 4.8 ms, so prompt reading hides the exchange behind compute instead.
- **The x4 link.** Fetching a chat's keys and values from RAM ahead of time gave nothing: the waits went away, but other work slowed by as much, probably because it shares the same link.
- **VRAM left after the weights and state slots: about 1.6 GiB a card.** Prompt buffers, decode graphs and the KV hot cache all compete for it. Going from 2,048 to 3,072-token chunks cut the hot cache from 61,856 to 40,440 tokens a layer. That costs 0% of writing speed at 1 chat, 5% at 2 and about 12% at 8.
- **System RAM.** 22.3 GB in use and up to 7 GB of swap with eight long chats. The KV pool holds eight chats of about 78k tokens, not eight of 100k, unless they share a prefix.
- **Not the power limit, for prompts in the baseline.** Cards averaged 133-137 W while reading, with no clock drop. This was not repeated on the faster code.

If you are choosing parts for a similar build: more RAM and a second card on CPU lanes would address the two limits that settings can't. Neither has been tested here.

## 8. Changes over time

One row per state of the running server. The first row used a benchmark that repeats its prompts, so compare it loosely with the others.

| state | 1 chat | 8 chats | code edit | reading 24k |
|---|---|---|---|---|
| 25 Dec 2026, starting point | 86 | 224 | 92 | 1,043 |
| + shared-RAM all-reduce, hot-cache spare 950 → 750 | 108 | 244 | 109 | 1,053 |
| 26 Dec 2026, new kernels, wider drafting, 3,072-token chunks | **140** | **298** | **225** | **1,813** (test copy) |
| 30 Dec 2026, streamed and joined kernels (test copy, not live; other prompts) | 137-152 prose, 213-219 code | not run | 304 | 1,673 at 30k |
