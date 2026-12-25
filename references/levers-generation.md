# Lever catalogue: diffusion, image and video pipelines

Options per stage, with what each gave in real runs. Numbers come from a 22B audio-video DiT (LTX-2.5) on 2× Turing T10 and 4× Pascal P100 unless stated. Use the catalogue after the stage breakdown, to fill in the options column. Don't apply it top to bottom.

## Contents

1. Text encoder
2. Denoiser: linears
3. Denoiser: attention
4. Denoiser: everything else (norms, modulation, gates, rope)
5. Multi-card splits
6. VAE decode
7. Loading, offloading and I/O
8. Pipeline-level waste
9. Output
10. Patching a framework's modules

## 1. Text encoder

Large LLM-based text encoders (Gemma, T5-XXL, Qwen) are often a third of a clip's non-sampling time. Frameworks treat them as an afterthought.

| lever | what it gave | notes |
|---|---|---|
| fp16 inputs with fp32 accumulation in the linears, instead of fp32 activations | 5-7× per GEMM at the encoder's shapes | ComfyUI runs text encoders with fp32 activations; fp16 weights got cast up and ran without tensor cores. Scale rows past fp16 range first. |
| each layer on the card that holds its weights | second encode 5.85 → 1.83 s | the default ran every layer on one card and copied the other card's layers over on every prompt |
| no copy back to RAM on unload | ~7 s per clip | keep the RAM tensors it was loaded from and re-point the weights |
| trim prompt padding | 1.83 → 0.47 s per encode | prompts were left-padded to 1024 tokens; with masking and relative positions the output is the same (1e-5 in fp32) |
| reload from pinned RAM, straight to each module's card | 3.4 → 1.1 s | the default loaded onto one card from pageable memory, then moved modules |
| run the projection where the weights are | 1.3 s per prompt | on cards without bf16 the output went to RAM and the 2.3 GB projection ran on the CPU |
| cache conditioning across stages and runs | 3.7 → 0.8 s per clip (with fp16) | the "connector" transformer re-ran per prompt per sampler; multi-stage pipelines repeat it |

## 2. Denoiser: linears

| lever | what it gave | notes |
|---|---|---|
| int8 tensor cores (Turing+), per-token activation scales, per-channel weight scales | block linears 119 → 55 ms | measure per-layer error on captured activations; skip outlier layers (one had max/rms 52 and 0.16 error, kept at fp16) |
| fp16 accumulation (Pascal, `CUBLAS_COMPUTE_16F`) | 2.14× on the clip (3591 → 2310 s) | ~2× fp32-accumulate on P100; guard overflow per GEMM |
| fuse the activation quantization into the kernel before the GEMM | see section 4 | a standalone quantize pass costs a large share of the int8 gain |
| SmoothQuant-style scale migration | estimated every layer ≤ 0.022 error | not built; a skip list was enough here |
| re-quantize GGUF Q8_0 blocks to per-channel int8 at load | requantization error 0.002-0.016 | most error is the per-token activation quantization, not the weights |

## 3. Denoiser: attention

| lever | what it gave | notes |
|---|---|---|
| memory-efficient SDPA instead of GEMM-softmax-GEMM | 121 → 94 ms at 14k tokens, 20× lower error | FlashAttention-2 needs sm_80; PyTorch's memory-efficient backend works on older cards |
| int8 attention (Q/K int8 after a Hadamard rotation, P uint8, V int8) | video self-attention 89 → 28 ms; block 284 → 221 ms | error of the block update 6.2e-3 vs 3.9e-3 for fp16; check it per attention type |
| keep small or sensitive attentions in fp16 | audio attentions in int8: 30× error, no time saved | short sequences gain nothing |
| per-frame adaLN values broadcast, not expanded | stage-2 block 325 → 293 ms (image-to-video only) | the framework expanded per-frame values to [tokens, hidden] copies |

## 4. Denoiser: everything else

After int8 linears and attention, the "other" row was the largest: ~95 ms of a 215 ms block in ATen elementwise chains, each pass reading and writing a [14080, 4096] fp32 tensor.

| fused kernel | ATen | fused |
|---|---|---|
| adaLN (rms_norm, × (1 + scale), + shift) + int8 quantization | 6.97 ms | 1.82 ms |
| FFN bias + gelu + int8 quantization (bias in the GEMM epilogue) | 9.03 ms | 1.09 ms |
| audio ↔ video cross attentions: q/k norm + RoPE into SDPA's layout (whole sub-layer, second pass) | 51.2 / 37.8 ms | 47.2 / 34.0 ms |
| all-reduced fp16 partial → fp32, + bias, × gate, + residual | 4.97 ms | 1.92 ms |
| q/k RMSNorm + RoPE, written in the attention layout | 15.75 ms | 2.43 ms |
| attention output × per-head gate + int8 quantization | 1.51 ms | 0.28 ms |

Block 215 → 153 ms, clip 132.7 → 115.8 s, error unchanged. See `kernels.md` for the patterns.

## 5. Multi-card splits

| split | when it wins | evidence |
|---|---|---|
| tensor parallel inside each block (heads and FFN columns split, one all-reduce per sub-layer) | fast links, few cards | 2× T10 on one switch; 4× P100 |
| hand-written split over generic sequence parallel | almost always for a fixed model | Raylight (USP + FSDP) 212 s vs a hand TP split 138 s per step |
| layer split (each card a range of blocks) | small links, models that don't fit, text encoders | text encoder layer split; LTX layer split on P100 before TP |
| tile split for the VAE (tiles dealt to cards) | decoders that tile anyway | 8 tiles, 4 per card; balance depends on the cards' temperatures |
| overlap all-reduce with compute | rarely | NCCL hid ~0.1 of 0.44 s per block at best (its kernels steal SMs and bandwidth); copy engines gave 3-10% per block in a benchmark but 0.3-0.75% per step in the clip, because the stage was power-bound |
| tensor parallel over an x1 link | never | as much transfer as compute saved |
| sequence parallelism or int8 all-reduces to cut collective bytes | only if the bound says so | skipping the large all-reduces (wrong output, real timing) took a block 150 → 128 ms, capping these at ~1 s and ~0.5 s per clip; neither was built |
| NCCL settings (channels, threads, protocol, buffer size) | not on 2 cards | no gain; `NCCL_P2P_USE_CUDA_MEMCPY=1` hung |

Check identities: a two-card result should match one card bit-for-bit where the math allows, or within a stated tolerance where the all-reduce order differs.

## 6. VAE decode

Video VAEs with attention (neighbourhood attention, 3-D convs) can take as long as the sampler on old cards.

| lever | what it gave | notes |
|---|---|---|
| fp16 VAE | decode ~60 → 38.7 s | compare decoded frames vs fp32 (77 dB here) |
| tensor-core kernel for the VAE's attention (fp16 mma, FlashAttention-2 style, masks per element) | 5.6× the fp32 kernel; decode 38.7 → 18.2 s | the stock fused kernel needed sm_80; the fallback cast to fp32 |
| fuse the decoder block's elementwise passes (norms, modulate, q/k norm + RoPE, SiLU × up) | tile 3.6 → 2.5 s, peak 5.1 → 4.4 GiB | keep q/k/v in one buffer; match the stock residual-add order |
| int8 GEMMs with the quantization fused into the norm and SiLU kernels | tile 2.91 → 2.56 s | a separate quantize pass ate the whole gain; 84.5 → 64.3 dB on a real latent |
| larger tiles (fit only after the memory savings) | ~0.7 s per clip | tiling error ~40 dB from untiled, whatever the size: a speed lever, not quality |
| grouped launch order in the attention kernel | 1.07-1.10× on its main call | bit-identical; L2 reuse between neighbouring query blocks |
| decode tiles on both cards | ~2× | watch per-card clocks: a warm card makes the split look uneven |

## 7. Loading, offloading and I/O

| lever | what it gave | notes |
|---|---|---|
| O_DIRECT parallel `pread`s into reused buffers, each block read once for all cards | shard build 11.9 → 5.3 s; 10.4 → 4.7 s cold | memmap page faults under memory pressure re-read the disk |
| reuse a few anonymous-mmap buffers instead of new numpy arrays | read 12.5 → 5.2 s in the pipeline | huge-page faults near a cgroup limit compact memory |
| pinned RAM copies of models reloaded every run | 3.4 → 1.1 s per reload | page-lock once per load of the model, not per copy |
| keep the RAM copy when offloading to RAM | ~7 s per clip | no copy back |
| move small non-block weights to a card | no change | compute-bound work; don't bother |
| load the next model in a thread while the previous stage runs | VAE load 1.9 s hidden; cold clip 77.9 → 75.8 s | start it once other loads are done: started at the sampler's start it slowed the shard build by 0.6 s |
| one kernel for the shard build's requantization (Q8_0 → int8) | build 4.7 → 3.8 s, bit-identical | then the disk read bounds the build |
| start reading the next model's weights early | lost: cold clip 78.6 → 82.9 s | the read was not what bounded the build, and it competed with other loads |
| keep built (quantized) weights in RAM between runs | ~3 s per warm clip, exact | needs RAM beside everything else kept resident; 17.6 GiB more OOM'd here |
| read weights through the page cache so warm runs read RAM | lost: 3.8 → 7 s | pays only if the file stays cached; 22 GB did not between clips |
| drop a checkpoint's page cache before page-locking a copy of it | cold loads stopped OOMing | long-term pins migrate pages first; see `hardware.md` §6 |

## 8. Pipeline-level waste

Found by timing the framework's own load, unload and conditioning functions:

- Conditioning recomputed per stage (multi-stage samplers). Cache it.
- Prompts padded to a fixed length for no reason. Trim them.
- Models evicted and reloaded between every run. Pin the reload, or keep them.
- CUDA caching-allocator flushes (`empty_cache`) at every model load and unload. Time every call: here 8 calls cost 2.2-2.5 s per clip. Keeping torch's cache through the framework's soft flushes (31 per two-clip run) saved ~1-2 s per warm clip (`free_memory` 2.5 → 1.0 s, model loads 4.1 → 2.9 s). Make it an option, since memory other code allocates outside torch sees less free.
- A small view into a memory-mapped checkpoint (a tokenizer's 0.1 GiB) keeps the whole file mapped and resident. Copy what you keep.
- Model loads repeated on warm servers: 2.3 s cold, 1.1 s warm for the sampler's model.

## 9. Output

- Video encoding (H.264 at CRF 18) took ~2 s per 5 s clip, and ~1.3 s of that was converting channel-planar float frames one at a time. Converting all frames once to packed uint8 (same truncation, so the encoder gets the same bytes) and opening libx264 with frame threads: 1.96 → 1.0 s. Frame threads alone: 1.94 → 1.88 s.
- The encoder sets a quality floor: 77 dB float differences became 44.5 dB between mp4s. Don't chase decoder accuracy past what the encoder keeps.
- Audio from nondeterministic cuDNN vocoders differs between identical runs (~32 dB after AAC). Make it deterministic for tests only.

## 10. Patching a framework's modules

- **Install custom kernels before CPU offload or other hooks.** Offload wraps each module's forward; a patch applied afterwards can be bypassed, or patch the wrapper. (From Hugging Face's cuda-kernels skill, https://github.com/huggingface/kernels/tree/main/kernel-builder/skills/cuda-kernels.)
- **Match modules by what they are.** diffusers' RMSNorm is its own class, not `torch.nn.RMSNorm`, and it may be built without a weight (`elementwise_affine=False`). Check the class name and handle a missing weight.
- **Framework layers may skip parameter initialization** (ComfyUI's ops do). A test that builds a block without loading weights must initialize every parameter, biases included, or it compares garbage (NaN).
- **Frameworks import node or plugin modules at startup.** Editing them while a server runs does not change that run; restart, and check log timestamps so an old log isn't read as the new run.
