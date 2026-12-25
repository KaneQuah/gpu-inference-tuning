# Lever ledger: <project> on <hardware>

One row per idea, including the ones that lost. Update a row when a result comes in; don't add a new one. Statuses: **open** (not tried), **trying**, **adopted** (in the default path), **opt-in** (behind a flag), **dropped** (measured and lost, or not worth it), **blocked** (say on what).

| # | stage | lever | estimate | measured | accuracy | status | notes / commit |
|---|---|---|---|---|---|---|---|
| 1 | | | | | | open | |

## Columns

- **stage:** from the stage breakdown (text encode, denoise linears, VAE decode, prefill, decode, load, ...).
- **estimate:** seconds of the whole run you expect to save, and how you got the number (a ceiling, a microbenchmark, a share of the profile).
- **measured:** before → after for the stage and for the whole run, with the clock it ran at.
- **accuracy:** against the reference, next to the replaced path's own error (or "bit-identical").

## Example rows (from a video-generation port to 2× Turing T10, 100 W cap)

| # | stage | lever | estimate | measured | accuracy | status | notes |
|---|---|---|---|---|---|---|---|
| 1 | denoise linears | int8 tensor cores, per-token / per-channel scales | ~20 s: linears 119 ms of a 428 ms block | block linears 119 → 55 ms; clip 220 → 205 s | per-layer 0.009-0.04 vs fp16 0.001-0.003; one layer 0.16 → kept fp16 | adopted | skip list for outlier layers |
| 2 | denoise other | fuse adaLN, gelu, gates, q/k norm + rope with the int8 quantization | ~15 s: 95 ms of a 215 ms block in ATen chains | block 215 → 153 ms; clip 132.7 → 115.8 s | block error 6.20e-3 → 6.21e-3 | adopted | five kernels |
| 3 | load | O_DIRECT parallel reads instead of memmap | ~6 s: 11.9 s build, disk reads 4.6 GiB/s | build 11.9 → 5.3 s | byte-identical shards | adopted | page cache evicted read-ahead under pressure |
| 4 | VAE decode | int8 GEMMs with a separate quantize pass | 0.3 s per tile from the GEMM benchmark | tile 2.80 → 2.71 s | 64 dB real tile | dropped | the quantize pass ate the gain; see 5 |
| 5 | VAE decode | int8 GEMMs, quantization fused into norm and SiLU kernels | same | tile 2.91 → 2.56 s; clip 86.6 → 83.7 s | 84.5 → 64.3 dB vs fp32 (H.264 floor ~45) | opt-in (on in example graph) | |
| 6 | VAE attention | 128-query CTAs (fewer key loads per query) | ~10%: key loads 36% fewer | 0.94× | identical math | dropped | one CTA per SM stalls at every barrier |
| 7 | VAE attention | grouped launch order for L2 reuse | ~5-10%: loads are 27% of time | 1.065-1.10× | bit-identical | adopted | only for windows ≥ 8× the query block |
| 8 | denoise attention | int8 for the audio attentions | small | no time saved | 30× error | dropped | |
| 9 | denoise linears | SmoothQuant scale migration | accuracy only | not built | estimated ≤ 0.022 for all layers | open | skip list was enough |
