# Results entry template

Use one entry per lever in the project's results document, and one line in the running "whole run after each change" table. Keep the conditions with the numbers: a number without its hardware, clock and comparison can't be reused.

```markdown
**<Lever name>** (`<flag or setting>`; <files>).

<One or two sentences: what the bottleneck was and how it was found (profile, stage timer, ablation).>

| | before | after |
|---|---|---|
| <unit benchmark at real shapes, e.g. one block / one tile / one layer> | <ms> | <ms> |
| <stage in the whole run> | <s> | <s> |
| whole run | <s> (<avg SM clock> MHz) | <s> (<avg SM clock> MHz) |

- Accuracy: <new path vs reference> against <old path vs reference>, on <real / random> inputs.
  <Whole-output check: dB, perplexity, decode vs re-read, task score.>
- Conditions: <cards, power cap, settings, seeds, server cold or warm>.
- Tried and dropped on the way: <variant: result>.
- Left: <next idea with its estimate>.
```

## Running table

```markdown
| change | whole run (s) |
|---|---|
| baseline: <what ran unchanged> | 220 |
| <lever> | 205 |
| <lever> (hotter cards: 1102 MHz average against 1157) | 89.7 |
```

When clocks differ between rows, say so in the row. When a gain is smaller than the run-to-run noise (2-3% for whole pipelines under a power cap), give the stage that moved and leave the total as measured.

## Example

> **int8 decoder GEMMs** (`int8_gemms` on the decode node). The decoder's linears took ~1.0 s of a 384 px tile in fp16 and 0.71 s on int8 tensor cores, but a separate pass to quantize their inputs took back nearly all of it. So the norm and SiLU kernels now write int8 rows and per-row scales directly.
>
> | | fused fp16 | fused + int8 GEMMs |
> |---|---|---|
> | one tile (384 px, 121 frames), interleaved medians | 2.98 s | 2.63 s |
> | whole clip | 86.6 s (1108 MHz) | 83.7 s (1108 MHz) |
>
> - Accuracy: real tile 84.5 → 64.3 dB vs fp32 (0.2 of an 8-bit level RMS); random tile 77.6 → 50.2 dB. The H.264 floor is ~45 dB.
> - Of the 2.9 s gain on the clip, 1.2 s is the decode; the rest is model-load noise.
> - Dropped: int8 GEMMs with a separate quantize pass (2.80 → 2.71 s); other CUTLASS tile shapes (within 15 ms of the default).
