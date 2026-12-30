# gpu-inference-tuning

An agent skill (and a human-readable playbook) for porting ML inference to GPUs nobody tuned it for, then making it faster in measured, accuracy-checked steps. It targets older and constrained NVIDIA cards (Pascal, Volta, Turing, power-capped datacenter cards in desktop cases, mixed multi-card hosts), where stock kernels are missing, fall back to slow paths, or ignore what the card is good at.

It comes from real ports. Two were to a pair of 100 W Tesla T10s (Turing):

- **Text-to-video** (LTX-2.5 in ComfyUI): 220 s → 76 s per 5 s clip, in two passes. The same clip took 255 s on four P100s.
- **LLM serving** (an SGLang fork serving GGUF): 6.5 → 40 tok/s on a MoE that doesn't fit on the cards, plus 30-50% faster long-prompt reads.

A third tuned the same LLM server on a consumer desktop: AM4, two Tesla P100s, PCIe 3.0 x8 from the CPU and x4 from the chipset, no card-to-card transfers. One chat went from about 86 to 140 tok/s and eight chats from about 224 to 298 (the starting figures come from an earlier benchmark). A second pass, which hides memory latency inside the small kernels, cut a four-token writing step from 17.8 to 15.5 ms with its last kernel alone. Its parts, wiring and current results are in [builds/](builds/README.md).

None came from one trick. Each was a ladder of 10-15 measured levers, plus as many ideas that were tried and dropped. The skill is the loop that produced them, with the ladders written out as worked examples.

**Check the numbers on your own cards.** The video port has a runner that times the graph cold and warm and prints every stage with each card's clock: [docs/reproduce-t10.md](https://github.com/KaneQuah/ComfyUI-P100-TensorParallel/blob/t10/docs/reproduce-t10.md) (a clean clone following it gave 72.4 s cold, 60.1 s warm). The LLM serving settings and benchmarks are in [docs/pascal/T10.md](https://github.com/KaneQuah/sglang-p100/blob/t10/docs/pascal/T10.md). Timing reports from other cards are welcome as issues there; the video repo has a template for them.

## What's inside

```
SKILL.md                                  the method: prior work → inventory → baseline → stage timing →
                                          ranked options → one lever at a time with an accuracy gate → re-measure
references/
  measurement.md                          traps: clock drift under power caps, random vs real inputs, codec floors,
                                          speed benchmarks that don't check output, noise floors
  kernels.md                              fusion, quantization fused into producers, rounding order, ablation
                                          without a profiler, launch order and L2, occupancy
  hardware.md                             feature table (sm_60 → sm_89), silent fallbacks, power/thermal, PCIe, host RAM
  levers-generation.md                    diffusion / image / video: text encoders, denoiser, multi-card, VAE, I/O
  levers-llm-serving.md                   LLM serving: decode vs prefill, experts, KV placement, drafting, VRAM budget
  case-study-video-generation.md          LTX-2.5 on 2× T10, step by step, with what was dropped
  case-study-llm-serving.md               GGUF serving on 2× T10, step by step
  case-study-llm-serving-p100.md          the same server on 2× P100 in an AM4 desktop, without P2P
builds/                                   whole machines by tier: parts, link topology, settings, dated results
  consumer-am4-2x-p100.md                 AM4, 2× P100, PCIe 3.0 x8 (CPU) + x4 (chipset)
templates/
  lever-ledger.md                         one row per idea, with a filled example
  results-entry.md                        how to write up a lever so others can reuse the number
scripts/
  ab_timer.py                             interleaved A/B timing of PyTorch callables with SM-clock sampling, one card or several
  kernel_profile.py                       profile only steady-state calls of one function; GPU time by kernel family per card
  stage_timer.py                          GPU-synchronized stage timing and a text timeline; can wrap framework functions
  gpu_monitor.sh, monitor_summary.py      log clocks/power/temperature/throttle reasons; busy-time clock per GPU
```

## Using it

**With an agent that supports Agent Skills** (Claude Code, Codex, Cursor, Gemini CLI, OpenCode and others that read `SKILL.md`): copy or clone this folder into the agent's skills directory, for example `~/.claude/skills/gpu-inference-tuning/` or `.agents/skills/gpu-inference-tuning/` in a project. The agent loads `SKILL.md` when a task matches the description and reads the references as needed.

**With any other agent:** paste `SKILL.md` into the system prompt or the first message, and attach the reference files the task needs.

**As a person:** read `SKILL.md`, then the case study closest to your workload.

The scripts need Python 3.9+ and PyTorch with CUDA. `ab_timer.py` reads the clock through NVML (`pip install nvidia-ml-py`) or falls back to `nvidia-smi`.

```bash
python scripts/ab_timer.py --demo            # add --cards 2 to time work spread over two cards
```

```bash
python scripts/kernel_profile.py --demo      # steady-state profile, GPU time by kernel family
```

```bash
scripts/gpu_monitor.sh run.csv 500 -- python my_pipeline.py
```

```bash
python scripts/monitor_summary.py run.csv
```

## Skills to use with it

Other public skills each cover one layer well. This skill points to them at the step where that layer comes up, and borrows a few of their ideas (credited where they appear):

- **[Sybil Solutions' inference-optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill)** (MIT): ceilings for LLM serving, an engine-agnostic benchmark for OpenAI-compatible servers, and a keep-or-drop rule. Its ceiling arithmetic is adapted in `references/levers-llm-serving.md`.
- **[AKO4ALL](https://github.com/TongmingLAIC/AKO4ALL)** (MIT): the loop for optimizing one kernel. Its commit-per-try, stall rule and checks that a fast kernel did real work are in `references/kernels.md`.
- **[Hugging Face's cuda-kernels skill](https://github.com/huggingface/kernels/tree/main/kernel-builder/skills/cuda-kernels)** (Apache-2.0): packaging kernels with kernel-builder, publishing to the Hub, and loading them into diffusers and transformers.
- General CUDA guides on [ClawHub](https://clawhub.ai/skills/nvidia-cuda) and [skills.sh](https://www.skills.sh/mohitmishra786/low-level-dev-skills/cuda).

This one is about the whole pipeline on hardware with constraints. It covers:

- timing every stage before choosing (the model is often half the time);
- architecture gates that silently skip a card;
- using the card's own features (int8 tensor cores on Turing, fp16 accumulation on Pascal) with accuracy gates;
- host RAM, disk and PCIe as bottlenecks;
- measurement under power caps;
- a ledger that keeps the rejected ideas.

None of the others has measured results on Turing or older cards; that, and the whole-pipeline method, is what this skill adds.

## Contributing

Ports to other cards and workloads are the most useful contribution: a P40, a V100, a T4 in a laptop dock, AMD cards with ROCm, Apple silicon. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE). Contributions are accepted under the same licence.
