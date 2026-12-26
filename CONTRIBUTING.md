# Contributing

The skill gets better with every port to hardware it hasn't seen. Results that contradict it are especially welcome: a lever that won here and lost on your card is exactly what the next person needs to know.

## What to contribute

1. **A case study** (`references/case-study-<workload>-<hardware>.md`). A port you did, written as a ladder: the baseline, each lever with before/after numbers and the clock it ran at, accuracy checks, and what you tried and dropped. Follow the shape of the existing case studies. Partial ladders are fine.
2. **A build page** (`builds/<tier>-<platform>-<cards>.md`). What a whole machine does today: parts, link topology, settings, dated results. See [builds/README.md](builds/README.md).
3. **Rows for the lever catalogues** (`references/levers-*.md`). One lever, what it gave, on what hardware, and its caveats. If your result contradicts a row, add yours beside it rather than replacing it, with conditions for both.
4. **Hardware notes** (`references/hardware.md`). Feature gaps, silent fallbacks in a library, power or thermal behaviour, PCIe or BIOS traps, measured peaks for a card.
5. **Measurement traps** (`references/measurement.md`). Something that fooled you, with the numbers that showed it.
6. **Scripts** (`scripts/`). Small, dependency-light, with a docstring that says why the tool exists. A new script should need only Python and PyTorch, or a common system tool.
7. **Fixes to `SKILL.md`.** Keep it short; it is loaded into an agent's context every time the skill triggers. Detail belongs in the references.

## Rules for numbers

- **Give the conditions:** card, power cap, clock (busy-time average), driver, toolkit, framework version, shapes or settings, cold or warm.
- **Give the comparison:** "1.37× faster" against what, measured how (interleaved in one process? medians over how many runs?).
- **Give accuracy** next to the speed: the new path's error against a reference, next to the replaced path's own error.
- **Report what lost.** A dropped lever with its measurement is as useful as an adopted one.
- **No marketing numbers.** Datasheet peaks only as context, never as results.

## Style

- Plain language, short sentences, numbers with units.
- No tool names specific to one agent product. The skill should work with any agent, or with none.
- No personal paths, hostnames, usernames, tokens or private repository names in examples.
- Keep reference files under ~400 lines; add a contents list to files over 100 lines.

## Before opening a pull request

- Run the scripts you changed (`python scripts/ab_timer.py --demo` on a CUDA machine, `python scripts/stage_timer.py` anywhere).
- Re-read `SKILL.md` as if you had never seen the project: would an agent know what to do first?
- In the description, say what hardware and workload your results come from.

By opening a pull request you agree that your contribution is released under the MIT licence in [LICENSE](LICENSE).
