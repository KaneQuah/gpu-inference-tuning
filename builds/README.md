# Builds: measured results from whole machines

One page per machine: its parts, how the cards are wired, the settings it runs, and what it measures today. The case studies in `references/` explain how a result was reached. A build page answers a different question: "what will a machine like mine do?"

| tier | build | workload | page |
|---|---|---|---|
| consumer | AM4 (Ryzen 5 3400G, B550M), 2× Tesla P100 16 GB on PCIe 3.0 x8 (CPU) + x4 (chipset) | 35B-A3B MoE, Q4_K_XL, 128k context, up to 8 chats | [consumer-am4-2x-p100.md](consumer-am4-2x-p100.md) |

## Tiers

The tier describes the platform, not the cards, because lanes and RAM decide what a multi-card host can do:

- **consumer:** a mainstream desktop socket (AM4, AM5, LGA1700). Few CPU lanes, two memory channels, and a second card that often hangs off the chipset.
- **workstation:** a socket with enough lanes to give every card x8 or x16 from the CPU.
- **server:** rack or multi-socket hosts, PCIe switches, NVLink or SXM cards.

## Adding or updating a page

- **Name:** `<tier>-<platform>-<cards>.md`, for example `consumer-am5-2x-p40.md`.
- **Sections:** parts and link topology, software, settings, results, accuracy checks, what limits this build, changes over time. The AM4 page is the model to copy.
- **Date the results.** Say which figures come from the running server and which from a test copy, and how many runs each has.
- **Replace the results when the machine changes,** and add a line to the page's change table so the old headline numbers stay visible.
- **Link width comes from the machine, under load,** not from the board's spec sheet: `nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current --format=csv`.
- The rules for numbers in [CONTRIBUTING.md](../CONTRIBUTING.md) apply. No hostnames, personal paths or serial numbers.
