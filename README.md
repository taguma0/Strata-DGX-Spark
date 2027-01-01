<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<p align="center"><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a></p>

> **This is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata).** Upstream has supported the NVIDIA DGX Spark (GB10, Arm64) since 0.2.7.1 ([DGX Spark setup](docs/DGX_SPARK_LINUX.md)); this fork tracks every upstream release and adds what the official Spark path leaves open (below). Everything below the DGX Spark section is the original README and still mostly describes x86-64 PCs. All credit for the engine goes to the original project.

## Strata on the NVIDIA DGX Spark (GB10, Arm64)

Upstream runs on the Spark too: the official path is the Terminal with a ready-made linux-aarch64 engine ([DGX Spark setup](docs/DGX_SPARK_LINUX.md), IQ3_S or NVFP4). This fork is the delta on top: the UD-IQ3_XXS build tested **with image reading enabled** (upstream leaves the picture reader untested on the Spark and keeps `--vision no`), two tuned Arm SDOT kernels and the GB10 fixes carried through every upstream release. Tested here: an ASUS GX10, the same chip as the DGX Spark, **Qwen3.8-Flash-Next UD-IQ3_XXS (Unsloth Dynamic v3.1) with images on, a 262,144-token context**. Other sizes should work but were **not tested**.

### How fast is it?

Measured on one ASUS GX10 (a GB10 machine like the DGX Spark; GB10, 20 Arm cores, 121 GiB of memory shared by CPU
and GPU), engine 0.1.98, model Swift Qwen4-35B-A3B GSQ-RCO Q4_K_S (the run configuration as installed, measured
over a suite-started serve, `--expert-cache 8192 --pool-workers 10 --kv int8 --vision --batch 2 --ple-io direct
--mmap-experts`, DFlash2 drafter with a spec-5 window; thinking off for the suite), context 262,144 tokens,
3 runs per test, medians with ranges:

| Test | Median | Range |
| ---: | ---: | ---: |
| Writing answers (chat) | **91.6 tokens/s** | 74.8-150.6 |
| Chat first token | **0.31 s** | 0.27-0.33 s |
| Reads a 4K prompt | **3,066 tokens/s** | 2,890-3,124 |
| First token after a 4K prompt | **1.33 s** | 1.31-1.41 s |
| Reads a 16K prompt | **3,636 tokens/s** | 3,516-3,680 |
| First token after a 16K prompt | **4.45 s** | 4.39-4.60 s |
| Agent session answers, cold first turn (no cache) | **95.5 tokens/s** | 87.9-104.4 |
| Agent session answers, cached follow-up turns | **179.1 tokens/s** | 90.3-195.4 |
| Agent conversation-cache hit | **70.7%** | 5 tokens re-read per session |

- Chat decode is unchanged from the 2026-12-29 run on engine 0.1.96 (92.6 -> 91.6 tokens/s, inside the
  run-to-run spread); prompt reading is +1% at 4K and +7% at 16K (3,020 -> 3,066 / 3,402 -> 3,636 tokens/s).
- Agent decode jumps from 103.1 to 179.1 tokens/s (+74%): this run drafts with DFlash2 (spec-5 window) instead
  of MTP and enables `--mmap-experts` - both changed relative to the earlier run, so the gain is not
  attributable to either alone.
- The agent conversation cache re-reads about 5 tokens per session: 70.7% of the earlier turns are reused.
- Agent decode by cache state: the cold first turn (nothing cached) decodes at ~95.5 tokens/s at a
  ~50% draft acceptance rate; cached follow-up turns reach 173-195 tokens/s at ~90% acceptance. The
  179.1 median above is the follow-up turns only (the suite's convention); including the cold turn it
  is 175.9 tokens/s (87.9-195.4 over all 18 requests).
- Full record with setup and caveats:
  [docs/bench-results/2026-12-30-community-gb10-swift-qwen4-35b-a3b-gsq-rco-q4-k-s](docs/bench-results/2026-12-30-community-gb10-swift-qwen4-35b-a3b-gsq-rco-q4-k-s/README.md).

<details>
<summary>Earlier figures (engine 0.1.96, model Swift Qwen4-35B-A3B GSQ-RCO Q4_K_S, measured 2026-12-29) - kept as history</summary>

Measured on one ASUS GX10 (a GB10 machine like the DGX Spark; GB10, 20 Arm cores, 121 GiB of memory shared by CPU
and GPU), engine 0.1.96, model Swift Qwen4-35B-A3B GSQ-RCO Q4_K_S (the run configuration as installed, measured
over a suite-started serve, `--expert-cache 8192 --kv int8 --vision --batch 2 --ple-io direct`, MTP spec5 drafting;
thinking off for the suite), context 262,144 tokens, 3 runs per test, medians with ranges:

| Test | Median | Range |
| ---: | ---: | ---: |
| Writing answers (chat) | **92.6 tokens/s** | 81.8-137.1 |
| Chat first token | **0.31 s** | 0.28-0.34 s |
| Reads a 4K prompt | **3,020 tokens/s** | 2,736-3,023 |
| First token after a 4K prompt | **1.36 s** | 1.35-1.49 s |
| Reads a 16K prompt | **3,402 tokens/s** | 3,262-3,427 |
| First token after a 16K prompt | **4.75 s** | 4.72-4.96 s |
| Agent session answers (follow-up turns) | **103.1 tokens/s** | 85.8-114.0 |
| Agent conversation-cache hit | **69.8%** | 5 tokens re-read per session |

- Chat decode is **+13%** over the 2026-12-22 run of the UD-Q4_K_XL build on engine 0.1.89 (median 81.7 -> 92.6
  tokens/s); prompt reading and the agent cache behaviour are unchanged.
- The agent conversation cache re-reads about 5 tokens per session: 69.8% of the earlier turns are reused.
- Full record with setup and caveats:
  [docs/bench-results/2026-12-29-community-gb10-swift-qwen4-35b-a3b-gsq-rco-q4-k-s](docs/bench-results/2026-12-29-community-gb10-swift-qwen4-35b-a3b-gsq-rco-q4-k-s/README.md).

</details>

<details>
<summary>Earlier figures (engine 0.1.98, model Qwen4-35B-A3B GSQ-RCO Q4_K_S, measured 2026-12-30) - kept as history</summary>

Measured on one ASUS GX10 (a GB10 machine like the DGX Spark; GB10, 20 Arm cores, 121 GiB of memory shared by CPU
and GPU), engine 0.1.98, model Qwen4-35B-A3B GSQ-RCO Q4_K_S (the run configuration as installed, measured over a
suite-started serve, `--expert-cache 8192 --kv int8 --vision --batch 2 --ple-io direct --mmap-experts`, MTP spec5
drafting; thinking off for the suite), context 262,144 tokens, 3 runs per test, medians with ranges:

| Test | Median | Range |
| ---: | ---: | ---: |
| Writing answers (chat) | **82.8 tokens/s** | 76.7-119.7 |
| Chat first token | **0.30 s** | 0.26-0.34 s |
| Reads a 4K prompt | **3,142 tokens/s** | 2,815-3,150 |
| First token after a 4K prompt | **1.30 s** | 1.30-1.45 s |
| Reads a 16K prompt | **3,634 tokens/s** | 3,489-3,639 |
| First token after a 16K prompt | **4.45 s** | 4.44-4.63 s |
| Agent session answers (follow-up turns) | **137.0 tokens/s** | 79.8-195.7 |
| Agent conversation-cache hit | **70.7%** | 5 tokens re-read per session |

- Chat decode is in line with the 2026-12-22 run of the same base build on engine 0.1.89 (median 84.1 -> 82.8
  tokens/s, inside the run-to-run spread); prompt reading is up +4% at 4K and +3% at 16K (3,017 -> 3,142 /
  3,519 -> 3,634 tokens/s).
- Agent decode is 137.0 tokens/s against 89.3 on the 2026-12-22 run (engine 0.1.89, `--spec 2`); this run drafts
  with MTP spec5.
- The agent conversation cache re-reads about 5 tokens per session: 70.7% of the earlier turns are reused.
- Full record with setup and caveats:
  [docs/bench-results/2026-12-30-community-gb10-qwen4-35b-a3b-gsq-rco-q4-k-s](docs/bench-results/2026-12-30-community-gb10-qwen4-35b-a3b-gsq-rco-q4-k-s/README.md).

</details>

<details>
<summary>Earlier figures (engine 0.1.89, model Qwen4-35B-A3B UD-Q4_K_XL, measured 2026-12-22) - kept as history</summary>

Measured on one ASUS GX10 (a GB10 machine like the DGX Spark; GB10, 20 Arm cores, 121 GiB of memory shared by CPU
and GPU), engine 0.1.89, model Qwen4-35B-A3B UD-Q4_K_XL (the run configuration as installed, measured over a
suite-started serve, `--expert-cache 8192 --kv int8 --spec 2 --batch 2`, dflash2 drafting; thinking off for the
suite), context 262,144 tokens, 3 runs per test, medians with ranges:

| Test | Median | Range |
| ---: | ---: | ---: |
| Writing answers (chat) | **81.7 tokens/s** | 75.9-138.4 |
| Chat first token | **0.34 s** | 0.32-0.38 s |
| Reads a 4K prompt | **2,701 tokens/s** | 2,452-2,732 |
| First token after a 4K prompt | **1.51 s** | 1.49-1.66 s |
| Reads a 16K prompt | **3,002 tokens/s** | 2,888-3,018 |
| First token after a 16K prompt | **5.38 s** | 5.35-5.59 s |
| Agent session answers | **89.9 tokens/s** | 76.4-102.1 |
| Agent conversation-cache hit | **69.8%** | 5 tokens re-read per session |

- Chat decode is **+6%** over the 2026-12-17 run of the same configuration on engine 0.1.83 (median 76.8 -> 81.7
  tokens/s); the chat first token and the agent cache behaviour are unchanged.
- The agent conversation cache re-reads about 5 tokens per session: 69.8% of the earlier turns are reused.
- Full record with setup and caveats:
  [docs/bench-results/2026-12-22-community-gb10-qwen4-35b-a3b-ud-q4-k-xl](docs/bench-results/2026-12-22-community-gb10-qwen4-35b-a3b-ud-q4-k-xl/README.md).

</details>


<details>
<summary>Earlier figures (engine 0.1.77, model Qwen3.8 Flash Next UD IQ3_XXS abliterated, measured 2026-12-12) - kept as history</summary>

Measured on one ASUS GX10 (a GB10 machine like the DGX Spark; GB10, 20 Arm cores, 121 GiB of memory shared by CPU
and GPU), engine 0.1.77, model Qwen3.8 Flash Next UD IQ3_XXS abliterated (the run configuration as installed,
measured over a suite-started serve, `--prefill auto:32768 --expert-cache 20480`), context 262,144 tokens,
3 runs per test, medians with ranges:

| Test | Median | Range |
| ---: | ---: | ---: |
| Writing answers (chat) | **57.3 tokens/s** | 52.5-86.3 |
| Chat first token | **0.44 s** | 0.40-0.50 s |
| Reads a 4K prompt | **1,742 tokens/s** | 1,631-1,750 |
| First token after a 4K prompt | **2.34 s** | 2.33-2.50 s |
| Reads a 16K prompt | **2,208 tokens/s** | 2,113-2,213 |
| First token after a 16K prompt | **7.32 s** | 7.30-7.64 s |
| Agent session answers | **58.4 tokens/s** | 47.3-71.9 |
| Agent conversation-cache hit | **69.9%** | 5 tokens re-read per session |

- Chat and agent answers hold at **56-58 tokens/s** and prompt reading at ~1,700/~2,200 tokens/s from engine 0.1.62 to
  0.1.77, on both the base and the abliterated build: the differences sit inside the run-to-run spread (**no regression**).
- The first token after a fresh 16K prompt is **7.3 s** - 7.5 s on the base build (0.1.69), down from 12.4 s (0.1.62).
- Full record with setup and caveats:
  [docs/bench-results/2026-12-12-community-gb10-qwen3-8-flash-next-unsloth-ud-iq3-xxs-ab](docs/bench-results/2026-12-12-community-gb10-qwen3-8-flash-next-unsloth-ud-iq3-xxs-ab/README.md).

</details>

<details>
<summary>Earlier figures (engine 0.1.69, model Qwen3.8 Flash Next UD IQ3_XXS, measured 2026-11-26) - kept as history</summary>

Measured on one ASUS GX10 (a GB10 machine like the DGX Spark; GB10, 20 Arm cores, 121 GiB of memory shared by CPU
and GPU), engine 0.1.69, model Qwen3.8 Flash Next UD IQ3_XXS (the run configuration as installed, measured over a
suite-started serve, `--prefill auto:32768 --expert-cache 20480`), context 262,144 tokens, 3 runs per test,
medians with ranges:

| Test | Median | Range |
| ---: | ---: | ---: |
| Writing answers (chat) | **56.8 tokens/s** | 52.1-86.1 |
| Chat first token | **0.45 s** | 0.41-0.50 s |
| Reads a 4K prompt | **1,699 tokens/s** | 1,625-1,700 |
| First token after a 4K prompt | **2.40 s** | 2.40-2.51 s |
| Reads a 16K prompt | **2,153 tokens/s** | 2,111-2,156 |
| First token after a 16K prompt | **7.50 s** | 7.49-7.65 s |
| Agent session answers | **57.5 tokens/s** | 47.3-66.0 |
| Agent conversation-cache hit | **70.2%** | 5 tokens re-read per session |

- Chat and agent answers hold at **56-58 tokens/s** and prompt reading at 1,700/2,150 tokens/s from engine 0.1.62 to
  0.1.69: the 0.2.20-0.2.22 release train brought **no regression** (the differences sit inside the run-to-run spread).
- The first token after a fresh 16K prompt came down from 12.4 s (0.1.62) to **7.5 s** - the prompt-path fixes landed
  through the releases; steady chat and agent answers are unchanged.
- Full record with setup and caveats:
  [docs/bench-results/2026-11-26-community-gb10-qwen3-8-flash-next-unsloth-ud-iq3-xxs](docs/bench-results/2026-11-26-community-gb10-qwen3-8-flash-next-unsloth-ud-iq3-xxs/README.md).
</details>

<details>
<summary>Earlier figures (engine 0.1.62, model Qwen3.8 Flash Next UD IQ3_XXS, measured 2026-11-19) - kept as history</summary>

Measured on one ASUS GX10 (a GB10 machine like the DGX Spark; GB10, 20 Arm cores, 121 GiB of memory shared by CPU
and GPU), engine 0.1.62, model Qwen3.8 Flash Next UD IQ3_XXS (the install's own configuration over a live serve,
`--prefill auto:32768`), context 262,144 tokens, 3 runs per test, medians with ranges:

| Test | Median | Range |
| ---: | ---: | ---: |
| Writing answers (chat) | **59.4 tokens/s** | 52.6-104.3 |
| Chat first token | **0.49 s** | 0.40-6.90 s |
| Reads a 4K prompt | **1,728 tokens/s** | 1,614-1,731 |
| First token after a 4K prompt | 5.92 s | 2.52-9.03 s |
| Reads a 16K prompt | **2,180 tokens/s** | 2,106-2,182 |
| First token after a 16K prompt | 12.4 s | 11.9-14.6 s |
| Agent session answers | **55.3 tokens/s** | 44.8-80.0 |
| Agent conversation-cache hit | **71.0%** | 5 tokens re-read per session |

- Chat and agent answers stay at **55-59 tokens/s**. The agent's conversation cache re-reads about 71% of each
  turn's earlier tokens, which keeps agent answers fast and cheap.
- A long *fresh* prompt is still the slow part: the first token after a 16K prompt takes 11.9-14.6 s. Steady chat
  and agent answers are not affected.
- Full record with setup and caveats:
  [docs/bench-results/2026-11-19-community-gb10-qwen3-8-flash-next-unsloth-ud-iq3-xxs-4](docs/bench-results/2026-11-19-community-gb10-qwen3-8-flash-next-unsloth-ud-iq3-xxs-4/README.md).
</details>

<details>
<summary>Earlier figures (engine 0.1.52, model swift-1.5-iq3_xxs, measured 2026-10-28) - kept as history</summary>

Same machine and suite, the October install:

| Test | Median | Range |
| ---: | ---: | ---: |
| Writing answers (chat) | **64 tokens/s** | 58.6-84.5 |
| Chat first token | **0.46 s** | 0.38-149.95 s |
| Reads a 4K prompt | **1,456 tokens/s** | 1,312-1,470 |
| First token after a 4K prompt | **2.79 s** | 2.77-3.10 s |
| Reads a 16K prompt | **1,653 tokens/s** | 1,525-1,669 |
| First token after a 16K prompt | 149 s | 9.7-157 s |
| Agent session answers | **68 tokens/s** | 60.1-77.3 |
| Agent conversation-cache hit | **70.4%** | 73 tokens re-read per session |

- Chat and agent answers stayed at **64-68 tokens/s** on the older engine and model; the agent's cache re-read
  about 70% of each turn's earlier tokens.
- The first token after a 16K prompt ranged 9.7-157 s there, against 11.9-14.6 s in the 2026-11-19 run above.
- Full record with setup and caveats:
  [bench/results/2026-10-28-community-gb10-swift-1-5-iq3-xxs](bench/results/2026-10-28-community-gb10-swift-1-5-iq3-xxs/README.md).

</details>

- The CPU expert pool runs on the performance cores only (`--pool-affinity auto`): agent decode +6.2% against the mixed P+E pool with half the workers, prompt reading unchanged ([A/B record](bench/results/2026-10-28-gb10-pool-affinity-ab/README.md)).
- Replacing the IQ3_XXS gate/up dot with a tuned Arm SDOT kernel (1.26x at 1 token, 3.11x at 4+) changed
  end-to-end prefill/decode by **nothing measurable**: the expert rows are DRAM/GPU-bound, not dot-bound
  ([A/B record](bench/results/2026-10-29-iq3xxs-neon-ab/RESULTS.md)).

<details>
<summary>Earlier figures (engine 0.1.38, measured 2026-10-05) - kept as history</summary>

One request per row, 128-token answers, greedy decoding:

| Prompt length | Reads your prompt | Writes answers |
| ---: | ---: | ---: |
| 6,190 tokens | 1,196 tokens/s | 37 tokens/s |
| 12,334 tokens | 1,294 tokens/s | 40 tokens/s |
| 24,622 tokens | 1,332 tokens/s | 39 tokens/s |
| 49,199 tokens | 1,338 tokens/s | 38 tokens/s |
| 75,047 tokens | 1,329 tokens/s | 39 tokens/s |
| 1,582 tokens | **61 tokens/s** | 42 tokens/s |
| 431 tokens | **56 tokens/s** | 15 tokens/s (the first request after start-up) |

- Writing answers stayed at about **38-42 tokens/s** however long the prompt was (up to the 75K tokens measured).
- **Short prompts were read about 20x slower** than long ones. Why is not yet known.
- One run per row, on a machine that was also in normal use. Full table, setup and caveats:
  [bench/results/2026-10-05-dgx-spark-gb10](bench/results/2026-10-05-dgx-spark-gb10/README.md).

</details>

### Install

**Plain Strata on a Spark:** the upstream [DGX Spark setup](docs/DGX_SPARK_LINUX.md) covers everything - the Terminal with a ready-made linux-aarch64 engine (`install.sh` + `strata launch`, IQ3_S or NVFP4), a source checkout, and building the engine by hand. Take that path unless you want the delta above.

**This fork (UD-IQ3_XXS + image reading):** the same steps as [Install from a source checkout](docs/DGX_SPARK_LINUX.md#install-from-a-source-checkout), with the clone URL and two flags swapped. The feed's engine does not carry this fork's changes, so setup compiles this fork's engine and the image encoder on your machine the first time.

```
git clone https://github.com/taguma0/Strata-DGX-Spark.git
cd Strata-DGX-Spark
./setup.sh --yes --family unsloth --model UD-IQ3_XXS --vision gpu --no-start
```

The guide's requirements hold here (CUDA Toolkit 13 - 13.0 through 13.3 measured, `g++`, `git`; if a run stops, rerun the same command - it continues). Budget about **85 GB of free disk** for UD-IQ3_XXS (model, image encoder and draft layer).

### Start it

The same `./setup.sh` command, without `--no-start`: on a finished install it just starts the model.

It fills the GPU expert cache with about 47 GB of experts (the expert files stay memory-mapped, not loaded into RAM): **the machine can be slow for 1-3 minutes** and the first start is the longest. When the terminal prints `ready: http://127.0.0.1:8080/v1`, open **http://127.0.0.1:8080** in a browser for the chat page (pictures can be added there), or check it:

```
curl http://127.0.0.1:8080/health
```

The API is OpenAI- and Anthropic-compatible: `http://127.0.0.1:8080/v1` (more in [DETAILS.md](docs/DETAILS.md#using-it)). If port 8080 is taken by another program, start it by hand on another port:

```
terminal/.venv/bin/python terminal/serve/server.py --engine strata --config terminal/strata-<model>.json --port 8081
```

### Keep the model settings read-only (optional)

The chat page's Settings view can change the model settings (the run config `strata-<model>.json`) from the
browser, and on a server without an API key everyone who can open the page can save them. To refuse those
saves on this PC, start with `STRATA_RUN_CONFIG_RO=1`:

```bash
STRATA_RUN_CONFIG_RO=1 ./setup.sh --start
```

The settings card disappears from the page and every save is refused (403). Chat, the API and the model
itself are untouched, and the file itself is as it was.

### What is different from the x86-64 build

- Strata's own AVX-512 / AVX-2 CPU kernels are x86-only and are **not built** on Arm64. The i-quant experts
  run on ggml-cpu's NEON code, plus two tuned Arm SDOT kernels for the IQ4_NL and IQ3_XXS gate/up rows. Both are
  bit-identical to the ggml dot they replace and 1.26-3.11x faster in isolation, yet the engine's speed is
  unchanged - the expert windows are DRAM/GPU-bound, not dot-bound
  ([A/B record](bench/results/2026-10-29-iq3xxs-neon-ab/RESULTS.md)).
- The canonical **Q2_0 pack's CPU kernel is x86-only**: on Arm64 it stops at start with a clear message. Use an
  i-quant size.
- The Arm64 / GB10 port first landed in [`324b0ef`](https://github.com/taguma0/Strata-DGX-Spark/commit/324b0ef) (`git show 324b0ef`); every upstream release since is merged on top of it.

Original project, releases and documentation: **[github.com/Niko1221/Strata](https://github.com/Niko1221/Strata)**.

The same four deltas file by file, with the regeneration commands: [docs/DGX_SPARK_FORK.md](docs/DGX_SPARK_FORK.md).

---

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | Compact (11.49 GB · 12 GiB card), Balanced (22.64 GB · 24 GiB card), Ultra (28.08 GB · 32 GiB card) |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | Q3\_K\_XXS (14.46 GB), Q3\_K (16.61 GB), Q3\_K\_XL (18.77 GB), Q4\_K\_S (20.92 GB), plus IQ2\_S, Q2\_K\_XL, IQ3\_XXS, IQ3\_S |
| **Unsloth · Dynamic v3.5 (and v2)** | UD-IQ2\_XS, UD-Q2\_K\_XL, UD-IQ3\_XXS, UD-IQ4\_XS, UD-Q4\_K\_M, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, UD-Q8\_K\_XL (dual v3.5 + v2), plus extended UD/Q8 catalog |

Built-in companions: **MTP / DFlash-2 drafter** (on by default), **Vision** (dynamic elastic GPU vision across all VRAM sizes), and optional **Loop (2 steps)** adapter.

Every pack starts on a 6 GiB graphics card or a 16 GiB Mac, supports automatic 2-GPU Tensor Parallelism (`TP=2`) on matched NVIDIA cards, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Model guide](docs/QWEN4_35B.md)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (26.21 GiB), IQ2\_XS (28.95 GiB), IQ2\_S (31.71 GiB), IQ3\_XXS (34.47 GiB), IQ3\_S (37.22 GiB) |
| **Strata** | Ultra (47.22 GiB · full 4.25-bit MXFP4), Compact (35.53 GiB), plus Kujirachan CHiPS-Abliterated Ultra & Compact |
| **Community GGUF / Safetensors** | Unsloth UD-Q4\_K\_XL (49.72 GiB native MXFP4, streams on 24 GB Macs), Q4\_K\_M, MXFP4\_MOE, Q8\_0, official BF16 + MXFP4 |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB, on by default on supported GPUs) and **Pixtral Vision** (1.62 GiB, native GPU on NVIDIA, AMD, and Apple Silicon).

Starts on an 8 GiB graphics card with RAM or SSD overflow, supports automatic 2-GPU Tensor Parallelism (`TP=2`), continuous text batching (`--parallel 1..4` on CUDA), and up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ3\_XXS (the DGX Spark build measured above), UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4.1-Flash</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (41.36 GiB), IQ2\_S (50.38 GiB), Q2\_K\_XL (54.88 GiB), Q3\_K\_S (63.95 GiB) + shared BF16 (118.0 GiB) or compact IQ4\_NL (33.19 GiB) Engram |
| **AngelSlim GGUF** | IQ2\_CH (58.43 GiB), IQ2\_AH (66.72 GiB), Q4\_K\_M (97.78 GiB) + shared FP8 Engram (59.01 GiB) |
| **Xylolabs GGUF** | IQ2\_M (52.40 GiB), IQ3\_XXS (60.43 GiB), IQ3\_S (67.28 GiB), IQ4\_XS (80.97 GiB) + shared IQ4\_NL Engram (33.19 GiB) |
| **Legacy Hy4.0 `.strata`** | Local SQ-64, SQ-96, SQ-128 packs remain supported |

Built-in companions: **DFly2.1 drafter** (`Q8_0`, on by default) and **Vision** (`mmproj-Q8_0`, 748 MiB). Runs across NVIDIA, AMD, Intel Arc, and Apple Silicon with up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) · [AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · [Xylolabs GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc (Windows), and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [Model guide](docs/DEEPSEEK41.md)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS (14.60 GiB), UD-Q5\_K\_XL (20.28 GiB), UD-Q6\_K\_XL (24.44 GiB), Q8\_0 (27.58 GiB), BF16 (51.90 GiB), plus extended UD catalog |
| **Meta** | INT4-Q4\_K (14.61 GiB) |
| **Kujirachan** | CHiPS-Abliterated GSQ-RCO & Unsloth variants |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (`mmproj-Q8_0`, 1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **ISTA-DASLab · GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

Built-in sidecars: **DFlash-2 drafter** (0.55 GB) and **Vision** (0.64 GB).

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>Files: `Strata-0.2.48-windows-x64-setup.exe` · `Strata-0.2.48-linux-x86_64.AppImage` · `Strata-0.2.48-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.maxsun.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/maxsun-logo-white.png"><img src="docs/media/sponsors/maxsun-logo-color.png" alt="Maxsun" title="Maxsun" width="140" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<a href="https://github.com/wengzhiwen"><img src="https://images.weserv.nl/?url=github.com/wengzhiwen.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="wengzhiwen" title="wengzhiwen"></a>
<a href="https://github.com/philosopherkk"><img src="https://images.weserv.nl/?url=github.com/philosopherkk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="philosopherkk" title="philosopherkk"></a>
<a href="https://github.com/hassanhabib"><img src="https://images.weserv.nl/?url=github.com/hassanhabib.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hassanhabib" title="hassanhabib"></a>
<a href="https://github.com/tori3ama"><img src="https://images.weserv.nl/?url=github.com/tori3ama.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tori3ama" title="tori3ama"></a>
<a href="https://github.com/ChihweiLHBird"><img src="https://images.weserv.nl/?url=github.com/ChihweiLHBird.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ChihweiLHBird" title="ChihweiLHBird"></a>
<a href="https://github.com/tinokahnefend"><img src="https://images.weserv.nl/?url=github.com/tinokahnefend.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tinokahnefend" title="tinokahnefend"></a>
<a href="https://github.com/Sabatha781"><img src="https://images.weserv.nl/?url=github.com/Sabatha781.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Sabatha781" title="Sabatha781"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

