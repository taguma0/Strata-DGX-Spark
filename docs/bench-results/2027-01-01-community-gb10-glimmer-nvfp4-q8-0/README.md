# Community benchmark on NVIDIA GB10

Measured on 2027-01-01 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1028-nvidia; GPU driver: 595.112.13; CUDA (driver supports up to): 13.2
- Strata: project 0.1.100, commit not a git checkout; engine 0.1.94
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=31.89, pcie=gen1 x1, pstate=P0, temp_c=70
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: glimmer-nvfp4-Q8_0
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
component:strata-glimmer --model Muse-Glimmer-1.5-30B-NVFP4.gguf --ctx 262144 --parallel 1 --kv nvfp4 --draft dflash-Q8_0.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-BF16.gguf --vision-mode gpu --draft-k 8
```

Environment of the config: `STRATA_RUN_CONFIG_RO=1`

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 169 (166-174) | 0 | 100 (100-100) | 9 | not measured | 34.1 (24.4-68.3) | 0.26 (0.26-0.29) |
| 4K prompt, fresh | 4071 (4071-4071) | 141 (139-141) | 24 cap | 3 | 2656.8 (2655.7-2657.7) | not measured | 1.60 (1.60-1.60) |
| 16K prompt, fresh | 16212 (16212-16212) | 0 (0-141) | 24 cap | 3 | 2623.8 (2618.8-2638.6) | not measured | 6.28 (6.26-6.33) |
| agent session, follow-up turns | 9769 (9750-9779) at the last turn | see below | up to 64 | 3 | see below | 40.5 (24.6-402.8) | 0.83 (0.78-0.92) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 72.7 % (72.7-72.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8513 (8512-8514) new tokens of the files are read once); first turn (nothing cached) first token: 0.44 s (0.44-0.46). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 960 | 0 | 960 | 2992.5 | 0.438 | 32.1 |
| 1 | 2722 | 1019 | 1703 | 2292.1 | 0.855 | 29.4 |
| 2 | 4489 | 2785 | 1704 | 2461.0 | 0.807 | 37.3 |
| 3 | 6256 | 4552 | 1704 | 2416.0 | 0.823 | 41.4 |
| 4 | 8023 | 6319 | 1704 | 2370.9 | 0.838 | 73.3 |
| 5 | 9769 | 8066 | 1703 | 2312.3 | 0.86 | 79.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 94 s.
