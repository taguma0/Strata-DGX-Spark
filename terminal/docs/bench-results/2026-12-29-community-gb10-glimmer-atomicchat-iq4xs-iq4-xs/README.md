# Community benchmark on NVIDIA GB10

Measured on 2026-12-29 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1028-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.96, commit not a git checkout; engine 0.1.96
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=52.68, pcie=gen1 x1, pstate=P0, temp_c=75
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: glimmer-atomicchat-iq4xs-IQ4_XS
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-glimmer --model Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf --ctx 262144 --parallel 1 --kv auto --draft dflash.gguf --mmproj mmproj.gguf --vision-mode gpu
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
| short chat | 169 (166-174) | 0 | 100 (100-100) | 9 | not measured | 26.8 (22.8-53.9) | 0.23 (0.20-0.23) |
| 4K prompt, fresh | 4071 (4071-4071) | 141 (139-141) | 24 cap | 3 | 1559.8 (1558.5-1569.5) | not measured | 2.63 (2.62-2.64) |
| 16K prompt, fresh | 16212 (16212-16212) | 0 (0-141) | 24 cap | 3 | 1589.7 (1589.4-1590.0) | not measured | 10.35 (10.28-10.36) |
| agent session, follow-up turns | 9546 (9546-9558) at the last turn | see below | up to 64 | 3 | see below | 29.1 (20.5-42.0) | 1.67 (1.49-1.75) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 72.1 % (72.1-72.2); earlier-turn tokens read again per session: 253 (253-253) (earlier turns that the cache did not hold; the 8282 (8282-8282) new tokens of the files are read once); first turn (nothing cached) first token: 0.84 s (0.84-0.84). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 960 | 0 | 960 | 1321.0 | 0.838 | 36.1 |
| 1 | 2722 | 1019 | 1703 | 1231.2 | 1.578 | 37.5 |
| 2 | 4431 | 2723 | 1708 | 1284.2 | 1.667 | 21.0 |
| 3 | 6140 | 4432 | 1708 | 1273.5 | 1.674 | 28.5 |
| 4 | 7849 | 6141 | 1708 | 1197.3 | 1.754 | 30.9 |
| 5 | 9558 | 7850 | 1708 | 1251.1 | 1.7 | 26.6 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 138 s.
