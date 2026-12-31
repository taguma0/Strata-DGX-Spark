# Community benchmark on NVIDIA GB10

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1025-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.77, commit not a git checkout; engine strata-q4-lite-serve-0
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=55.99, pcie=gen1 x1, pstate=P0, temp_c=76
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ultra-Q8_0
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-q4-lite --model Qwen4-35B-A3B-Ultra.strata --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --max-ctx 262144 --kv int8 --vision Qwen4-35B-A3B-Vision.strata --chunk 4096 --ple-io direct
```

Environment of the config: `STRATA_RUN_CONFIG_RO=1`

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 70.4 (66.2-96.8) | 0.17 (0.16-0.17) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2158.6 (1977.0-2159.0) | not measured | 1.87 (1.87-5.32) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1789.7 (1788.6-1790.8) | not measured | 13.22 (9.00-16.94) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1721.5 (1721.1-1722.4) | not measured | 18.65 (18.64-18.66) |
| agent session, follow-up turns | 14110 (14109-14113) at the last turn | see below | up to 64 | 3 | see below | 53.2 (44.2-67.2) | 1.57 (0.77-7.76) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.8 % (58.9-69.8); earlier-turn tokens read again per session: 5 (5-4824) (earlier turns that the cache did not hold; the 13337 (13337-13337) new tokens of the files are read once); first turn (nothing cached) first token: 0.34 s (0.32-5.01). Corpus: `repo_docs` (f10e92081617) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1423.7 | 5.01 | 68.6 |
| 1 | 4205 | 0 | 4205 | 1510.9 | 6.992 | 67.2 |
| 2 | 5731 | 0 | 5731 | 1761.4 | 7.762 | 60.8 |
| 3 | 9022 | 5791 | 3231 | 1712.9 | 1.899 | 44.2 |
| 4 | 11138 | 9070 | 2068 | 1640.1 | 1.27 | 54.6 |
| 5 | 14109 | 11183 | 2926 | 1784.3 | 1.65 | 50.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 181 s.
