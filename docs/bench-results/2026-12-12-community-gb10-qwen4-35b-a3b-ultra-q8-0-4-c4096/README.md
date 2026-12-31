# Community benchmark on NVIDIA GB10

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1025-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.77, commit not a git checkout; engine strata-q4-lite-serve-0
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=57.16, pcie=gen1 x1, pstate=P0, temp_c=83
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ultra-Q8_0
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-q4-lite --model Qwen4-35B-A3B-Ultra.strata --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --max-ctx 262144 --kv int8 --vision Qwen4-35B-A3B-Vision.strata --chunk 4096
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 75.2 (68.6-96.7) | 0.16 (0.16-0.17) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2179.2 (2170.5-2179.8) | not measured | 1.86 (1.85-1.86) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1801.9 (1801.0-1802.1) | not measured | 8.93 (8.93-8.94) |
| 32K prompt, fresh | 32049 (32049-32049) | 0 (0-0) | 24 cap | 3 | 1738.2 (1736.9-1738.7) | not measured | 18.47 (18.46-18.48) |
| agent session, follow-up turns | 14122 (14100-14124) at the last turn | see below | up to 64 | 3 | see below | 54.1 (45.3-63.6) | 1.42 (0.76-1.72) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.8 % (69.8-69.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13338 (13337-13338) new tokens of the files are read once); first turn (nothing cached) first token: 0.32 s (0.32-0.33). Corpus: `repo_docs` (f10e92081617) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1740.0 | 0.323 | 67.8 |
| 1 | 4206 | 559 | 3647 | 2134.6 | 1.717 | 47.9 |
| 2 | 5732 | 4262 | 1470 | 1921.8 | 0.774 | 60.2 |
| 3 | 9016 | 5785 | 3231 | 2093.2 | 1.553 | 48.4 |
| 4 | 11130 | 9062 | 2068 | 2028.0 | 1.03 | 58.2 |
| 5 | 14100 | 11174 | 2926 | 2069.7 | 1.424 | 51.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 146 s.
