# Community benchmark on NVIDIA GB10

Measured on 2026-12-27 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1028-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.96, commit not a git checkout; engine 0.1.96
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=54.91, pcie=gen1 x1, pstate=P0, temp_c=81
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: glimmer-gsq-rco-iq3_xxs
- Context: 262144 tokens; parallel slots: 2
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-glimmer --model Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf --ctx 262144 --parallel 2 --kv auto --draft dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --vision-mode gpu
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
| short chat | 169 (166-174) | 0 | 100 (100-100) | 9 | not measured | 22.0 (12.9-43.1) | 0.40 (0.18-0.54) |
| 4K prompt, fresh | 4071 (4071-4071) | 0 (0-139) | 24 cap | 3 | 308.1 (302.5-311.6) | not measured | 13.21 (13.20-13.43) |
| 16K prompt, fresh | 16212 (16212-16212) | 0 (0-0) | 24 cap | 3 | 633.6 (534.8-638.0) | not measured | 25.74 (25.56-30.48) |
| agent session, follow-up turns | 13956 (13955-13967) at the last turn | see below | up to 64 | 3 | see below | 35.0 (26.4-44.0) | 5.00 (2.61-5.30) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 12687 (12686-12687) new tokens of the files are read once); first turn (nothing cached) first token: 1.52 s (1.52-1.52). Corpus: `repo_docs` (5717bcd3eebb) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 960 | 0 | 960 | 672.1 | 1.524 | 44.2 |
| 1 | 4361 | 1023 | 3338 | 668.1 | 5.218 | 33.0 |
| 2 | 5847 | 4424 | 1423 | 586.3 | 2.617 | 42.5 |
| 3 | 8881 | 5910 | 2971 | 610.8 | 5.077 | 26.4 |
| 4 | 11121 | 8944 | 2177 | 585.9 | 3.915 | 41.6 |
| 5 | 13967 | 11184 | 2783 | 581.3 | 4.996 | 33.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 278 s.
