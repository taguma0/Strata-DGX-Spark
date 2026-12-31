# Community benchmark on NVIDIA GB10

Measured on 2026-12-27 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1028-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.96, commit not a git checkout; engine 0.1.94
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=45.49, pcie=gen1 x1, pstate=P0, temp_c=75
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: glimmer-nvfp4-Q4_K
- Context: 131072 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
component:strata-glimmer --model Muse-Glimmer-1.5-30B-NVFP4.gguf --ctx 131072 --parallel 1 --kv auto --draft dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --vision-mode gpu
```

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 169 (166-174) | 0 | 100 (100-100) | 9 | not measured | 28.7 (13.8-69.8) | 0.51 (0.24-0.56) |
| 4K prompt, fresh | 4071 (4071-4071) | 141 (139-141) | 24 cap | 3 | 1104.7 (1055.4-1109.0) | not measured | 3.77 (3.75-3.94) |
| 16K prompt, fresh | 16212 (16212-16212) | 0 (0-141) | 24 cap | 3 | 1820.0 (1122.7-1880.4) | not measured | 9.00 (8.86-14.69) |
| agent session, follow-up turns | 13968 (13967-13974) at the last turn | see below | up to 64 | 3 | see below | 20.1 (14.0-43.5) | 2.48 (0.76-3.44) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.2-71.3); earlier-turn tokens read again per session: 10 (5-30) (earlier turns that the cache did not hold; the 12688 (12687-12695) new tokens of the files are read once); first turn (nothing cached) first token: 0.96 s (0.45-1.06). Corpus: `repo_docs` (5717bcd3eebb) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 960 | 0 | 960 | 1130.3 | 1.057 | 17.6 |
| 1 | 4369 | 1018 | 3351 | 1863.4 | 1.934 | 33.2 |
| 2 | 5855 | 4432 | 1423 | 2255.5 | 0.764 | 37.9 |
| 3 | 8889 | 5918 | 2971 | 2284.2 | 1.433 | 43.5 |
| 4 | 11129 | 8952 | 2177 | 1808.7 | 1.404 | 22.6 |
| 5 | 13974 | 11191 | 2783 | 1013.9 | 3.033 | 20.5 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 183 s.
