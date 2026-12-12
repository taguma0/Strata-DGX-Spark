# Community benchmark on NVIDIA GB10

Measured on 2026-12-12 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1025-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.77, commit not a git checkout; engine 0.1.77
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=43.36, pcie=gen1 x1, pstate=P0, temp_c=71
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-unsloth-ud-iq3_xxs-abliterated
- Context: 262144 tokens; parallel slots: 2
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata --pack unsloth-ud-iq3_xxs-abliterated --native Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf --expert-profile expert-profile.bin --expert-cache 20480 --prefill auto:32768 --spec 4 --mtp rt --max-context 262144 --kv int8 --mmap-experts --mtp-q4 all --mtp-hnorm stream --ple-io direct --kv-resident 32768 --vision --vram-reserve-mib 700 --spec-min-p 0.5 --adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97 --pool-affinity auto --batch 2 --aux-cpus auto --expert-cache-per-layer --coupled-draft
```

Environment of the config: `STRATA_CACHE_MESSAGE_BOUNDARY=1`, `STRATA_HC_Q8=1`, `STRATA_RUN_CONFIG_RO=1`

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 57.3 (52.5-86.3) | 0.44 (0.40-0.50) |
| 4K prompt, fresh | 4019 (4019-4019) | 0 (0-0) | 24 cap | 3 | 1741.8 (1631.3-1750.1) | not measured | 2.34 (2.33-2.50) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2208.3 (2113.1-2212.7) | not measured | 7.32 (7.30-7.64) |
| agent session, follow-up turns | 14048 (13984-14069) at the last turn | see below | up to 64 | 3 | see below | 58.4 (47.3-71.9) | 1.94 (1.22-2.38) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.9 % (69.8-69.9); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13193 (13192-13194) new tokens of the files are read once); first turn (nothing cached) first token: 0.94 s (0.91-0.97). Corpus: `repo_docs` (896b01de6060) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 609 | 0 | 609 | 694.8 | 0.912 | 36.7 |
| 1 | 4105 | 612 | 3493 | 1490.9 | 2.381 | 68.7 |
| 2 | 5641 | 4168 | 1473 | 1120.2 | 1.351 | 59.2 |
| 3 | 8938 | 5704 | 3234 | 1483.2 | 2.221 | 47.3 |
| 4 | 11039 | 8969 | 2070 | 1209.1 | 1.75 | 54.9 |
| 5 | 13984 | 11056 | 2928 | 1414.7 | 2.108 | 54.9 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 98 s.
