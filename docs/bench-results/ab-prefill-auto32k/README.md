# Community benchmark on NVIDIA GB10

Measured on 2026-12-21 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1027-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.87, commit not a git checkout; engine 0.1.87
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=55.33, pcie=gen1 x1, pstate=P0, temp_c=72
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 262144 tokens; parallel slots: 2
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-q4-gguf --pack qwen4-35b-a3b-ud-q4_k_xl --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --expert-profile expert-profile-40x256.bin --mmap-experts --expert-cache 8192 --prefill auto:32768 --vram-reserve-mib 512 --kv int8 --vision --spec 2 --max-context 262144 --batch 2 --ple-io direct
```

Environment of the config: `STRATA_RUN_CONFIG_RO=1`

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 78.3 (69.8-133.2) | 0.35 (0.34-0.38) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2690.0 (2448.1-2705.6) | not measured | 1.52 (1.51-1.67) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2905.5 (2801.3-2911.2) | not measured | 5.56 (5.56-5.76) |
| agent session, follow-up turns | 14109 (14095-14115) at the last turn | see below | up to 64 | 3 | see below | 83.0 (34.9-96.8) | 1.31 (0.72-7.68) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 69.8 % (69.8-69.8); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 13337 (13337-13338) new tokens of the files are read once); first turn (nothing cached) first token: 0.54 s (0.52-0.54). Corpus: `repo_docs` (058abf120ed9) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1061.4 | 0.539 | 94.3 |
| 1 | 4204 | 557 | 3647 | 2268.2 | 1.64 | 34.9 |
| 2 | 5738 | 4267 | 1471 | 1625.4 | 7.684 | 56.2 |
| 3 | 9025 | 5794 | 3231 | 2014.0 | 1.649 | 40.9 |
| 4 | 11139 | 9071 | 2068 | 1744.3 | 1.215 | 76.5 |
| 5 | 14109 | 11183 | 2926 | 2098.1 | 1.432 | 83.0 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 77 s.
