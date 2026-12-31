# Community benchmark on NVIDIA GB10

Measured on 2026-12-29 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, VRAM not read
- CPU: aarch64 (? cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1028-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.96, commit not a git checkout; engine not read
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=20.27, pcie=gen1 x1, pstate=P0, temp_c=68
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: swift-qwen4-35b-a3b-gsq-rco-q4_k_s
- Context: not read tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-q4-gguf --pack swift-qwen4-35b-a3b-gsq-rco-q4_k_s --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --mmap-experts --expert-cache 8192 --prefill auto --vram-reserve-mib 512 --kv int8 --vision --spec 5 --max-context 262144 --batch 2 --ple-io direct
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 47.6 (31.5-73.5) | 0.34 (0.30-0.39) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 2993.7 (2969.9-3029.8) | not measured | 1.38 (1.37-1.40) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3419.6 (3418.7-3421.3) | not measured | 4.73 (4.73-4.75) |
| agent session, follow-up turns | 9013 (7309-9013) at the last turn | see below | up to 64 | 3 | see below | 40.1 (21.3-106.2) | 0.78 (0.70-1.41) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (65.5-70.7); earlier-turn tokens read again per session: 5 (4-5) (earlier turns that the cache did not hold; the 8199 (6559-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.48 s (0.46-0.52). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1261.6 | 0.48 | 55.8 |
| 1 | 2197 | 557 | 1640 | 2440.5 | 0.696 | 22.0 |
| 2 | 3901 | 2260 | 1641 | 2265.3 | 0.793 | 39.1 |
| 3 | 5605 | 3964 | 1641 | 2139.2 | 0.831 | 40.4 |
| 4 | 7309 | 5668 | 1641 | 2132.0 | 0.834 | 48.2 |
| 5 | 9013 | 7372 | 1641 | 2352.7 | 0.744 | 41.5 |

### Skipped and failed

- failed agent: ConnectionResetError(104, 'Connection reset by peer')

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 105 s.
