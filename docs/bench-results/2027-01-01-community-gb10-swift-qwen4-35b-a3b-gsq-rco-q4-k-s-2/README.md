# Community benchmark on NVIDIA GB10

Measured on 2027-01-01 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1028-nvidia; GPU driver: 595.112.13; CUDA (driver supports up to): 13.2
- Strata: project 0.1.100, commit not a git checkout; engine 0.1.100
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=38.60, pcie=gen1 x1, pstate=P0, temp_c=66
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: swift-qwen4-35b-a3b-gsq-rco-q4_k_s
- Context: 262144 tokens; parallel slots: 2
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
strata-q4-gguf --pack swift-qwen4-35b-a3b-gsq-rco-q4_k_s --native trunk40.gguf --native-dense-gguf trunk40.gguf --ple-gguf Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00002-of-00002.gguf --expert-profile expert-profile-40x256.bin --mmap-experts --expert-cache 8192 --pool-workers 10 --prefill auto --vram-reserve-mib 512 --kv int8 --vision --spec 5 --max-context 262144 --batch 2 --ple-io direct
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 86.1 (78.5-147.7) | 0.32 (0.30-0.36) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 3094.5 (2863.0-3143.3) | not measured | 1.33 (1.31-1.44) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3677.0 (3557.6-3703.8) | not measured | 4.41 (4.38-4.56) |
| agent session, follow-up turns | 9013 (9013-9013) at the last turn | see below | up to 64 | 3 | see below | 190.5 (79.4-195.1) | 0.65 (0.63-0.71) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.7 % (70.7-70.7); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 8199 (8199-8199) new tokens of the files are read once); first turn (nothing cached) first token: 0.53 s (0.51-0.54). Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 1136.8 | 0.512 | 102.9 |
| 1 | 2197 | 557 | 1640 | 2695.6 | 0.64 | 97.9 |
| 2 | 3901 | 2260 | 1641 | 2695.0 | 0.641 | 194.4 |
| 3 | 5605 | 3964 | 1641 | 2416.1 | 0.714 | 193.8 |
| 4 | 7309 | 5668 | 1641 | 2677.0 | 0.646 | 191.4 |
| 5 | 9013 | 7372 | 1641 | 2669.6 | 0.648 | 191.4 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 51 s.
