# Community benchmark on NVIDIA GB10

Measured on 2026-12-29 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GB10, 122 GiB VRAM
- CPU: aarch64 (20 cores, 20 threads); installed RAM: 121.6 GiB; storage: nvme0n1 ESL01TBTLCZ-27J2-TYN nvme
- OS: Linux 7.0.0-1028-nvidia; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.96, commit not a git checkout; engine 0.1.94
- GPU detail (after the run, near idle): power_limit_w=[N/A], power_draw_w=12.32, pcie=gen1 x1, pstate=P0, temp_c=49
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: glimmer-nvfp4-Q4_K
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

```text
component:strata-glimmer --model Muse-Glimmer-1.5-30B-NVFP4.gguf --ctx 262144 --parallel 1 --kv nvfp4 --draft dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --vision-mode gpu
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
| short chat | not measured | 0 | not measured | 0 | not measured | not measured | not measured |
| 4K prompt, fresh | not measured | not measured | 24 cap | 0 | not measured | not measured | not measured |
| 16K prompt, fresh | not measured | not measured | 24 cap | 0 | not measured | not measured | not measured |
| agent session, follow-up turns | not measured at the last turn | see below | up to 64 | 0 | see below | not measured | not measured |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: not measured; earlier-turn tokens read again per session: 0 (0-0) (earlier turns that the cache did not hold; the 0 (0-0) new tokens of the files are read once); first turn (nothing cached) first token: not measured. Corpus: `generated` (f7c53f0820e5) [generated/part0.txt, generated/part1.txt, generated/part2.txt, generated/part3.txt, generated/part4.txt].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |

### Skipped and failed

- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed chat: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed 4K: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed 4K: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed 4K: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed 16K: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed 16K: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed 16K: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed agent: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed agent: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'
- failed agent: HTTP 503: b'{"error": {"type": "server_error", "message": "The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats). The last thing it sa'

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 0 s.
