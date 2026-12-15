# What this fork changes over upstream Strata

Upstream is [Niko1221/Strata](https://github.com/Niko1221/Strata), kept as the `upstream` remote (a local clone of it on the build host). The
[DGX Spark section of the README](../README.md#what-is-different-from-the-x86-64-build) states the
substantive deltas; this page is the file-by-file version of the same claim, so a reviewer can check them
against the code instead of trusting the prose.

220 files changed, 59124 insertions(+), 3299 deletions(-) as measured on 2026-12-15 against the merge-base
with upstream - the `v0.2.31` release commit, the fork being merged through every upstream release up to and
including v0.2.31 (fork tag `dgx-v0.2.31`). (The page measures itself, so a docs edit shifts the insertion
count by its own size.) The benchmark records under `bench/results/` and `docs/bench-results/` are indexed in
[DGX_SPARK_BENCH_RECORDS.md](DGX_SPARK_BENCH_RECORDS.md); the code-and-docs delta is **88 files (21 added, 51
modified, 16 deleted)** - files whose fork version differs from current upstream; the merge-base and
byte-identical counting rules are in Regenerating this page (the drop check removes nothing today: none of
the 88 is byte-identical to `upstream/main`).

One-way sync: every upstream release is merged on top of the port; nothing goes back.  The ledger is a
file diff, never a commit log - releases arrive as cherry-picks, so `upstream/main..main` is mostly
upstream's own authors.

## Regenerating this page

```
git fetch upstream
MB=$(git merge-base upstream/main main)
git diff --shortstat "$MB" main
git diff --name-status "$MB" main -- ':(exclude)bench/*' ':(exclude)docs/bench-results/*'
# bench-record folders, fork vs upstream:
git ls-tree -r --name-only main           | grep -E '^(bench/results|docs/bench-results)/' | cut -d/ -f1-3 | sort -u > /tmp/bench-main.txt
git ls-tree -r --name-only upstream/main  | grep -E '^(bench/results|docs/bench-results)/' | cut -d/ -f1-3 | sort -u > /tmp/bench-up.txt
comm -13 /tmp/bench-up.txt /tmp/bench-main.txt
```

Regenerate the area lists and the bench index from the commands above - do not hand-extend them.  Use the
merge-base, never `upstream/main`: the two-dot form counts upstream commits the fork has not merged yet
(it drifted on 2026-11-19).  Then drop every file byte-identical to `upstream/main`
(`git diff --quiet upstream/main main -- <path>`) - a carried post-base edit, not a fork delta.  The
section counts below sum to the 88-file delta; `terminal/serve/server.py` carries several lanes and is
counted once, under the VRAM load gate.

## Engine (22 files)

The Arm64 / GB10 kernel layer - the heart of the fork.

- **Added** `engine/src/kernels/cpu/iq3xxs_neon.cpp`, `engine/src/kernels/cpu/iq4nl_neon.cpp` and their
  `engine/src/kernels/cpu/iq3xxs_neon_parity.cpp` / `iq4nl_neon_parity.cpp` twins: the two tuned
  SDOT kernels for the IQ3_XXS and IQ4_NL gate/up rows. Bit-identical to the ggml dots they replace,
  1.26x (1 token) to 3.11x (4+) in isolation; end-to-end speed is unchanged because the expert windows are
  DRAM/GPU-bound ([A/B record](../bench/results/2026-10-29-iq3xxs-neon-ab/RESULTS.md)). They stay because
  the parity twins make the swap free, behind the kill switches `STRATA_NO_IQ3XXS` / `STRATA_NO_IQ4NL`
  (`native_expert.cpp`).
- **Added** `engine/src/kernels/cpu/iq2xs_neon.cpp`, `iq2s_neon.cpp`, `iq3s_neon.cpp` (+parity twins) and the shared
  `engine/src/kernels/cpu/iq2_keven_signs.hpp` (2026-11-22): the IQ2_XS/IQ2_XXS/IQ2_S/IQ3_S gate/up rows on the same
  SDOT method (types 21/22/17/16), all four bit-identical to ggml-cpu at nt=1..8, each behind a kill switch
  (`STRATA_NO_IQ2XS` / `NO_IQ2S` / `NO_IQ3S`). The GB10 A/B (alternating fallback/kernel arms) is **decode-neutral**
  (±0.2%); they stay enabled for IQ2-pack coverage
  ([A/B record](../bench/results/2026-11-22-q2-neon/RESULTS.md)).
- **Added** `engine/src/kernels/cpu/portable_stubs.cpp`: `ggml_fp16_to_fp32`, the CPU-pool probe answers the ARM64
  branch lacks when it compiles instead of upstream's generic non-x86 region (`cpu_gather_fast` and friends), and
  the `x86_only` stand-ins that keep a missing AVX kernel linkable - needed because the 0.2.16 release engine no
  longer links `ggml-base`.
- **Modified** `engine/CMakeLists.txt`, `engine/cmake/backends/cpu.cmake`: build the NEON sources on Arm64 and leave
  the x86-only AVX-512/AVX-2 kernels out of the Arm build.
- **Modified** `engine/src/kernels/cpu/native_expert.cpp`, `engine/src/kernels/cpu/expert_layout.cpp`,
  `engine/include/strata/kernels/cpu/expert.hpp`, `engine/include/strata/kernels/cpu/iq_avx2.hpp`,
  `engine/src/core/native_dense.cpp`, `engine/src/core/verify.cpp`: the i-quant rows' GB10 path - the NEON
  include propagation, the f16 scale decode, and the dense-layer GB10 fixes. `native_expert.cpp` also carries the
  permanent lane that makes `q8k_avx2()` return false under `#if defined(__aarch64__)`: the fork's
  `expert_layout.cpp` Arm64 branch answers `cpu_avx2_ok()=true` (gating the NEON 256-bit kernels), which would
  otherwise select the aborting AVX-2 Q8_K stand-in - the guard's code comment carries the full chain.
- **Modified** `engine/include/strata/platform/cpu_relax.hpp`: the aarch64 doorbell fences use the full
  system barrier `dmb sy` where upstream (which owns the fence mechanism itself, its PR #1077 port) carries
  the tuned `dmb oshst` / `dmb ishld` - a scope choice, re-countable via
  `objdump -d terminal/engine/strata | grep -cE 'dmb\s+sy'` (29 on the 2026-11-26 build). The fences sit
  outside the spin loops: no speed moved, the served stream stayed bit-identical across the swap
  (`slot 0 verified`). The header comment carries the full rationale (the Jetson weak-ordering
  precedent, the cost bound).
- **Modified** `engine/src/program/generate.cpp` - **E2, model loading**: the mapped-read readahead
  (`advise_pairs`, `STRATA_FILL_AHEAD`, default 256) used to gate off for `--expert-cache-per-layer`, which is
  what the Spark config deploys, so the cold profile fill faulted 24,576 blobs serially at 587 MB/s (73.1 s;
  warm the same loop runs 9.3 GB/s - the fault stream is the whole cold boot). The advise now covers the
  per-layer fill, masked to the pairs a layer actually admits: cold fill 2.9x faster, default on
  ([E2 record](../bench/results/2026-11-05-e2-profile-fill-advise/README.md),
  [startup phases](../bench/results/2026-11-05-serve-startup-time/README.md): warm restart 8.3 s).

## Serve: the VRAM load gate (9 files)

- `terminal/serve/server.py` (the `vram_fit_start_need` wiring), `terminal/serve/server_parts/engines.py`,
  `terminal/strata_control/vram_fit.py` (+**added** `terminal/serve/test_vram_load_gate.py`,
  `terminal/serve/test_evict_peers.py`, `terminal/serve/test_observed_vram.py`,
  `terminal/serve/test_telemetry_unified.py`, **modified** `terminal/serve/telemetry.py` and
  `terminal/serve/test_crash_loop_restart.py`): the model **load** gate.
  `vram_need` raises the gate line above `min_free_vram_mib` - a number, or `"auto"`: `vram_fit.start_need_mib()`
  prices the model's own floor, and a start's **measured footprint** - the card's free VRAM around the start,
  kept under the engine-arguments hash in `strata-vram-observed.json` beside the engine's log - raises that
  line to what the last real run of these arguments really took, the higher of the two deciding.  The floor
  alone is no footprint when `--expert-cache` fills eagerly: on this machine it priced 8.2 GiB where the pack
  takes ~54 GiB.  `load_wait_s` lets an unloaded model wait for the card to come back instead of failing
  (503 + `Retry-After` as before).  On GB10 the "free VRAM" the gate
  waits on comes from `terminal/serve/telemetry.py`'s unified card read: on a card whose total **is** the machine
  RAM, `unified_used()` judges by `MemAvailable`, because the raw driver read (`cuMemGetInfo`, still cached and
  still the reading for discrete frame buffers) counts the whole reclaimable page cache as used - on 2026-11-23 it
  pinned 79.1 GiB "used" with 40 GiB of warm model page cache right there and every load timed out. NVML reports
  no frame buffer at all on unified memory.
  The **unload** side stays upstream's - on this machine an unload is expensive (the 46.84 GiB GPU expert
  cache must be refilled; see the E2 entry above) - with one exception, the pressure eviction
  `evict_on_pressure` (its keys are enumerated in the Config JSON section): a gate short on free VRAM asks
  the machine's other strata servers for their GPU back.  The ask is the peer's own `POST /v1/unload`, so
  that peer's busy/queued rules still guard its running requests; the only thing the route learns from a
  fork server is `asked_by` - a server does not ask back, inside `evict_grace_s`, the peer that unloaded
  it, that very request and its return being the ping-pong the grace is for.  Off by default, `--offline`
  refuses it like `before_load`; the eviction is for carrying several models whose next request nobody
  schedules - when who holds the GPU is known, `idle_unload_s` and `before_load` stay the cheaper way.
  `test_crash_loop_restart.py`'s fake service stubs the gate's two reads (`vram_need_mib` -> `(0, "")`,
  `observed_vram_key` -> `""`) so the crash-loop test stays gate-free.

## Serve: read-only run config (`server.py` + `test_server.py`)

- `STRATA_RUN_CONFIG_RO=1` makes the run config `strata-<model>.json` read-only: GET `/config` answers 404 (the
  web app already hides the Model settings card when the endpoint does not answer - upstream behavior the fork
  reuses), POST `/config` answers 403 for every client, the API-key holder included, and a plain line says the
  mode is on when serve starts. Upstream lets any device that can open the chat page save the model settings -
  on a server without an API key that is everyone on the LAN. The `RunConfigReadOnly` tests in
  `terminal/serve/test_server.py` pin the off/on pair (off: the card loads and saves as always; on: 404/403, the
  file byte-for-byte untouched). The README section "Keep the model settings read-only" is the user-facing story.
- The run config's own `env` block can also raise the switch (`run_config_ro_switch` in `server.py`): the
  `RunConfigReadOnlySwitch` tests pin the pair (the config's env counts; missing or broken answers false).
  `env` is upstream's key - the engine-settings block its own server already reads - so the fork reads one
  more name from it and adds **no** key to the run-config schema (`terminal/serve/runconfig.py` carries no
  delta); the fork only routes its lazy wake through the VRAM gate.
- The same file also carries two IPv6 behavior tests - upstream switches to `AF_INET6` on a colon address, so
  `::1` answering and `::` dual-stack are pins on upstream's mechanism (the fork had its own IPv6 stack until
  it converged to upstream's on 2026-11-19, `5a6736bfc`).

## Serve: per-request drafter window caps (`server.py` + `test_split_gen_keys.py`)

- `spec_t` / `spec_s`: this request's window depths - `spec_t` caps the MTP drafter's depth, `spec_s` the
  verify window (a smaller `--mtp-max-t` / `--spec` for one request; the engine only accepts caps below the
  start-up window).  `StrataEngine.sampling_keys` forwards them (integers 1..8) **never for the all-cards split
  engine**: it has no drafter, and its `parse_gen` ends the request on an unknown key -
  `terminal/tests/split/test_split_gen_keys.py` pins them in `DROPPED`.  A changed DFlash2 cap re-captures
  its window graphs, so the code comment warns against flipping it between turns of one conversation.

## Serve: Qwen4 family flags (`terminal/strata_control/qwen4_family.py`)

- **`--ple-io` is passed, not ignored** (fork lane, 2026-12-12): the fork's engine parses `--ple-io`
  (`q4_main.cpp`), so it left `STRATA_SERVE_IGNORED` for `STRATA_SERVE_FLAGS` - serve passes it on CUDA too.
- **`STRATA_BUILD_FLAG_READY` flips `vision` to True**: the fork's q4-lite engine reads pictures (the README's
  "tested with image reading enabled" story).  Known tension, kept as-is: the host mirror tables
  (`QWEN4_STRATA_READY` in `app/host/server/qwen4.mjs` and `app/host/src/lib/qwen4.ts`) still pin
  `vision: false` while the terminal's table says True - this page records the fork side as it stands.

## Config JSON: the keys the fork adds (7)

- `vram_need`, `load_wait_s` and the five pressure-eviction keys are the **only** keys the fork adds to the
  serve config JSON (mechanics in the VRAM load gate section above; the set re-derived by a symmetric diff
  of the `cfg.get(...)` key sets of the two `terminal/serve/server.py`, fork vs upstream).  The mechanical
  diff also surfaces `layer_split` - that one is **upstream's** key (upstream reads it through
  `layer_split_of()`; the fork's `vram_fit_start_need` reads it directly to skip pricing a split start),
  not a key the fork adds.  Enumerated:
  - `"vram_need"`: the load gate's own line - a MiB number, or `"auto"` (gating mechanics above). No default (off).
  - `"load_wait_s"`: how long an unloaded model waits past the memory-settle wait for its line of free VRAM
    (0: `vram_free_wait_s` alone).  Default 0.
  - `"evict_on_pressure"`: the pressure eviction's master switch (off by default, `--offline` refuses it -
    both above); with no line set it falls back to `vram_need: "auto"` as the compared line.
  - `"evict_peers"`: the servers to ask - `"http://host:port"` strings or objects `{"url", "api_key",
    "priority", "protect"}`; `protect: true` never gets asked.  Default: none named.
  - `"evict_discover"`: also find the machine's other `serve/server.py --port N` in `/proc` (Linux; empty
    where there is no process table).  Default off.
  - `"evict_order"`: `"idle"` (the peer idle longest first, by its own `/v1/status`
      `activity.last_request_at`) or `"priority"` (the config's `priority`, lower number first).
      Default `"idle"`.
  - `"evict_grace_s"`: the ask-back grace (the ping-pong stop above).  Default 60.
  Everything else the server reads from that file - `min_free_vram_mib`,
  `idle_unload_s`, `lazy_load`, `fit_max_tokens`, the `before_load` hooks - is upstream's.
  Adjacent, but not config keys: `STRATA_RUN_CONFIG_RO` is an environment
  variable (the read-only run config section above), and the fork adds **no** key to the run-config schema
  (`terminal/serve/runconfig.py`).

## Setup, tests and data (21 files)

- `terminal/setup.py`: ARM64 detection as a test-overridable global (golden-style tests set `setup.ARM64 = False`
  to describe an x86 PC on any host - upstream reads `machine()` live and its tests carry no Arm handling, so
  without the global these fork-run tests break on Spark hardware), NEON as the Arm baseline in place of the AVX
  checks, the machine model suffixed "(Arm64, NEON)", and `eng = None if ... or ARM64`: on Arm the engine is
  always built from this checkout, because the ready-made aarch64 engine of the signed update feed (upstream's
  own Spark path since 0.2.7.1) carries none of the fork's SDOT kernels. The GB10 VRAM count itself is upstream's (`gpus()` handles the `[N/A]` as unified
  memory, Strix-Halo style); an earlier fork rule counting a quarter of the RAM became dead code and was
  removed once upstream's own handling landed in the sync.
- `terminal/strata_control/drafting.py`: Swift (UkisAI's fine-tune of the same weights - same hidden size,
  vocabulary and experts layout) joins `EXPERIMENTAL_FAMILIES`: a start that NAMES `dflash2` runs the DFlash2
  drafter, Auto keeps the MTP. `supported_model` grew an `experimental` argument for it - the starts that name
  the drafter pass it, Auto never does. Upstream refuses Swift there (no acceptance numbers, MTP only); the
  fork's acceptance record is [docs/SWIFT-DF2-GB10-2026-11-04.md](SWIFT-DF2-GB10-2026-11-04.md) (gx10, 2026-11-04).
- `terminal/strata_control/app_policy.py`: the policy-vector dump counts the experimental families in its
  `named` column (`supported_model(..., experimental=True, named=True)`), so a Swift start that names
  DFlash2 answers named there too.
- `terminal/data/settings-register.json`: the fork's four NEON kill switches (`STRATA_NO_IQ2S` /
  `STRATA_NO_IQ2XS` / `STRATA_NO_IQ3S` / `STRATA_NO_IQ3XXS`) are registered as `research` entries (owner
  `kernels/cpu`), and `STRATA_NO_IQ4NL` now lists the fork's two read sites; the rest of the file's delta is
  regenerated line numbers following the fork's engine edits.
- `terminal/tools/test_setup_*.py` (11): ten carry one pin - `setup.ARM64 = False` - so they describe an
  x86-64 PC whatever machine runs them (the CUDA repo URL, `cpu_floor`'s gate and the feed-engine path read the
  global from setup.py). The golden test also normalizes the host-derived `vision.threads` out of the recorded
  Unsloth UD-Q4_K_XL golden configs on non-WIN hosts (and the Windows-recorded `.exe` suffixes on Linux);
  `test_setup_sycl` carries no pin - its entire delta is dropping upstream's xe/i915 expert-profile ranking
  test.
- `terminal/tests/terminal/test_drafting*.py` (3): not adaptations - behavior tests of `EXPERIMENTAL_FAMILIES`
  above: naming `dflash2` on a swift model runs the drafter with no note, the auto path keeps the MTP, and
  NVFP4 stays refused.
- `terminal/tools/test_no_llama_download.py`, `terminal/tests/terminal/test_bench_standard.py`: fallout fixes
  for the Removed-from-upstream pass below - both read a deleted file directly (the `backends.yml` workflow,
  the `BENCH.bat` launcher) and failed with `FileNotFoundError` until the dead entries came out.
- `terminal/serve/test_telemetry_intel.py`: the minimal-server CI fix - it asserted the bare `_Nvml` where the
  fork's `gpu_reader` hands out the GB10 wrapper `_Nvidia` (composition, not a subclass). The sibling fix on
  `test_abort_sync.py`'s `sys.path` import is no longer a delta (upstream landed its own guard in 0.2.21).

## App (6 files)

`app/host/server/native-settings.mjs` and `app/host/src/lib/drafting.ts` mirror the terminal's drafting lane:
`DRAFTING_EXPERIMENTAL = ['swift']` plus the `DFLASH2_EXPERIMENTAL_MODEL` name pattern - a start that NAMES
DFlash2 runs the drafter on a Swift fine-tune, Auto keeps the MTP (the `resolveDrafter` restructure in both
mirrors). `app/host/tests/data/policy-vectors.json` follows `app_policy.py`: the Swift rows answer
`named: true`. Three tests pin the mirrors: `drafting.test.mjs` (the choice is pickable on swift, a named
DFlash2 runs, Auto keeps the MTP), and `draft-layer.test.mjs` / `qwen4-family.test.mjs` - the last two also
pin `ds_experts` in `APP_OWNED_FIELDS`: the fork keeps the DeepSeek expert setting app-owned (its UI row is
gone, the key stays).

## Docs (7 files)

`docs/DGX_SPARK_LINUX.md` (the upstream-official Spark path, retested here), `docs/DETAILS.md`,
`docs/TERMINAL.md` (the `--offline` line names `evict_on_pressure`) and
`docs/VRAM_ELASTIC.md` (the load-gate additions), **added** `docs/SWIFT-DF2-GB10-2026-11-04.md` (the DF2
drafter record on GB10), and this page with its bench index (`docs/DGX_SPARK_FORK.md`,
`docs/DGX_SPARK_BENCH_RECORDS.md`).  All seven `docs/lang/` README translations the fork once rewrote now
match upstream byte-for-byte - they follow upstream for free; the Spark story lives in the
English README and this page.

## Removed from upstream (16 files)

GitHub plumbing that does not run (or does not make sense) on a fork: the 4 `ISSUE_TEMPLATE` files,
`pull_request_template.md`, the `backends.yml`, `docs.yml` and `snapshot.yml` workflows,
the seven scripts under `.github/ci/` (upstream's Inkling speed/chat harness, dropped when it arrived in the
v0.2.21 merge), plus `tools/BENCH.bat`. (`intel-runner.yml` was in the deletion set when this page last
read upstream; a later upstream merge restored upstream's copy and the fork now carries it - it is not in
the delta.) Upstream remains the place to report issues. The deletions had fallout the first pass
missed: two tests read the deleted files and broke (fixed as noted under Setup and tests), `setup.py`'s
benchmark prompt offered the removed `BENCH.bat` (it names `./bench.sh` only now), and
`vram_fit.py` carried a `ctx_label` helper nothing had ever called (removed with the rest).

## Root and tools (4 files)

`build.sh` (**added**, the fork's GB10 build entry: the main engine through `setup.build_engine`, plus the
shape engines the signed feed carries no linux-arm64 package for - Inkling-2/Hy4 through
`build_shape_engine`, q4lite through its own standalone CMake), `.gitignore` (`*.bak` and `build-neon/`
local install/build artifacts, the `/engine-feed/` download cache), `README.md` (the fork's intro rewrite
and the DGX Spark section); and
`tools/requant_dense_gguf.py` (**added**, requantizing the dense layers).

The counts above exclude the 59 tracked bench-record folders (A/B and community evidence) this fork adds -
28 under `bench/results/`, 31 under `docs/bench-results/` - indexed in the
[bench records page](DGX_SPARK_BENCH_RECORDS.md) named at the top. The index currently lists 55 of them;
the four 2026-12-12 folders are not yet indexed (its own regeneration is pending).