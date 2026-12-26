#!/bin/sh
set -e
cd "$(dirname "$0")"

# 0.2.16 layout: setup.py and the installed engine live in terminal/ (the repo's engine/ is the engine's sources)
export PATH=/usr/local/cuda/bin:"$(dirname "$0")"/terminal/.venv/bin:$PATH
rm -f terminal/engine/strata terminal/engine/strata-vision
rm -rf terminal/build terminal/build-vision
(cd terminal && .venv/bin/python -c "import setup; setup.build_engine(setup.gpu_info(), 'gpu', True, setup.get_llama_cpp(), toolkit=13)")

# stdbuf log wrapper (rebuilt here because build_engine replaces the engine/ dir)
# The engine's stdout is piped to serve/server.py; libc buffering loses abort
# messages. server.py prepends --serve to the config args, so the config "exe"
# must point at this wrapper, not at /usr/bin/stdbuf directly.
cat > terminal/engine/strata-stdbuf <<'EOF'
#!/bin/bash
exec stdbuf -o0 -e0 "$(dirname "$0")/strata" "$@"
EOF
chmod +x terminal/engine/strata-stdbuf
echo "wrote terminal/engine/strata-stdbuf"

# Shape engines (strata_control/shape_engine.py): Inkling-2-Mini (and Hy4) run on their own
# executables, NOT the main strata. The run configs' exe points at
# terminal/engine-inkling2/strata-inkling; the signed feed has no linux-arm64 shape package,
# so GB10 must compile them here (setup.py build_shape_engine -> CMake target strata-<shape>
# from engine/, installs to terminal/engine-<shape>/ + BUILD.json). Incremental by design:
# the cmake cache in engine/build-<shape> survives; do NOT wipe it here.
#
# q4lite (Qwen4-35B-A3B, the .strata tiers) is NOT a target of the main build and
# build_shape_engine does not know the shape: engine/src/q4lite is its own standalone CMake
# project (geometry defaults to q4_lite, the version rides in from engine/CMakeLists.txt's
# project(strata VERSION ...)). It compiles clean on GB10 (no ARM64 lane needed as of 0.1.77):
#   cmake -S engine/src/q4lite -B engine/build-q4lite -DQ4LITE_CUDA_ARCH=<card arch>
# The exe installs to terminal/engine/strata-q4-lite next to the main engine (the run configs'
# exe carries that absolute path, so no component/feed pin is involved). rm -f before cp:
# unlinking a running exe is legal and beats "Text file busy" on a live serve.
#
# q4gguf (Qwen4-35B-A3B, the GGUF builds: Unsloth UD-* / ISTA GSQ-RCO-* / SC117, the
# --pack/--native/--ple-gguf lane of docs/QWEN4_35B.md) is the SAME engine sources as the main
# build but compiled for the OTHER geometry: -DSTRATA_GEOMETRY=q4_lite. The main
# terminal/engine/strata is a flash_next build (its CMakeCache says so) and the q4_lite expert
# shapes fail its guard at start ("native experts: expert geometry is not whole blocks":
# strata::core::kCompiledGeometry is Flash-Next's, so 2048/256 miss the block division);
# strata-q4-lite above is the .strata tier's standalone host and does not know --pack
# ("unknown option"). So a Qwen4 GGUF run config needs THIS program:
#   cmake -S engine -B engine/build-q4gguf -DSTRATA_GEOMETRY=q4_lite ... (below), target strata
# The exe installs to terminal/engine/strata-q4-gguf (NOT over terminal/engine/strata, which
# stays the flash_next engine of the Flash-Next lane). A run config of the lane carries that
# absolute path in "exe" plus arch "qwen4exp_q4_lite"; see terminal/strata-sc117-*.json.
# Incremental by design: the cmake cache in engine/build-q4gguf survives; do NOT wipe it here.
#
# Default shapes: inkling2 q4lite q4gguf nemochonk-gguf nemochonk-ncx glimmer. Pick per run:  ./build.sh q4gguf | ./build.sh inkling2 hy4
for shape in ${*:-inkling2 q4lite q4gguf nemochonk-gguf nemochonk-ncx glimmer}; do
  case "$shape" in
    q4lite|q4_lite)
      ARCH=$(cd terminal && .venv/bin/python -c "import setup; g=setup.gpu_info(); print(';'.join(str(a) for a in g.get('archs', [g['arch']])))")
      cmake -S engine/src/q4lite -B engine/build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release "-DQ4LITE_CUDA_ARCH=$ARCH"
      cmake --build engine/build-q4lite --target strata-q4-lite
      rm -f terminal/engine/strata-q4-lite
      cp -p engine/build-q4lite/strata-q4-lite terminal/engine/strata-q4-lite
      terminal/engine/strata-q4-lite --version
      ;;
    q4gguf|q4-gguf|q4_gguf)
      ARCH=$(cd terminal && .venv/bin/python -c "import setup; g=setup.gpu_info(); print(';'.join(str(a) for a in g.get('archs', [g['arch']])))")
      cmake -S engine -B engine/build-q4gguf -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
        "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" -DSTRATA_GEOMETRY=q4_lite
      cmake --build engine/build-q4gguf --target strata
      rm -f terminal/engine/strata-q4-gguf
      cp -p engine/build-q4gguf/strata terminal/engine/strata-q4-gguf
      ls -l terminal/engine/strata-q4-gguf
      echo "q4-gguf built for arch $ARCH at geometry q4_lite (Qwen4 GGUF lane run configs point their exe here)"
      ;;
    nemochonk-gguf|nemochonk_gguf)
      # PR #10138 engine (engine/src/nemochonk/nc_main.cpp, community GGUF/safetensors).
      # build_shape_engine does NOT know this shape (hy4/inkling2/ling32 only), so cmake
      # directly. sm_121 (GB10) accepted even though the CMakeLists header says sm_120.
      # -j 8: GB10 UMA is shared; parallel compile competes with resident models.
      # Incremental by design: the cmake cache in engine/build-nemochonk-gguf survives.
      # Named strata-nemochonk-gguf so it is not confused with the ncx component binary.
      ARCH=$(cd terminal && .venv/bin/python -c "import setup; g=setup.gpu_info(); print(g.get('archs', [g['arch']])[0])")
      cmake -S engine/src/nemochonk -B engine/build-nemochonk-gguf -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=$ARCH"
      cmake --build engine/build-nemochonk-gguf --target strata-nemochonk -j 8
      rm -f terminal/engine/strata-nemochonk-gguf
      cp -p engine/build-nemochonk-gguf/strata-nemochonk terminal/engine/strata-nemochonk-gguf
      terminal/engine/strata-nemochonk-gguf --version
      ;;
    nemochonk-ncx|ncx)
      # ncx unified runtime (engine/src/nemochonk/ncx/, CMake target `ncx`): the .strata v3.1 pack
      # runtime that loads the official NemoChonk GSQ-RCO GGUF (IQ2_XXS etc.) and takes --dmtp5/--vision
      # (the PR #10138 strata-nemochonk-gguf lane above does NOT). It is the program the signed-feed
      # component `strata-nemochonk` ships (0.1.94: BUILD.json archs 121a, cmake_dialect pr, toolkit
      # cuda13); build it locally so a run config can point "exe" at terminal/engine/strata-nemochonk
      # instead of the component store. GB10 needs 121a (family-specific "a" target, as
      # engine/spark/build_engine.sh SHAPE=nemochonk and tools/packaging/nemochonk/build.py
      # CUDA_ARCHS["spark"]), while gpu_info() reports '121', so append 'a' (same as the glimmer lane).
      # -j 8: GB10 UMA is shared; parallel compile competes with resident models.
      # Incremental by design: the cmake cache in engine/build-nemochonk-ncx survives.
      ARCH=$(cd terminal && .venv/bin/python -c "import setup; g=setup.gpu_info(); print(g.get('archs', [g['arch']])[0])")
      if [ "$ARCH" = "121" ]; then ARCH=121a; fi
      cmake -S engine/src/nemochonk -B engine/build-nemochonk-ncx -G Ninja \
        -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=$ARCH"
      cmake --build engine/build-nemochonk-ncx --target ncx -j 8
      rm -f terminal/engine/strata-nemochonk
      cp -p engine/build-nemochonk-ncx/ncx terminal/engine/strata-nemochonk
      terminal/engine/strata-nemochonk --version
      ;;
    glimmer)
      # strata-glimmer: Meta Muse-Glimmer 1.5 30B engine (engine/src/glimmer, CUDA + AVX2/AVX-512).
      # build_shape_engine does NOT know this shape (hy4/inkling2/ling32 only), so cmake
      # directly (same as nemochonk-gguf). The official GB10 package is CUDA 13 with arch
      # 121a (tools/packaging/glimmer/build.py: CUDA_ARCHS["spark"]), while gpu_info()
      # reports '121', so append 'a' to match. The prebuilt component
      # (strata-glimmer-0.1.90-linux-aarch64-cuda-cuda13) comes from the signed feed;
      # this local build is the source-parity lane for GB10.
      # -j 8: GB10 UMA is shared; parallel compile competes with resident models.
      # Incremental by design: the cmake cache in engine/build-glimmer survives.
      ARCH=$(cd terminal && .venv/bin/python -c "import setup; g=setup.gpu_info(); print(g.get('archs', [g['arch']])[0])")
      if [ "$ARCH" = "121" ]; then ARCH=121a; fi
      cmake -S engine/src/glimmer -B engine/build-glimmer -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=OFF "-DCMAKE_CUDA_ARCHITECTURES=$ARCH"
      cmake --build engine/build-glimmer --target strata-glimmer -j 8
      rm -f terminal/engine/strata-glimmer
      cp -p engine/build-glimmer/strata-glimmer terminal/engine/strata-glimmer
      terminal/engine/strata-glimmer --version
      ;;
    *)
      (cd terminal && .venv/bin/python -c "import setup; setup.build_shape_engine('$shape', setup.gpu_info(), False, 13, True)")
      ;;
  esac
done
