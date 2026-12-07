#!/bin/bash
# Build llama.cpp with the HIP (ROCm) backend for LUMI-G MI250X (gfx90a).
# Runs on a login node (~10 min); installs into $LLM_ENV/llama.cpp.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"

# v1.1.1 (2026-12-04) includes Inkling 2 (#32217), NVFP4 per-expert scales
# (#32657), CUDA+HIP Flash Attention with indexed bias (#33063), CDNA bf16
# MFMA fix (#33086), and Inkling 2 DSpark speculative decoding (#32218).
LLAMA_REF=${LLAMA_REF:-v1.1.1}
PREFIX="$LLM_ENV/llama.cpp"

if [ -x "$PREFIX/bin/llama-server" ] && [ "$(cat "$PREFIX/REF" 2>/dev/null)" = "$LLAMA_REF" ]; then
    echo "llama.cpp $LLAMA_REF already installed at $PREFIX; skipping."
    echo "(delete $PREFIX to force a rebuild)"
    exit 0
fi

llm_load_modules
mkdir -p "$LLM_BUILD"
cd "$LLM_BUILD"
rm -rf llama.cpp
git clone --branch "$LLAMA_REF" --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# - CMAKE_INSTALL_RPATH='$ORIGIN/../lib64': binaries find libllama*.so without
#   LD_LIBRARY_PATH (CMake strips build-tree RPATHs on install).
# - GPU_TARGETS=gfx90a + GGML_HIP_ROCWMMA_FATTN=ON: targets MI250X directly
#   and enables CDNA2 matrix-core Flash Attention (~10% faster agent prefill).
# - GGML_NATIVE=OFF: login nodes and LUMI-G compute nodes use different EPYC
#   CPUs, so native host ISA tuning on the login node can SIGILL on compute.
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib64' \
    -DGGML_HIP=ON \
    -DGGML_HIP_ROCWMMA_FATTN=ON \
    -DGPU_TARGETS=gfx90a \
    -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    ${LLAMA_CMAKE_EXTRA_ARGS:-}

cmake --build build -j "${NCPU:-16}"
rm -rf "$PREFIX"
cmake --install build
echo "$LLAMA_REF" > "$PREFIX/REF"
"$PREFIX/bin/llama-server" --version
