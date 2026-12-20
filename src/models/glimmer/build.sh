#!/bin/bash
# Build glimmer_run and libqglimmer.so (SM89 = RTX 4090). Out-of-tree: OUT=<dir> (default build_glimmer
# at the repo root). The tokenizer links the installed llama.cpp (LIBLLAMA=/path/to/libllama.so, default
# /D/home/wannago/work/llama.cpp/build/bin). CUDA 13.1 + g++-13.
set -e
cd "$(dirname "$0")"
ROOT=$(cd ../../.. && pwd)
OUT=${OUT:-$ROOT/build_glimmer}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
CXX=${CXX:-g++-13}
CU=${CU:-/usr/local/cuda-13.1}
NVCC=${NVCC:-$CU/bin/nvcc}
LLAMA_DIR=${LLAMA_DIR:-/D/home/wannago/work/llama.cpp}
LIBLLAMA=${LIBLLAMA:-$LLAMA_DIR/build/bin/libllama.so}
[ -f "$LIBLLAMA" ] || { echo "build.sh: $LIBLLAMA missing"; exit 1; }
NV="$NVCC -O3 -std=c++20 -arch=sm_89 -ccbin $CXX"
$NV -lineinfo -Xcompiler -O3,-fPIC -c engine.cu -o "$OUT/glimmer.o"
$CXX -O3 -std=c++20 -fPIC -c gguf.cpp -o "$OUT/gguf.o"
$CXX -O3 -std=c++20 -fPIC -I$LLAMA_DIR/include -I$LLAMA_DIR/ggml/include -c tokenizer.cpp -o "$OUT/tok.o"
$CXX -O3 -std=c++20 -fPIC -c main.cpp -o "$OUT/main.o"
$NV "$OUT/glimmer.o" "$OUT/gguf.o" "$OUT/tok.o" "$OUT/main.o" -L$CU/lib64 -lcublas -L$(dirname "$LIBLLAMA") -lllama -lpthread \
    -Xlinker -rpath -Xlinker $(dirname "$LIBLLAMA") -o "$OUT/glimmer_run"
echo built $OUT/glimmer_run
$NV -shared "$OUT/glimmer.o" "$OUT/gguf.o" "$OUT/tok.o" -L$CU/lib64 -lcublas -L$(dirname "$LIBLLAMA") -lllama -lpthread -Xlinker -rpath -Xlinker $(dirname "$LIBLLAMA") -o "$OUT/libqglimmer.so"
echo built $OUT/libqglimmer.so