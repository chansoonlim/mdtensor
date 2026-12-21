#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run after building //benchmarks/math/add:{main,static} in optimized mode.
set -euo pipefail

mode=${1:-smoke}
bin=${MDTENSOR_ADD_BIN:-bazel-bin/benchmarks/math/add}
if (( $# > 1 )) || [[ $mode != smoke && $mode != full ]]; then
    echo 'Usage: bash tools/tuning/benchmark_add.sh [smoke|full]' >&2
    exit 2
fi
for target in main static; do
    if [[ ! -x "$bin/$target" ]]; then
        echo 'Build first with bazelisk build -c opt //benchmarks/math/add:{main,static}' >&2
        exit 2
    fi
done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OMP_THREAD_LIMIT=${OMP_THREAD_LIMIT:-$OMP_NUM_THREADS}
export OMP_DYNAMIC=FALSE
if [[ -z ${MDTENSOR_BENCHMARK_FLAGS:-} ]]; then
    rev=$(git rev-parse HEAD)
    export MDTENSOR_BENCHMARK_FLAGS="rev=$rev add-v2 -std=c++20 -O3 -DNDEBUG -funroll-loops -march=native -fopenmp"
fi

if [[ $mode == full ]]; then
    sizes=(1 2 3 4 5 6 7 8 9 12 15 16 17 20 24 25 28 30 31 32 33 36 48 49 64
           96 128 192 256 384 512 768 1024 1536 2048 3072 4096 6144 8192
           12288 16384 24576 32768 49152 65536 98304 131071 131072 131073
           196608 262144 524288 1048576 2097152 4194304 8388608)
    fixed=(3 6 7 16 24 28 31 32 36 49 64)
    budget=8
    seconds=0.05
else
    sizes=(7 24 28 31 32 33 6144 8192 12288 131071 131072 131073)
    fixed=(7 31 32)
    budget=2
    seconds=0.002
    echo 'Short integration run. Use full for deployment measurements.'
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/mdtensor-add-$mode.XXXXXXXX")
printf 'Output directory: %s\n' "$out"
printf 'Build identity: %s\n' "$MDTENSOR_BENCHMARK_FLAGS"
tune=(python3 -B tools/tuning/tune_add.py)
"${tune[@]}" "$bin/main" --output "$out/dynamic" --min-time "$seconds" \
    --probe-budget "$budget" --sizes "${sizes[@]}"
"${tune[@]}" "$bin/static" --output "$out/static" --min-time "$seconds" \
    --static --sizes "${fixed[@]}"

tar -czf "$out/results.tar.gz" -C "$out" \
    {dynamic,static}/{manifest.json,profile.json,validation.csv,final.csv,samples.jsonl,profile.bin,machine_profile.hpp}
printf 'Results: %s/results.tar.gz\n' "$out"
