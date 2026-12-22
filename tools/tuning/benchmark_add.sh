#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run after building //benchmarks/math/add:{main,static,miss,lazy} in optimized mode.
set -euo pipefail

mode=${1-smoke}
bin=${MDTENSOR_ADD_BIN:-bazel-bin/benchmarks/math/add}
if [[ $mode != smoke && $mode != full ]] ||
    { (( $# > 1 )) && [[ $# != 3 || ${2-} != --resume || -z ${3-} ]]; }; then
    echo 'Usage: bash tools/tuning/benchmark_add.sh [smoke|full] [--resume RUN_DIR]' >&2
    exit 2
fi
resume_dynamic=()
resume_static=()
resume_bursts=()
if (( $# == 3 )); then
    out=$3
    if [[ ! -f "$out/dynamic/checkpoint.json" ]]; then
        echo 'Resume requires a run directory containing dynamic/checkpoint.json' >&2
        exit 2
    fi
    resume_dynamic=(--resume)
    if [[ -f "$out/static/checkpoint.json" ]]; then
        resume_static=(--resume)
    fi
    if [[ -f "$out/bursts/checkpoint.json" ]]; then
        resume_bursts=(--resume)
    fi
fi
for target in main static miss lazy; do
    if [[ ! -x "$bin/$target" ]]; then
        echo 'Build first with bazelisk build -c opt //benchmarks/math/add:{main,static,miss,lazy}' >&2
        exit 2
    fi
done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OMP_THREAD_LIMIT=${OMP_THREAD_LIMIT:-$OMP_NUM_THREADS}
export OMP_DYNAMIC=FALSE
if [[ -z ${MDTENSOR_BENCHMARK_FLAGS:-} ]]; then
    rev=$(git rev-parse HEAD)
    export MDTENSOR_BENCHMARK_FLAGS="rev=$rev add-v6 -std=c++20 -O3 -DNDEBUG -funroll-loops -march=native -fopenmp"
fi

if [[ $mode == full ]]; then
    sizes=(1 2 3 4 5 6 7 8 9 12 15 16 17 20 24 25 28 30 31 32 33 36 48 49 64
           96 128 192 256 384 512 768 1024 1536 2048 3072 4096 6144 8192
           12288 16384 24576 32768 49151 49152 49153 65535 65536 65537
           98304 131071 131072 131073
           196608 262144 524288 1048576 2097152 4194304 8388608)
    fixed=(3 6 7 16 24 28 31 32 36 49 64)
    budget=8
    seconds=0.05
    burst_grid=()
else
    sizes=(7 24 28 31 32 33 6144 8192 12288 131071 131072 131073)
    fixed=(7 31 32)
    budget=2
    seconds=0.002
    burst_grid=(--calls 1 4 --gaps-us 0 1000 --sizes 12288 131072)
    echo 'Short integration run. Use full for deployment measurements.'
fi
if (( $# < 3 )); then
    out=${MDTENSOR_TUNING_OUTPUT:-}
    if [[ -z $out ]]; then
        out=$(mktemp -d "${TMPDIR:-/tmp}/mdtensor-add-$mode.XXXXXXXX")
    else
        mkdir -p -- "$out"
        # Let tune_add validate any interrupted pre-checkpoint dynamic stage.
        if [[ -n $(find "$out" -mindepth 1 -maxdepth 1 ! -name dynamic -print -quit) ]]; then
            echo 'Choose an empty MDTENSOR_TUNING_OUTPUT or use --resume' >&2
            exit 2
        fi
    fi
fi
out=$(cd -- "$out" && pwd -P)
# Keep a second wrapper from replaying dynamic while static or tar is active.
exec 9<"$out"
if ! flock -n 9; then
    echo "Cannot lock run directory $out" >&2
    exit 2
fi
printf 'Output directory: %s\n' "$out"
printf 'Resume (same environment): bash tools/tuning/benchmark_add.sh %q --resume %q\n' "$mode" "$out"
printf 'Build identity: %s\n' "$MDTENSOR_BENCHMARK_FLAGS"

objective=${MDTENSOR_TUNING_OBJECTIVE:-steady}
idle_us=${MDTENSOR_TUNING_IDLE_US:-1000}
interval=${MDTENSOR_TUNING_PROGRESS_INTERVAL:-10}
tune=(python3 -B tools/tuning/tune_add.py --progress-interval "$interval")
"${tune[@]}" "$bin/main" --output "$out/dynamic" --min-time "$seconds" \
    "${resume_dynamic[@]}" --objective "$objective" --idle-us "$idle_us" \
    --probe-budget "$budget" --sizes "${sizes[@]}"
"${tune[@]}" "$bin/static" --output "$out/static" --min-time "$seconds" \
    "${resume_static[@]}" --static --sizes "${fixed[@]}"

# Only a sustained profile may be bound to the steady key.
if [[ $objective == steady ]]; then
    burst_grid+=(--steady "$out/dynamic")
fi
python3 -B tools/tuning/tune_bursts.py "$bin/main" --output "$out/bursts" \
    --progress-interval "$interval" "${resume_bursts[@]}" "${burst_grid[@]}"

python3 -B tools/tuning/export_plan.py "$out"
options=()
if [[ $mode == smoke ]]; then options+=(--smoke); fi
python3 -B tools/tuning/benchmark_executor.py "$bin/miss" --profile-dir "$out/dynamic" \
    --output "$out/executor" "${options[@]}"
echo 'Measuring the two-node lazy add plan against two preallocated adds'
MDTENSOR_TUNING_PLAN="$out/bursts/plan.bin" "$bin/lazy" --strict --probe-team \
    --dtype=ps --backend=auto --benchmark_min_time="${seconds}s" \
    --benchmark_repetitions=7 --benchmark_enable_random_interleaving=true \
    --benchmark_out_format=json --benchmark_out="$out/lazy.json" > "$out/lazy.log"

archive=$(mktemp "$out/.results.XXXXXXXX")
trap 'rm -f -- "$archive"' EXIT
tar -czf "$archive" -C "$out" \
    {dynamic,static}/{manifest.json,profile.json,validation.csv,final.csv,states.csv,progress.json,samples.jsonl,profile.bin,machine_profile.hpp} \
    bursts/{manifest.json,profile.json,costs.csv,progress.json,samples.jsonl,schedule.bin,plan.bin} \
    executor/{summary.json,raw.json} lazy.json
mv -f -- "$archive" "$out/results.tar.gz"
trap - EXIT
printf 'Results: %s/results.tar.gz\n' "$out"
