#!/usr/bin/env bash
# Exercise the real benchmark executables once per size. Pass the output
# directory (e.g. bazel-bin/benchmarks), then optional targets such as math/add.
set -euo pipefail
export LC_ALL=C OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=4 OMP_WAIT_POLICY=PASSIVE

root=${1:?Pass the directory containing the built benchmarks}
shift
ci=$(cd "$(dirname "$0")" && pwd)
sources=$ci/../../benchmarks
targets=("$@")
if (( $# == 0 )); then
    shopt -s globstar
    for src in "$sources"/**/main.cpp; do
        path=${src#"$sources"/}
        [[ $path == math/add/raw/gpump/main.cpp ]] && continue  # Disabled example.
        targets+=("${path%/main.cpp}")
    done
fi

# Compare complete names and labels without depending on timing or order.
# Extra rows (including misleading BigO and RMS results) fail the comparison.
expect() {
    local mode=$1 lo=$2 hi=$3 output actual expected
    shift 3
    local -a args=()
    if [[ $1 == --dtype=* ]]; then
        local dtype=${1#*=}
        args+=("$1")
        shift
    fi
    local accuracy=balanced
    if [[ $1 == --accuracy=* ]]; then
        accuracy=${1#*=}
        args+=("$1")
        shift
    fi
    if [[ $1 == --benchmark_filter=* ]]; then
        args+=("$1")
        shift
    fi
    if [[ $mode == default ]]; then
        mode=auto
    else
        args+=("--backend=$mode")
    fi
    if ! output=$("$exe" --strict "${args[@]}" --benchmark_color=false --benchmark_min_time=1x \
            --range_start="$lo" --range_end="$hi" 2>&1); then
        echo "$target failed: $output" >&2
        exit 1
    fi
    if ! grep -Fqx "mdtensor.backend: $mode" <<< "$output" ||
       ! grep -Fqx "mdtensor.accuracy: $accuracy" <<< "$output"; then
        echo "$target lacks metadata for $mode and $accuracy" >&2
        exit 1
    fi
    # Google Benchmark formats small counter values with SI suffixes.
    # A missing counter or a NaN value must not pass as a valid error.
    if [[ $accuracy == all ]] &&
       ! awk '/\/real_time/ && !/ [a-z_]+_error=[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?[munpfazykMGTPEZY]? / { exit 1 }' <<< "$output"; then
        echo "$target has missing or invalid numerical error counters" >&2
        exit 1
    fi
    actual=$(awk '$1 ~ /\/real_time/ {print $1, $NF}' <<< "$output" | sort)
    expected=$(printf '%s\n' "$@" |
        awk -v p="$name/$dtype" '{print p "/" $1 "/real_time", $2}' | sort)
    if [[ $actual != "$expected" ]]; then
        printf '%s (%s, %s..%s)\nExpected:\n%s\nGot:\n%s\n' \
            "$target" "$mode" "$lo" "$hi" "$expected" "$actual" >&2
        exit 1
    fi
}

# Unsupported integer /tiny/ filters used to pass even in automation. Keep
# Google Benchmark's default behavior but require an error with --strict.
check_empty_filter() {
    local output mode
    for mode in true false; do
        local -a args=(--dtype=i32 --backend=auto --range_start=37 --range_end=37
                       --benchmark_filter=/tiny/ --benchmark_min_time=1x
                       --benchmark_list_tests="$mode")
        output=$("$exe" "${args[@]}" 2>&1)
        if [[ $output != *"Failed to match"* ]] ||
           output=$("$exe" --strict "${args[@]}" 2>&1) ||
           [[ $output != *"Failed to match"* ]]; then
            echo "Unexpected empty-filter status (list=$mode): $output" >&2
            exit 1
        fi
    done
}

# A runtime may bind the leader before main. Confirm that two explicit
# singleton places still reach the team after Google Benchmark startup.
check_places() (
    [[ -r /proc/self/status ]] || exit 0
    local first second output
    read -r first second < <(awk '/^Cpus_allowed_list:/ {
        n = split($2, a, ",")
        split(a[1], p, "-")
        if (p[2] > p[1]) print p[1], p[1] + 1
        else if (n > 1) { split(a[2], q, "-"); print p[1], q[1] }
        else print p[1]
    }' /proc/self/status)
    [[ -n $second ]] || exit 0
    unset GOMP_CPU_AFFINITY KMP_AFFINITY KMP_HW_SUBSET
    export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OMP_PROC_BIND=close
    export OMP_PLACES="{$first},{$second}" GOMP_SPINCOUNT=0 KMP_BLOCKTIME=0
    output=$("$exe" --strict --probe-team --range_start=32 --range_end=32 \
        --benchmark_min_time=1x 2>&1)
    if ! grep -Fqx "mdtensor.omp_probe_affinity: $first|$second" <<< "$output" ||
       ! grep -Fqx "mdtensor.gomp_spincount: 0" <<< "$output" ||
       ! grep -Fqx "mdtensor.kmp_blocktime: 0" <<< "$output"; then
        echo "Unexpected worker placement or wait controls: $output" >&2
        exit 1
    fi
)

# Check dispatch around the AUTO threshold with one and four workers.
# Timing and dispersion are reported, never used as performance gates.
check_repetitions() (
    local tmp n directory
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    directory=${MDTENSOR_REPORT_DIR:-"$tmp"}
    mkdir -p "$directory"
    for n in 1 4; do
        if ! OMP_NUM_THREADS=$n OMP_THREAD_LIMIT=$n "$exe" --strict --probe-team \
            --dtype=ps --backend=all --range_start=49151 --range_end=49152 \
            --benchmark_min_time=0.001s --benchmark_repetitions=7 \
            --benchmark_out="$directory/$n.json" --benchmark_out_format=json \
            >"$tmp/$n.log" 2>&1; then
            cat "$tmp/$n.log" >&2
            exit 1
        fi
    done
    # The build container can export the two reports for a Python host.
    if [[ -z ${MDTENSOR_REPORT_DIR:-} ]]; then
        python3 -B "$ci/check_repetitions.py" "$directory"
    fi
)

for target in "${targets[@]}"; do
    exe=$root/$target/main
    name=${target##*/}
    dtype=ps
    case $target in
        math/sum|random/randint) dtype=i32 ;;
        logic/all|logic/any|logic/logical_*) dtype=b ;;
    esac

    empty=("auto/0 kernel=empty")
    kernel=
    suffix=
    case $target in
        creation/arange) kernel=arange ;;
        creation/empty) kernel=allocation ;;
        creation/linspace) kernel=linspace ;;
        linalg/inv) kernel=lu ;;
        linalg/solve)
            regular=() diagonal=() empty=()
            for v in single_rhs multi_rhs dense_control tridiagonal mixed_rhs scaled_columns independent_blocks scaled_center; do
                regular+=("auto/$v/32 kernel=lu")
                diagonal+=("native/$v/1 kernel=diagonal")
                empty+=("auto/$v/0 kernel=empty")
            done
            expect default 6 6 --benchmark_filter=/single_rhs/ "auto/single_rhs/6 kernel=lu"
            expect auto 6 6 --dtype=pd --accuracy=all --benchmark_filter=/single_rhs/ \
                "auto/fast/single_rhs/6 kernel=lu" "auto/balanced/single_rhs/6 kernel=lu" \
                "auto/accurate/single_rhs/6 kernel=lu"
            expect auto 7 7 --accuracy=balanced --benchmark_filter=/dense_control/ \
                "auto/dense_control/7 kernel=lu"
            expect all 32 32 "${regular[@]}"
            expect native 1 1 "${diagonal[@]}"
            # The inverse corners are tiny but still normal in float.
            expect auto 64 64 --benchmark_filter=/tridiagonal/ \
                "auto/tridiagonal/64 kernel=lu"
            expect auto 64 64 --accuracy=accurate --benchmark_filter=/scaled_center/ \
                "auto/scaled_center/64 kernel=lu"
            # Exercise retry-prone inputs rather than depending on timings.
            for v in mixed_rhs scaled_columns independent_blocks scaled_center; do
                expect auto 64 64 --benchmark_filter="/$v/" "auto/$v/64 kernel=lu"
            done
            # Multiplication by three is not a permutation at order three.
            expect auto 3 3 --benchmark_filter=/scaled_center/ \
                "auto/scaled_center/3 kernel=lu"
            for input in pd pl; do
                expect auto 64 64 --dtype="$input" --benchmark_filter=/scaled_center/ \
                    "auto/scaled_center/64 kernel=lu"
            done
            # Mixed-RHS diagonal entries can round just above one in double.
            expect auto 3 3 --dtype=pd --benchmark_filter=/mixed_rhs/ \
                "auto/mixed_rhs/3 kernel=lu"
            # A fixed 16-epsilon check rejected valid double solutions here.
            # Limit the larger orders to the dense control.
            expect auto 127 129 --dtype=pd --benchmark_filter=/dense_control/ \
                "auto/dense_control/127 kernel=lu" "auto/dense_control/128 kernel=lu" \
                "auto/dense_control/129 kernel=lu"
            ;;
        linalg/dot|linalg/matvec|linalg/vecmat|linalg/cholesky)
            kernel=contraction
            if [[ $target == linalg/cholesky ]]; then kernel=cholesky; fi
            for input in ps pd; do
                expect native 7 7 --dtype="$input" --accuracy=all \
                    "native/fast/7 kernel=$kernel" "native/balanced/7 kernel=$kernel" \
                    "native/accurate/7 kernel=$kernel"
                expect auto 17 17 --dtype="$input" --accuracy=accurate \
                    "auto/17 kernel=$kernel"
            done
            ;;
        linalg/lu|linalg/norm)
            label=lu
            tiny=$label
            if [[ $target == linalg/norm ]]; then
                label=pairwise
                tiny=pairwise+protected
            fi
            empty=("auto/0 kernel=empty" "auto/tiny/0 kernel=empty")
            expect all 32 32 "auto/32 kernel=$label" "auto/tiny/32 kernel=$tiny"
            expect native 3 3 --dtype=pd "native/3 kernel=$label" "native/tiny/3 kernel=$tiny"
            ;;
        logic/allclose|logic/array_equal|logic/array_equiv) kernel=short_circuit ;;
        manipulation/expand_dims) kernel=view ;;
        random/*) kernel=prng ;;
        math/add/raw/none) name=add; suffix=raw_none/; kernel=raw_serial ;;
        math/add/raw/cpump) name=add; suffix=raw_cpump/; kernel=raw_openmp ;;
        math/sum|linalg/matmul)
            n=128
            if [[ $target == math/sum ]]; then
                name=sum_rows
                n=512
                expect openmp 257 257 --dtype=ps --accuracy=all \
                    --benchmark_filter='/openmp/[^/]+/257/' \
                    "openmp/fast/257 selected=openmp" \
                    "openmp/balanced/257 selected=openmp" \
                    "openmp/accurate/257 selected=openmp"
            fi
            if [[ $target == linalg/matmul ]]; then
                expect auto 6 6 --dtype=pd --accuracy=all \
                    "auto/fast/6 selected=native" "auto/balanced/6 selected=native" \
                    "auto/accurate/6 selected=native"
                expect openmp 33 33 --dtype=ps --accuracy=all \
                    --benchmark_filter='/openmp/[^/]+/batch_2x4/33/' \
                    "openmp/fast/batch_2x4/33 selected=openmp" \
                    "openmp/balanced/batch_2x4/33 selected=openmp" \
                    "openmp/accurate/batch_2x4/33 selected=openmp"
            fi
            variants=("" "singleton/")
            if grep -Fq batch_2x4 "$sources/$target/main.cpp"; then
                variants+=("batch_2x4/")
            fi
            small=() large=() forced=() empty=()
            for v in "${variants[@]}"; do
                small+=("auto/${v}32 selected=native" "native/${v}32 selected=native"
                        "openmp/${v}32 selected=openmp")
                large+=("auto/$v$n selected=openmp")
                empty+=("auto/${v}0 kernel=empty")
                # Only the 2x4 batch has independent products at size one.
                fallback=native
                if [[ $v == batch_2x4/ ]]; then fallback=openmp; fi
                forced+=("openmp/${v}1 selected=$fallback")
            done
            expect all 32 32 "${small[@]}"
            expect auto "$n" "$n" "${large[@]}"
            if [[ $target == linalg/matmul ]]; then expect openmp 1 1 "${forced[@]}"; fi
            ;;
        creation/*|logic/all|logic/any)
            expect all 32 32 "auto/32 selected=native" "native/32 selected=native" \
                "openmp/32 selected=openmp"
            ;;
        logic/less|logic/equal|logic/isclose)
            # Both input sets exercise the same packed elementwise dispatch.
            # Each binary checks its own output before the timer starts.
            empty=("auto/0 kernel=empty" "auto/tiny/0 kernel=empty")
            expect all 37 37 "auto/37 selected=simd" "native/37 selected=native" \
                "simd/37 selected=simd" "openmp/37 selected=openmp" \
                "auto/tiny/37 selected=simd" "native/tiny/37 selected=native" \
                "simd/tiny/37 selected=simd" "openmp/tiny/37 selected=openmp"
            expect auto 31 32 --dtype=pd "auto/31 selected=native" "auto/32 selected=simd" \
                "auto/tiny/31 selected=native" "auto/tiny/32 selected=simd"
            expect auto 131071 131072 "auto/131071 selected=simd" "auto/131072 selected=openmp" \
                "auto/tiny/131071 selected=simd" "auto/tiny/131072 selected=openmp"
            expect auto 37 37 --dtype=i32 "auto/37 selected=simd"
            ;;
        logic/*|math/*)
            expect all 32 32 "auto/32 selected=simd" "native/32 selected=native" \
                "simd/32 selected=simd" "openmp/32 selected=openmp"
            ;;
        *) echo "Missing expectations for $target" >&2; exit 1 ;;
    esac
    if [[ -n $kernel ]]; then
        empty=("auto/${suffix}0 kernel=empty")
        expect all 32 32 "auto/${suffix}32 kernel=$kernel"
    fi
    expect auto 0 0 "${empty[@]}"

    case $target in
        logic/equal) check_empty_filter ;;
        creation/arange|creation/linspace)
            for n in 1 2 31 33 8192; do
                expect auto "$n" "$n" "auto/$n kernel=$kernel"
            done
            ;;
        linalg/inv)
            expect auto 1 2 "auto/1 kernel=diagonal" "auto/2 kernel=lu"
            expect auto 1 1 --accuracy=all "auto/fast/1 kernel=lu" \
                "auto/balanced/1 kernel=diagonal" "auto/accurate/1 kernel=diagonal"
            expect native 7 7 --accuracy=fast "native/7 kernel=lu"
            ;;
        linalg/norm)
            expect simd 32 32 "simd/32 kernel=pairwise" "simd/tiny/32 kernel=pairwise+protected"
            # FAST uses a short direct sum only with gradual underflow.
            case $("$exe" --strict --range_start=32 --range_end=32 \
                    --accuracy=fast --benchmark_min_time=1x 2>&1) in
                *"mdtensor.protect_subnormals: false"*) short=direct ;;
                *"mdtensor.protect_subnormals: true"*) short=pairwise ;;
                *) echo 'Missing norm subnormal handling mode' >&2; exit 1 ;;
            esac
            expect auto 32 32 --accuracy=fast "auto/32 kernel=$short" \
                "auto/tiny/32 kernel=$short+protected"
            expect auto 65 65 --accuracy=fast "auto/65 kernel=pairwise" \
                "auto/tiny/65 kernel=pairwise+protected"
            expect auto 65 65 --accuracy=all --benchmark_filter='/auto/[^/]+/65/' \
                "auto/fast/65 kernel=pairwise" "auto/balanced/65 kernel=pairwise" \
                "auto/accurate/65 kernel=pairwise"
            ;;
        math/sin)
            expect auto 4095 4096 "auto/4095 selected=simd" "auto/4096 selected=openmp"
            expect auto 4096 4096 --dtype=pd "auto/4096 selected=simd"
            ;;
        math/multiply|math/subtract|math/divide)
            expect auto 49151 49152 "auto/49151 selected=simd" "auto/49152 selected=openmp"
            ;;
        math/sign)
            # Exercise the benchmark's default-sign value check on inputs that
            # can change sign if narrowed to int8 before comparison.
            for input in u8 i32 u32; do
                expect all 37 37 --dtype="$input" "auto/37 selected=simd" \
                    "native/37 selected=native" "simd/37 selected=simd" \
                    "openmp/37 selected=openmp"
            done
            # Exercise bounded sampling with a partial vector at the end.
            expect all 257 257 --dtype=u8 "auto/257 selected=simd" \
                "native/257 selected=native" "simd/257 selected=simd" \
                "openmp/257 selected=openmp"
            ;;
        math/add/raw/none|math/add/raw/cpump)
            # Compare each pointer loop with scalar add outside the timer.
            for input in b i8 i32 i64 u8 u32 u64; do
                expect auto 257 257 --dtype="$input" "auto/${suffix}257 kernel=$kernel"
            done
            ;;
        math/add)
            expect default 37 37 "auto/37 selected=simd"
            expect auto 37 37 --accuracy=accurate "auto/37 selected=simd"
            # A fixed arithmetic kernel cannot advertise a three-way comparison.
            for accuracy in fast all invalid; do
                if error=$("$exe" --accuracy "$accuracy" --benchmark_list_tests 2>&1) ||
                   [[ $error != *"accuracy=$accuracy"* ]]; then
                    echo "Unexpected accuracy selection for $target" >&2
                    exit 1
                fi
            done
            check_places
            check_repetitions
            if [[ -x ${exe%/*}/miss ]]; then
                (
                    unset MDTENSOR_TUNING_PROFILE
                    exe=${exe%/*}/miss
                    name=add_miss
                    for path in plain direct prepared executor; do
                        expect auto 31 32 --benchmark_filter="/$path/" \
                            "auto/$path/31 selected=native" "auto/$path/32 selected=simd"
                    done
                )
            fi
            if [[ -x ${exe%/*}/lazy ]]; then
                (
                    unset MDTENSOR_TUNING_PLAN
                    exe=${exe%/*}/lazy
                    name=add_lazy
                    for path in plain planned; do
                        expect auto 31 32 --benchmark_filter="/$path/" \
                            "auto/$path/31 selected=native" "auto/$path/32 selected=simd"
                    done
                )
            fi
            for input in b i8 i32 i64 u8 u32 u64; do
                expect all 257 257 --dtype="$input" "auto/257 selected=simd" \
                    "native/257 selected=native" "simd/257 selected=simd" \
                    "openmp/257 selected=openmp"
            done
            expect auto 1 100 "auto/1 selected=native" "auto/10 selected=native" \
                "auto/100 selected=simd"
            expect auto 31 32 "auto/31 selected=native" "auto/32 selected=simd"
            expect auto 49151 49152 "auto/49151 selected=simd" "auto/49152 selected=openmp"
            expect native 0 1 "native/0 kernel=empty" "native/1 selected=native"
            ;;
        math/sum|linalg/matmul|linalg/solve|linalg/lu|random/rand)
            if error=$("$exe" --backend=simd --benchmark_list_tests 2>&1) ||
               [[ $error != *backend=simd* ]]; then
                echo "$target must reject an unsupported SIMD request" >&2
                exit 1
            fi
            ;;
    esac
done
echo "Checked backend names and labels for ${#targets[@]} benchmarks"
