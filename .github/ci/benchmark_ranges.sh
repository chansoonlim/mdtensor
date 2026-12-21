#!/usr/bin/env bash
# Check the actual arguments registered by Google Benchmark without timing them.
set -euo pipefail
matmul=$1
sum=$2

list_cases() {
    local exe=$1
    shift
    "$exe" --strict --backend=openmp --benchmark_list_tests "$@"
}

expect_range_error() {
    local message
    if message=$(list_cases "$@" 2>&1); then
        echo "Invalid benchmark range was accepted: $*" >&2
        exit 1
    fi
    grep -Fq 'Benchmark option error: --range_' <<< "$message" || {
        echo "$message" >&2
        exit 1
    }
}

# Check the final range, including any endpoint left at its default.
expect_range_error "$matmul" --range_start=31
expect_range_error "$sum" --range_end 64
expect_range_error "$sum" --range_step=1
expect_range_error "$matmul" --range_step=0
expect_range_error "$matmul" --range_step=2147483648
expect_range_error "$matmul" --range_step=1 --range_end=2147483648
expect_range_error "$sum" --range_end=9223372036854775808

# Explicit ranges replace all additional sizes. Accept both CLI spellings.
cases=$(list_cases "$matmul" --range_start 17)
[[ $(grep '^matmul/ps/openmp/[0-9]' <<< "$cases") == \
    $'matmul/ps/openmp/17/real_time\nmatmul/ps/openmp/19/real_time' ]]
cases=$(list_cases "$sum" --range_end=128)
[[ $(grep '^sum_rows/i32/openmp/[0-9]' <<< "$cases") == \
    'sum_rows/i32/openmp/128/real_time' ]]

# Registration at the signed limit must terminate without wrapping.
cases=$(list_cases "$matmul" --range_start=9223372036854775805 \
    --range_end=9223372036854775807)
grep -Fq 'matmul/ps/openmp/9223372036854775807/' <<< "$cases"

cases=$(list_cases "$matmul" --dtype=ps)
for n in 31 32 33 101 102 128; do
    grep -Fq "matmul/ps/openmp/$n/" <<< "$cases"
done
grep -Fq 'matmul/ps/openmp/singleton/128/' <<< "$cases"
grep -Fq 'matmul/ps/openmp/batch_2x4/128/' <<< "$cases"
# Each supported floating-point policy must see the same requested sizes.
cases=$(list_cases "$matmul" --accuracy all --dtype=pd --range_start 6 --range_end 8)
for accuracy in fast balanced accurate; do
    for n in 6 8; do
        grep -Fxq "matmul/pd/openmp/$accuracy/$n/real_time" <<< "$cases"
    done
done
[[ $(wc -l <<< "$cases") == 6 ]]
cases=$(list_cases "$sum" --dtype=i32)
grep -Fq 'sum_rows/i32/openmp/1024/' <<< "$cases"
grep -Fq 'sum_rows/i32/openmp/singleton/1024/' <<< "$cases"
grep -Fq 'sum_rows/i32/openmp/batch_2x4/1024/' <<< "$cases"
