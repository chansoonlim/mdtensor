#!/usr/bin/env bash
# Run from the repository root. Optional arguments select the sample count and seed.
set -euo pipefail
inc=${1:?Pass the Kokkos mdspan include directory}
d=tests/stability
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cxx=("${CXX:-g++}" -std=c++20 -Wall -Wextra -Werror -Wpedantic -fno-lto)
count=${2:-512}
seed=${3:-317}
builds=(regular relaxed)
# Only the isolated kernel changes ABI. No long double crosses the boundary.
if [[ $(uname -m) == x86_64 ]] && "${cxx[@]}" -mlong-double-64 \
    -x c++ -fsyntax-only - <<< 'static_assert(__LDBL_MAX_EXP__ == 1024);' 2>/dev/null; then
    builds+=(narrow narrow-relaxed)
fi
"${cxx[@]}" -O2 -fno-fast-math -ffp-contract=off -c "$d/check.cpp" -o "$tmp/check.o"
status=0
for build in "${builds[@]}"; do
    flags=(-O2)
    if [[ $build == *relaxed ]]; then
        flags=(-O3 -march=native -ffast-math -fno-finite-math-only -fopenmp)
    fi
    if [[ $build == narrow* ]]; then flags+=(-mlong-double-64); fi
    "${cxx[@]}" "${flags[@]}" -I. -isystem "$inc" -c "$d/kernel.cpp" -o "$tmp/kernel.o"
    "${cxx[@]}" -fopenmp -fno-fast-math "$tmp/check.o" "$tmp/kernel.o" -o "$tmp/check"
    echo "Checking $build (count=$count seed=$seed)"
    "$tmp/check" "$count" "$seed" || status=1
done
exit "$status"
