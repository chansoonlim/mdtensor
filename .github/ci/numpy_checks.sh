#!/usr/bin/env bash
# Run from the repository root. Keep NumPy out of the library and Bazel graph.
set -euo pipefail
include=${1:?Pass the Kokkos mdspan include directory}
shift
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for mode in standard relaxed; do
    flags=(-std=c++20 -O3 -march=native -fopenmp -shared -fPIC)
    if [[ $mode == relaxed ]]; then
        flags+=(-ffast-math -fno-finite-math-only)
    fi
    echo "Testing $(uname -m) with ${flags[*]}"
    "${CXX:-g++}" "${flags[@]}" -I. -isystem "$include" \
        .github/ci/numpy_checks.cpp -o "$tmp/kernels.so"
    OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 \
        python3 .github/ci/numpy_checks.py "$tmp/kernels.so" "$@"
done
