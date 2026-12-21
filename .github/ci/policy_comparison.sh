#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# From the repository root, write one JSON object per policy and workload.
set -euo pipefail
include=${1:?Pass the Kokkos mdspan include directory}
shift
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
flags=(-std=c++20 -O2 -march=native -DNDEBUG -fPIC -shared -Wall -Wextra -Werror -Wpedantic)
"${CXX:-g++}" "${flags[@]}" -I. -isystem "$include" \
    .github/ci/policy_comparison.cpp -o "$tmp/policies.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MDTENSOR_BENCHMARK_FLAGS="${flags[*]}"
export MDTENSOR_COMPILER=$("${CXX:-g++}" --version | sed -n '1p')
python3 -B -m unittest discover -s .github/ci -p test_policy_comparison.py
python3 -B .github/ci/policy_comparison.py "$tmp/policies.so" "$@"
