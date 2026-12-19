#!/usr/bin/env bash
# Run inside the CI container. Mount the output root and repository cache on
# the same filesystem so Bazel can rename prepared repositories atomically.
set -euo pipefail
# The image selects a local binary, so Bazelisk no longer reads .bazelversion.
bazel_info=$(bazelisk --output_user_root=/ci/bazel-root version)
printf '%s\n' "$bazel_info"
if ! grep -Fxq "Build label: $(<.bazelversion)" <<< "$bazel_info"; then
    echo '::error::CI image Bazel version differs from .bazelversion. Rebuild the image.'
    exit 1
fi

args=(
    --repository_cache=/ci/downloads/repository
    --repo_contents_cache=/ci/repos
    --disk_cache=/ci/build
    --nocache_test_results
    --test_output=errors
    --verbose_failures
    --keep_going
)
if [[ $CI_COMPILER == clang ]]; then
    args+=(--config=clang-ci)
    if [[ $CI_MODE == opt ]]; then
        # Exercise AUTO with the benchmark's OpenMP and optimization flags.
        # Clang diagnoses a forced, non-vectorizable loop only at codegen.
        args+=('--per_file_copt=tests/math/sin/main[.]cpp$@-O3,-fopenmp')
    fi
fi
if [[ $CI_HEADERS == single ]]; then
    args+=(--config=single-header)
fi

bazelisk --output_user_root=/ci/bazel-root test //tests/... -c "$CI_MODE" "${args[@]}"

# Run a second, focused pass without replacing the normal IEEE checks.
if [[ $CI_COMPILER == gcc && $CI_MODE == opt && $CI_HEADERS == modular ]]; then
    bazelisk --output_user_root=/ci/bazel-root test "${args[@]}" \
        --config=fastmath --cxxopt=-fopenmp --linkopt=-fopenmp \
        --test_env=OMP_NUM_THREADS=4 \
        //tests/common:main //tests/core/shape_range:main \
        //tests/creation/{arange,eye,linspace}:main \
        //tests/linalg/{cholesky,contracts,inv,solve}:main \
        //tests/math/reduction_contract:main
fi

# Exercise the same floating-point regressions with and without FMA.
# Limit code generation flags to the tests so dependency caches stay shared.
if [[ $CI_MODE == opt && $CI_HEADERS == modular ]] &&
    grep -qw fma /proc/cpuinfo; then
    sources='tests/(creation/(arange|linspace)|linalg/(contracts|solve))/main[.]cpp$'
    for contract in fast off; do
        bazelisk --output_user_root=/ci/bazel-root test -c opt "${args[@]}" \
            "--per_file_copt=${sources}@-O3,-mfma,-ffp-contract=$contract" \
            //tests/creation/{arange,linspace}:main //tests/linalg/{contracts,solve}:main
    done
fi
