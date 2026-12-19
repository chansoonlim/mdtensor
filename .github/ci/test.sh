#!/usr/bin/env bash
# Run inside the CI container. Mount the output root and repository cache on
# the same filesystem so Bazel can rename prepared repositories atomically.
set -euo pipefail
cat /etc/os-release
g++ --version
bazelisk --output_user_root=/ci/bazel-root version

args=(
    test //tests/...
    -c "$CI_MODE"
    --repository_cache=/ci/downloads/repository
    --repo_contents_cache=/ci/repos
    --disk_cache=/ci/build
    --nocache_test_results
    --profile=/ci/profiles/bazel.json.gz
    --test_output=errors
    --verbose_failures
    --keep_going
)
if [[ $CI_COMPILER == clang ]]; then
    if [[ $LLVM_SOURCE == image || $LLVM_SOURCE == slim ]]; then
        /opt/llvm/bin/clang++ --version
        args+=(--config=clang-ci)
    else
        args+=(--config=clang)
    fi
fi
if [[ $CI_HEADERS == single ]]; then
    args+=(--config=single-header)
fi

bazelisk --output_user_root=/ci/bazel-root "${args[@]}"
