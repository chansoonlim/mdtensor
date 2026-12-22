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

cache_args=(
    --repository_cache=/ci/downloads/repository
    --repo_contents_cache=/ci/repos
    --disk_cache=/ci/build
)
args=(
    "${cache_args[@]}"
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

# Run all numerical configurations even if one fails. Keep build and
# report errors fatal and propagate failed test invocations at the end.
test_status=0
check_tests() {
    bazelisk --output_user_root=/ci/bazel-root test "$@" || test_status=1
}

# Keep the arithmetic probes isolated from third-party code and enable
# float-cast checks explicitly (GCC's undefined group does not include them).
casts=(
    //tests/core/{alias,elementwise}:main //tests/linalg/dot:main //tests/contracts:access
    //tests/math/reduction_contract:main
    //tests/creation/{arange,copy,full,full_like,linspace}:main
    //tests/linalg/contracts:inputs //tests/linalg/alias:main
    //tests/manipulation/{copyto,concatenate}:main //tests/util/fill:main
)
if [[ $CI_COMPILER == gcc && $CI_MODE == opt && $CI_HEADERS == modular ]]; then
    check_tests "${args[@]}" -c opt \
        '--per_file_copt=tests/.*[.]cpp$@-fsanitize=float-cast-overflow,-fsanitize=signed-integer-overflow,-fno-sanitize-recover=all' \
        --linkopt=-fsanitize=float-cast-overflow --linkopt=-fsanitize=signed-integer-overflow \
        "${casts[@]}" //tests/core/shape_range:main
fi

# Compare the same numerical cases with and without relaxed arithmetic.
# The tests switch DAZ and FTZ independently where supported.
numeric=(
    //tests/contracts:{main,policy,access,tuning,profile,static_tuning,add_schedule,lazy_add,expression_ir,expression_kernels,optimized_add,mixed_expression} //tests/stability:{main,policy}
    //tests/core/shape_range:main //tests/core/base/submdspan:main
    //tests/creation/{arange,eye,linspace}:main //tests/random/{rand,uniform}:main
    //tests/linalg/{alias,cholesky,contracts,inv,solve,lu,norm}:main
    //tests/linalg/contracts:{inputs,policy} //tests/math/{sin,nan_extrema}:main
    //tests/linalg/solve:retries //tests/util/to_string:main
    //tests/math/{atan2,denormal,divide,reduction_contract,sign}:main
)
parallel=(
    --cxxopt=-fopenmp --linkopt=-fopenmp
    --test_env=OMP_NUM_THREADS=4 --test_env=OMP_DYNAMIC=FALSE
)

# Keep these flags in sync with mdtensor_benchmark in macro.bzl.
export MDTENSOR_BENCHMARK_FLAGS='-c opt -std=c++20 -O3 -funroll-loops -march=native -fopenmp'

# Limit code generation flags to these tests so dependency caches stay shared.
# On GCC, contraction can differ between contiguous and strided triangles.
test_fma() {
    if ! grep -qw fma /proc/cpuinfo; then
        return 0
    fi
    local sources=$1 contract
    shift
    for contract in fast off; do
        echo "Testing $CI_COMPILER with -ffp-contract=$contract"
        check_tests -c opt "${args[@]}" \
            "--per_file_copt=${sources}@-O3,-mfma,-ffp-contract=$contract" "$@"
    done
}

# Run with and without contraction in both optimized toolchains. Include
# the policy tests as well as the operation-level tests.
test_numerical_fma() {
    test_fma 'tests/((creation/(arange|linspace)|linalg/(cholesky|contracts|solve|lu|norm)|math/(denormal|sum))/main|(stability|linalg/contracts)/policy|contracts/mixed_expression)[.]cpp$' \
        //tests/creation/{arange,linspace}:main //tests/math/{denormal,sum}:main \
        //tests/linalg/{cholesky,contracts,solve,lu,norm}:main \
        //tests/stability:policy //tests/linalg/contracts:policy //tests/contracts:mixed_expression
}

# Keep clock readings diagnostic. The executables check numerical results,
# success flags, sample counts and their separate instrumentation paths.
test_robotics() {
    # Do not reuse native binaries built on a different runner CPU.
    bazelisk --output_user_root=/ci/bazel-root build -c opt "${cache_args[@]}" \
        --disk_cache= //benchmarks/robotics:{latency,allocations}
    local report=${MDTENSOR_REPORT_DIR:-/ci/benchmark-reports}
    mkdir -p "$report"
    OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE bazel-bin/benchmarks/robotics/latency 32 \
        > "$report/latency.csv"
    OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE bazel-bin/benchmarks/robotics/allocations \
        > "$report/allocations.csv"
}

# The broadcast division regression requires target-specific vectorization.
# Avoid reusing native test binaries compiled on a different runner CPU.
if [[ $CI_COMPILER == gcc && $CI_MODE == opt && $CI_HEADERS == modular ]]; then
    check_tests "${args[@]}" \
        --config=fastmath "${parallel[@]}" --disk_cache= \
        '--per_file_copt=tests/math/divide/main[.]cpp$@-O3,-march=native' \
        //tests/math/divide:main
fi

if [[ $CI_MODE == opt && $CI_HEADERS == modular ]]; then
    check_tests "${args[@]}" -c opt //benchmarks/common:contraction_test
fi

# On stabilization pushes, use the same toolchain and cache keys as main.
# Static assertions compile at the normal GCC constexpr limit.
if [[ ${CI_SUITE:-full} == stabilize ]]; then
    if [[ $CI_COMPILER == clang ]]; then
        # Keep GNU linker wrappers and the OpenMP runtime probes on GCC.
        check_tests "${args[@]}" -c opt \
            //tests/contracts:{main,policy,access,tuning,profile,static_tuning,add_schedule,lazy_add,expression_ir,expression_kernels,optimized_add,mixed_expression} //tests/core/shape_range:main \
            //tests/core/{elementwise,batch_while_alias}:main //tests/math/sum:main \
            //tests/creation/eye:main //tests/random/rand:main //tests/util/to_string:main \
            //tests/linalg/{norm,cholesky}:main //tests/linalg/contracts:policy \
            //tests/stability:policy //tests/logic/{array_equal,array_equiv}:main
        test_numerical_fma
        exit "$test_status"
    fi
    check_tests "${args[@]}" -c opt \
        "${numeric[@]}" //tests/core/{elementwise,masked_alias,batch_while_alias}:main \
        //tests/logic/{array_equiv,array_equal,isclose,allclose}:main \
        //tests/random/randint:main //tests/math/sum:main \
        --test_env=OMP_NUM_THREADS=4 --test_env=OMP_DYNAMIC=FALSE \
        //tests/math/reduction_contract:regions //tests/logic/boolean_reduction:regions \
        //tests/core/alias:allocations
    check_tests "${args[@]}" \
        --config=fastmath "${parallel[@]}" "${numeric[@]}" \
        //tests/core/{elementwise,masked_alias,batch_while_alias}:main //tests/math/sum:main
    # Run the exception paths with ordinary FP semantics and an actual
    # OpenMP team too. Each test executable has its own Bazel process.
    check_tests "${args[@]}" -c opt \
        "${parallel[@]}" //tests/contracts:{main,access,tuning,profile,static_tuning,add_schedule,lazy_add,expression_ir,expression_kernels,optimized_add,mixed_expression} //tests/creation/linspace:main \
        //tests/math/{bool_count,denormal,reduction_contract}:main
    test_numerical_fma
    test_robotics
    paths=(creation/arange creation/linspace math/add math/add/raw/none math/add/raw/cpump logic/less logic/equal logic/isclose
           linalg/solve linalg/lu linalg/norm linalg/inv math/sum
           linalg/dot linalg/cholesky linalg/matmul linalg/matvec linalg/vecmat)
    targets=(//benchmarks/math/add:{static,miss,lazy})
    for path in "${paths[@]}"; do targets+=("//benchmarks/$path:main"); done
    bazelisk --output_user_root=/ci/bazel-root build -c opt "${cache_args[@]}" --disk_cache= "${targets[@]}"
    bash .github/ci/benchmark_backends.sh bazel-bin/benchmarks "${paths[@]}"
    exit "$test_status"
fi

check_tests //tests/... -c "$CI_MODE" "${args[@]}"

if [[ $CI_COMPILER == gcc && $CI_MODE == opt && $CI_HEADERS == modular ]]; then
    check_tests -c opt "${args[@]}" //tests/core/alias:allocations
fi

# All benchmark executables use -march=native. Share dependency downloads
# but never restore those executables from a runner with a different ISA.
# Check the full benchmark matrix once. The single-header job also builds
# examples with only the exported root header on its include path.
if [[ $CI_COMPILER == gcc && $CI_MODE == opt && $CI_HEADERS == single ]]; then
    bazelisk --output_user_root=/ci/bazel-root build -c opt "${cache_args[@]}" \
        --disk_cache= --config=single-header //benchmarks/math/{sin,sum}:main \
        //benchmarks/logic/{less,equal,isclose}:main
    bash .github/ci/benchmark_backends.sh bazel-bin/benchmarks math/sin math/sum logic/less logic/equal logic/isclose
fi

if [[ $CI_COMPILER == gcc && $CI_MODE == opt && $CI_HEADERS == modular ]]; then
    bazelisk --output_user_root=/ci/bazel-root build -c opt "${cache_args[@]}" \
        --disk_cache= //benchmarks/...
    test_robotics
    bash .github/ci/benchmark_ranges.sh \
        bazel-bin/benchmarks/linalg/matmul/main bazel-bin/benchmarks/math/sum/main
    bash .github/ci/benchmark_backends.sh bazel-bin/benchmarks

    # Run through serialization and the real consumer. A shared runner may
    # reject every candidate. Never require a particular speedup in CI.
    (
        out=$(mktemp -d)
        trap 'rm -rf "$out"' EXIT
        python3 -B tools/tuning/tune_expression.py smoke --output "$out" \
            --threads 1 2 --sizes 7 32768 40960 57344 --probe-gaps
    )

    # Exercise explicit and AUTO dispatch separately from relaxed FP flags.
    check_tests "${args[@]}" \
        -c opt "${parallel[@]}" //tests/contracts:{main,access,tuning,profile,static_tuning,add_schedule,lazy_add,expression_ir,expression_kernels,optimized_add,mixed_expression} \
        //tests/core/{alias,elementwise}:main \
        //tests/linalg/{alias,dot,matmul,norm}:main \
        //tests/logic/{all,any,boolean_reduction}:main \
        //tests/logic/boolean_reduction:regions \
        //tests/math/reduction_contract:regions \
        //tests/creation/linspace:main \
        //tests/math/{bool_count,denormal,reduce_alias,reduction_contract,sum}:main

    check_tests "${args[@]}" \
        --config=fastmath "${parallel[@]}" "${numeric[@]}" \
        //tests/common:main \
        //tests/math/sum:main //tests/core/masked_alias:main
fi

# Build from a separate module so the library cannot rely on its dev deps.
# Include Kokkos first to check that Bazel propagates its configuration.
if [[ $CI_COMPILER == gcc && $CI_MODE == opt && $CI_HEADERS == modular ]]; then
    (
        root=$PWD
        tmp=$(mktemp -d)
        trap 'rm -rf "$tmp"' EXIT
        cd "$tmp"
        cat > MODULE.bazel <<EOF
module(name = "consumer")
bazel_dep(name = "mdtensor")
local_path_override(module_name = "mdtensor", path = "$root")
EOF
        grep '^bazel_dep(name = "rules_cc",' "$root/MODULE.bazel" >> MODULE.bazel
        cat > BUILD.bazel <<'EOF'
load("@rules_cc//cc:defs.bzl", "cc_test")
cc_test(name = "consumer", srcs = ["main.cpp"], deps = ["@mdtensor//:mdtensor"])
EOF
        cat > main.cpp <<'EOF'
#include <mdspan/mdarray.hpp>
#include "mdtensor/mdtensor.hpp"
int main() {
    constexpr auto x = mdtensor::arange<3>();
    static_assert(x(1) == 1);
}
EOF
        bazelisk --batch --output_user_root=/ci/bazel-root test "${args[@]}" \
            --cxxopt=-std=c++23 //:consumer
    )
fi

if [[ $CI_MODE == opt && $CI_HEADERS == modular ]]; then
    test_numerical_fma
fi

exit "$test_status"
