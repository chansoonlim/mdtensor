# Working with mdtensor

These instructions apply throughout the repository. mdtensor is a header-only C++20 tensor library. Read the [English](README.md), [Korean](README-ko.md), [Japanese](README-jp.md), or [Simplified Chinese](README-cn.md) README for the project goals and API index.

## Development principles

Lower numbers indicate higher design priority. Every optimization must preserve mathematical correctness and the meaning of existing calls.

1. **Compile-time optimization** — Use C++ static types, shape information known at compile time, and constant evaluation to improve performance.
2. **Hardware acceleration** — Make full use of SIMD and other forms of hardware acceleration, along with parallel execution across multiple cores and processes.
3. **NumPy-style interfaces** — Prefer NumPy calling conventions for supported operations. A C++-specific interface is appropriate when it better supports compile-time computation.
4. **Mathematical compatibility with NumPy** — Follow NumPy’s mathematical semantics for supported operations. Outside edge cases, results must match NumPy for the same input types and corresponding options. Apply operation-specific tolerances to floating-point results.
5. **Edge cases** — Prefer NumPy’s algorithms for handling edge cases. An alternative algorithm may be used if it yields more accurate results or substantially improves performance.
6. **Preserving the meaning of existing calls** — Do not add overloads that change the meaning of existing calls.
7. **Minimal external dependencies** — Keep dependencies beyond the C++ standard library to a minimum so that internal algorithms remain easy to change and optimize.
8. **AI-assisted and test-driven development** — Use AI to write and improve code. Support test-driven development (TDD) by writing and maintaining tests that specify the expected behavior of each operation in edge cases. When an interface or algorithm differs from NumPy’s, define its behavior and expected results explicitly in tests.
9. **Documentation for AI agents** — Document the development principles, API contracts, and guidelines for implementation and verification in [AGENTS.md](AGENTS.md). Keep that guidance up to date. This helps other AI agents understand the library’s design and behavior and use it correctly.

## Using the library

Include [mdtensor/mdtensor.hpp](mdtensor/mdtensor.hpp). For standalone builds, add the repository root and the Kokkos mdspan `include` directory to the include path. The [Bazel module](MODULE.bazel) pins the dependency. If any translation unit includes Kokkos mdspan before mdtensor, define `MDSPAN_USE_PAREN_OPERATOR=1` project-wide before the first Kokkos include. This enables `operator()` while preserving support for multidimensional `operator[]` in C++23. Keep `using namespace md::operators;` local to code that needs the optional operators.

Use `md::extents` for dimensions known at compile time and `md::dims<Rank>` for dynamic extents with a fixed rank. A tensor owns its data. An mdspan borrows storage. Keep the owner alive for as long as a view can be used.

### Example of an existing call that must stay unambiguous

```cpp
#include <cstddef>
#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;

constexpr md::tensor<int, md::extents<std::size_t, 2, 3>> x{{1, 2, 3, 4, 5, 6}};
constexpr auto rows = md::sum(x, md::axes<-1>{});
static_assert(decltype(rows)::static_extent(0) == 2);
static_assert(rows(0) == 6 && rows(1) == 15);
static_assert(md::sum(x, 1) == 22);  // Sum all elements with initial value 1.
```

## Public API contracts and NumPy differences

Here `md` stands for `mdtensor`. Compare equivalent operations with matching input types and options. The README lists related functions. Check the signatures below before translating a NumPy call or adding an overload.

| mdtensor call | NumPy comparison and reason | Regression tests |
|---|---|---|
| `md::sum(x, 1)`, `md::min(x, 1)`, `md::max(x, 1)` | Reduce all axes with `initial=1`. Keep the existing initial-value slot unambiguous by passing axes as types. | [SumAxes.DistinguishesAxesFromInitial](tests/math/sum/main.cpp), [min](tests/math/min/main.cpp) and [max](tests/math/max/main.cpp) |
| `md::sum(x, md::axes<-1>{})` | Equivalent to `np.sum(x, axis=-1)`. Axis types let the compiler infer the result rank and retain known extents. Empty `md::axes<>{}` means all axes, like `axis=None`. Retain support for existing integer sequences. | [SumAxes.MixedAxesKeepStaticShape](tests/math/sum/main.cpp) |
| `md::all(x, mask)`, `md::any(x, mask)` | The second argument selects elements like NumPy's `where=mask`. Keep axis selection separate so a mask cannot change the result rank. | [BooleanReduction.EmptyInputsAndScalarMasks](tests/logic/boolean_reduction/main.cpp) |
| `md::eye(n, k)` | Build a square matrix with diagonal offset `k`, as in `np.eye(n, k=k, dtype=np.int8)` for the default element type. Use extents for a rectangular matrix to preserve the meaning of the second argument. | [Eye.OffsetRangeOnSignedAndUnsignedShapes](tests/creation/eye/main.cpp) |
| `md::linspace<N>(lo, hi)`, `md::linspace(n, lo, hi)` | Pass NumPy's sample count as a template argument to retain a static extent, or pass it first at runtime. Explicit integer results use floor after floating-point interpolation. | [Static and runtime samples](tests/creation/linspace/main.cpp) |
| `md::sign(x)` for integers | The default `std::int8_t` result covers all three signs. NumPy retains the input integer dtype. mdtensor also accepts `bool` and returns `std::int8_t` where NumPy 2.3.5 rejects Boolean input. Preserve explicit `sign<void>` and `sign<T>` choices. | [Sign.PreservesIntegralDefaultsAndExplicitDtypes](tests/math/sign/main.cpp) |
| `md::linalg::norm(x)` | Require rank ≥ 1. Dependent `requires` checks must reject an unwritable, short-lived or insufficiently precise output, a wrong rank or an incompatible static extent. Validate dynamic lengths before writing. Compute `np.linalg.norm(x, axis=-1)` so the leading axes remain batch axes. Sum squares pairwise in the calculation type. Use `norm<double>` to widen float products. An output buffer alone does not widen them. | [Norm.RequireLastAxis, Norm.CheckOutputConstraints, Norm.ValidateDynamicOutputBeforeWriting, Norm.ReduceOnlyLastAxis and Norm.LongFloatVectors](tests/linalg/norm/main.cpp) |
| `md::dot<int>(2.9, 3.9)` | The explicit C++ computation type determines the operands before multiplication. Truncating each operand toward zero gives 6. A wider output buffer only changes storage. NumPy requires the exact result dtype for `dot` output. | [ElementwiseDtype.DotKeepsItsOwnComputationType](tests/core/elementwise_dtype/main.cpp), [Contraction.DotWiderOutputOnlyChangesStorage](tests/linalg/contracts/main.cpp) |
| `md::matmul(a, b, out)` | The operands determine the result shape, so the same static shape checks apply with and without `out`. NumPy can expand a batch to fit a larger output. | [Contraction.MatmulOutputCannotExpandTheInputBatch](tests/linalg/contracts/main.cpp) |
| `md::linalg::solve(a, b)` | A vector right-hand side has rank one. For a matrix, the penultimate dimension counts rows. Reject invalid shapes before writing. Return the solution with a validity flag or batch mask so callers can handle numerical failure separately for each system. | [FactorizationShape.RejectBeforeWriting](tests/linalg/contracts/main.cpp), [Solve.RejectsUnrepresentableSolutionsPerBatch](tests/linalg/solve/main.cpp) |
| `md::broadcast(a, b)` | Returns a tuple of views, similar to `np.broadcast_arrays(a, b)`. Keep the backing storage alive while using the views. | [ViewLifetime.RejectsTemporaryOwnersAndBorrowsTemporaryViews](tests/manipulation/transpose/main.cpp) |

Keep the element types of `md::arange(3.f)`, `md::arange(0.f, 3.f)` and `md::arange(0.f, 3.f, 1.f)` as `float`, `double` and `float`, respectively. In the two-argument form, count the implicit integer unit for result promotion but add it to a floating start in the start type, as NumPy does with a weak scalar. An explicit `1` or `{1}` still uses integer promotion. This distinction affects the second seed and thus every subsequent sample. See [Arange.OmittedStepPreservesTypesAndRoundsTheSecondSeed](tests/creation/arange/main.cpp).

C++20 does not guarantee constant evaluation of all standard math functions. Keep checks for `sin`, `cos`, `tan` and `atan2` conditional on [compiler support](tests/common/cmath.hpp). Always test the runtime result.

### Numerical edge cases

Use explicitly typed NumPy inputs and record the NumPy version in the test. These examples use NumPy 2.3.5 as a reference. Floating-point results can depend on the platform and BLAS implementation. For an accuracy exception, give an exact or higher-precision reference. For a speed exception, record the baseline, measured gain and numerical error on the affected inputs.

| Operation and condition | Reason for the different strategy | Regression tests |
|---|---|---|
| `sqrt` on small integer types | Use at least `float` for the default calculation. This avoids a nonstandard half type. Compare with NumPy's explicit float32 results when NumPy defaults to float16. | [Sqrt.SmallIntegersUseAtLeastFloat](tests/math/sqrt/main.cpp) |
| Cholesky with a tiny positive pivot | A usable triangular factor needs a finite, positive diagonal after rounding to the calculation dtype. Return false for the affected batch if any diagonal rounds to zero. Preserve representable positive subnormals when supported. Use `cholesky<double>(a)` to widen float32 calculations. A wider output alone changes only storage. | [Cholesky.RoundedDiagonalMustStayPositive](tests/linalg/cholesky/main.cpp) |
| Cholesky with severe cancellation | Verify a zero Schur update before skipping it. When cancellation obscures a pivot, try a ratio of consecutive leading principal minors within the bounded expansion budget. A coupling that is a linear combination of one or two columns of the leading block can give a direct Schur update even beyond the minor limit. Select candidates by projection, verify the identity against every row and defer division until after cancellation. If verification fails, retain the bounded minor or scaled LDL path. Compare with the analytic factor or exact Gram determinant. | [Cholesky.OrthogonalityAloneDoesNotCancelTheUpdate, Cholesky.GramPivotSignIsScaleInvariant, Cholesky.CoupledGramPivotUsesLeadingMinors, Cholesky.ProportionalColumnPreservesSchurEntry and Cholesky.TwoColumnSchurUpdate](tests/linalg/cholesky/main.cpp) |
| `arange` with extended-precision endpoints or large integer seeds | For an increasing range, keep a representable sample that rounding the stop to double would exclude. Round the integer seed directly to the requested type when an intermediate double would lose the tie-breaking bit. | [ArangeLength.KeepsExtendedPrecisionThroughTheCeiling and ArangeValues.FloatSeedPreservesTheIntegerTieBreaker](tests/creation/arange/main.cpp) |
| `linspace` with an explicitly wider floating dtype | Use the wider type only where subtracting finite endpoints overflows. For float32 endpoints ±2e38 and three float64 samples, this recovers the midpoint 0 where NumPy returns infinity. | [Linspace.ExplicitWiderDtypeRecoversFiniteInterval and Linspace.WidenOnlyWhenTheRoundedDeltaOverflows](tests/creation/linspace/main.cpp) |
| Float32 contractions with cancellation | Widen products and accumulation to preserve exact cancellation. For example, the dot product of `[2e38, 2e38, -2e38, -2e38]` with four twos is zero even when individual float32 products would overflow. | [Contraction.FloatCancellationBeforeFinalRounding](tests/linalg/contracts/main.cpp) |
| `solve` near the largest finite value | Preserve exact endpoints. Reject a proven out-of-range solution even if narrowing would round it to a finite value. A finite rounded candidate alone cannot establish that the exact answer fits. For suspect float systems, compare signed determinant differences before rounding independent blocks of order at most four. Keep independent components separate throughout the retry. A zero after substitution may be cancellation. Use the homogeneous subsystem check before treating it as structural. Test small components against analytic solutions under row and column permutations, since LAPACK results can depend on ordering. | [Solve.FloatEndpointSurvivesCancellation and Solve.FloatEndpointRequiresAnExactCertificate](tests/linalg/solve/main.cpp), [Solve.FloatEndpointBeyondWorkingPrecision and Solve.MixedScalesPreserveSmallComponents](tests/linalg/solve/main.cpp), [Solve.MixedScalesInIndependentBlocks, Solve.MixedScalesInCoupledFourByFour, Solve.MixedScalesInLongSingletonChains, Solve.UniformRhsScaleCanStillLoseComponents, Solve.FourByFourComparesBeforeRounding and Solve.CancellationToZeroStillChecksSmallFloatSystem](tests/linalg/solve/main.cpp) |
| Float32 `solve` with dependent equations | Appending rows can expose rounding of a shared quotient such as 1/3. Carry a common denominator and two-part numerators through singleton equations in the correction workspace. Accept that representation only after checking the original equations exactly. If this fails, solve the entire connected component from the original inputs. Preserve the LU rank decision and the calculation dtype. | [Solve.DependentRowsDoNotChangeFloatRange and Solve.FloatDependentRowsCarryUnroundedQuotients](tests/linalg/solve/main.cpp) |
| Coupled float32 `solve` and `inv` with cancellation or endpoint risk | Near ±FLT_MAX, a sensitive LU solve can err in either direction. Check the range before rounding. A small component can be lost even when the normwise residual is small. Use analytic or exact rational expectations in these cases because floating-point LAPACK results can depend on ordering. For unresolved blocks larger than four, clear binary row scales and recover the determinant and all Cramer numerators by modular elimination. Skip primes that make the matrix singular, and stop only when the product determines the signed integers uniquely. Round each ratio once, with ties to even. Keep this retry off the ordinary LU path. Small blocks use inline scratch, larger ones can allocate additional storage. | [Solve.FloatEndpointInCoupledCycles, FloatEndpointAfterScalingTwoEquations, FloatEndpointWithIndependentDenominators, FloatEndpointBeforeRoundingSensitiveSystems, FloatBlockSkipsSingularModulus, FloatEndpointWithZeroEliminationWeight, FloatEndpointWithThreeRowDenominators, MixedScalesRefineThroughZero and FloatEndpointKeepsSmallComponentsAfterRefinement](tests/linalg/solve/main.cpp), [Inverse.CyclicTailAboveSubnormalMidpoint](tests/linalg/inv/main.cpp) |
| Sensitive float32 systems | Keep the LU rank decision separate from component accuracy. Cancellation of two large components can conceal a third equal to one, even above the usual relative cutoff. For partial LU, combine the growth of U with the equilibrated inverse estimate to screen for amplified roundoff. After complete pivoting keep the old growth as a separate warning. For normal components, try a correction from the original equations before block elimination. Accept an updated float column only if its exact residual vanishes in every row. Preserve the independent checks for sensitive systems. | [Solve.SensitiveFloatPreservesIndependentComponents and Solve.FloatGrowthPreservesSmallComponent](tests/linalg/solve/main.cpp) |
| Float32 systems with many right-hand sides | Certify a solution supported on one column or a signed pair by exact cross-products in every row. For normal tails, accept an estimate only when the weighted residual bound keeps every component inside its rounding interval. Otherwise group up to eight unresolved columns per connected block and reuse the elimination workspace. Choose row scales from A alone. Apply one exact binary shift to the RHS tile, include it once in the reconstruction bound and undo it before the final range and rounding decisions. Exercise widths 7, 8, 9 and 17, including mixed signs, exponents and subnormal results. | [Solve.SparseFloatMatrixRhs and Solve.ScaledFloatMatrixRhs](tests/linalg/solve/main.cpp), [Inverse.NormalTailsInTridiagonalSystems](tests/linalg/inv/main.cpp) |
| Independent float32 blocks | Discover connected components in pivot order on the first retry and reuse them across tiles. A rounded 1/3 can have a nonzero residual. Check the block's own rounding intervals before exact elimination. A homogeneous equation needs weights beyond a common multiple of the solution magnitudes. If the first weights fail, a common radius inside all rounding intervals can certify a diagonally dominant block. Enforce the same strict residual inequalities for both proposals. | [Solve.SensitiveFloatBlockWithPermutedRows and Solve.DiagonallyDominantFloatBlock](tests/linalg/solve/main.cpp) |
| Binary32 subnormals in `solve` and `inv` | Preserve binary32 subnormals through the binary64 workspace without changing the caller's floating-point environment. Test signed zero, adjacent values and ties to even by bit pattern. Float comparisons can treat subnormals as zero under DAZ. Recheck a column near underflow even when every estimate rounded to zero. In small determinant ratios far below the first midpoint, recover the sign before division can underflow in binary64. This does not require gradual underflow for arbitrary binary64 operations. | [Solve.FloatCycleStraddlesSubnormalMidpoints, Solve.FloatUnderflowPreservesSignBeforeDivision and Solve.ExplicitDtypeKeepsSubnormalInputsAndWiderOutput](tests/linalg/solve/main.cpp), [Inverse.CyclicTailAboveSubnormalMidpoint and Inverse.SubnormalTiesRoundToEven](tests/linalg/inv/main.cpp) |

## Changing an operation

1. Find the public header, a similar operation, and the corresponding tests. For example, start with [add.hpp](mdtensor/math/add.hpp), [its tests](tests/math/add/main.cpp), and [the shared element-wise implementation](mdtensor/core/ufunc/elementwise.hpp). Export new public headers through the relevant module header. Check that the top-level include exposes them.
2. Write a focused regression test first. State the input types, shapes, options, and expected results. For a change to an overload, test existing calls and their result types. Include any calls that must remain ill-formed in dependent `requires` checks.
3. Implement the change with the smallest practical effect on unrelated code. Preserve static rank and known extents, including in temporary storage. Keep a native C++20 path for constant evaluation. Select runtime backends only outside constant evaluation.
4. Verify correctness before measuring speed. For each intentional difference from NumPy, capture the expected behavior in tests and explain the choice. Update the relevant contract here and any affected README examples in all four languages.

### Implementation checks

- Separate operand promotion, calculation type, and output storage. Default `sum` counts Boolean values in a signed platform integer and promotes narrow integers to platform width with their signedness preserved. Keep integer contractions consistent with the modular product and sum used by element-wise arithmetic.
- Validate shapes, axes, derived lengths, dense sizes, and indices before narrowing, allocation, or writes. Check zero extents and all reduction axes before fast returns. Keep runtime checks active in release builds.
- For `solve` and `inv`, propagate a validated static order into the LU workspace even when only the right-hand side or output supplies it. Limit newly inferred LU storage to 4 KiB per system. Move large static solve and Cholesky work arrays to dynamic storage above a 64 KiB workspace budget. Reserve space for inline float32 retry buffers when choosing LU storage. The partition needs two indices per row. Keep 128 slots for an unknown order and size known orders 5 through 64 exactly. Other known orders bypass the inline partition. See [Solve.FloatRetryPreservesStaticWorkspace](tests/linalg/solve/main.cpp). This budget excludes caller storage, returned tensors, and other stack use. Keep public result types unchanged. See [Inverse.InferOnlySmallSquareWorkspacesFromValidatedAxes](tests/linalg/inv/main.cpp).
- Parallelize independent rows or outer batches only after resolving overlap. For matrix products and direct last-axis integer sums, consider all independent rows when selecting OpenMP. For integer sums below 1,048,576 elements, AUTO retains its first non-singleton axis check to avoid waking more workers for short reductions. Explicit OPENMP can split small batches as well. Split the shortest prefix of batch axes that supplies enough tasks for the actual team, including rows when needed. Slice the staged inputs, outputs, seeds and masks together. Leave a single reduction row serial. Preserve the order within each contraction and keep custom accessors out of automatic parallel dispatch. See [SumRows.StagesOverlappingInputMaskAndBroadcastInitial](tests/math/sum/main.cpp) and [Matmul.StridedRightOperandOverlapsOutputAcrossRows and Matmul.SingletonBatchesSplitOnceAfterAliasStaging](tests/linalg/matmul/main.cpp), [Matmul.ShortBatchPrefixCanIncludeRows](tests/linalg/matmul/main.cpp) and [SumRows.SkipLeadingSingletonsBeforeSplitting, SumRows.ShortPrefixKeepsBroadcastSeedsAndMasks](tests/math/sum/main.cpp).
- For axis reductions with `all` and `any`, AUTO keeps the ordered native loop. An explicit OPENMP request can assign whole outputs to a single team after protecting overlapping inputs and masks. Use SIMD across adjacent columns for unmasked unit-stride rows and a packed Boolean output. Other direct views can stop at the first decisive value in each slice. Check the mask before reading an element. Keep custom accessors, constant evaluation, active nested regions and reductions without independent axes on the ordered path. Empty outputs need no work. Empty or fully masked slices return true for `all` and false for `any`. See [all](tests/logic/all/main.cpp), [any](tests/logic/any/main.cpp) and the [GCC region count test](tests/logic/boolean_reduction/regions.cpp).
- For floating-point `sum` with explicit OPENMP, distribute independent outputs across the shortest sufficient prefix of retained axes after alias staging. Keep the pairwise order inside each slice. Split only direct nonvolatile views with a unique output. Do not start a team for a single output, seed-only initialization on direct views, or inside an existing team. Leave AUTO unchanged. Test actual row ownership as well as region counts. See [SumRows.FloatingBatchesPreserveSlices](tests/math/sum/main.cpp) and [NumericReduction.FloatingSumSharesShortBatchPrefixes and FloatingSumSkipsUnneededTeams](tests/math/reduction_contract/regions.cpp).
- For general integer sums and extrema with explicit OpenMP, partition independent outputs after alias staging. Keep the reduction order within each slice. Split contiguous columns across workers for axis 0 of a matrix. A supplied, unseeded output can require a separate readiness pass before any writes. Check shapes and required seeds even for empty outputs. Preserve the floating pairwise sum and direct integer row paths. See [NumericReduction](tests/math/reduction_contract/regions.cpp) and [ReduceAlias](tests/math/reduce_alias/main.cpp).
- Reuse `core::detail::apply_elementwise` for stateless, single-output scalar kernels with optional masks. Keep callbacks with observable state out of automatic parallel dispatch. Check backend availability before selecting a path. OpenMP support is conditional on `MDTENSOR_USE_OPENMP`.
- Public kernels take supported scalars, tensors, or mdspans. If a custom type provides `to_mdspan()`, pass the view explicitly. A value-returning accessor may be used as input. Outputs need writable storage.
- Preserve mapping origins, strides, accessor offset policies, and repeated axes. Keep repeated broadcast elements read-only. Never return a view into a temporary owner or scalar.
- Preserve supplied output where a mask is false. With automatic alias handling, snapshot inputs that could be overwritten before their last read. Include initialization in this analysis. `md::noalias(out)` is a caller guarantee that permits skipping overlap checks. `md::always_copy(out)` requests input snapshots. See [alias policies](mdtensor/core/base/alias.hpp) and [overlap handling](mdtensor/core/ufunc/overlap.hpp).
- Avoid extra copies, allocation, and type erasure solely to mimic Python syntax. Retain storage needed for ownership, accumulation precision, and overlapping operands. Prefer the C++ standard library and the existing project utilities when selecting dependencies.

## Testing and benchmarking

Use [the shared test helpers](tests/common/gtest.hpp) with GoogleTest. Use `static_assert` to check constant results and static extents. Exercise dynamic shapes and error paths at runtime. Cover the cases relevant to the operation, including empty and singleton dimensions, incompatible shapes, strided views, masks, supplied outputs, aliasing, integer bounds, NaNs, infinities, and signed zeros. Compare floating-point results with an operation-specific tolerance and test special values separately.

Run commands from the repository root. Use `bazelisk` in place of `bazel` in the [development container](.devcontainer/dockerfile). Replace the example targets with those for the operation you changed.

```sh
bazel test //tests/math/add:main //tests/math/sum:main
bazel test -c opt //tests/math/sum:main
bazel run -c opt //benchmarks/math/add:main
```

Use `bazel run -c opt //benchmarks/linalg/solve:main -- --dtype=ps --backend=all` to compare one and multiple right-hand sides with sparse solutions, a dense control and a tridiagonal system with the identity as RHS. Each case times one system. The kernel label describes its primary factorization. Count allocations and precision retries separately from timing. Keep the static 18-by-18 regression within the normal compiler evaluation limits.

Validate [solve benchmarks](benchmarks/linalg/solve/main.cpp) before timing. For the dense and sparse controls, check every known solution component with a tolerance scaled by order and dtype. Check normalized residuals on all rows for a single RHS and on the first, middle and last rows for multiple RHS columns. For the tridiagonal inverse, check every equation with a local scale and an allowance for subnormal rounding. The [CI checks](.github/ci/benchmark_backends.sh) cover float32 tails at order 64 and the float64 dense control at orders 127–129.

Use `bazel run -c opt //benchmarks/linalg/matmul:main -- --dtype=ps --backend=all` to compare square products on both sides of the OpenMP cutoffs. The default sizes include 31, 32, 33, 101, 102 and 128. Specifying a range option replaces the added sizes. Use `bazel run -c opt //benchmarks/math/sum:main -- --dtype=i32 --backend=all` for integer row sums. Compare the ordinary, `singleton` and `batch_2x4` cases at the same thread count. The last case processes eight batches. Compare equal workloads when measuring speedups. Read the requested backend from the name and the runtime choice from `selected`. For `norm`, `kernel=pairwise` describes the summation algorithm. Check compiler vectorization reports or generated instructions to establish SIMD use.

Validate the benchmark range after merging CLI options with defaults. The start must not exceed the end, endpoints must fit in signed 64 bits and the step must fit in a positive `int`. A multiplier must be at least 2. To select just one size, supply both endpoints, for example `--range_start=128 --range_end=128`. Keep [CLI regression checks](.github/ci/benchmark_ranges.sh) in sync with the registered sizes.

### Benchmark dispatch and measurement

Build and check the registered benchmark executables from the repository root.

```sh
bazelisk build -c opt //benchmarks/...
bash .github/ci/benchmark_backends.sh bazel-bin/benchmarks
bash .github/ci/benchmark_ranges.sh bazel-bin/benchmarks/linalg/matmul/main bazel-bin/benchmarks/math/sum/main
bazelisk run -c opt //benchmarks/math/add:main -- --backend=all --benchmark_repetitions=7
```

Choose `Target::dispatch` for the exact operation **and shape being timed**. The [common runner](benchmarks/common/benchmarking.hpp) owns registration and labeling. Include it from the target to support both header layouts. Keep setup, validation and labeling outside the timed loop.

| Dispatch | Contract |
|---|---|
| `elementwise` | Contiguous rank-one built-ins with direct accessors and independent outputs. Register AUTO, NATIVE, SIMD and, when enabled, OPENMP. Resolve the label with the same `select_elementwise_backend` call as the operation. |
| `batch` | Ordinary positive-rank batches, including `isclose` and the axis reductions `all` and `any`. AUTO uses the native loop. Explicit OPENMP is available in OpenMP builds. |
| `rows` | For `matmul` and integer row sums return the decision made by the operation-specific selector on the actual shape. A forced request may still take the native path. |
| `single` | One numerical kernel for this shape, with no batch axis to distribute. Measure once for `all`. Keep explicit `native` and the existing `norm --backend=simd` request. |
| `fixed` | One kernel with no selectable backend. Register a single `auto` entry for `auto` or `all`. Reject unsupported requests. |

The name contains the requested mode. `selected=` describes a library loop selected for the measured input. Inspect generated code to confirm hardware SIMD instructions. `kernel=` identifies a fixed algorithm or an empty workload. The empty label makes no claim about setup work. For zero sizes and families whose selection can vary, skip complexity fits because Google Benchmark copies the first report label onto BigO and RMS. Keep explicit backend comparisons on identical inputs. Generation uses fixed seeds, including for the PRNG benchmarks. Equality scans use equal arrays in separate storage. The CPU raw baselines use `/raw_none` and `/raw_cpump` suffixes and independently addressable outputs even for `bool`. Add registration and label checks in [benchmark_backends.sh](.github/ci/benchmark_backends.sh) for each new path.

Benchmark `sign` with its default calculation policy and infer output storage from `decltype(md::sign(in))`. For integers, explicitly requesting `int8_t` may narrow the operand before the sign test. Floating inputs retain their floating output type. Check against scalar defaults outside the timed loop. Check every result through length 195. For larger inputs sample 65 values at the start, middle and end, including the final partial vector. The [backend checks](.github/ci/benchmark_backends.sh) include signed and unsigned inputs.

On GCC/Linux, run `bazelisk test -c opt //tests/logic/boolean_reduction:regions //tests/math/reduction_contract:regions` to count OpenMP entries independently of wall time. These explicit targets use the GNU linker and libgomp only in the tests. Vary the row that determines each Boolean result so that skipping the middle or last row is detectable. See [BooleanReduction.MiddleAndLastRowsDecideColumns](tests/logic/boolean_reduction/main.cpp).

### Final verification

Before merging, run the full suite against both the modular headers and the locally generated single header.

```sh
bazel test //tests/...
python3 make_single_header.py mdtensor/mdtensor.hpp > mdtensor.hpp
bazel test --config=single-header //tests/...
```

- Run `bash .github/ci/standalone.sh /path/to/mdspan/include` to check the README and this guide with C++20 and C++23. Exercise GCC OpenMP with normal floating-point flags as well as the separate fast-math pass in [CI](.github/ci/test.sh).
- Edit the modular headers. Regenerate the root `mdtensor.hpp` for testing and keep it out of source changes. The [single-header workflow](.github/workflows/single-header.yml) handles publication.
- For changes to concepts or constant evaluation, check both GCC and Clang. Use the normal floating-point build as the numerical reference. Test optimized builds when validating runtime errors.
- Compare performance with the native path across representative sizes and layouts. Record the CPU, compiler and flags, input shapes and dtypes, thread count, selected backend, allocation counts when relevant, and timings. Confirm the intended SIMD or parallel path ran before changing dispatch thresholds.
- When handing off changes, summarize the affected calls, types, lifetimes, and numerical behavior. Report the tests and benchmarks run, the results, and any unverified cases.
