# Small-system latency and numerical checks

Each CSV row describes one static double-precision operation at order 6 or 7.
The three compile-time policies use AUTO in a single-threaded build. The
`api` measurement includes the public call, shape and alias handling, and
construction of the returned tensor and validity flags. The `kernel`
measurement reuses output storage and directly calls the same per-system
ufunc. Both include factorization and substitution. Input generation, error
checks, allocation accounting and retry probes run outside timing.

## Run

Build both executables with GCC on Linux x86-64. Choose one available CPU
and keep the affinity, clock policy, compiler, optimization flags and load
fixed when comparing revisions. Run the binary directly after building.

```bash
bazelisk build -c opt //benchmarks/robotics:{latency,allocations}
taskset -pc $$
cpu=3
taskset -c "$cpu" bazel-bin/benchmarks/robotics/latency 10000 > latency.csv
taskset -c "$cpu" bazel-bin/benchmarks/robotics/allocations > allocations.csv
```

Pass 1 to 1,000,000 samples per timed row, default 1,000. After eight warmup
calls, each observation measures one complete invocation using steady_clock.
A batch of four counts as one invocation. Times in ns include clock and
measurement overhead. The median averages the two middle values for an even
count. P95 and P99 use nearest ranks. The maximum is an observed sample.
Repeat on the intended controller under representative system load. Avoid
using shared CI timings for performance thresholds.

## Workloads and checks

- `dense` uses a rank-one update of twice the identity with an analytic
  inverse. `diagonal` uses distinct diagonal entries.
- `cancellation` has a known unit component alongside components of size
  2^57. `range` scales the identity by 2^300.
- `coupled` checks a component of -1/3 obtained by subtracting two
  quotients of order 2^57. The reference cancels the common terms
  algebraically before converting to floating point.
- `solve` uses a single vector or three right-hand sides. They select columns
  of the known inverse starting at zero-based column 2. `inv` checks all
  columns. The four-system batches repeat the dense or coupled workload,
  or mix the first four cases in the order above.
- `rejection_rate` is the fraction of systems returning a false validity
  flag in a separate preflight call. FAST may reject the cancellation,
  range and coupled cases. A timing row with any rejection has zero samples and blank
  time fields. Check validity before consuming any output.
- `max_relative_error` checks every nonzero reference component of accepted
  systems. `max_zero_abs_error` checks exact zeros separately. Both are
  blank when all systems are rejected. `inaccurate` counts accepted systems
  exceeding 512 double epsilons in either metric. These also suppress
  timing. Nonfinite successes always fail. Rejections and excessive errors
  return a nonzero status except on FAST cancellation, range and coupled inputs.
  The tolerance belongs to these fixtures.
- `bounded_retry_rate` replays the BALANCED bounded solver once per system
  on the same direct views. It measures the fraction requiring the adaptive
  path in this probe. FAST and ACCURATE leave this field blank.
- The manual allocations target uses GNU ld wrappers for scalar and array
  operator new. It checks the counters on known allocations at startup,
  then reports calls and bytes for one invocation of each workload, even
  on rejection. The counters cover ordinary C++ allocations on the calling
  thread. They omit aligned allocation, malloc and stack storage.
