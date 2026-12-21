# Calibrate float32 add on a deployment PC

This offline tool uses the existing [add benchmark](../../benchmarks/math/add/main.cpp)
and [comparison checks](../../benchmarks/compare.py). It measures BALANCED add on
two independent, contiguous, dynamic rank-one float32 inputs and a separate
preallocated output. The process reuses these buffers. The resulting profile
only overrides AUTO for exact measured lengths and matching call types.

## Run

Use Python 3.9 or newer and an optimized Linux build. Match the target application’s
compiler, ISA, floating-point flags, OpenMP runtime, thread settings and CPU
placement. Pin the process as needed before starting the tuner. Disable dynamic
teams. The environment probe runs during initialization and warms the OpenMP team.

```sh
bazelisk build -c opt //benchmarks/math/add:main
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE

# Example only. Replace with the shared kernel revision and actual build flags.
export MDTENSOR_BENCHMARK_FLAGS="rev=$(git rev-parse HEAD) -std=c++20 -O3 -DNDEBUG -funroll-loops -march=native -fopenmp"
python3 -B tools/tuning/tune_add.py bazel-bin/benchmarks/math/add/main \
    --sizes 31 32 33 131071 131072 131073 --output /tmp/add-calibration
```

Supply the same build identity to the application. Include configuration flags
that the C++ preprocessor cannot infer. The default benchmark uses
`-march=native`. When distributing a portable binary, build both programs for
the same target ISA. For example, build `//benchmarks/math/add:deployment`
with your application's Bazel configuration and use
`bazel-bin/benchmarks/math/add/deployment` in the command. This target inherits
the configured ISA, optimization and OpenMP flags. For a GCC OpenMP build
pass both `--cxxopt=-fopenmp` and `--linkopt=-fopenmp`. Set the build identity
from the effective options of that target. Run a separate calibration per deployment configuration
and choose a **new output directory** each time. Failed measurements stop
the run before publishing a profile.

Omit `--sizes` for the default grid. For a quick integration check use
`--sizes 32 --min-time 0.001 --validate-all`. This forces paired validation
even if discovery predicts little benefit. Discard this short run after testing.
For actual calibration use an idle machine, increase the default 0.05 seconds
per repetition as needed, and review the raw measurements. Repeat the run
if the time ratios vary widely. The tool validates the proposed table before
dropping rejected records. Recheck the resulting table on the target workload
because its lookup cost and cache behavior can change. Run the deterministic
tests with `python3 -B -m unittest discover -s tools/tuning`.

## Read the results

Each size gets three rounds of discovery in rotated order. Each request runs
in a fresh process on the same inputs for that round. The tool takes the
median of seven wall-clock samples per process and then the median across
processes. Discovery compares AUTO with native, SIMD and, when eligible, OpenMP.
The fastest alternative to the current AUTO loop advances if it predicts at
least a 10% improvement. The tool keeps a single candidate per length.

For each call type the tool alternates the order of untuned AUTO and tuned AUTO
across five independent pairs with fresh input seeds. A record is approved
only if the median tuned / baseline ratio is at most 0.90, at least four pairs
favor tuning, and no ratio exceeds 1.10. Validation measures lookup in
`api_out` and excludes plan construction in `prepared_execute`. The prepared
measurements also report warm plan construction separately using batches of
128 calls. In `profile.json`, `break_even_calls` is the ceiling of the median
preparation time divided by the median saving per call, or null for no saving.
This estimate excludes calibration, loading and probing. A profile
with zero approved records is valid and retains the default behavior.

| File | Meaning |
|---|---|
| `manifest.json`, `runs/*.json` | Environment, experimental settings and original benchmark reports |
| `samples.jsonl` | Wall times in ns, ordered by repetition within each process |
| `profile.json` | Per-request costs, median absolute deviations, win counts and validation decisions |
| `validation.csv` | Paired ratios and outcome per length and scope. Discovery and holdout identify the stage that rejected a candidate. |
| `profile.bin`, `machine_profile.hpp` | The same approved records for loading from disk or embedding at build time |

## Load during initialization

```cpp
#include <string_view>
#include <utility>
#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;

auto configure_add(std::string_view build_id) {
    const auto env = md::tuning::probe_environment(build_id);
    auto profile = md::tuning::Profile::load("profile.bin", env);
    return md::tuning::make_context(std::move(profile), env);
}
```

For embedding, include the generated header and replace the load call with
`md::tuning::Profile::decode(md::tuning::machine_profile, env)`. The context
owns the table. With compatible buffers use
`ctx.add(md::exec::balanced, a, b, out)` or
`auto plan = ctx.prepare_add(md::exec::balanced, a, b, out)` followed by
`plan.execute(a, b, out)`. Both return a decision when executing the operation.
Check `decision.hit` to distinguish an approved record from fallback.
For a prepared plan, `plan.try_execute(a, b, out)` returns false without writing
if the call no longer qualifies or no measured entry is available. The ordinary
`execute` method still honors shape errors and alias snapshots on fallback.
The profile never overrides explicit backends or accuracy settings.

Automatic probing currently targets Linux x86 with SSE and AArch64. The
profile stores the measured worker configuration. The fast path checks
the caller's FP controls, OpenMP workers, dynamic mode and nesting. It does
not inspect worker affinity or each worker's FP state on every call.
Re-probe and recreate the context and plans after those settings change.
A missing or incompatible profile retains ordinary dispatch. Plan objects
own no tensors and remain usable after their original context is destroyed.
The hot path does no file I/O. OpenMP runtime costs and allocation inside
the runtime depend on the deployment environment.

## Format

`MDTADD01` is the eight-byte ASCII version tag for this workload. All following
integers are unsigned little-endian. The header contains the 64-bit environment
fingerprint, 32-bit worker count and 32-bit record count. Each record contains
the 64-bit length, 32-bit scope (1 for api_out, 2 for prepared_execute) and
32-bit backend (1 native, 2 SIMD, 3 OpenMP). Up to 65,536 records are ordered
strictly by scope and then length. The final 32 bits are the CRC32 of all
preceding bytes. Read [the decoder](../../mdtensor/core/dispatch/profile.hpp)
for compatibility checks.
