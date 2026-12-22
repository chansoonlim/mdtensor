# Calibrate float32 add on a deployment PC

The public `md::add` fast path works without a profile. For dynamic, nonempty,
equal-length, rank-one `layout_right` float32 vectors it checks the original
storage once and uses the built-in AUTO loop. This requires BALANCED accuracy,
two direct inputs, a preallocated direct output, pairwise disjoint storage
and no mask. Other cases retain general elementwise dispatch. Explicit
backends and constant evaluation are independent of machine profiles.

The optional tuner compares that public call with `Context::add` (api_out)
and prepared execution (prepared_execute). Static calibration selects
compile-time backends separately for exact lengths (static_add).

## Build and run

Use Linux, Bash, flock, Python 3.9+ and an optimized build. Match the application's
compiler, target ISA, OpenMP runtime, placement and FP settings. The wrapper
defaults to four workers, a matching thread limit and dynamic teams disabled.
Use a quiet machine for calibration.

```bash
bazelisk build -c opt //benchmarks/math/add:{main,static,miss,lazy}
python3 -B -m unittest discover -s tools/tuning
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE
export MDTENSOR_BENCHMARK_FLAGS="rev=$(git rev-parse HEAD) add-v5 -std=c++20 -O3 -DNDEBUG -funroll-loops -march=native -fopenmp"
bash tools/tuning/benchmark_add.sh smoke
bash tools/tuning/benchmark_add.sh full
```

Supply the same build identity to the application, including flags the
preprocessor cannot infer. Change this example for a custom build. The default
targets use native ISA flags. For a portable dynamic application build
`//benchmarks/math/add:deployment` with the application's Bazel settings
and pass its executable to the Python tuner directly. GCC OpenMP builds
require both `--cxxopt=-fopenmp` and `--linkopt=-fopenmp`.

Smoke uses short repetitions for integration testing. Full starts with 56
dynamic lengths and up to eight adaptive points, probes proposed intervals
and checks 11 static sizes. It targets 0.05 seconds per repetition. Total
time depends on verification, table revisions and the machine.

The wrapper prints a new directory, a resume command and progress on stderr
at stage changes and process boundaries (default interval 10 seconds).
ETA uses completed processes in the current stage. Larger arrays late in a
stage can take longer. A long individual measurement can delay an update. Set `MDTENSOR_TUNING_PROGRESS_INTERVAL=0` to silence progress.
Read the active stage's `progress.json` from another terminal. For example,
after setting OUT to the printed directory, run

```bash
watch -n 5 "cat '$OUT'/dynamic/progress.json '$OUT'/static/progress.json '$OUT'/bursts/progress.json 2>/dev/null"
bash tools/tuning/benchmark_add.sh full --resume "$OUT"
```

Stop the monitor with Ctrl+C. Resume only after the original run stops.
Use the original mode and environment. A checkpoint records executable and
tuner hashes, host, affinity, build identity and measurement settings. Resume
checks the live environment, validates and replays completed reports and
continues with the first missing process. Preserve the original directory,
including `runs/`, `reports.jsonl` and `checkpoint.json`. The summary archive
alone cannot resume a run. The lock covers all three stages and archiving.
Use a new run after changing the configuration or finding damaged reports.
The executor and lazy diagnostics run after the three calibrated stages.
Resume replays the calibrated stages and reruns both diagnostics. The optional
`MDTENSOR_TUNING_OUTPUT` sets a fresh output directory instead of using mktemp.
The printed `results.tar.gz` includes the deployment files and diagnostics.

## Calibrate several team sizes

Run the same build and environment as above. A sweep runs one process group
at a time with OMP_NUM_THREADS and OMP_THREAD_LIMIT set to the requested count
and OMP_DYNAMIC disabled. Each group has its own fingerprint and profile.

```bash
OUT=$(mktemp -d /tmp/mdtensor-teams.XXXXXXXX)
python3 -B tools/tuning/tune_threads.py smoke --threads 1 2 4 --output "$OUT"
# After an interruption, use the printed command with the same settings.
python3 -B tools/tuning/tune_threads.py smoke --threads 1 2 4 --output "$OUT" --resume
```

Use a new directory for `full`. Keep the requested order on resume.
`index.json` records fingerprints and file digests. `fastest.csv` ranks
measured medians at common workloads against the fastest plain AUTO across
the same teams. These are descriptive minima and may be noisy. They never
approve new entries, combine profiles or change the process thread count.
Pick a team for the application's workload before initialization. Load that
team's directory with the same environment and build identity. The outer
archive contains each team's deployment files and a nested results archive.

## Measure the deployed executor

The wrapper passes the completed dynamic profile to the miss benchmark.
It samples each observed combination of direct and prepared hit status,
including fallback. Full also checks the small lengths available in the
audit. Each case compares public add, context add, prepared execution and
the callback supplied by `with_executor` in randomized order. The observed
label for the void executor is verified with the same plan before timing.
`executor/summary.json` reports hit counts, medians and ratios.
`executor/raw.json` contains the individual reports. Zero prepared hits
means only fallback was tested. This warm loop diagnostic includes neither
plan creation nor executor selection and never changes approvals.

```bash
python3 -B tools/tuning/benchmark_executor.py bazel-bin/benchmarks/math/add/miss \
    --profile-dir "$OUT/dynamic" --output "$OUT/executor"
```

Here and below, OUT denotes a single run directory, such as a sweep's
`threads-4` directory. The unconfigured miss binary is still available
separately.

## Compare missed plans

The separate miss target times the loop body on ten lengths from 1 to 128
with no selected backend. It uses identical inputs for plain public add,
direct context, prepared execution and the executor passed to the caller's
loop. It discards all decisions and excludes plan creation and loop selection.
Check the medians and variability on an idle machine. This diagnostic does
not change the calibrated table or the wrapper's inputs.

```bash
bazelisk build -c opt //benchmarks/math/add:miss
env -u MDTENSOR_TUNING_PROFILE bazel-bin/benchmarks/math/add/miss --strict --benchmark_repetitions=7 \
    --benchmark_enable_random_interleaving=true --benchmark_min_time=0.05s \
    --benchmark_out_format=json --benchmark_out=/tmp/add-miss.json
```

## Choose a schedule once per group

The wrapper runs the dynamic and static stages, then measures whole groups
of calls in separate processes. Full uses 1, 2, 4, 8, 16 and 32 operations
after setup or a 100, 1000 or 10000 microsecond pause at lengths 12288,
32768, 65536, 131071, 131072 and 262144. Smoke uses 1 and 4 operations at
lengths 12288 and 131072 after setup or a 1000 microsecond pause.
For a custom grid, use a fresh output directory and an explicit build identity.

```bash
python3 -B tools/tuning/tune_bursts.py bazel-bin/benchmarks/math/add/main \
    --output "$OUT/custom" --steady "$OUT/dynamic" \
    --calls 1 2 4 8 16 32 --gaps-us 0 100 1000 10000 \
    --sizes 12288 32768 65536 131071 131072 262144
```

Use `--steady` only with a completed dynamic steady run from the same binary,
flags and runtime. Without it the schedule has no steady key. The wrapper
adds it when the dynamic objective is steady. Changing the single-call
probe duration does not change the burst grid. A zero gap identifies the
first group after setup. For a positive gap each process runs the same
untimed public AUTO warmup, checks output and sleeps before measurement.
The requested sleep duration can differ from the actual pause.

Each process times a group once. The seven Google Benchmark rows carry
the same group counters. The decision uses the measured group duration
plus one measured plan construction for prepared execution. It excludes
sleep, environment probing and schedule selection. The same paired gates
and independent audit apply at each exact combination of length, scope,
gap and count. Only approved exact sizes may be used for finite groups.

Inspect `bursts/costs.csv` for measured group totals, cost per call, speedups
and decisions. The OpenMP prediction uses the measured discovery median
for the exact length, gap and call count. Other backends use the first
operation plus (calls - 1) times the steady discovery median. A miss uses
the AUTO request. For the prepared scope add one setup from independent
seeds 11, 13 and 15. `linear_ns` keeps the old estimator for comparison.
`error_pct` and `linear_error_pct` are signed errors relative to the final
audited total. Unavailable forecasts stay blank. These forecasts are
conditional on the selected backend and never authorize an override.
The `approved_counts`
in `bursts/profile.json` list measured wins and can have gaps.

```cpp
#include <string_view>
#include "mdtensor/mdtensor.hpp"

namespace mt = mdtensor::tuning;

auto configure_schedule(std::string_view build_id) {
    return mt::AddSchedule::load("bursts/schedule.bin", mt::probe_environment(build_id));
}

template <class V>
void run_four(const mt::AddSchedule &schedule, const V &a, const V &b, V &out) {
    const auto &ctx = schedule.select(mt::AddWorkload::after_idle(1000, 4));
    auto plan = ctx.prepare_add(mdtensor::exec::balanced, a, b, out);
    plan.with_executor([&](auto execute) {
        for (int i = 0; i < 4; ++i)
            execute(a, b, out);
    });
}
```

Choose `AddWorkload::first(k)` for the first group and `AddWorkload::steady()`
for sustained work. The caller supplies these hints. Keep the schedule alive
and stationary while using its borrowed context. A plan owns its choice.
A missing key uses AUTO, including any normal AUTO OpenMP decision. No
nearest key or automatic steady fallback is used. `contains` checks the key
only. Check the returned decision from `execute` or `ctx.add` to observe hits.

For loops that do not need decisions, `with_executor` invokes the callback
once. An unselected plan passes ordinary public add to the loop. A selected
plan rechecks eligibility on each execution. The benchmark times the
decision-returning API. Nested execution bypasses tuning and uses the packed
AUTO path when eligible, preserving ordinary alias and shape handling.

## Bind an ordered lazy expression

`bursts/plan.bin` contains the validated schedule and exact costs for
approved scopes. For steady work, compare per-call audited medians. Finite
work uses the group forecast including one setup when applicable. If both
scopes pass, their backend forecasts alone would systematically prefer
direct calls. Compare the separate matched group medians in
`scope_group_ns` instead. The extra probes use the setup seeds and alternate
order. They have no effect on holdout, final audits or forecast errors.
An unavailable single-scope forecast uses that exact audited total.
`python3 -B tools/tuning/export_plan.py "$OUT"` rebuilds the deployment
file from completed measurements.

```cpp
#include <string>
#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;
namespace mt = md::tuning;
using V = md::tensor<float, md::dims<1>>;

void example(const std::string &run, const std::string &build_id,
             const V &a, const V &b, const V &c, V &out) {
    const auto env = mt::probe_environment(build_id);
    auto model = mt::AddPlanner::load(run + "/bursts/plan.bin", env);
    // For a sweep use mt::AddPlanner::load_for_team(sweep_root, env).
    const auto expr = md::lazy::add(md::lazy::add(a, b), c);
    auto plan = md::lazy::prepare(model, mt::AddWorkload::first(4), expr, out);
    for (int i = 0; i < 4; ++i)
        plan.execute();
}
```

Build expressions from live lvalue owners or direct views of dynamic
rank-one contiguous layout_right float32 vectors. The writable output and
all leaf objects and backing storage must remain valid through execution.
Temporary subexpressions are copied. Temporary leaves are rejected.
The explicit API leaves ordinary operators untouched. All lengths must match.
The plan checks lengths before writing and permits equal-length rebinding.
Aliasing falls back to ordinary protected addition, which may stage copies.
A plan owns scratch for intermediate results, keeps the required context
alive, and may be executed repeatedly by one caller at a time. Build separate
plans for concurrent executions. To evaluate once without a profile use
`md::lazy::eval(expr, out)`.

A finite workload counts **expression evaluations**. The example plans
eight unfused additions over four evaluations. `after_idle` uses the same
rule. For sustained work use `steady()`. Missing exact costs, an invalid
environment at load, or more than 1024 finite kernel calls select ordinary
AUTO. `route()` reports the planned scope. The underlying calls still check
eligibility and worker state. An accepted isolated add does not guarantee a
speedup for a chain with different data reuse. No reassociation, fusion,
broadcasting, or GPU cost inference takes place.

`lazy.json` compares the warm planned expression with two ordinary adds
using preallocated scratch. The timing covers one chain of two operations.
Route counters 0, 1 and 2 denote automatic, direct and prepared. The wrapper
runs this steady diagnostic even when only finite workload keys exist, in
which case it measures fallback. Check individual rows and medians.

## Joint expression calibration

Use `md::lazy::add`, `subtract`, `multiply`, `divide` and `sin` to build
ordered expressions on equal-length, contiguous rank-one float32 vectors.
All leaves are lvalue owners or direct views, with the same lifetime rules
as the add planner. Each arithmetic node produces a float32 intermediate.
In particular `add(multiply(a,b),c)` rounds the product before adding `c`.

For a single evaluation use `md::lazy::eval(expr, out)`. A fixed output
with 1 through 64 elements uses a single bounded result snapshot, including
for shifted overlap. Larger or dynamic outputs use ordinary operations with
scratch storage. Fixed operands never use a dynamic tuning profile.
`lazy::prepare(AddPlanner, ...)` still accepts only dynamic addition trees.

For repeated dynamic work, use the whole-expression tuner. It compares
preallocated public AUTO calls with direct, prepared and fused loops.
A fused loop reads all its operands per lane, uses no intermediate vector,
and enters at most one parallel region. The table holds the complete
expression's choice of backend and worker count. It leaves ordinary
elementwise AUTO and the caller's OpenMP settings unchanged.

| Key | Expression |
|---:|---|
| 56 | `(a+b)+c` |
| 52 | `a+(b+c)` |
| 228 | `(a+b)+(c+d)` |
| 76801 | `(a*b)+c` |
| 6359041 | `(a+(b-c))/d` |
| 13441 | `sin(a+b)` |
| 631169 | `sin(a)+(b*c)` |

Build on the deployment machine and use the same flags and worker cap
in your application. With GCC and OpenMP, the following commands use a
maximum of eight workers. Choose fresh output directories. Use
`--threads 1` for a build without mdtensor OpenMP support.

```bash
bazelisk build -c opt //benchmarks/math/add:expression
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 OMP_DYNAMIC=FALSE
export MDTENSOR_BENCHMARK_FLAGS="rev=$(git rev-parse HEAD) expr-v7 -std=c++20 -O3 -DNDEBUG -funroll-loops -march=native -fopenmp"
python3 -B tools/tuning/tune_expression.py smoke --output /tmp/expr-smoke \
    --threads 1 2 4 8 --sizes 7 40960 57344 --probe-gaps
python3 -B tools/tuning/tune_expression.py full --output /tmp/expr-full \
    --threads 1 2 4 8 --probe-gaps
```

Smoke checks integration. Deploy only after a full run on representative
lengths. Use `--keys 56 52 228` for the original three trees or `--sizes`
to include your actual lengths. Add `--resume` to the original command
to revalidate and reuse compatible measurements. Start a fresh run after
a source, executable, environment or option change. The result archive
includes the raw trials, checkpoint, candidates, selection and profile.

```cpp
#include <string_view>
#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;
using Vector = md::tensor<float, md::dims<1>>;

auto configure(std::string_view build_id, const Vector &a, const Vector &b,
               const Vector &c, Vector &out) {
    const auto env = md::tuning::probe_environment(build_id);
    const auto model = md::tuning::ExpressionModel::load(
        "/tmp/expr-full/expression.bin", env);
    auto expr = md::lazy::add(md::lazy::multiply(a, b), c);
    return md::lazy::optimize(model, expr, out);
}
```

Pass the complete build identity as `build_id`. Keep the four vector
objects alive and call `plan.execute()` repeatedly on the returned plan.
The return value is the selected team size or zero for ordinary execution
or an undersized team. A changed length throws before writing. Aliasing,
a missing choice, a changed execution environment or an invalid model
falls back to ordinary evaluation. Fallback may allocate. Inspect
`model.valid()` at initialization if an application requires a loaded table.
The measurements cover warm execution only and exclude setup.

By default only exact lengths qualify. With `--probe-gaps` two neighboring
measured lengths must select the same route, backend and team. The lower
length must be at least 1024, the larger at most twice the smaller, and
both must be on the same side of the AUTO parallel threshold. Abrupt cost
changes block a proposal. Fresh seeds check the midpoint, both near-end
lengths for gaps of at least 8 and both quartiles for gaps of at least 4096.
Every probe must pass. A failing deployed anchor removes its adjacent
intervals. A failing interior removes the whole interval. Each audit
rechecks every original length and all probes with the same model.
Probing cannot guarantee improvement at every interior length.

`selection.csv` reports the original grid. See `profile.json` for
`intervals`, `interior` and `audits`. The paired speedup uses the median of
within-seed time ratios. A hit needs at least 80% wins, no regression over
10% and the requested gain after a dispersion penalty. Scores for one
length never become measured costs for a different length.

`MDTEXP01` remains readable. Pure addition keys retain their preorder bits.
Mixed keys start with a one, encode each preorder token in three bits
(leaf 0, add 1, subtract 2, multiply 3, divide 4, sin 5), and end with a one.
A mixed tree fits up to 20 tokens, including leaves. Oversized trees use
ordinary evaluation. Only a table with approved intervals uses `MDTEXP02`.
In each 48-byte record its word at offset 28 is zero or the last covered
interior length before the next anchor. Both alternatives at an anchor
must agree on the bound. Recalibrate when the build changes.

### Independent branch benchmark

```bash
OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE bazelisk run -c opt \
    //benchmarks/math/add:branches -- --strict --benchmark_min_time=0.02s \
    --benchmark_repetitions=5 --benchmark_enable_random_interleaving=true
```

This diagnostic compares sequential execution, a thread created and joined
on every call, a persistent worker, and a two-thread OpenMP team for
`sum(a+b) * sum(c+d)`. Each branch uses the same native kernels and its own
scratch buffer. The caller runs one branch. Startup of the persistent
worker is outside the timed loop. These timings do not select library
backends or start background workers in application code.

## Single-profile objectives

`MDTENSOR_TUNING_OBJECTIVE` selects a single dynamic objective per run.
Use separate output directories and contexts for different objectives.
The application chooses a context before a workload. No clock, sleep,
sampling or file lookup is added to the library execution path.

| State | Measurement per process |
|---|---|
| steady (default) | Median of the last four of seven wall-clock repetition means |
| initial | First repetition mean, including many operations |
| first_call | One operation after input, environment and any plan setup |
| idle | One operation after the configured sleep, excluding sleep time |
| full | Median of all seven means, used for static selection |
| nested | Diagnostic AUTO fallback inside an active OpenMP team |

The team is probed at initialization. A first call does not include process
startup or cold team creation. Single-call measurements include timer noise.
The benchmark repeats a probe value on each iteration row. The tuner counts
it once per process. Nested AUTO probes require multiple workers and must
fall back to native or SIMD with no profile hit. Explicit discovery backend
requests have no nested probe. The dynamic idle duration comes from
`MDTENSOR_TUNING_IDLE_US` (default 1000 microseconds, maximum 1000000).
Setting it to 0 disables all single-call probes and leaves steady and initial
objectives available. Static runs always use full without single-call probes.

For example, calibrate after a 2 ms gap, or measure only selected lengths.

```bash
MDTENSOR_TUNING_OBJECTIVE=idle MDTENSOR_TUNING_IDLE_US=2000 \
    bash tools/tuning/benchmark_add.sh full

out=$(mktemp -d)
python3 -B tools/tuning/tune_add.py bazel-bin/benchmarks/math/add/main \
    --output "$out/dynamic" --objective steady --idle-us 1000 \
    --sizes 12 31 32 33 64 96 128 8192 16384 131071 131072 131073 \
    --exact-only --validate-all
```

The CLI also accepts `--resume`, `--progress-interval`, `--min-time` and
`--probe-budget`. Use the static binary with `--static` and its supported
sizes. Run the tuner separately for each deployment configuration.

## Interpret the measurements

Three rotated discovery rounds compare actual AUTO against native, SIMD
and eligible OpenMP. Per-state costs include the median, median absolute
deviation and wins. The best alternative to the selected AUTO backend
advances if the predicted saving reaches 10%. `--validate-all` bypasses
only this screening step.

At each dynamic holdout point the tuner rotates three processes per seed.
They use the same inputs for public AUTO, a measured hit, and a forced
miss in the same API with a valid empty profile. For each of five seeds
the decision ratio is tuned time divided by the faster reference time.
The median must be at most 0.90, at least four ratios must be below 1,
and none may exceed 1.10. Both individual reference comparisons are also
checked. Static candidates are compared with untuned static AUTO only.

Independent interior checks test each nonempty gap, with additional
quartile probes for wide gaps. Failed spans are split into exact candidates at measured anchors and
interior points that passed the relevant checks for that scope and backend.
The final table is audited with fresh seeds. Any pruning triggers another
audit. Miss-only points are measured after the hits pass. An empty table
is valid and retains AUTO. Interval probes sample the interior. They give
no performance guarantee at every unmeasured length.

The wrapper saves a `results.tar.gz` summary with all three stages.
The following files describe the dynamic and static stages.

| File | Contents |
|---|---|
| manifest.json | Environment and measurement settings |
| samples.jsonl | One record per validated process, with wall times, probes, costs and control flag |
| profile.json | Per-state models and crossovers, holdout, interiors, audits, final intervals and offline piecewise linear costs for the selected objective |
| validation.csv | Discovery, holdout, control rejection or initial acceptance by length and scope |
| final.csv | Selected backend, hit, public, instrumented, measured and control times, and paired ratios |
| states.csv | Final costs by state. Only approved rows authorize a hit. Nested rows always show fallback. |
| progress.json | Status, stage, size, report and replay counts, elapsed time and stage ETA |
| profile.bin, machine_profile.hpp | Identical approved table for runtime or compile-time loading |

`plain_ns` measures the public call. `baseline_ns` includes backend observation.
`control_ns` is the same-scope miss. `speedup` and `control_speedup` are
reciprocals of median paired ratios. Plan construction is measured separately
in batches of 128. `break_even_calls` divides median preparation cost by
median per-call saving against public AUTO, rounding up. `break_even_vs_direct`
uses the final direct context call. No saving yields a blank value. Treat
amortization as an estimate for repeated use. Review actual workload latency
before deploying a profile.

## Load at initialization

```cpp
#include <string_view>
#include <utility>
#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;

auto configure_add(std::string_view build_id) {
    const auto env = md::tuning::probe_environment(build_id);
    auto profile = md::tuning::Profile::load("dynamic/profile.bin", env);
    return md::tuning::make_context(std::move(profile), env);
}
```

Call `ctx.add(md::exec::balanced, a, b, out)` or create a plan once with
`auto plan = ctx.prepare_add(md::exec::balanced, a, b, out)`. Use
`plan.has_selection()` before a loop and check `plan.execute(a,b,out).hit`
for the actual decision. A failed `try_execute` leaves the output untouched.
Fallback handles shape errors and alias staging. Plans own no tensors.

For a static-length application, add the output directory to the include
search path and build the following code with the same flags.

```cpp
#include <string_view>
#include "mdtensor/mdtensor.hpp"
#include "static/machine_profile.hpp"

auto configure_static_add(std::string_view build_id) {
    namespace mt = mdtensor::tuning;
    return mt::make_static_context<mt::machine_profile>(mt::probe_environment(build_id));
}
```

Rebuild when the static header changes. Use the same `ctx.add` syntax for
static operands. The generated headers share a symbol, so use the dynamic
binary file when loading both profiles in one translation unit. Probing
supports Linux x86 with SSE and AArch64. Recreate contexts and plans after
changes to placement, runtime or worker FP controls. Execution checks the
caller's FP mode, worker count, dynamic mode and parallel state.

## Compatibility

The [decoder](../../mdtensor/core/dispatch/profile.hpp) retains the
`MDTADD02` little-endian layout with a 64-bit fingerprint, 32-bit worker
count and 32-bit record count. Each record stores inclusive 64-bit lower
and upper bounds, a 32-bit scope (1 direct, 2 prepared, 3 static) and a
32-bit backend (1 native, 2 SIMD, 3 OpenMP). Up to 65536 records are sorted
by scope and length. A trailing CRC32 covers the preceding bytes. The
add-v5 environment fingerprint invalidates earlier calibration results.
Recalibrate on each target. The selected objective is recorded in the
manifest and JSON, so label the profile files when moving them.

The [schedule decoder](../../mdtensor/add_schedule.hpp) accepts up to 16 MiB.
`MDTSEQ01` uses the same header fields with a block count between 1 and 128.
Each block holds three little-endian 32-bit integers for call count, gap in
microseconds and byte length, followed by a complete dynamic `MDTADD02` table.
Sort uniquely by gap then count. Zero for both means steady. Positive counts
up to 1024 represent finite groups with gaps from 0 to 1000000. A final CRC32
covers the complete schedule before the checksum. An invalid block rejects
the schedule as a whole.


The [lazy planner](../../mdtensor/add_planner.hpp) accepts up to 32 MiB.
`MDTPLN01` holds the byte length of the embedded schedule and a cost count
(both uint32), the complete `MDTSEQ01` bytes, then sorted unique records
`(idle_us:u32, calls:u32, n:u64, direct_ps:u64, prepared_ps:u64)` and a final
CRC32. Fields are little-endian. Zero marks an absent scope. At least one
cost must be present and each present scope must have an approved record
in the embedded schedule. Exact ties prefer direct execution.
