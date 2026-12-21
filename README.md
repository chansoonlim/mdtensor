[English](./README.md) | [한국어](./README-ko.md) | [日本語](./README-jp.md) | [简体中文](./README-cn.md)

# mdtensor — A C++ Tensor Library with a NumPy-Style API

**mdtensor** is a header-only C++20 tensor library with a NumPy-style interface. It uses [mdspan](https://en.cppreference.com/w/cpp/container/mdspan) for non-owning views of external memory and [Kokkos mdarray](https://github.com/kokkos/mdspan/blob/stable/include/experimental/mdarray) for tensors that own their data. When the rank and extents are known at compile time, the compiler can specialize operations for that shape. The compiler can also evaluate constant expressions at compile time.

> mdtensor is experimental. Its public API and internal implementation may change as development continues.

---

## Why build another numerical computing library?

NumPy uses vectorization and broadcasting to express multidimensional array operations concisely. This reduces the overhead of explicit Python loops and lets NumPy perform the work in optimized routines.

In my robotics research, I have spent many years porting algorithms from Python to C++ or C to make them run faster on PCs and microcontrollers (MCUs). Even with tools such as PyPy and Numba, performance requirements and deployment constraints often led me to reimplement algorithms in C++ and check the results against the Python versions. Taking advantage of SIMD or parallel execution on CPUs and GPUs required additional optimization work.

Introduced in C++23, [`std::mdspan`](https://en.cppreference.com/w/cpp/container/mdspan) provides a standard way to represent a non-owning view of multidimensional data. The number of axes (the rank) is fixed at compile time. The size of each axis (its extent) can also be specified at compile time. This information helps the compiler analyze multidimensional operations and apply optimizations such as loop unrolling. My experiments have shown how these properties can help the compiler optimize numerical code.

Vectorization has also substantially reduced execution times in robotics. For example, [Motions in Microseconds via Vectorized Sampling-Based Planning](https://arxiv.org/abs/2309.14545) shows how vectorizing tasks such as forward kinematics and collision checking can bring motion planning times down to microseconds.

I started mdtensor to combine the concise notation of NumPy-style multidimensional array operations with the performance that C++ can offer through compile-time computation and hardware acceleration. My first priority is robotics algorithms with real-time performance requirements. To make the library useful in other fields as well, I am implementing core NumPy functionality and releasing mdtensor under the Apache License 2.0.

GPT Astra 6.3 made me more optimistic about the role of AI in writing and optimizing code. I see numerical libraries as particularly well suited to repeated cycles of AI-assisted implementation, verification, and optimization because tests can specify the mathematical meaning and expected results of each operation precisely.

Guided by the development principles below, we use AI to explore different ways to implement each operation. We refine these implementations by testing for correctness and benchmarking performance.

The long-term goal is to let users express algorithms in concise code that reads much like mathematical notation. The library would then analyze the structure of the operations and the properties of the data, choose an efficient way to perform the computation, and execute it.

---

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

---

## Quick example ([Run on Godbolt 😃](https://godbolt.org/z/bPzEoj451))

### Compile-time addition with broadcasting

```cpp
#include <iostream>

#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;
using namespace md::operators;

int main() {
    constexpr auto a = md::full<int>(md::extents<std::size_t, 3, 1, 2>{}, 1);
    constexpr auto b = md::full<int>(md::extents<std::size_t, 2, 1>{}, 2);
    constexpr auto c = a + b;

    std::cout << "a extents: " << a.extents() << std::endl;
    std::cout << "a: " << a << std::endl << std::endl;

    std::cout << "b extents: " << b.extents() << std::endl;
    std::cout << "b: " << b << std::endl << std::endl;

    std::cout << "c extents: " << c.extents() << std::endl;
    std::cout << "c: " << c << std::endl;

    static_assert(md::all(c == md::full<int>(md::extents<std::size_t, 3, 2, 2>{}, 3)));
}
```

Output

```text
a extents: (3, 1, 2)
a: [[[1, 1]], [[1, 1]], [[1, 1]]]

b extents: (2, 1)
b: [[2], [2]]

c extents: (3, 2, 2)
c: [[[3, 3], [3, 3]], [[3, 3], [3, 3]], [[3, 3], [3, 3]]]
```

### Execution policy and output storage

Pass a policy as the first argument to select accuracy and backend at compile time. Omitting it selects `BALANCED` and `AUTO`. The following example uses a separate output buffer.

```cpp
constexpr auto control = md::exec::fast.on<md::Backend::NATIVE>();
auto out = md::empty<double>(md::extents<std::size_t, 3, 2, 2>{});
(void)md::add<double>(control, a, b, md::noalias(out));
```

Use a bare output for automatic overlap checks. Use `md::noalias(out)` only when the output is disjoint from the inputs. `md::always_copy(out)` requests input snapshots. Check the validity flag before using a result from `solve`, `inv` or `cholesky`. For these operations, `BALANCED` can retry difficult inputs with the `ACCURATE` algorithm. `FAST` can reject a valid input to avoid that cost. Use `md::exec::accurate` to request the previous default explicitly. See [AGENTS.md](AGENTS.md) for details.

---

## Implemented APIs by module

| Module | mdtensor API | Related NumPy and SciPy functions |
|---|---|---|
| Creation | [`empty`](mdtensor/creation/empty.hpp), [`empty_like`](mdtensor/creation/empty_like.hpp), [`eye`](mdtensor/creation/eye.hpp), [`ones`](mdtensor/creation/ones.hpp), [`ones_like`](mdtensor/creation/ones_like.hpp), [`zeros`](mdtensor/creation/zeros.hpp), [`zeros_like`](mdtensor/creation/zeros_like.hpp), [`nans`](mdtensor/creation/nans.hpp), [`nans_like`](mdtensor/creation/nans_like.hpp), [`full`](mdtensor/creation/full.hpp), [`full_like`](mdtensor/creation/full_like.hpp), [`copy`](mdtensor/creation/copy.hpp), [`arange`](mdtensor/creation/arange.hpp), [`linspace`](mdtensor/creation/linspace.hpp) | [`np.empty`](https://numpy.org/doc/stable/reference/generated/numpy.empty.html), [`np.empty_like`](https://numpy.org/doc/stable/reference/generated/numpy.empty_like.html), [`np.eye`](https://numpy.org/doc/stable/reference/generated/numpy.eye.html), [`np.ones`](https://numpy.org/doc/stable/reference/generated/numpy.ones.html), [`np.ones_like`](https://numpy.org/doc/stable/reference/generated/numpy.ones_like.html), [`np.zeros`](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html), [`np.zeros_like`](https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html), [`np.full`](https://numpy.org/doc/stable/reference/generated/numpy.full.html), [`np.full_like`](https://numpy.org/doc/stable/reference/generated/numpy.full_like.html), [`np.copy`](https://numpy.org/doc/stable/reference/generated/numpy.copy.html), [`np.arange`](https://numpy.org/doc/stable/reference/generated/numpy.arange.html), [`np.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html) |
| Manipulation | [`copyto`](mdtensor/manipulation/copyto.hpp), [`reshape`](mdtensor/manipulation/reshape.hpp), [`flatten`](mdtensor/manipulation/flatten.hpp), [`transpose`](mdtensor/manipulation/transpose.hpp), [`broadcast`](mdtensor/manipulation/broadcast.hpp), [`broadcast_to`](mdtensor/manipulation/broadcast_to.hpp), [`expand_dims`](mdtensor/manipulation/expand_dims.hpp), [`concatenate`](mdtensor/manipulation/concatenate.hpp) | [`np.copyto`](https://numpy.org/doc/stable/reference/generated/numpy.copyto.html), [`np.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html), [`ndarray.flatten`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flatten.html), [`np.transpose`](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html), [`np.broadcast_arrays`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_arrays.html), [`np.broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html), [`np.expand_dims`](https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html), [`np.concatenate`](https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html) |
| Bitwise | [`bitwise_and`](mdtensor/bitwise/bitwise_and.hpp), [`bitwise_or`](mdtensor/bitwise/bitwise_or.hpp), [`bitwise_xor`](mdtensor/bitwise/bitwise_xor.hpp), [`invert`](mdtensor/bitwise/invert.hpp), [`left_shift`](mdtensor/bitwise/left_shift.hpp), [`right_shift`](mdtensor/bitwise/right_shift.hpp) | [`np.bitwise_and`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_and.html), [`np.bitwise_or`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_or.html), [`np.bitwise_xor`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_xor.html), [`np.invert`](https://numpy.org/doc/stable/reference/generated/numpy.invert.html), [`np.left_shift`](https://numpy.org/doc/stable/reference/generated/numpy.left_shift.html), [`np.right_shift`](https://numpy.org/doc/stable/reference/generated/numpy.right_shift.html) |
| Logic | [`all`](mdtensor/logic/all.hpp), [`any`](mdtensor/logic/any.hpp), [`isfinite`](mdtensor/logic/isfinite.hpp), [`isinf`](mdtensor/logic/isinf.hpp), [`isnan`](mdtensor/logic/isnan.hpp), [`isneginf`](mdtensor/logic/isneginf.hpp), [`isposinf`](mdtensor/logic/isposinf.hpp), [`logical_and`](mdtensor/logic/logical_and.hpp), [`logical_or`](mdtensor/logic/logical_or.hpp), [`logical_not`](mdtensor/logic/logical_not.hpp), [`logical_xor`](mdtensor/logic/logical_xor.hpp), [`allclose`](mdtensor/logic/allclose.hpp), [`isclose`](mdtensor/logic/isclose.hpp), [`array_equal`](mdtensor/logic/array_equal.hpp), [`array_equiv`](mdtensor/logic/array_equiv.hpp), [`greater`](mdtensor/logic/greater.hpp), [`greater_equal`](mdtensor/logic/greater_equal.hpp), [`less`](mdtensor/logic/less.hpp), [`less_equal`](mdtensor/logic/less_equal.hpp), [`equal`](mdtensor/logic/equal.hpp), [`not_equal`](mdtensor/logic/not_equal.hpp) | [`np.all`](https://numpy.org/doc/stable/reference/generated/numpy.all.html), [`np.any`](https://numpy.org/doc/stable/reference/generated/numpy.any.html), [`np.isfinite`](https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html), [`np.isinf`](https://numpy.org/doc/stable/reference/generated/numpy.isinf.html), [`np.isnan`](https://numpy.org/doc/stable/reference/generated/numpy.isnan.html), [`np.isneginf`](https://numpy.org/doc/stable/reference/generated/numpy.isneginf.html), [`np.isposinf`](https://numpy.org/doc/stable/reference/generated/numpy.isposinf.html), [`np.logical_and`](https://numpy.org/doc/stable/reference/generated/numpy.logical_and.html), [`np.logical_or`](https://numpy.org/doc/stable/reference/generated/numpy.logical_or.html), [`np.logical_not`](https://numpy.org/doc/stable/reference/generated/numpy.logical_not.html), [`np.logical_xor`](https://numpy.org/doc/stable/reference/generated/numpy.logical_xor.html), [`np.allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html), [`np.isclose`](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html), [`np.array_equal`](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html), [`np.array_equiv`](https://numpy.org/doc/stable/reference/generated/numpy.array_equiv.html), [`np.greater`](https://numpy.org/doc/stable/reference/generated/numpy.greater.html), [`np.greater_equal`](https://numpy.org/doc/stable/reference/generated/numpy.greater_equal.html), [`np.less`](https://numpy.org/doc/stable/reference/generated/numpy.less.html), [`np.less_equal`](https://numpy.org/doc/stable/reference/generated/numpy.less_equal.html), [`np.equal`](https://numpy.org/doc/stable/reference/generated/numpy.equal.html), [`np.not_equal`](https://numpy.org/doc/stable/reference/generated/numpy.not_equal.html) |
| Math | [`sin`](mdtensor/math/sin.hpp), [`cos`](mdtensor/math/cos.hpp), [`tan`](mdtensor/math/tan.hpp), [`atan2`](mdtensor/math/atan2.hpp), [`deg2rad`](mdtensor/math/deg2rad.hpp), [`rad2deg`](mdtensor/math/rad2deg.hpp), [`sum`](mdtensor/math/sum.hpp), [`log`](mdtensor/math/log.hpp), [`add`](mdtensor/math/add.hpp), [`positive`](mdtensor/math/positive.hpp), [`negative`](mdtensor/math/negative.hpp), [`multiply`](mdtensor/math/multiply.hpp), [`divide`](mdtensor/math/divide.hpp), [`subtract`](mdtensor/math/subtract.hpp), [`remainder`](mdtensor/math/remainder.hpp), [`maximum`](mdtensor/math/maximum.hpp), [`max`](mdtensor/math/max.hpp), [`nanmax`](mdtensor/math/nanmax.hpp), [`minimum`](mdtensor/math/minimum.hpp), [`min`](mdtensor/math/min.hpp), [`nanmin`](mdtensor/math/nanmin.hpp), [`clip`](mdtensor/math/clip.hpp), [`sqrt`](mdtensor/math/sqrt.hpp), [`absolute`](mdtensor/math/absolute.hpp), [`sign`](mdtensor/math/sign.hpp) | [`np.sin`](https://numpy.org/doc/stable/reference/generated/numpy.sin.html), [`np.cos`](https://numpy.org/doc/stable/reference/generated/numpy.cos.html), [`np.tan`](https://numpy.org/doc/stable/reference/generated/numpy.tan.html), [`np.atan2`](https://numpy.org/doc/stable/reference/generated/numpy.atan2.html), [`np.deg2rad`](https://numpy.org/doc/stable/reference/generated/numpy.deg2rad.html), [`np.rad2deg`](https://numpy.org/doc/stable/reference/generated/numpy.rad2deg.html), [`np.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html), [`np.log`](https://numpy.org/doc/stable/reference/generated/numpy.log.html), [`np.add`](https://numpy.org/doc/stable/reference/generated/numpy.add.html), [`np.positive`](https://numpy.org/doc/stable/reference/generated/numpy.positive.html), [`np.negative`](https://numpy.org/doc/stable/reference/generated/numpy.negative.html), [`np.multiply`](https://numpy.org/doc/stable/reference/generated/numpy.multiply.html), [`np.divide`](https://numpy.org/doc/stable/reference/generated/numpy.divide.html), [`np.subtract`](https://numpy.org/doc/stable/reference/generated/numpy.subtract.html), [`np.remainder`](https://numpy.org/doc/stable/reference/generated/numpy.remainder.html), [`np.maximum`](https://numpy.org/doc/stable/reference/generated/numpy.maximum.html), [`np.max`](https://numpy.org/doc/stable/reference/generated/numpy.max.html), [`np.nanmax`](https://numpy.org/doc/stable/reference/generated/numpy.nanmax.html), [`np.minimum`](https://numpy.org/doc/stable/reference/generated/numpy.minimum.html), [`np.min`](https://numpy.org/doc/stable/reference/generated/numpy.min.html), [`np.nanmin`](https://numpy.org/doc/stable/reference/generated/numpy.nanmin.html), [`np.clip`](https://numpy.org/doc/stable/reference/generated/numpy.clip.html), [`np.sqrt`](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html), [`np.absolute`](https://numpy.org/doc/stable/reference/generated/numpy.absolute.html), [`np.sign`](https://numpy.org/doc/stable/reference/generated/numpy.sign.html) |
| Linear algebra | [`dot`](mdtensor/linalg/dot.hpp), [`matmul`](mdtensor/linalg/matmul.hpp), [`matvec`](mdtensor/linalg/matvec.hpp), [`vecmat`](mdtensor/linalg/vecmat.hpp), [`cholesky`](mdtensor/linalg/cholesky.hpp), [`norm`](mdtensor/linalg/norm.hpp), [`inv`](mdtensor/linalg/inv.hpp), [`lu`](mdtensor/linalg/lu.hpp), [`solve`](mdtensor/linalg/solve.hpp) | [`np.dot`](https://numpy.org/doc/stable/reference/generated/numpy.dot.html), [`np.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html), [`np.matvec`](https://numpy.org/doc/stable/reference/generated/numpy.matvec.html), [`np.vecmat`](https://numpy.org/doc/stable/reference/generated/numpy.vecmat.html), [`np.linalg.cholesky`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html), [`np.linalg.norm(x, axis=-1)`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html), [`np.linalg.inv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html), [`scipy.linalg.lu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu.html), [`np.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) |
| Random | [`rand`](mdtensor/random/rand.hpp), [`randint`](mdtensor/random/randint.hpp), [`uniform`](mdtensor/random/uniform.hpp) | [`np.random.rand`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.rand.html), [`np.random.randint`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.randint.html), [`np.random.uniform`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.uniform.html) |
| Utility | [`broadcast_extents`](mdtensor/util/broadcast_extents.hpp), [`fill`](mdtensor/util/fill.hpp), [`to_string`](mdtensor/util/to_string.hpp) | [`np.broadcast_shapes`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html), [`ndarray.fill`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.fill.html), [`np.array2string`](https://numpy.org/doc/stable/reference/generated/numpy.array2string.html) |

---

## Installation

mdtensor is a header-only library. It requires a compiler that supports C++20 or later. The repository’s Bazel build fetches Kokkos mdspan automatically.

If you compile directly, add the mdtensor repository root and the `include` directory of Kokkos mdspan to your compiler’s header search path. Then include the following header.

```cpp
#include "mdtensor/mdtensor.hpp"
```

If any translation unit includes Kokkos mdspan before mdtensor, define `MDSPAN_USE_PAREN_OPERATOR=1` project-wide before the first Kokkos include. This enables `operator()` while preserving support for multidimensional `operator[]` in C++23.

---

## Tests and benchmarks

The project uses [Bazel](https://bazel.build/). After installing Bazel, run the following commands from the repository root. In the development container built from `.devcontainer/dockerfile`, use the preinstalled `bazelisk` command in place of `bazel`.

### 1. Run the full test suite

```bash
bazel test tests/...
```

### 2. Run a sample benchmark for addition

```bash
bazel run benchmarks/math/add:main
```

---

## Roadmap

- Expand coverage of the NumPy API.
- Improve support for NumPy’s general broadcasting rules.
- Introduce lazy evaluation.
- Estimate computational cost at compile time and at runtime to select the most efficient execution backend, such as SIMD or parallel execution on CPUs or GPUs.

---

## Contributing

My own use cases currently guide most changes to the API and the framework. To suggest a feature or improvement, please open an issue or submit a pull request.

See [AGENTS.md](AGENTS.md) for public API behavior and verification procedures. When introducing behavior that differs from NumPy’s, document the rationale and include regression tests. For performance improvements, report the input conditions, build options, execution backend, and measurement results.

---

## License

mdtensor is distributed under the Apache License 2.0. See [`LICENSE`](LICENSE) for details.

mdtensor includes code derived from CTMD v0.16.1, released on August 19, 2025. CTMD was developed by Chan-Soon Lim at Uon Robotics and released under the Apache License 2.0. Since then, mdtensor has undergone substantial changes, including a reworked framework and an expanded API.

Uon Robotics retains the copyright to the original CTMD code. Chan-Soon Lim maintains the modifications and extensions in mdtensor.
