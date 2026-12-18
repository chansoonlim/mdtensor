[English](./README.md) · [한국어](./README-ko.md)

# mdtensor

**mdtensor** is a header-only C++20 library for NumPy-style array operations. You can run the same calculation on an owning tensor or a view over an existing buffer. The rank is fixed at compile time. Each dimension can have a fixed or runtime size.

The project grew out of porting robotics algorithms from Python to C++ for PCs and microcontrollers. The goal is to keep the broadcasting rules of a NumPy prototype while giving the C++ caller control over storage, output reuse, and evaluation at compile time.

> mdtensor is experimental. Public APIs and backend support may change.

## Quick start

Suppose two samples each contain three sensor readings. Subtract one bias per channel, then sum each channel across samples. The vector of shape `(3,)` broadcasts across both rows of the `(2, 3)` tensor. The compiler checks the result with `static_assert`.

```cpp
#include <cstddef>
#include <iostream>
#include <utility>
#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;

int main() {
    using namespace md::operators;
    using Samples = md::extents<std::size_t, 2, 3>;
    using Channels = md::extents<std::size_t, 3>;

    constexpr md::tensor<int, Samples> raw{{12, 20, 35, 14, 19, 37}};
    constexpr md::tensor<int, Channels> bias{{10, 20, 30}};
    constexpr auto corrected = raw - bias;
    constexpr auto totals = md::sum(corrected, std::index_sequence<0>{});

    static_assert(totals(0) == 6 && totals(1) == -1 && totals(2) == 12);
    std::cout << md::to_string(corrected) << '\n';
    std::cout << md::to_string(totals) << '\n';
}
```

```text
[[2, 0, 5], [4, -1, 7]]
[6, -1, 12]
```

`raw - bias` calls `md::subtract(raw, bias)`. The named functions work without importing `md::operators`. For another example, see the [broadcasting demo on Godbolt](https://godbolt.org/z/hr77doW34).

## Build with C++20

The repository uses the [Kokkos mdspan implementation](https://github.com/kokkos/mdspan/tree/9ceface91483775a6c74d06ebf717bbb2768452f) of `std::experimental::mdspan` and `std::experimental::mdarray`. [MODULE.bazel](MODULE.bazel) pins mdspan 0.6.0 and sets `MDSPAN_USE_BRACKET_OPERATOR=0` for indexing with `a(i, j)`.

For a direct build, save the example as `example.cpp` in the repository root. Set `MDSPAN_ROOT` to the Kokkos mdspan checkout containing `include/experimental/mdspan` and `include/experimental/mdarray`.

```bash
g++ -std=c++20 -O2 -DMDSPAN_USE_BRACKET_OPERATOR=0 -I. -I"$MDSPAN_ROOT/include" example.cpp -o example
./example
```

To generate a single mdtensor header, run the following command from the repository root. Use `#include "mdtensor.hpp"` in your program and keep the same Kokkos include path and compiler definition.

```bash
python3 make_single_header.py mdtensor/mdtensor.hpp > mdtensor.hpp
```

## Tensors, views, and operators

| Type or operation | Storage and behavior |
|---|---|
| `md::tensor<T, md::extents<std::size_t, 2, 3>>` | Owns six elements in a `std::array`. |
| `md::tensor<T, md::dims<2>>` | Owns a runtime-sized matrix backed by a `std::vector`. Dynamic Boolean tensors store `std::int8_t` values. |
| `md::mdspan<T, Shape>` | Borrows storage. Keep the underlying buffer alive while using the view. |
| `md::submdspan`, `md::transpose`, `md::broadcast_to` | Return views. A broadcast view is read-only. |
| `md::reshape`, `md::flatten`, `md::copy` | By default, `reshape` can borrow a row-major input or make a copy. `flatten` and `copy` create independent storage. |

Use `using namespace md::operators;` inside a function to enable element-wise expressions. Expressions evaluate eagerly. For example, `a * b + c` can create an intermediate tensor.

- Arithmetic supports unary `+` and `-`, binary `+`, `-`, `*`, `/`, `%`, and their compound assignments. Use `md::matmul(a, b)` for a matrix product. Integer tensor division produces `double` by default. The destination of `/=` must be floating-point.
- Comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` produce masks. Use `md::array_equal` for exact equality or `md::allclose` for a tolerance check that returns one Boolean.
- Use `!`, `md::logical_and`, `md::logical_or`, and `md::logical_xor` for logical operations. Integer tensors also support `&`, `|`, `^`, `~`, `<<`, `>>`, and the corresponding binary compound assignments.

## In-place operations and overlapping views

In this example, `src` and `dst` share two elements. With the default policy, `dst += src` uses the original values of `src`. The second operation has a separate output buffer, so it can safely use `md::noalias`. The mask leaves the first output element at zero.

```cpp
#include <cassert>
#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;

int main() {
    using namespace md::operators;
    using View = md::mdspan<int, md::dims<1>>;

    int data[] = {1, 2, 3, 4};
    View src(data, 3);
    View dst(data + 1, 3);

    dst += src;
    assert(data[0] == 1 && data[1] == 3 && data[2] == 5 && data[3] == 7);

    auto out = md::zeros<int>(3);
    const auto mask = dst > 3;
    const auto result = md::multiply(dst, 2, md::noalias(out), mask);
    assert(result(0) == 0 && result(1) == 10 && result(2) == 14);
}
```

For element-wise functions such as `md::multiply(a, b, out, where)`, the inputs and mask can broadcast to the output shape. The destination must already have the required shape. Initialize `out` if you need specific values at masked-off positions. Initialize scalar inputs even when the mask is false, since an operation can read them before applying the mask. For a copy, the destination comes first in `md::copyto(dst, src, where)`.

### Choosing an alias policy

For supported operations, pass the policy on the output. The policy applies to the whole call, including other outputs.

| Policy | Output argument | Behavior |
|---|---|---|
| `md::AliasMode::AUTO` | `out` | Preserves arithmetic inputs when a write could affect a later read. Built-in element-wise kernels can update an identical mapping directly. |
| `md::AliasMode::NO_ALIAS` | `md::noalias(out)` | Skips overlap checks and protective copies. Use only when every output is disjoint from all inputs, masks, and other outputs. |
| `md::AliasMode::ALWAYS_COPY` | `md::always_copy(out)` | Snapshots arithmetic inputs even when their storage is separate. |

A reduction can write into its own input. Here each column sum includes the original value in the last row, which also holds the result.

```cpp
#include <cassert>
#include <cstddef>
#include <utility>
#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;

int main() {
    md::tensor<int, md::extents<std::size_t, 2, 2>> a{{1, 2, 3, 4}};
    auto last = md::submdspan(a, 1, md::full_extent);
    const auto sums = md::sum(a, std::index_sequence<0>{}, last);

    assert(sums(0) == 4 && sums(1) == 6);
    assert(a(0, 0) == 1 && a(0, 1) == 2);
    assert(a(1, 0) == 4 && a(1, 1) == 6);
}
```

For the same operation with forced copies, pass `md::always_copy(last)` in place of `last`. The [alias policy definitions](mdtensor/core/base/alias.hpp) also expose `md::with_alias_mode<Mode>(out)`.

- Keep distinct outputs disjoint. For example, `md::linalg::lu` checks the output views before writing under `AUTO` and `ALWAYS_COPY`. Mixing `NO_ALIAS` and `ALWAYS_COPY` in one call is a compile-time error.
- Overlap protection covers C++ arithmetic types. Avoid overlapping views of `std::complex<T>`, even with `ALWAYS_COPY`. A custom writable accessor must give distinct logical elements distinct storage. A failed operation can leave partial results in the destination.
- Protective copies can allocate memory. If a control loop has a fixed time budget, measure allocations with the shapes and layouts used in that loop. `NO_ALIAS` still permits algorithm-specific work buffers.

<details>
<summary>Writing custom batch and reduction kernels</summary>

In [`core::batch` and `core::batch_while`](mdtensor/core/ufunc/batch.hpp), use `std::integer_sequence<bool, true, false>{}` for one input followed by one output. Omitting these flags treats views with const elements as inputs and writable views as outputs. A `const mdspan<int, ...>` still has writable elements. Use explicit roles for a writable input view. [`core::reduce`](mdtensor/core/ufunc/reduce.hpp) also uses explicit roles. In `batch_while`, returning `false` from the callback stops the iteration.

</details>

## API reference

The table links to the implementations. The NumPy and SciPy links describe related operations. Signatures, return types, and edge cases can differ.

| Group | mdtensor | Related NumPy and SciPy functions |
|---|---|---|
| Creation | [`md::empty`](mdtensor/creation/empty.hpp), [`md::eye`](mdtensor/creation/eye.hpp), [`md::zeros`](mdtensor/creation/zeros.hpp), [`md::ones`](mdtensor/creation/ones.hpp), [`md::full`](mdtensor/creation/full.hpp), [`md::nans`](mdtensor/creation/nans.hpp) | [`np.empty`](https://numpy.org/doc/stable/reference/generated/numpy.empty.html), [`np.eye`](https://numpy.org/doc/stable/reference/generated/numpy.eye.html), [`np.zeros`](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html), [`np.ones`](https://numpy.org/doc/stable/reference/generated/numpy.ones.html), [`np.full`](https://numpy.org/doc/stable/reference/generated/numpy.full.html) |
| Shape-preserving creation | [`md::empty_like`](mdtensor/creation/empty_like.hpp), [`md::zeros_like`](mdtensor/creation/zeros_like.hpp), [`md::ones_like`](mdtensor/creation/ones_like.hpp), [`md::full_like`](mdtensor/creation/full_like.hpp), [`md::nans_like`](mdtensor/creation/nans_like.hpp) | [`np.empty_like`](https://numpy.org/doc/stable/reference/generated/numpy.empty_like.html), [`np.zeros_like`](https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html), [`np.ones_like`](https://numpy.org/doc/stable/reference/generated/numpy.ones_like.html), [`np.full_like`](https://numpy.org/doc/stable/reference/generated/numpy.full_like.html) |
| Sequences and copies | [`md::arange`](mdtensor/creation/arange.hpp), [`md::linspace`](mdtensor/creation/linspace.hpp), [`md::copy`](mdtensor/creation/copy.hpp) | [`np.arange`](https://numpy.org/doc/stable/reference/generated/numpy.arange.html), [`np.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html), [`np.copy`](https://numpy.org/doc/stable/reference/generated/numpy.copy.html) |
| Shape and layout | [`md::reshape`](mdtensor/manipulation/reshape.hpp), [`md::flatten`](mdtensor/manipulation/flatten.hpp), [`md::transpose`](mdtensor/manipulation/transpose.hpp), [`md::expand_dims`](mdtensor/manipulation/expand_dims.hpp) | [`np.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html), [`ndarray.flatten`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flatten.html), [`np.transpose`](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html), [`np.expand_dims`](https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html) |
| Combining arrays | [`md::broadcast`](mdtensor/manipulation/broadcast.hpp), [`md::broadcast_to`](mdtensor/manipulation/broadcast_to.hpp), [`md::concatenate`](mdtensor/manipulation/concatenate.hpp), [`md::copyto`](mdtensor/manipulation/copyto.hpp) | [`np.broadcast`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast.html), [`np.broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html), [`np.concatenate`](https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html), [`np.copyto`](https://numpy.org/doc/stable/reference/generated/numpy.copyto.html) |
| Arithmetic | [`md::add`](mdtensor/math/add.hpp), [`md::subtract`](mdtensor/math/subtract.hpp), [`md::multiply`](mdtensor/math/multiply.hpp), [`md::divide`](mdtensor/math/divide.hpp), [`md::remainder`](mdtensor/math/remainder.hpp) | [`np.add`](https://numpy.org/doc/stable/reference/generated/numpy.add.html), [`np.subtract`](https://numpy.org/doc/stable/reference/generated/numpy.subtract.html), [`np.multiply`](https://numpy.org/doc/stable/reference/generated/numpy.multiply.html), [`np.divide`](https://numpy.org/doc/stable/reference/generated/numpy.divide.html), [`np.remainder`](https://numpy.org/doc/stable/reference/generated/numpy.remainder.html) |
| Signs and magnitude | [`md::positive`](mdtensor/math/positive.hpp), [`md::negative`](mdtensor/math/negative.hpp), [`md::sign`](mdtensor/math/sign.hpp), [`md::absolute`](mdtensor/math/absolute.hpp) | [`np.positive`](https://numpy.org/doc/stable/reference/generated/numpy.positive.html), [`np.negative`](https://numpy.org/doc/stable/reference/generated/numpy.negative.html), [`np.sign`](https://numpy.org/doc/stable/reference/generated/numpy.sign.html), [`np.absolute`](https://numpy.org/doc/stable/reference/generated/numpy.absolute.html) |
| Math functions | [`md::sqrt`](mdtensor/math/sqrt.hpp), [`md::log`](mdtensor/math/log.hpp), [`md::sin`](mdtensor/math/sin.hpp), [`md::cos`](mdtensor/math/cos.hpp), [`md::tan`](mdtensor/math/tan.hpp), [`md::atan2`](mdtensor/math/atan2.hpp) | [`np.sqrt`](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html), [`np.log`](https://numpy.org/doc/stable/reference/generated/numpy.log.html), [`np.sin`](https://numpy.org/doc/stable/reference/generated/numpy.sin.html), [`np.cos`](https://numpy.org/doc/stable/reference/generated/numpy.cos.html), [`np.tan`](https://numpy.org/doc/stable/reference/generated/numpy.tan.html), [`np.atan2`](https://numpy.org/doc/stable/reference/generated/numpy.atan2.html) |
| Angle conversion | [`md::deg2rad`](mdtensor/math/deg2rad.hpp), [`md::rad2deg`](mdtensor/math/rad2deg.hpp) | [`np.deg2rad`](https://numpy.org/doc/stable/reference/generated/numpy.deg2rad.html), [`np.rad2deg`](https://numpy.org/doc/stable/reference/generated/numpy.rad2deg.html) |
| Element-wise bounds | [`md::minimum`](mdtensor/math/minimum.hpp), [`md::maximum`](mdtensor/math/maximum.hpp), [`md::clip`](mdtensor/math/clip.hpp) | [`np.minimum`](https://numpy.org/doc/stable/reference/generated/numpy.minimum.html), [`np.maximum`](https://numpy.org/doc/stable/reference/generated/numpy.maximum.html), [`np.clip`](https://numpy.org/doc/stable/reference/generated/numpy.clip.html) |
| Reductions | [`md::sum`](mdtensor/math/sum.hpp), [`md::min`](mdtensor/math/min.hpp), [`md::max`](mdtensor/math/max.hpp), [`md::nanmin`](mdtensor/math/nanmin.hpp), [`md::nanmax`](mdtensor/math/nanmax.hpp) | [`np.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html), [`np.min`](https://numpy.org/doc/stable/reference/generated/numpy.min.html), [`np.max`](https://numpy.org/doc/stable/reference/generated/numpy.max.html), [`np.nanmin`](https://numpy.org/doc/stable/reference/generated/numpy.nanmin.html), [`np.nanmax`](https://numpy.org/doc/stable/reference/generated/numpy.nanmax.html) |
| Comparison | [`md::equal`](mdtensor/logic/equal.hpp), [`md::not_equal`](mdtensor/logic/not_equal.hpp), [`md::greater`](mdtensor/logic/greater.hpp), [`md::greater_equal`](mdtensor/logic/greater_equal.hpp), [`md::less`](mdtensor/logic/less.hpp), [`md::less_equal`](mdtensor/logic/less_equal.hpp) | [`np.equal`](https://numpy.org/doc/stable/reference/generated/numpy.equal.html), [`np.not_equal`](https://numpy.org/doc/stable/reference/generated/numpy.not_equal.html), [`np.greater`](https://numpy.org/doc/stable/reference/generated/numpy.greater.html), [`np.greater_equal`](https://numpy.org/doc/stable/reference/generated/numpy.greater_equal.html), [`np.less`](https://numpy.org/doc/stable/reference/generated/numpy.less.html), [`np.less_equal`](https://numpy.org/doc/stable/reference/generated/numpy.less_equal.html) |
| Array comparisons | [`md::isclose`](mdtensor/logic/isclose.hpp), [`md::allclose`](mdtensor/logic/allclose.hpp), [`md::array_equal`](mdtensor/logic/array_equal.hpp), [`md::array_equiv`](mdtensor/logic/array_equiv.hpp) | [`np.isclose`](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html), [`np.allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html), [`np.array_equal`](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html), [`np.array_equiv`](https://numpy.org/doc/stable/reference/generated/numpy.array_equiv.html) |
| Classification | [`md::isfinite`](mdtensor/logic/isfinite.hpp), [`md::isnan`](mdtensor/logic/isnan.hpp), [`md::isinf`](mdtensor/logic/isinf.hpp), [`md::isneginf`](mdtensor/logic/isneginf.hpp), [`md::isposinf`](mdtensor/logic/isposinf.hpp) | [`np.isfinite`](https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html), [`np.isnan`](https://numpy.org/doc/stable/reference/generated/numpy.isnan.html), [`np.isinf`](https://numpy.org/doc/stable/reference/generated/numpy.isinf.html), [`np.isneginf`](https://numpy.org/doc/stable/reference/generated/numpy.isneginf.html), [`np.isposinf`](https://numpy.org/doc/stable/reference/generated/numpy.isposinf.html) |
| Logic | [`md::logical_and`](mdtensor/logic/logical_and.hpp), [`md::logical_or`](mdtensor/logic/logical_or.hpp), [`md::logical_xor`](mdtensor/logic/logical_xor.hpp), [`md::logical_not`](mdtensor/logic/logical_not.hpp), [`md::all`](mdtensor/logic/all.hpp), [`md::any`](mdtensor/logic/any.hpp) | [`np.logical_and`](https://numpy.org/doc/stable/reference/generated/numpy.logical_and.html), [`np.logical_or`](https://numpy.org/doc/stable/reference/generated/numpy.logical_or.html), [`np.logical_xor`](https://numpy.org/doc/stable/reference/generated/numpy.logical_xor.html), [`np.logical_not`](https://numpy.org/doc/stable/reference/generated/numpy.logical_not.html), [`np.all`](https://numpy.org/doc/stable/reference/generated/numpy.all.html), [`np.any`](https://numpy.org/doc/stable/reference/generated/numpy.any.html) |
| Bitwise | [`md::bitwise_and`](mdtensor/bitwise/bitwise_and.hpp), [`md::bitwise_or`](mdtensor/bitwise/bitwise_or.hpp), [`md::bitwise_xor`](mdtensor/bitwise/bitwise_xor.hpp), [`md::invert`](mdtensor/bitwise/invert.hpp) | [`np.bitwise_and`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_and.html), [`np.bitwise_or`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_or.html), [`np.bitwise_xor`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_xor.html), [`np.invert`](https://numpy.org/doc/stable/reference/generated/numpy.invert.html) |
| Bit shifts | [`md::left_shift`](mdtensor/bitwise/left_shift.hpp), [`md::right_shift`](mdtensor/bitwise/right_shift.hpp) | [`np.left_shift`](https://numpy.org/doc/stable/reference/generated/numpy.left_shift.html), [`np.right_shift`](https://numpy.org/doc/stable/reference/generated/numpy.right_shift.html) |
| Products | [`md::matmul`](mdtensor/linalg/matmul.hpp), [`md::matvec`](mdtensor/linalg/matvec.hpp), [`md::vecmat`](mdtensor/linalg/vecmat.hpp) | [`np.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html), [`np.matvec`](https://numpy.org/doc/stable/reference/generated/numpy.matvec.html), [`np.vecmat`](https://numpy.org/doc/stable/reference/generated/numpy.vecmat.html) |
| Linear algebra | [`md::linalg::cholesky`](mdtensor/linalg/cholesky.hpp), [`md::linalg::norm`](mdtensor/linalg/norm.hpp), [`md::linalg::inv`](mdtensor/linalg/inv.hpp), [`md::linalg::lu`](mdtensor/linalg/lu.hpp), [`md::linalg::solve`](mdtensor/linalg/solve.hpp) | [`np.linalg.cholesky`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html), [`np.linalg.norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html), [`np.linalg.inv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html), [`scipy.linalg.lu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu.html), [`np.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) |
| Random sampling | [`md::random::rand`](mdtensor/random/rand.hpp), [`md::random::randint`](mdtensor/random/randint.hpp), [`md::random::uniform`](mdtensor/random/uniform.hpp) | [`np.random.rand`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.rand.html), [`np.random.randint`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.randint.html), [`np.random.uniform`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.uniform.html) |
| Utilities | [`md::broadcast_extents`](mdtensor/util/broadcast_extents.hpp), [`md::fill`](mdtensor/util/fill.hpp), [`md::to_string`](mdtensor/util/to_string.hpp) | [`np.broadcast_shapes`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html), [`ndarray.fill`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.fill.html) |

## Backends, tests, and benchmarks

`md::Backend::AUTO` currently uses native batch execution. To select an optional backend, enable it at build time and request it on a supported operation.

- With GCC, `-fopenmp` enables `md::Backend::OPENMP` for parallel execution over the outermost batch axis.
- With Eigen headers on the include path, `-DMDTENSOR_USE_EIGEN` enables `md::Backend::EIGEN` for selected linear algebra operations. Output views must support the required Eigen mapping.

Run these commands from the repository root with [Bazelisk](https://github.com/bazelbuild/bazelisk). The single-header test requires the generated `mdtensor.hpp` described above.

```bash
bazelisk test //tests/...
bazelisk test --config=single-header //tests/...
bazelisk test --config=eigen //tests/...
bazelisk run //benchmarks/math/add:main
```

The [overlap tests](tests/core/alias/main.cpp) include multiple outputs. Further examples cover [early exit](tests/core/batch_while_alias/main.cpp), [strided views](tests/core/strided_alias/main.cpp), [masked operations](tests/core/masked_alias/main.cpp), [custom accessors](tests/core/accessor_alias/main.cpp), [reductions](tests/math/reduce_alias/main.cpp), and [linear algebra](tests/linalg/alias/main.cpp).

## Roadmap

- Extend NumPy API coverage and generalized broadcasting.
- Explore lazy evaluation and fusion of element-wise expressions.
- Investigate backend selection based on shape and workload, including SIMD and GPU execution.

For an example of vectorized computation in robotics, see [Motions in Microseconds via Vectorized Sampling-Based Planning](https://arxiv.org/abs/2309.14545).

## Contributing

This project is actively maintained, although new APIs and framework changes are currently driven primarily by the author's needs. Feel free to open an issue or pull request if you are interested in developing new APIs, improving the framework, or extending backend support.

---

## License

mdtensor is distributed under the Apache License 2.0. See [`LICENSE`](LICENSE) for details.

mdtensor contains some code derived from CTMD v0.16.1, released on August 19, 2025. CTMD is an Apache License 2.0 library developed by the author of this project at Uon Robotics. Since then, mdtensor has been substantially modified through API extensions and framework improvements.

The original copyright for CTMD is held by Uon Robotics. The modifications and extensions in mdtensor are maintained by Chan-Soon Lim.
