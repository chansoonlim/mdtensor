# Contributing to mdtensor

## Design principles

1. Match the mathematical meaning, shape, values and result dtype of supported NumPy operations. Compare explicitly typed inputs and record the NumPy version in numerical regression tests.
2. Preserve C++20 static types, known extents, static rank and constant evaluation. Keep a native implementation available during constant evaluation.
3. Keep every existing positional argument unambiguous. Reject overloads that change the meaning of an existing call. Use an explicit type or tag when a choice changes the return type.
4. Avoid copies, allocation and type erasure added for Python syntax. Retain storage needed for ownership, accumulator precision and overlapping operands.
5. Explain deliberate differences in the public documentation and pin them with tests. Flag changes to accepted calls, result types or lifetimes when submitting a patch.

## Public contracts

Here `md` means `mdtensor`.

| Call | Meaning to preserve |
|---|---|
| `md::sum(x, 1)` | All axes with initial value 1. The same slot is the initial value for `min` and `max`. |
| `md::sum(x, md::axes<-1>{})` | Reduce the last axis. Empty reduction axes mean all axes. Retain support for existing integer sequences. |
| `md::all(x, mask)`, `md::any(x, mask)` | The second argument here is a mask. |
| `md::eye(n, k)` | Square matrix with diagonal offset k. Pass extents for a rectangular shape. |
| `md::linspace<N>(lo, hi)`, `md::linspace(n, lo, hi)` | Static or runtime count. Explicit integer results use floor after floating-point interpolation. |
| `md::linalg::norm(x)` | L2 norm along the last axis. |
| `md::linalg::solve(a, b)` | A vector RHS has rank one. A matrix RHS uses its penultimate dimension as the row count. Invalid shapes must fail before writing. Numerical failure uses the validity flag or batch mask. |

## Implementation checklist

- Start with the public header, its closest sibling and the corresponding tests. Use `core::detail::apply_elementwise` for stateless, masked, single-output scalar kernels. Keep callbacks with observable state out of automatic parallel dispatch.
- Keep operand promotion, explicit calculation dtype and output storage separate. Default `sum` counts booleans in a signed platform integer and promotes narrow integers to platform width with their sign preserved. Integer contractions use the same modular product and sum as element-wise arithmetic.
- Validate derived lengths, dense sizes and indices before narrowing, allocating or writing. Preserve static dimensions. Check zero extents and all reduction axes before fast returns.
- A non-owning result may borrow an lvalue or an mdspan with live backing storage. Never return a view into a temporary owner or scalar. Preserve mapping origins, strides, accessor offset policies and repeated axes. Repeated broadcast elements are read-only.
- Public kernels accept supported scalars, tensors and mdspans. A user-defined `to_mdspan()` member alone is outside the public contract. Pass the resulting view explicitly. A value-returning accessor may be used as input. An output must refer to writable storage.
- Preserve supplied output where a mask is false. Keep overlap checks and snapshot inputs before the first write, including initialization. Respect `md::noalias` and `md::always_copy`. Never rely on an assertion for runtime input validation.
- Test type constraints with `requires`, known values with `static_assert`, and dynamic shapes and errors with GoogleTest. Cover independent NumPy references, supplied outputs, noncontiguous views and aliasing where relevant. Use tolerances for floating reductions, with separate checks for NaN, infinity and signed zero.

## Verification

Run the relevant targets during development and the full suite before merging. Generate the root header locally for the second test mode. Keep generated headers out of source changes on main.

```sh
bazel test //tests/...
python3 make_single_header.py mdtensor/mdtensor.hpp > mdtensor.hpp
bazel test --config=single-header //tests/...
```

Check both GCC and Clang when changing concepts or constant evaluation. Test release builds for runtime validation. Measure allocation counts and representative sizes before changing performance thresholds. Record the compiler, flags, thread count and selected backend. The normal floating-point build is the numerical reference.
