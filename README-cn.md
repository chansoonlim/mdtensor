[English](./README.md) | [한국어](./README-ko.md) | [日本語](./README-jp.md) | [简体中文](./README-cn.md)

# mdtensor — 具有 NumPy 风格接口的 C++ 张量库

**mdtensor** 是一个仅由头文件组成的 C++20 张量库，提供与 NumPy 相似的接口。它使用 [mdspan](https://en.cppreference.com/w/cpp/container/mdspan) 表示引用外部内存的视图，使用 [Kokkos mdarray](https://github.com/kokkos/mdspan/blob/stable/include/experimental/mdarray) 表示拥有自身数据的张量。如果轴数和各轴的长度在编译期已知，编译器就可以针对该形状优化运算。常量表达式也可以在编译期求值。

> mdtensor 仍处于实验阶段，公开 API 和内部实现都可能在开发过程中发生变化。

---

## 为什么还要开发一个数值计算库？

借助向量化运算（vectorized operations）和广播（broadcasting），NumPy 可以用简洁的代码表达多维数组运算。这样既能减少在 Python 中显式编写循环带来的开销，又能利用库内部经过优化的实现。

作者长期从事机器人算法研究，经常需要将用 Python 编写的算法移植到 C++ 或 C，以提高算法在 PC 和微控制器（MCU）上的运行速度。尽管 Python 有 PyPy、Numba 等多种加速工具，受性能要求和部署环境的限制，作者仍常常需要用 C++ 重新实现算法，并验证计算结果是否与 Python 版本一致。要进一步利用 SIMD 或在 CPU、GPU 上进行并行计算，还需要额外的优化工作。

C++23 引入的 [`std::mdspan`](https://en.cppreference.com/w/cpp/container/mdspan) 为多维数据提供了标准化的非拥有型视图（non-owning view）。`std::mdspan` 的轴数（rank）在编译期确定，各轴的长度（extent）也可以在编译期指定。这些信息有助于编译器提前分析多维运算的结构，并进行循环展开（loop unrolling）等优化。作者在一些实验中也看到了利用这些特性优化运算的潜力。

在机器人领域，向量化也能显著缩短一些算法的运行时间。例如，论文 [Motions in Microseconds via Vectorized Sampling-Based Planning](https://arxiv.org/abs/2309.14545) 展示了如何通过对正运动学计算、碰撞检测等环节进行向量化，将路径规划时间缩短到微秒级。

基于这些经验和技术探索，mdtensor 旨在让用户像使用 NumPy 一样简洁地表达多维数组运算，同时充分利用 C++ 的编译期计算能力和硬件加速，尽可能提高运算性能。项目优先考虑对实时性要求较高的机器人算法。为了让其他领域的开发者也能使用该库，项目逐步实现 NumPy 的主要功能，并以 Apache License 2.0 发布 mdtensor。

GPT Astra 6.3 让作者看到了 AI 辅助编程和代码优化的更多可能性。作者认为，数值计算库尤其适合借助 AI 反复进行实现、验证和优化，因为每项运算的数学含义和预期结果都可以通过测试明确定义。

因此，mdtensor 遵循下文列出的开发原则，积极利用 AI 辅助开发。我们不断探索不同的实现方案，通过测试验证正确性，借助基准测试评估性能，从而持续提高计算效率。

我们的最终目标是让用户用接近数学表达式的简洁代码编写算法，由库分析运算结构和数据特征，选择并执行高效的计算方案。

---

## 开发原则

编号越小，设计优先级越高。任何优化都必须保证运算在数学上的正确性，并保留现有调用的语义。

1. **编译期优化** — 充分利用 C++ 的静态类型、编译期已知的形状信息和常量表达式求值等特性，提高运算性能。
2. **硬件加速** — 充分利用 SIMD 等硬件加速技术以及多核、多进程并行计算，提高运算性能。
3. **NumPy 风格的接口** — 对于支持的运算，优先采用 NumPy 的调用方式。如果其他接口更有利于编译期计算，可以采用更适合 C++ 的设计。
4. **与 NumPy 保持数学语义一致** — 对于支持的运算，采用与 NumPy 一致的数学定义。除边界情况外，在输入类型相同、运算选项相互对应时，计算结果应与 NumPy 一致。浮点结果的允许误差按具体运算确定。
5. **边界情况处理** — 处理边界情况时，优先采用 NumPy 的算法。如果能得到数学上更精确的结果或显著提高性能，也可以选择其他算法。
6. **保留现有调用的语义** — 不添加会改变现有调用语义的重载。
7. **尽量减少外部依赖** — 除 C++ 标准库外，尽量减少对其他库的依赖，以便灵活地调整和优化内部算法。
8. **AI 辅助开发与测试驱动开发** — 积极利用 AI 编写和改进代码。为支持测试驱动开发（Test-Driven Development，TDD），在测试中明确规定各项运算在边界情况下的预期行为，并持续维护这些测试。若采用与 NumPy 不同的接口或算法，也要通过测试明确其行为和预期结果。
9. **面向 AI 智能体的文档** — 在 [AGENTS.md](AGENTS.md) 中系统地记录开发原则、API 约定、实现与验证指南，并及时更新，帮助其他 AI 智能体准确理解 mdtensor 的设计意图和行为，正确使用本库。

---

## 快速示例（[在 Godbolt 上运行 😃](https://godbolt.org/z/bPzEoj451)）

### 在编译期通过广播执行加法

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

运行结果

```text
a extents: (3, 1, 2)
a: [[[1, 1]], [[1, 1]], [[1, 1]]]

b extents: (2, 1)
b: [[2], [2]]

c extents: (3, 2, 2)
c: [[[3, 3], [3, 3]], [[3, 3], [3, 3]], [[3, 3], [3, 3]]]
```

### 执行策略与输出缓冲区

将策略作为第一个参数传入，即可在编译时选择精度和后端。省略策略时，默认使用 `BALANCED` 和 `AUTO`。以下示例使用与输入分离的输出缓冲区。

```cpp
constexpr auto control = md::exec::fast.on<md::Backend::NATIVE>();
auto out = md::empty<double>(md::extents<std::size_t, 3, 2, 2>{});
(void)md::add<double>(control, a, b, md::noalias(out));
```

直接传入输出缓冲区时，库会自动检查它与输入的内存是否重叠。仅在输出与输入不重叠时使用 `md::noalias(out)`。`md::always_copy(out)` 要求预先复制输入。使用 `solve`、`inv` 和 `cholesky` 时，请先检查有效性标志，再读取结果。对于这些运算，`BALANCED` 可以使用 `ACCURATE` 算法重新计算数值上难以处理的输入。`FAST` 为避免重新计算的开销，可能会拒绝有效输入。若要使用原有的默认策略，请指定 `md::exec::accurate`。详情请参阅 [AGENTS.md](AGENTS.md)。

---

## 已实现的 API

| 模块 | mdtensor API | NumPy 和 SciPy 中的类似函数 |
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

## 安装

mdtensor 是一个仅由头文件组成的库，需要支持 C++20 或更高版本的编译器。使用本仓库的 Bazel 配置构建时，Bazel 会自动获取 Kokkos mdspan。

直接编译时，请将 mdtensor 仓库的根目录和 Kokkos mdspan 的 `include` 目录加入头文件搜索路径，然后在代码中包含以下头文件。

```cpp
#include "mdtensor/mdtensor.hpp"
```

如果有源文件在 mdtensor 之前引入 Kokkos mdspan，请在整个项目的编译选项中定义 `MDSPAN_USE_PAREN_OPERATOR=1`。这样既能使用 `operator()`，也能保留 C++23 对多维 `operator[]` 的支持。

---

## 测试与基准测试

本项目使用 [Bazel](https://bazel.build/) 构建。安装 Bazel 后，请在仓库根目录下运行以下命令。如果使用由 `.devcontainer/dockerfile` 构建的开发容器，请将命令中的 `bazel` 替换为容器中预装的 `bazelisk`。

### 1. 运行全部测试

```bash
bazel test tests/...
```

### 2. 运行基准测试（以加法为例）

```bash
bazel run benchmarks/math/add:main
```

---

## 开发路线图

- 扩大对 NumPy API 的覆盖范围。
- 完善对通用广播规则的支持。
- 引入惰性求值。
- 在编译期和运行时分析计算量，选择最合适的执行后端（如 SIMD、CPU 并行计算或 GPU 并行计算）。

---

## 如何参与贡献

目前，API 和框架的改进主要围绕作者的实际需求展开。欢迎通过 Issue 或 Pull Request 提出新功能或改进建议。

有关公开 API 的行为和验证流程，请参阅 [AGENTS.md](AGENTS.md)。如果引入与 NumPy 不同的行为，请说明设计依据并添加回归测试。如果改进了性能，请一并提供测量时的输入条件、构建选项、执行后端和测量结果。

---

## 许可证

mdtensor 采用 Apache License 2.0 发布。详情请参阅 [`LICENSE`](LICENSE)。

mdtensor 包含部分源自 CTMD v0.16.1（于 2025 年 8 月 19 日发布）的代码。CTMD 是作者在 Uon Robotics 开发的库，采用 Apache License 2.0 发布。此后，mdtensor 经历了大幅修改，包括调整框架和扩展 API 等。

CTMD 的原始版权归 Uon Robotics 所有。mdtensor 的修改和扩展部分由 Chan-Soon Lim 维护。
