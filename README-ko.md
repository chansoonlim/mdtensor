[English](./README.md) | [한국어](./README-ko.md) | [日本語](./README-jp.md) | [简体中文](./README-cn.md)

# mdtensor — NumPy 스타일의 C++ 텐서 라이브러리

**mdtensor**는 NumPy와 유사한 인터페이스를 제공하는 헤더 전용 C++20 텐서 라이브러리입니다. 외부 메모리를 참조하는 뷰에는 [mdspan](https://en.cppreference.com/w/cpp/container/mdspan)을, 데이터를 소유하는 텐서에는 [Kokkos mdarray](https://github.com/kokkos/mdspan/blob/stable/include/experimental/mdarray)를 사용합니다. 축의 개수와 각 축의 크기를 컴파일 타임에 알 수 있으면 컴파일러가 해당 형상에 맞게 연산을 최적화하고 상수식을 미리 계산할 수 있습니다.

> mdtensor는 실험 단계에 있으며, 공개 API와 내부 구현은 개발 과정에서 변경될 수 있습니다.

---

## 왜 또다시 연산 라이브러리를 만드는가?

NumPy는 벡터화 연산(vectorized operation)과 브로드캐스팅(broadcasting)을 통해 다차원 배열 연산을 간결하게 표현할 수 있도록 합니다. 이러한 방식은 Python에서 반복문을 직접 작성할 때 발생하는 오버헤드를 줄이고, 라이브러리 내부에서 최적화된 연산을 활용할 수 있다는 장점이 있습니다.

저자는 로보틱스 알고리즘을 연구하며 Python으로 작성한 알고리즘을 C++ 또는 C로 옮겨 PC와 MCU 환경에서 고속화하는 작업을 오랫동안 수행해 왔습니다. Python에도 PyPy, Numba 등 다양한 고속화 도구가 있지만, 요구되는 연산 성능과 배포 환경의 제약으로 인해 C++에서 알고리즘을 다시 구현하고 Python에서의 계산 결과와 일치하는지 검증하는 과정을 반복해 왔습니다. 여기에 SIMD나 CPU/GPU 병렬 처리를 적용하려면 추가적인 최적화 작업이 필요했습니다.

C++23에 추가된 [`std::mdspan`](https://en.cppreference.com/w/cpp/container/mdspan)은 다차원 데이터를 표준화된 방식으로 표현할 수 있는 비소유 뷰(non-owning view)입니다. std::mdspan은 축의 개수(rank)가 컴파일 타임에 결정되며, 각 축의 크기(extent) 역시 컴파일 타임에 지정할 수 있습니다. 이러한 특성은 컴파일러가 다차원 연산의 구조를 사전에 분석하고, 루프 전개(loop unrolling) 등의 최적화를 수행하는 데 유리합니다. 저자는 일부 실험을 통해 이러한 특성을 활용한 연산 최적화의 가능성을 확인했습니다.

로보틱스 분야에서도 벡터화 연산을 활용해 알고리즘의 실행 시간을 크게 단축한 사례가 있습니다. 예를 들어 [Motions in Microseconds via Vectorized Sampling-Based Planning](https://arxiv.org/abs/2309.14545)은 순기구학 계산과 충돌 검사 등에 벡터화 연산을 적용하여 마이크로초 단위의 경로 계획이 가능함을 보여줍니다.

mdtensor는 이러한 경험과 기술적 가능성을 바탕으로 NumPy와 유사한 다차원 배열 연산을 간결하게 표현하면서, C++의 컴파일 타임 계산 능력과 하드웨어 가속 기능을 적극 활용해 연산 성능을 극대화하는 것을 목표로 합니다. 특히 실시간 연산 성능이 중요한 로보틱스 알고리즘에 우선적으로 적용하기 위해 개발하고 있으며, 다양한 분야에서도 활용할 수 있도록 NumPy의 주요 기능을 구현하여 Apache License 2.0으로 공개합니다.

저자는 GPT Astra 6.3을 계기로 AI를 활용한 코드 개발과 최적화의 가능성이 더욱 커졌다고 판단하고 있습니다. 특히 연산 라이브러리는 각 연산의 수학적 의미와 기대 결과를 테스트로 명확히 정의할 수 있어 AI를 활용한 반복적인 구현과 검증, 최적화에 적합한 분야라고 생각합니다.

이에 mdtensor는 아래의 개발 원칙을 바탕으로 AI를 활용한 개발을 적극적으로 추진하고 있습니다. 다양한 구현 전략을 탐색하고, 테스트와 벤치마크를 통해 정확성과 성능을 검증하는 과정을 반복함으로써 연산 효율을 지속적으로 개선하고자 합니다.

궁극적으로는 사용자가 수학적 표현에 가까운 간결한 코드로 알고리즘을 작성하면, 라이브러리가 연산의 구조와 데이터의 특성을 분석하여 효율적인 계산 방법을 선택하고 실행하는 것을 지향합니다.

---

## 개발 원칙

번호가 낮을수록 설계상의 우선순위가 높습니다. 다만 연산의 수학적 정확성과 기존 호출의 의미는 모든 최적화 과정에서 보존해야 합니다.

1. **컴파일 타임 최적화** — C++의 정적 타입, 컴파일 타임에 결정되는 형상 정보, 상수식 계산 등을 적극 활용해 성능을 최적화합니다.
2. **하드웨어 가속** — SIMD를 비롯한 하드웨어 가속 기능과 멀티코어 및 멀티프로세스 기반의 병렬 처리를 적극 활용해 성능을 최적화합니다.
3. **NumPy 스타일의 인터페이스** — 지원하는 연산의 인터페이스는 NumPy의 호출 방식을 우선합니다. 다만 컴파일 타임 계산에 더 유리한 방식이 있다면 C++에 적합한 별도의 인터페이스를 사용할 수 있습니다.
4. **NumPy와의 수학적 호환성** — 지원하는 연산의 수학적 의미는 NumPy를 따릅니다. 경계조건을 제외한 일반 입력에서는 동일한 입력 타입과 대응하는 연산 옵션을 기준으로 NumPy와 일치하는 결과를 제공하며, 부동소수점 연산에는 연산별 허용 오차를 적용합니다.
5. **경계조건 처리** — 경계조건에서는 NumPy의 알고리즘을 우선합니다. 다만 수학적으로 더 정확한 결과를 얻거나 성능을 크게 향상할 수 있다면 별도의 알고리즘을 사용할 수 있습니다.
6. **기존 호출의 의미 보존** — 기존 호출의 의미를 변경하는 오버로드를 추가하지 않습니다.
7. **외부 의존성 최소화** — 내부 알고리즘을 유연하게 변경하고 최적화할 수 있도록 C++ 표준 라이브러리 이외의 외부 의존성을 최소화합니다.
8. **AI 활용과 테스트 주도 개발** — 코드 작성과 개선에 AI를 적극 활용합니다. 테스트 주도 개발(Test-Driven Development, TDD)이 가능하도록 각 연산의 경계조건에서 기대하는 동작을 테스트 코드로 명시하고 지속적으로 관리합니다. NumPy와 다른 인터페이스나 알고리즘을 채택한 경우에도 해당 동작과 기대 결과를 테스트로 명확히 정의합니다.
9. **AI 에이전트를 위한 문서화** — 다른 AI 에이전트가 본 라이브러리의 설계 의도와 동작을 정확히 이해하고 쉽게 활용할 수 있도록 개발 원칙, API 규약, 구현 및 검증 지침을 [AGENTS.md](AGENTS.md)에 체계적으로 정리하고 최신 상태로 유지합니다.

---

## 빠른 예제 ([Godbolt에서 실행하기 😃](https://godbolt.org/z/bPzEoj451))

### 브로드캐스팅을 적용한 컴파일 타임 덧셈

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

실행 결과

```text
a extents: (3, 1, 2)
a: [[[1, 1]], [[1, 1]], [[1, 1]]]

b extents: (2, 1)
b: [[2], [2]]

c extents: (3, 2, 2)
c: [[[3, 3], [3, 3]], [[3, 3], [3, 3]], [[3, 3], [3, 3]]]
```

### 실행 정책과 출력 버퍼

정책을 첫 번째 인자로 전달하면 정확도와 백엔드를 컴파일 타임에 선택할 수 있습니다. 정책을 생략하면 `BALANCED`와 `AUTO`를 사용합니다. 다음 예제에서는 입력과 별도의 출력 버퍼를 사용합니다.

```cpp
constexpr auto control = md::exec::fast.on<md::Backend::NATIVE>();
auto out = md::empty<double>(md::extents<std::size_t, 3, 2, 2>{});
(void)md::add<double>(control, a, b, md::noalias(out));
```

출력 버퍼를 그대로 전달하면 입력과의 메모리 중첩을 자동으로 검사합니다. 입력과 겹치지 않는 경우에만 `md::noalias(out)`을 사용합니다. `md::always_copy(out)`은 입력을 미리 복사하도록 요청합니다. `solve`, `inv`, `cholesky`에서는 결과를 사용하기 전에 유효성 플래그를 확인합니다. 이 연산들에서 `BALANCED`는 수치적으로 까다로운 입력을 `ACCURATE` 알고리즘으로 다시 계산할 수 있습니다. `FAST`는 재계산 비용을 줄이기 위해 유효한 입력도 거부할 수 있습니다. 이전 기본 정책은 `md::exec::accurate`로 지정합니다. 자세한 내용은 [AGENTS.md](AGENTS.md)를 참고하세요.

---

## 기 개발된 API 그룹

| Module | Mdtensor API | 관련 NumPy·SciPy API |
|---|---|---|
| Creation | [`empty`](mdtensor/creation/empty.hpp), [`empty_like`](mdtensor/creation/empty_like.hpp), [`eye`](mdtensor/creation/eye.hpp), [`ones`](mdtensor/creation/ones.hpp), [`ones_like`](mdtensor/creation/ones_like.hpp), [`zeros`](mdtensor/creation/zeros.hpp), [`zeros_like`](mdtensor/creation/zeros_like.hpp), [`nans`](mdtensor/creation/nans.hpp), [`nans_like`](mdtensor/creation/nans_like.hpp), [`full`](mdtensor/creation/full.hpp), [`full_like`](mdtensor/creation/full_like.hpp), [`copy`](mdtensor/creation/copy.hpp), [`arange`](mdtensor/creation/arange.hpp), [`linspace`](mdtensor/creation/linspace.hpp) | [`np.empty`](https://numpy.org/doc/stable/reference/generated/numpy.empty.html), [`np.empty_like`](https://numpy.org/doc/stable/reference/generated/numpy.empty_like.html), [`np.eye`](https://numpy.org/doc/stable/reference/generated/numpy.eye.html), [`np.ones`](https://numpy.org/doc/stable/reference/generated/numpy.ones.html), [`np.ones_like`](https://numpy.org/doc/stable/reference/generated/numpy.ones_like.html), [`np.zeros`](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html), [`np.zeros_like`](https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html), [`np.full`](https://numpy.org/doc/stable/reference/generated/numpy.full.html), [`np.full_like`](https://numpy.org/doc/stable/reference/generated/numpy.full_like.html), [`np.copy`](https://numpy.org/doc/stable/reference/generated/numpy.copy.html), [`np.arange`](https://numpy.org/doc/stable/reference/generated/numpy.arange.html), [`np.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html) |
| Manipulation | [`copyto`](mdtensor/manipulation/copyto.hpp), [`reshape`](mdtensor/manipulation/reshape.hpp), [`flatten`](mdtensor/manipulation/flatten.hpp), [`transpose`](mdtensor/manipulation/transpose.hpp), [`broadcast`](mdtensor/manipulation/broadcast.hpp), [`broadcast_to`](mdtensor/manipulation/broadcast_to.hpp), [`expand_dims`](mdtensor/manipulation/expand_dims.hpp), [`concatenate`](mdtensor/manipulation/concatenate.hpp) | [`np.copyto`](https://numpy.org/doc/stable/reference/generated/numpy.copyto.html), [`np.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html), [`ndarray.flatten`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flatten.html), [`np.transpose`](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html), [`np.broadcast_arrays`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_arrays.html), [`np.broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html), [`np.expand_dims`](https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html), [`np.concatenate`](https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html) |
| Bitwise | [`bitwise_and`](mdtensor/bitwise/bitwise_and.hpp), [`bitwise_or`](mdtensor/bitwise/bitwise_or.hpp), [`bitwise_xor`](mdtensor/bitwise/bitwise_xor.hpp), [`invert`](mdtensor/bitwise/invert.hpp), [`left_shift`](mdtensor/bitwise/left_shift.hpp), [`right_shift`](mdtensor/bitwise/right_shift.hpp) | [`np.bitwise_and`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_and.html), [`np.bitwise_or`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_or.html), [`np.bitwise_xor`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_xor.html), [`np.invert`](https://numpy.org/doc/stable/reference/generated/numpy.invert.html), [`np.left_shift`](https://numpy.org/doc/stable/reference/generated/numpy.left_shift.html), [`np.right_shift`](https://numpy.org/doc/stable/reference/generated/numpy.right_shift.html) |
| Logic | [`all`](mdtensor/logic/all.hpp), [`any`](mdtensor/logic/any.hpp), [`isfinite`](mdtensor/logic/isfinite.hpp), [`isinf`](mdtensor/logic/isinf.hpp), [`isnan`](mdtensor/logic/isnan.hpp), [`isneginf`](mdtensor/logic/isneginf.hpp), [`isposinf`](mdtensor/logic/isposinf.hpp), [`logical_and`](mdtensor/logic/logical_and.hpp), [`logical_or`](mdtensor/logic/logical_or.hpp), [`logical_not`](mdtensor/logic/logical_not.hpp), [`logical_xor`](mdtensor/logic/logical_xor.hpp), [`allclose`](mdtensor/logic/allclose.hpp), [`isclose`](mdtensor/logic/isclose.hpp), [`array_equal`](mdtensor/logic/array_equal.hpp), [`array_equiv`](mdtensor/logic/array_equiv.hpp), [`greater`](mdtensor/logic/greater.hpp), [`greater_equal`](mdtensor/logic/greater_equal.hpp), [`less`](mdtensor/logic/less.hpp), [`less_equal`](mdtensor/logic/less_equal.hpp), [`equal`](mdtensor/logic/equal.hpp), [`not_equal`](mdtensor/logic/not_equal.hpp) | [`np.all`](https://numpy.org/doc/stable/reference/generated/numpy.all.html), [`np.any`](https://numpy.org/doc/stable/reference/generated/numpy.any.html), [`np.isfinite`](https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html), [`np.isinf`](https://numpy.org/doc/stable/reference/generated/numpy.isinf.html), [`np.isnan`](https://numpy.org/doc/stable/reference/generated/numpy.isnan.html), [`np.isneginf`](https://numpy.org/doc/stable/reference/generated/numpy.isneginf.html), [`np.isposinf`](https://numpy.org/doc/stable/reference/generated/numpy.isposinf.html), [`np.logical_and`](https://numpy.org/doc/stable/reference/generated/numpy.logical_and.html), [`np.logical_or`](https://numpy.org/doc/stable/reference/generated/numpy.logical_or.html), [`np.logical_not`](https://numpy.org/doc/stable/reference/generated/numpy.logical_not.html), [`np.logical_xor`](https://numpy.org/doc/stable/reference/generated/numpy.logical_xor.html), [`np.allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html), [`np.isclose`](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html), [`np.array_equal`](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html), [`np.array_equiv`](https://numpy.org/doc/stable/reference/generated/numpy.array_equiv.html), [`np.greater`](https://numpy.org/doc/stable/reference/generated/numpy.greater.html), [`np.greater_equal`](https://numpy.org/doc/stable/reference/generated/numpy.greater_equal.html), [`np.less`](https://numpy.org/doc/stable/reference/generated/numpy.less.html), [`np.less_equal`](https://numpy.org/doc/stable/reference/generated/numpy.less_equal.html), [`np.equal`](https://numpy.org/doc/stable/reference/generated/numpy.equal.html), [`np.not_equal`](https://numpy.org/doc/stable/reference/generated/numpy.not_equal.html) |
| Math | [`sin`](mdtensor/math/sin.hpp), [`cos`](mdtensor/math/cos.hpp), [`tan`](mdtensor/math/tan.hpp), [`atan2`](mdtensor/math/atan2.hpp), [`deg2rad`](mdtensor/math/deg2rad.hpp), [`rad2deg`](mdtensor/math/rad2deg.hpp), [`sum`](mdtensor/math/sum.hpp), [`log`](mdtensor/math/log.hpp), [`add`](mdtensor/math/add.hpp), [`positive`](mdtensor/math/positive.hpp), [`negative`](mdtensor/math/negative.hpp), [`multiply`](mdtensor/math/multiply.hpp), [`divide`](mdtensor/math/divide.hpp), [`subtract`](mdtensor/math/subtract.hpp), [`remainder`](mdtensor/math/remainder.hpp), [`maximum`](mdtensor/math/maximum.hpp), [`max`](mdtensor/math/max.hpp), [`nanmax`](mdtensor/math/nanmax.hpp), [`minimum`](mdtensor/math/minimum.hpp), [`min`](mdtensor/math/min.hpp), [`nanmin`](mdtensor/math/nanmin.hpp), [`clip`](mdtensor/math/clip.hpp), [`sqrt`](mdtensor/math/sqrt.hpp), [`absolute`](mdtensor/math/absolute.hpp), [`sign`](mdtensor/math/sign.hpp) | [`np.sin`](https://numpy.org/doc/stable/reference/generated/numpy.sin.html), [`np.cos`](https://numpy.org/doc/stable/reference/generated/numpy.cos.html), [`np.tan`](https://numpy.org/doc/stable/reference/generated/numpy.tan.html), [`np.atan2`](https://numpy.org/doc/stable/reference/generated/numpy.atan2.html), [`np.deg2rad`](https://numpy.org/doc/stable/reference/generated/numpy.deg2rad.html), [`np.rad2deg`](https://numpy.org/doc/stable/reference/generated/numpy.rad2deg.html), [`np.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html), [`np.log`](https://numpy.org/doc/stable/reference/generated/numpy.log.html), [`np.add`](https://numpy.org/doc/stable/reference/generated/numpy.add.html), [`np.positive`](https://numpy.org/doc/stable/reference/generated/numpy.positive.html), [`np.negative`](https://numpy.org/doc/stable/reference/generated/numpy.negative.html), [`np.multiply`](https://numpy.org/doc/stable/reference/generated/numpy.multiply.html), [`np.divide`](https://numpy.org/doc/stable/reference/generated/numpy.divide.html), [`np.subtract`](https://numpy.org/doc/stable/reference/generated/numpy.subtract.html), [`np.remainder`](https://numpy.org/doc/stable/reference/generated/numpy.remainder.html), [`np.maximum`](https://numpy.org/doc/stable/reference/generated/numpy.maximum.html), [`np.max`](https://numpy.org/doc/stable/reference/generated/numpy.max.html), [`np.nanmax`](https://numpy.org/doc/stable/reference/generated/numpy.nanmax.html), [`np.minimum`](https://numpy.org/doc/stable/reference/generated/numpy.minimum.html), [`np.min`](https://numpy.org/doc/stable/reference/generated/numpy.min.html), [`np.nanmin`](https://numpy.org/doc/stable/reference/generated/numpy.nanmin.html), [`np.clip`](https://numpy.org/doc/stable/reference/generated/numpy.clip.html), [`np.sqrt`](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html), [`np.absolute`](https://numpy.org/doc/stable/reference/generated/numpy.absolute.html), [`np.sign`](https://numpy.org/doc/stable/reference/generated/numpy.sign.html) |
| Linear algebra | [`dot`](mdtensor/linalg/dot.hpp),[`matmul`](mdtensor/linalg/matmul.hpp), [`matvec`](mdtensor/linalg/matvec.hpp), [`vecmat`](mdtensor/linalg/vecmat.hpp), [`cholesky`](mdtensor/linalg/cholesky.hpp), [`norm`](mdtensor/linalg/norm.hpp), [`inv`](mdtensor/linalg/inv.hpp), [`lu`](mdtensor/linalg/lu.hpp), [`solve`](mdtensor/linalg/solve.hpp) | [`np.dot`](https://numpy.org/doc/stable/reference/generated/numpy.dot.html), [`np.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html), [`np.matvec`](https://numpy.org/doc/stable/reference/generated/numpy.matvec.html), [`np.vecmat`](https://numpy.org/doc/stable/reference/generated/numpy.vecmat.html), [`np.linalg.cholesky`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html), [`np.linalg.norm(x, axis=-1)`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html), [`np.linalg.inv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html), [`scipy.linalg.lu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu.html), [`np.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) |
| Random | [`rand`](mdtensor/random/rand.hpp), [`randint`](mdtensor/random/randint.hpp), [`uniform`](mdtensor/random/uniform.hpp) | [`np.random.rand`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.rand.html), [`np.random.randint`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.randint.html), [`np.random.uniform`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.uniform.html) |
| Utility | [`broadcast_extents`](mdtensor/util/broadcast_extents.hpp), [`fill`](mdtensor/util/fill.hpp), [`to_string`](mdtensor/util/to_string.hpp) | [`np.broadcast_shapes`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html), [`ndarray.fill`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.fill.html), [`np.array2string`](https://numpy.org/doc/stable/reference/generated/numpy.array2string.html) |

---

## 설치

mdtensor는 C++20 이상을 지원하는 컴파일러가 필요한 헤더 전용 라이브러리입니다. 저장소의 Bazel 설정을 사용하면 Kokkos mdspan을 자동으로 가져옵니다.

직접 컴파일할 때는 mdtensor 저장소의 루트와 Kokkos mdspan의 `include` 디렉터리를 헤더 검색 경로에 추가한 뒤 다음 헤더를 포함합니다.

```cpp
#include "mdtensor/mdtensor.hpp"
```

Kokkos mdspan을 mdtensor보다 먼저 포함하는 소스 파일이 있다면 프로젝트 전체에 `MDSPAN_USE_PAREN_OPERATOR=1`을 컴파일 옵션으로 지정합니다. 이렇게 하면 C++23에서 다차원 `operator[]` 지원을 유지하면서 `operator()`도 사용할 수 있습니다.

---

## 테스트 및 benchmark

저장소는 [Bazel](https://bazel.build/) 빌드 시스템을 사용합니다. Bazel을 설치한 뒤 아래 명령어로 테스트와 벤치마크를 실행할 수 있습니다. 저장소의 `.devcontainer/dockerfile`로 구성한 개발 환경에서는 `bazel` 대신 미리 설치된 `bazelisk`를 사용합니다.

### 1. 전체 테스트 실행:

```bash
bazel test tests/...
```

### 2. 벤치마크 실행 (예):

```bash
bazel run benchmarks/math/add:main
```

---

## Roadmap

- NumPy API coverage 확장.
- General broadcasting rule 강화.
- Lazy computation 도입.
- Compile-time 및 run-time 계산량 분석을 통한 최적 backend 선택 (예: SIMD, CPU/GPU multiprocessor 등).

---

## 기여 방법

현재는 주로 저자의 필요에 따라 API와 프레임워크를 개선하고 있습니다. 새로운 기능이나 개선 사항을 제안하려면 이슈나 풀 리퀘스트를 열어 주세요.

공개 API의 동작과 검증 절차는 [AGENTS.md](AGENTS.md)를 참고하세요. NumPy와 다른 동작을 도입할 때는 설계 근거와 회귀 테스트를 함께 남겨 주세요. 성능을 개선했다면 측정에 사용한 입력 조건, 빌드 옵션, 실행 백엔드와 측정 결과를 함께 알려 주세요.

---

## License

mdtensor는 Apache License 2.0으로 배포됩니다. 자세한 내용은 [`LICENSE`](LICENSE)를 참고하세요.

mdtensor는 CTMD v0.16.1 (2025.08.19 release)에서 유래한 일부 코드를 포함합니다. CTMD는 Uon Robotics에서 본 저자에 의해 개발된 Apache License 2.0 기반 라이브러리입니다. 이후 mdtensor는 프레임워크 변경, API 확장 구현 등 크게 수정되었습니다.

CTMD의 원저작권은 Uon Robotics에 있으며, mdtensor의 수정 및 확장 부분은 Chan-Soon Lim에 의해 유지 관리됩니다.
