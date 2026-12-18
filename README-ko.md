[한국어](./README-ko.md) · [English](./README.md)

# mdtensor

**mdtensor**는 NumPy 방식의 배열 연산을 지원하는 C++20 헤더 전용 라이브러리입니다. 메모리를 소유하는 텐서와 기존 버퍼를 참조하는 뷰에 같은 연산을 적용할 수 있습니다. 축의 개수는 컴파일 시점에 정하고, 각 축의 길이는 컴파일 시점이나 실행 시점에 정할 수 있습니다.

이 프로젝트는 Python으로 개발한 로봇 알고리즘을 PC와 마이크로컨트롤러용 C++ 코드로 옮기면서 시작했습니다. NumPy로 작성한 알고리즘의 브로드캐스팅 규칙을 유지하면서 저장 공간, 출력 버퍼 재사용, 컴파일 시점 계산을 C++에서 직접 제어하는 것이 목표입니다.

> mdtensor는 개발 중인 실험적 라이브러리입니다. 공개 API와 백엔드 지원 범위는 변경될 수 있습니다.

## 빠른 시작

세 채널의 센서 값을 두 번 측정했다고 가정합니다. 각 측정값에서 채널별 오프셋을 뺀 뒤, 채널별로 합계를 구합니다. 크기가 `(3,)`인 오프셋 벡터가 `(2, 3)` 텐서의 두 행에 브로드캐스트됩니다. `static_assert`로 컴파일 시점에 결과를 검증합니다.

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

`raw - bias`는 내부적으로 `md::subtract(raw, bias)`를 호출합니다. 함수를 직접 호출하면 `md::operators`를 가져올 필요가 없습니다. 다른 예제는 [Godbolt 브로드캐스팅 데모](https://godbolt.org/z/hr77doW34)에서 볼 수 있습니다.

## C++20 빌드

현재 저장소는 [Kokkos mdspan](https://github.com/kokkos/mdspan/tree/9ceface91483775a6c74d06ebf717bbb2768452f)이 제공하는 `std::experimental::mdspan`과 `std::experimental::mdarray`를 사용합니다. [MODULE.bazel](MODULE.bazel)에서 mdspan 0.6.0 버전을 지정하고 `a(i, j)` 방식으로 인덱싱하도록 `MDSPAN_USE_BRACKET_OPERATOR=0`을 설정합니다.

직접 빌드하려면 위 예제를 저장소 루트의 `example.cpp`로 저장하세요. `MDSPAN_ROOT`는 `include/experimental/mdspan`과 `include/experimental/mdarray`가 들어 있는 Kokkos mdspan 저장소의 루트 경로로 설정합니다.

```bash
g++ -std=c++20 -O2 -DMDSPAN_USE_BRACKET_OPERATOR=0 -I. -I"$MDSPAN_ROOT/include" example.cpp -o example
./example
```

mdtensor를 단일 헤더로 생성하려면 저장소 루트에서 아래 명령을 실행하세요. 프로그램에서는 `#include "mdtensor.hpp"`를 사용합니다. Kokkos 헤더 경로와 컴파일 옵션은 그대로 유지합니다.

```bash
python3 make_single_header.py mdtensor/mdtensor.hpp > mdtensor.hpp
```

## 텐서, 뷰, 연산자

| 타입 또는 연산 | 저장 방식과 동작 |
|---|---|
| `md::tensor<T, md::extents<std::size_t, 2, 3>>` | `std::array`에 원소 6개를 저장합니다. |
| `md::tensor<T, md::dims<2>>` | 실행 시 크기를 정하는 행렬로, `std::vector`를 사용합니다. 동적 크기의 Boolean 텐서는 원소를 `std::int8_t`로 저장합니다. |
| `md::mdspan<T, Shape>` | 외부 메모리를 참조합니다. 뷰를 사용하는 동안 원본 버퍼가 유효해야 합니다. |
| `md::submdspan`, `md::transpose`, `md::broadcast_to` | 뷰를 반환합니다. 브로드캐스트 뷰는 읽기 전용입니다. |
| `md::reshape`, `md::flatten`, `md::copy` | 기본 설정에서 `reshape`는 행 우선 입력을 참조하거나 복사합니다. `flatten`과 `copy`는 독립된 저장 공간을 만듭니다. |

함수 안에서 `using namespace md::operators;`를 선언하면 원소별 연산자를 사용할 수 있습니다. 각 연산은 즉시 실행되므로 `a * b + c`와 같은 식에서 중간 텐서가 생성될 수 있습니다.

- 산술 연산은 단항 `+`, `-`와 이항 `+`, `-`, `*`, `/`, `%` 및 복합 대입을 지원합니다. 행렬곱은 `md::matmul(a, b)`를 사용합니다. 정수 텐서 간 나눗셈의 기본 결과 타입은 `double`이며, `/=`의 왼쪽 피연산자는 부동소수점 타입이어야 합니다.
- 비교 연산자 `==`, `!=`, `<`, `<=`, `>`, `>=`는 원소별 마스크를 반환합니다. 배열 전체를 비교해 하나의 참·거짓 값을 얻으려면 정확한 비교에는 `md::array_equal`, 허용 오차를 적용하는 비교에는 `md::allclose`를 사용합니다.
- 논리 연산에는 `!`, `md::logical_and`, `md::logical_or`, `md::logical_xor`를 사용합니다. 정수 텐서는 `&`, `|`, `^`, `~`, `<<`, `>>`와 이항 비트 연산의 복합 대입도 지원합니다.

## In-place 연산과 메모리 중첩

아래 예제에서 `src`와 `dst`는 원소 두 개를 공유합니다. 기본 설정에서 `dst += src`는 연산을 시작하기 전의 `src` 값을 사용합니다. 두 번째 연산은 별도 출력 버퍼에 쓰므로 `md::noalias`를 사용할 수 있습니다. 마스크가 거짓인 첫 번째 출력 원소에는 초기값 0이 남습니다.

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

`md::multiply(a, b, out, where)`와 같은 원소별 연산에서는 입력과 마스크가 출력 크기에 맞게 브로드캐스트될 수 있습니다. 출력 버퍼는 필요한 크기로 미리 준비해야 합니다. 마스크로 제외한 위치에 특정 값이 필요하면 `out`을 그 값으로 초기화하세요. 스칼라 입력은 마스크를 적용하기 전에 읽을 수 있으므로 마스크가 거짓이어도 초기화해야 합니다. 복사 함수는 `md::copyto(dst, src, where)`처럼 목적지를 먼저 받습니다.

### 메모리 중첩 정책 선택

정책을 지원하는 함수에서는 출력 인자에 정책을 지정합니다. 한 출력에 지정한 정책은 다른 출력을 포함해 해당 호출 전체에 적용됩니다.

| 정책 | 출력 인자 | 동작 |
|---|---|---|
| `md::AliasMode::AUTO` | `out` | 출력에 값을 쓰면 이후에 읽을 입력이 달라질 수 있는 경우 산술 타입 입력을 보존합니다. 내장 원소별 연산은 입출력 매핑이 동일하면 제자리에서 갱신할 수 있습니다. |
| `md::AliasMode::NO_ALIAS` | `md::noalias(out)` | 중첩 검사와 입력 보호용 복사를 생략합니다. 각 출력이 모든 입력, 마스크, 다른 출력과 겹치지 않을 때만 사용하세요. |
| `md::AliasMode::ALWAYS_COPY` | `md::always_copy(out)` | 메모리가 분리되어 있어도 산술 타입 입력을 미리 복사합니다. |

축소 결과도 입력에 직접 쓸 수 있습니다. 아래 예제에서는 마지막 행의 원래 값까지 합산한 뒤 같은 행에 열별 합계를 저장합니다.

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

같은 연산에서 입력을 항상 복사하려면 `last` 자리에 `md::always_copy(last)`를 전달합니다. [중첩 정책 헤더](mdtensor/core/base/alias.hpp)에서 제공하는 `md::with_alias_mode<Mode>(out)`으로도 지정할 수 있습니다.

- 복수 출력은 서로 겹치지 않게 준비하세요. 예를 들어 `md::linalg::lu`는 `AUTO`와 `ALWAYS_COPY`에서 출력에 쓰기 전에 출력 뷰 간 중첩을 검사합니다. 한 호출에 `NO_ALIAS`와 `ALWAYS_COPY`를 섞으면 컴파일 오류가 발생합니다.
- 입력 보호는 C++ 산술 타입에 적용됩니다. `std::complex<T>` 원소를 사용하는 경우 `ALWAYS_COPY`에서도 입력과 출력을 분리하세요. 사용자 정의 accessor로 출력에 쓸 때는 서로 다른 논리 원소가 서로 다른 저장 위치를 가리켜야 합니다. 연산 도중 예외가 발생하면 출력에 일부 결과가 남을 수 있습니다.
- 입력 보호용 복사에는 메모리 할당이 발생할 수 있습니다. 실행 시간에 제약이 있는 제어 루프에서는 실제 사용할 크기와 메모리 배치로 할당 여부를 확인하세요. `NO_ALIAS`에서도 알고리즘 자체에 필요한 작업 버퍼는 할당될 수 있습니다.

<details>
<summary>사용자 정의 배치·축소 커널 작성</summary>

[`core::batch`와 `core::batch_while`](mdtensor/core/ufunc/batch.hpp)에서 입력 하나와 출력 하나를 순서대로 전달할 때는 `std::integer_sequence<bool, true, false>{}`로 역할을 지정합니다. 역할을 생략하면 원소 타입이 const인 뷰는 입력으로, 쓰기 가능한 뷰는 출력으로 처리합니다. `const mdspan<int, ...>`도 원소에는 쓸 수 있으므로 가변 뷰를 입력으로 사용할 때는 역할을 명시하세요. [`core::reduce`](mdtensor/core/ufunc/reduce.hpp)도 역할을 명시해 호출합니다. `batch_while`은 콜백이 `false`를 반환하면 반복을 종료합니다.

</details>

## API 목록

표에서 각 함수의 구현을 확인할 수 있습니다. NumPy와 SciPy 링크는 비슷한 연산을 찾기 위한 참고 자료입니다. 인자 순서, 반환 타입, 경계 조건에서의 동작은 다를 수 있습니다.

| 분류 | mdtensor | 관련 NumPy · SciPy 함수 |
|---|---|---|
| 생성 | [`md::empty`](mdtensor/creation/empty.hpp), [`md::eye`](mdtensor/creation/eye.hpp), [`md::zeros`](mdtensor/creation/zeros.hpp), [`md::ones`](mdtensor/creation/ones.hpp), [`md::full`](mdtensor/creation/full.hpp), [`md::nans`](mdtensor/creation/nans.hpp) | [`np.empty`](https://numpy.org/doc/stable/reference/generated/numpy.empty.html), [`np.eye`](https://numpy.org/doc/stable/reference/generated/numpy.eye.html), [`np.zeros`](https://numpy.org/doc/stable/reference/generated/numpy.zeros.html), [`np.ones`](https://numpy.org/doc/stable/reference/generated/numpy.ones.html), [`np.full`](https://numpy.org/doc/stable/reference/generated/numpy.full.html) |
| 기존 크기로 생성 | [`md::empty_like`](mdtensor/creation/empty_like.hpp), [`md::zeros_like`](mdtensor/creation/zeros_like.hpp), [`md::ones_like`](mdtensor/creation/ones_like.hpp), [`md::full_like`](mdtensor/creation/full_like.hpp), [`md::nans_like`](mdtensor/creation/nans_like.hpp) | [`np.empty_like`](https://numpy.org/doc/stable/reference/generated/numpy.empty_like.html), [`np.zeros_like`](https://numpy.org/doc/stable/reference/generated/numpy.zeros_like.html), [`np.ones_like`](https://numpy.org/doc/stable/reference/generated/numpy.ones_like.html), [`np.full_like`](https://numpy.org/doc/stable/reference/generated/numpy.full_like.html) |
| 수열과 복사 | [`md::arange`](mdtensor/creation/arange.hpp), [`md::linspace`](mdtensor/creation/linspace.hpp), [`md::copy`](mdtensor/creation/copy.hpp) | [`np.arange`](https://numpy.org/doc/stable/reference/generated/numpy.arange.html), [`np.linspace`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html), [`np.copy`](https://numpy.org/doc/stable/reference/generated/numpy.copy.html) |
| 모양과 배치 | [`md::reshape`](mdtensor/manipulation/reshape.hpp), [`md::flatten`](mdtensor/manipulation/flatten.hpp), [`md::transpose`](mdtensor/manipulation/transpose.hpp), [`md::expand_dims`](mdtensor/manipulation/expand_dims.hpp) | [`np.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html), [`ndarray.flatten`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.flatten.html), [`np.transpose`](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html), [`np.expand_dims`](https://numpy.org/doc/stable/reference/generated/numpy.expand_dims.html) |
| 배열 결합과 복사 | [`md::broadcast`](mdtensor/manipulation/broadcast.hpp), [`md::broadcast_to`](mdtensor/manipulation/broadcast_to.hpp), [`md::concatenate`](mdtensor/manipulation/concatenate.hpp), [`md::copyto`](mdtensor/manipulation/copyto.hpp) | [`np.broadcast`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast.html), [`np.broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html), [`np.concatenate`](https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html), [`np.copyto`](https://numpy.org/doc/stable/reference/generated/numpy.copyto.html) |
| 산술 | [`md::add`](mdtensor/math/add.hpp), [`md::subtract`](mdtensor/math/subtract.hpp), [`md::multiply`](mdtensor/math/multiply.hpp), [`md::divide`](mdtensor/math/divide.hpp), [`md::remainder`](mdtensor/math/remainder.hpp) | [`np.add`](https://numpy.org/doc/stable/reference/generated/numpy.add.html), [`np.subtract`](https://numpy.org/doc/stable/reference/generated/numpy.subtract.html), [`np.multiply`](https://numpy.org/doc/stable/reference/generated/numpy.multiply.html), [`np.divide`](https://numpy.org/doc/stable/reference/generated/numpy.divide.html), [`np.remainder`](https://numpy.org/doc/stable/reference/generated/numpy.remainder.html) |
| 부호와 크기 | [`md::positive`](mdtensor/math/positive.hpp), [`md::negative`](mdtensor/math/negative.hpp), [`md::sign`](mdtensor/math/sign.hpp), [`md::absolute`](mdtensor/math/absolute.hpp) | [`np.positive`](https://numpy.org/doc/stable/reference/generated/numpy.positive.html), [`np.negative`](https://numpy.org/doc/stable/reference/generated/numpy.negative.html), [`np.sign`](https://numpy.org/doc/stable/reference/generated/numpy.sign.html), [`np.absolute`](https://numpy.org/doc/stable/reference/generated/numpy.absolute.html) |
| 수학 함수 | [`md::sqrt`](mdtensor/math/sqrt.hpp), [`md::log`](mdtensor/math/log.hpp), [`md::sin`](mdtensor/math/sin.hpp), [`md::cos`](mdtensor/math/cos.hpp), [`md::tan`](mdtensor/math/tan.hpp), [`md::atan2`](mdtensor/math/atan2.hpp) | [`np.sqrt`](https://numpy.org/doc/stable/reference/generated/numpy.sqrt.html), [`np.log`](https://numpy.org/doc/stable/reference/generated/numpy.log.html), [`np.sin`](https://numpy.org/doc/stable/reference/generated/numpy.sin.html), [`np.cos`](https://numpy.org/doc/stable/reference/generated/numpy.cos.html), [`np.tan`](https://numpy.org/doc/stable/reference/generated/numpy.tan.html), [`np.atan2`](https://numpy.org/doc/stable/reference/generated/numpy.atan2.html) |
| 각도 변환 | [`md::deg2rad`](mdtensor/math/deg2rad.hpp), [`md::rad2deg`](mdtensor/math/rad2deg.hpp) | [`np.deg2rad`](https://numpy.org/doc/stable/reference/generated/numpy.deg2rad.html), [`np.rad2deg`](https://numpy.org/doc/stable/reference/generated/numpy.rad2deg.html) |
| 원소별 범위 | [`md::minimum`](mdtensor/math/minimum.hpp), [`md::maximum`](mdtensor/math/maximum.hpp), [`md::clip`](mdtensor/math/clip.hpp) | [`np.minimum`](https://numpy.org/doc/stable/reference/generated/numpy.minimum.html), [`np.maximum`](https://numpy.org/doc/stable/reference/generated/numpy.maximum.html), [`np.clip`](https://numpy.org/doc/stable/reference/generated/numpy.clip.html) |
| 축소 | [`md::sum`](mdtensor/math/sum.hpp), [`md::min`](mdtensor/math/min.hpp), [`md::max`](mdtensor/math/max.hpp), [`md::nanmin`](mdtensor/math/nanmin.hpp), [`md::nanmax`](mdtensor/math/nanmax.hpp) | [`np.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html), [`np.min`](https://numpy.org/doc/stable/reference/generated/numpy.min.html), [`np.max`](https://numpy.org/doc/stable/reference/generated/numpy.max.html), [`np.nanmin`](https://numpy.org/doc/stable/reference/generated/numpy.nanmin.html), [`np.nanmax`](https://numpy.org/doc/stable/reference/generated/numpy.nanmax.html) |
| 비교 | [`md::equal`](mdtensor/logic/equal.hpp), [`md::not_equal`](mdtensor/logic/not_equal.hpp), [`md::greater`](mdtensor/logic/greater.hpp), [`md::greater_equal`](mdtensor/logic/greater_equal.hpp), [`md::less`](mdtensor/logic/less.hpp), [`md::less_equal`](mdtensor/logic/less_equal.hpp) | [`np.equal`](https://numpy.org/doc/stable/reference/generated/numpy.equal.html), [`np.not_equal`](https://numpy.org/doc/stable/reference/generated/numpy.not_equal.html), [`np.greater`](https://numpy.org/doc/stable/reference/generated/numpy.greater.html), [`np.greater_equal`](https://numpy.org/doc/stable/reference/generated/numpy.greater_equal.html), [`np.less`](https://numpy.org/doc/stable/reference/generated/numpy.less.html), [`np.less_equal`](https://numpy.org/doc/stable/reference/generated/numpy.less_equal.html) |
| 배열 비교 | [`md::isclose`](mdtensor/logic/isclose.hpp), [`md::allclose`](mdtensor/logic/allclose.hpp), [`md::array_equal`](mdtensor/logic/array_equal.hpp), [`md::array_equiv`](mdtensor/logic/array_equiv.hpp) | [`np.isclose`](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html), [`np.allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html), [`np.array_equal`](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html), [`np.array_equiv`](https://numpy.org/doc/stable/reference/generated/numpy.array_equiv.html) |
| 수의 분류 | [`md::isfinite`](mdtensor/logic/isfinite.hpp), [`md::isnan`](mdtensor/logic/isnan.hpp), [`md::isinf`](mdtensor/logic/isinf.hpp), [`md::isneginf`](mdtensor/logic/isneginf.hpp), [`md::isposinf`](mdtensor/logic/isposinf.hpp) | [`np.isfinite`](https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html), [`np.isnan`](https://numpy.org/doc/stable/reference/generated/numpy.isnan.html), [`np.isinf`](https://numpy.org/doc/stable/reference/generated/numpy.isinf.html), [`np.isneginf`](https://numpy.org/doc/stable/reference/generated/numpy.isneginf.html), [`np.isposinf`](https://numpy.org/doc/stable/reference/generated/numpy.isposinf.html) |
| 논리 | [`md::logical_and`](mdtensor/logic/logical_and.hpp), [`md::logical_or`](mdtensor/logic/logical_or.hpp), [`md::logical_xor`](mdtensor/logic/logical_xor.hpp), [`md::logical_not`](mdtensor/logic/logical_not.hpp), [`md::all`](mdtensor/logic/all.hpp), [`md::any`](mdtensor/logic/any.hpp) | [`np.logical_and`](https://numpy.org/doc/stable/reference/generated/numpy.logical_and.html), [`np.logical_or`](https://numpy.org/doc/stable/reference/generated/numpy.logical_or.html), [`np.logical_xor`](https://numpy.org/doc/stable/reference/generated/numpy.logical_xor.html), [`np.logical_not`](https://numpy.org/doc/stable/reference/generated/numpy.logical_not.html), [`np.all`](https://numpy.org/doc/stable/reference/generated/numpy.all.html), [`np.any`](https://numpy.org/doc/stable/reference/generated/numpy.any.html) |
| 비트 연산 | [`md::bitwise_and`](mdtensor/bitwise/bitwise_and.hpp), [`md::bitwise_or`](mdtensor/bitwise/bitwise_or.hpp), [`md::bitwise_xor`](mdtensor/bitwise/bitwise_xor.hpp), [`md::invert`](mdtensor/bitwise/invert.hpp) | [`np.bitwise_and`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_and.html), [`np.bitwise_or`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_or.html), [`np.bitwise_xor`](https://numpy.org/doc/stable/reference/generated/numpy.bitwise_xor.html), [`np.invert`](https://numpy.org/doc/stable/reference/generated/numpy.invert.html) |
| 비트 이동 | [`md::left_shift`](mdtensor/bitwise/left_shift.hpp), [`md::right_shift`](mdtensor/bitwise/right_shift.hpp) | [`np.left_shift`](https://numpy.org/doc/stable/reference/generated/numpy.left_shift.html), [`np.right_shift`](https://numpy.org/doc/stable/reference/generated/numpy.right_shift.html) |
| 행렬과 벡터의 곱 | [`md::matmul`](mdtensor/linalg/matmul.hpp), [`md::matvec`](mdtensor/linalg/matvec.hpp), [`md::vecmat`](mdtensor/linalg/vecmat.hpp) | [`np.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html), [`np.matvec`](https://numpy.org/doc/stable/reference/generated/numpy.matvec.html), [`np.vecmat`](https://numpy.org/doc/stable/reference/generated/numpy.vecmat.html) |
| 선형대수 | [`md::linalg::cholesky`](mdtensor/linalg/cholesky.hpp), [`md::linalg::norm`](mdtensor/linalg/norm.hpp), [`md::linalg::inv`](mdtensor/linalg/inv.hpp), [`md::linalg::lu`](mdtensor/linalg/lu.hpp), [`md::linalg::solve`](mdtensor/linalg/solve.hpp) | [`np.linalg.cholesky`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html), [`np.linalg.norm`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html), [`np.linalg.inv`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html), [`scipy.linalg.lu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lu.html), [`np.linalg.solve`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) |
| 난수 생성 | [`md::random::rand`](mdtensor/random/rand.hpp), [`md::random::randint`](mdtensor/random/randint.hpp), [`md::random::uniform`](mdtensor/random/uniform.hpp) | [`np.random.rand`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.rand.html), [`np.random.randint`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.randint.html), [`np.random.uniform`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.uniform.html) |
| 유틸리티 | [`md::broadcast_extents`](mdtensor/util/broadcast_extents.hpp), [`md::fill`](mdtensor/util/fill.hpp), [`md::to_string`](mdtensor/util/to_string.hpp) | [`np.broadcast_shapes`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html), [`ndarray.fill`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.fill.html) |

## 백엔드, 테스트 및 벤치마크

현재 `md::Backend::AUTO`는 기본 배치 구현을 사용합니다. 선택형 백엔드는 빌드 시 활성화한 뒤 해당 백엔드를 지원하는 연산에서 명시적으로 지정합니다.

- GCC에서 `-fopenmp`를 사용하면 `md::Backend::OPENMP`를 선택해 가장 바깥쪽 배치 축을 병렬로 처리할 수 있습니다.
- Eigen 헤더 경로를 추가하고 `-DMDTENSOR_USE_EIGEN`을 지정하면 일부 선형대수 연산에서 `md::Backend::EIGEN`을 사용할 수 있습니다. 출력 뷰는 해당 연산에 필요한 Eigen 매핑을 지원해야 합니다.

저장소 루트에서 [Bazelisk](https://github.com/bazelbuild/bazelisk)로 아래 명령을 실행합니다. 단일 헤더 테스트를 실행하려면 먼저 위의 생성 명령으로 `mdtensor.hpp`를 만들어야 합니다.

```bash
bazelisk test //tests/...
bazelisk test --config=single-header //tests/...
bazelisk test --config=eigen //tests/...
bazelisk run //benchmarks/math/add:main
```

[중첩 테스트](tests/core/alias/main.cpp)에는 복수 출력 예제가 있습니다. [조기 종료](tests/core/batch_while_alias/main.cpp), [stride가 있는 뷰](tests/core/strided_alias/main.cpp), [마스크](tests/core/masked_alias/main.cpp), [사용자 정의 accessor](tests/core/accessor_alias/main.cpp), [축소](tests/math/reduce_alias/main.cpp), [선형대수](tests/linalg/alias/main.cpp) 테스트에서도 사용 예제를 확인할 수 있습니다.

## 개발 계획

- NumPy 대응 API와 일반적인 브로드캐스팅 지원 범위 확대
- 지연 평가와 원소별 연산 융합 검토
- 텐서 크기와 계산량을 고려한 백엔드 선택 및 SIMD·GPU 실행 방식 연구

로봇 알고리즘에 벡터 연산을 적용한 사례는 [Motions in Microseconds via Vectorized Sampling-Based Planning](https://arxiv.org/abs/2309.14545)에서 살펴볼 수 있습니다.

## Contributing

이 프로젝트는 현재 적극적으로 관리되고 있으나, 신규 API 추가와 framework 수정은 저자의 필요를 중심으로 진행되고 있습니다. 새로운 API, framework 개선, backend 확장 등을 함께 개발하고 싶은 분들은 issue 또는 pull request를 편하게 생성해 주세요.

---

## License

mdtensor는 Apache License 2.0으로 배포됩니다. 자세한 내용은 [`LICENSE`](LICENSE)를 참고하세요.

mdtensor는 CTMD v0.16.1 (2025.08.19 release)에서 유래한 일부 코드를 포함합니다. CTMD는 Uon Robotics에서 본 저자에 의해 개발된 Apache License 2.0 기반 라이브러리입니다. 이후 mdtensor는 프레임워크 변경, API 확장 구현 등 크게 수정되었습니다.

CTMD의 원저작권은 Uon Robotics에 있으며, mdtensor의 수정 및 확장 부분은 Chan-Soon Lim에 의해 유지 관리됩니다.
