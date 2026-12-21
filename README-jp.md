[English](./README.md) | [한국어](./README-ko.md) | [日本語](./README-jp.md) | [简体中文](./README-cn.md)

# mdtensor — NumPy スタイルの C++ テンソルライブラリ

**mdtensor** は、NumPy に似たインターフェースを備えたヘッダーオンリーの C++20 テンソルライブラリです。外部メモリを参照するビューには [mdspan](https://en.cppreference.com/w/cpp/container/mdspan) を、データを所有するテンソルには [Kokkos mdarray](https://github.com/kokkos/mdspan/blob/stable/include/experimental/mdarray) を使用します。軸の数と各軸の長さがコンパイル時にわかれば、コンパイラはその形状に合わせて演算を最適化できます。定数式はコンパイル時に評価できます。

> mdtensor は実験段階にあり、開発の過程で公開 API や内部実装が変更されることがあります。

---

## なぜ新たに数値計算ライブラリを作るのか

NumPy では、ベクトル化とブロードキャストによって多次元配列の演算を簡潔に記述できます。Python でループを直接記述する際のオーバーヘッドを抑え、ライブラリ内部で最適化された処理を活用できます。

著者はロボティクスの研究に長年携わり、Python で記述したアルゴリズムを C++ や C に移植して、PC やマイクロコントローラ（MCU）上での処理を高速化してきました。Python にも PyPy や Numba などの高速化ツールがありますが、要求性能や実行環境の制約から、アルゴリズムを C++ で実装し直し、計算結果が Python 版と一致するかを何度も検証してきました。さらに、SIMD や CPU・GPU による並列処理を活用するには、個別の最適化が必要でした。

C++23 で導入された [`std::mdspan`](https://en.cppreference.com/w/cpp/container/mdspan) は、多次元データを標準的な方法で表現する非所有ビューです。`std::mdspan` では軸の数（rank）がコンパイル時に決まり、各軸の長さ（extent）もコンパイル時に指定できます。こうした情報があれば、コンパイラは多次元演算の構造を事前に解析し、ループ展開などの最適化を行いやすくなります。著者もいくつかの実験を通じて、こうした特性を演算の最適化に活かせることを確認しました。

ロボティクスの分野でも、ベクトル化によってアルゴリズムの実行時間を大幅に短縮した例があります。たとえば、[Motions in Microseconds via Vectorized Sampling-Based Planning](https://arxiv.org/abs/2309.14545) では、順運動学の計算や衝突判定などをベクトル化することで、マイクロ秒単位での経路計画が可能になることを示しています。

こうした経験をもとに、mdtensor は、NumPy のように多次元配列の演算を簡潔に記述できるようにしながら、C++ のコンパイル時の計算とハードウェアアクセラレーションを活用して計算性能を最大限に引き出すことを目指しています。まずはリアルタイム性が求められるロボティクスのアルゴリズムへの適用を念頭に開発を進めています。他の分野でも利用できるよう、NumPy の主要な機能を実装し、Apache License 2.0 のもとで公開しています。

著者は、GPT Astra 6.3 を機に、AI を活用したコードの開発と最適化の可能性がさらに広がったと考えています。特に数値計算ライブラリでは、各演算の数学的な意味と期待する結果をテストで明確に定義できます。そのため、AI を活用して実装・検証・最適化を繰り返すのに適した分野だと考えています。

mdtensor の開発では、以下の開発原則に沿って AI を積極的に活用しています。さまざまな実装方法を試し、テストとベンチマークで正しさと性能を検証する作業を繰り返しながら、計算効率の向上に取り組んでいます。

最終的な目標は、利用者が数式に近い簡潔なコードでアルゴリズムを記述すると、ライブラリが演算の構造とデータの特性を解析し、効率的な計算方法を選んで実行できるようにすることです。

---

## 開発原則

番号が小さいほど、設計上の優先順位が高くなります。ただし、どのような最適化を行う場合も、演算の数学的な正しさと既存の呼び出しの意味を保つ必要があります。

1. **コンパイル時の最適化** — C++ の静的な型、コンパイル時に確定する形状情報、定数式の評価などを積極的に活用し、性能を高めます。
2. **ハードウェアアクセラレーション** — SIMD などのハードウェアアクセラレーションと、複数のコアやプロセスを使った並列処理を積極的に活用し、性能を高めます。
3. **NumPy スタイルのインターフェース** — サポートする演算では、NumPy の呼び出し方を優先します。ただし、コンパイル時の計算に有利な場合は、C++ に適した別のインターフェースを採用することがあります。
4. **NumPy との数学的な互換性** — サポートする演算の数学的な意味は NumPy に従います。境界ケースを除く通常の入力では、入力の型をそろえ、対応する演算オプションを指定したときに、NumPy と一致する結果を返します。浮動小数点演算には、演算ごとに定めた許容誤差を適用します。
5. **境界ケースの扱い** — 境界ケースでは NumPy のアルゴリズムを優先します。ただし、数学的により正確な結果が得られる場合や、性能が大幅に向上する場合は、別のアルゴリズムを採用することがあります。
6. **既存の呼び出しの意味を保つ** — 既存の呼び出しの意味を変えるオーバーロードは追加しません。
7. **外部依存の最小化** — 内部のアルゴリズムを柔軟に変更・最適化できるよう、C++ 標準ライブラリ以外への依存を最小限に抑えます。
8. **AI の活用とテスト駆動開発** — コードの作成と改善に AI を積極的に活用します。テスト駆動開発（Test-Driven Development、TDD）を実践できるよう、各演算の境界ケースで期待する動作をテストコードに明記し、継続的に保守します。NumPy と異なるインターフェースやアルゴリズムを採用した場合も、その動作と期待する結果をテストで明確に定義します。
9. **AI エージェント向けのドキュメント整備** — 他の AI エージェントが mdtensor の設計意図と動作を正確に理解し、容易に活用できるよう、開発原則、API の規約、実装と検証の指針を [AGENTS.md](AGENTS.md) に整理し、常に最新の状態に保ちます。

---

## 簡単な例（[Godbolt で実行 😃](https://godbolt.org/z/bPzEoj451)）

### ブロードキャストを使ったコンパイル時の加算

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

実行結果

```text
a extents: (3, 1, 2)
a: [[[1, 1]], [[1, 1]], [[1, 1]]]

b extents: (2, 1)
b: [[2], [2]]

c extents: (3, 2, 2)
c: [[[3, 3], [3, 3]], [[3, 3], [3, 3]], [[3, 3], [3, 3]]]
```

### 実行ポリシーと出力バッファ

ポリシーを第 1 引数に渡すと、精度とバックエンドをコンパイル時に選択できます。省略時は `BALANCED` と `AUTO` を使用します。次の例では、入力とは別の出力バッファを使用します。

```cpp
constexpr auto control = md::exec::fast.on<md::Backend::NATIVE>();
auto out = md::empty<double>(md::extents<std::size_t, 3, 2, 2>{});
(void)md::add<double>(control, a, b, md::noalias(out));
```

出力バッファをそのまま渡すと、入力とのメモリの重なりを自動的に検査します。入力と重ならない場合にのみ `md::noalias(out)` を使用してください。`md::always_copy(out)` は入力の事前コピーを要求します。`solve`、`inv`、`cholesky` では結果を使用する前に有効性フラグを確認してください。これらの演算では、`BALANCED` は数値的に扱いにくい入力を `ACCURATE` のアルゴリズムで再計算することがあります。`FAST` は再計算のコストを抑えるため、有効な入力でも失敗することがあります。以前の既定のポリシーは `md::exec::accurate` で指定できます。詳しくは [AGENTS.md](AGENTS.md) を参照してください。

---

## 実装済みの API 一覧

| モジュール | mdtensor API | 類似する NumPy・SciPy の関数 |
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

## インストール

mdtensor はヘッダーオンリーのライブラリです。C++20 以降に対応したコンパイラが必要です。このリポジトリの Bazel 設定では、ビルド時に Kokkos mdspan を自動的に取得します。

Bazel を使わずに直接コンパイルする場合は、mdtensor リポジトリのルートと Kokkos mdspan の `include` ディレクトリをインクルードパスに追加し、次のヘッダーをインクルードしてください。

```cpp
#include "mdtensor/mdtensor.hpp"
```

Kokkos mdspan を mdtensor より先にインクルードする翻訳単位がある場合は、プロジェクト全体のコンパイルオプションで `MDSPAN_USE_PAREN_OPERATOR=1` を定義してください。C++23 の多次元 `operator[]` のサポートを維持しながら `operator()` も使用できます。

---

## テストとベンチマーク

このプロジェクトでは、ビルドに [Bazel](https://bazel.build/) を使用しています。Bazel をインストールしたら、リポジトリのルートで以下のコマンドを実行してください。`.devcontainer/dockerfile` から構築した開発コンテナでは、`bazel` の代わりにインストール済みの `bazelisk` を使用してください。

### 1. すべてのテストを実行する

```bash
bazel test tests/...
```

### 2. ベンチマークを実行する（加算の例）

```bash
bazel run benchmarks/math/add:main
```

---

## ロードマップ

- 対応する NumPy API の拡充
- ブロードキャストの一般規則への対応強化
- 遅延評価の導入
- コンパイル時と実行時の計算量の分析に基づく最適なバックエンドの選択（SIMD、CPU・GPU による並列処理など）

---

## コントリビューション

現在は主に著者のニーズに合わせて API やフレームワークを改善しています。新機能や改善の提案は、Issue またはプルリクエストでお寄せください。

公開 API の動作と検証手順については、[AGENTS.md](AGENTS.md) を参照してください。NumPy と異なる動作を導入する場合は、その設計を採用した理由を明記し、回帰テストを追加してください。性能を改善した場合は、測定時の入力条件、ビルドオプション、実行バックエンド、測定結果をあわせてお知らせください。

---

## ライセンス

mdtensor は Apache License 2.0 のもとで配布されています。詳細は [`LICENSE`](LICENSE) を参照してください。

mdtensor には、CTMD v0.16.1（2025 年 8 月 19 日リリース）に由来するコードが一部含まれています。CTMD は著者が Uon Robotics で開発したライブラリで、Apache License 2.0 のもとで公開されています。その後、mdtensor ではフレームワークの変更や API の拡張など、大幅な改修を行いました。

CTMD のオリジナルコードの著作権は Uon Robotics に帰属します。mdtensor で変更・拡張した部分は Chan-Soon Lim が保守しています。
