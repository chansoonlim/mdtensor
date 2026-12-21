#!/usr/bin/env bash
# Run from the repository root without any Bazel-provided definitions.
set -euo pipefail
mdspan=${1:?Pass the Kokkos mdspan include directory}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Check benchmark aggregation on the host without timing a shared runner.
python3 -B -m unittest discover -s benchmarks -p test_compare.py
python3 -B -m unittest discover -s tools/tuning

first_block() {
    awk -v lang="$1" '$0 == "```" lang { body = 1; next }
        body && $0 == "```" { exit }
        body { print }' "$2"
}

# Run the policy snippet in the scope of the broadcast example. Keep
# translations in sync without comparing localized prose.
example() {
    awk '/^```cpp$/ { ++block; body = 1; next }
         body && /^```$/ { body = 0; next }
         body && block == 1 && $0 != "}" { print }
         body && block == 2 { print; policy = 1 }
         END { if (!policy) exit 1
               print "return md::array_equal(c, out) ? 0 : 1;"
               print "}" }' "$1"
}
example README.md > "$tmp/example.cpp"
for readme in README-ko.md README-jp.md README-cn.md; do
    example "$readme" > "$tmp/translation.cpp"
    diff -u "$tmp/example.cpp" "$tmp/translation.cpp"
done
first_block text README.md > "$tmp/expected"
first_block cpp AGENTS.md > "$tmp/guide.cpp"
test -s "$tmp/guide.cpp" && test -s "$tmp/expected" || exit 1
cat >> "$tmp/guide.cpp" <<'CPP'
static_assert(x(0, 1) == 2);
#if defined(__cpp_multidimensional_subscript) && defined(REAL_GCC)
static_assert(MDSPAN_USE_BRACKET_OPERATOR);
static_assert(x[0, 1] == 2);
#endif
CPP
python3 make_single_header.py mdtensor/mdtensor.hpp > "$tmp/mdtensor.hpp"
for header in mdtensor/mdtensor.hpp mdtensor.hpp; do
    for source in example guide; do
        sed "s|mdtensor/mdtensor.hpp|$header|" "$tmp/$source.cpp" > "$tmp/$source-test.cpp"
    done
    for std in c++20 c++23; do
        echo "Testing $header with $std"
        cxx=("${CXX:-g++}" "-std=$std" -I. -isystem "$mdspan")
        "${cxx[@]}" "$tmp/example-test.cpp" -o "$tmp/example"
        "$tmp/example" > "$tmp/actual"
        diff -u "$tmp/expected" "$tmp/actual"
        "${cxx[@]}" -fsyntax-only "$tmp/guide-test.cpp"
    done
    # Projects that include Kokkos first must enable () in all translation units.
    "${cxx[@]}" -DMDSPAN_USE_PAREN_OPERATOR=1 -include mdspan/mdarray.hpp \
        -fsyntax-only "$tmp/guide-test.cpp"
done
