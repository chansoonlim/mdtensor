# CI is intentionally separate from .devcontainer/dockerfile.
FROM ubuntu:24.04 AS base

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git libxml2 && \
    rm -rf /var/lib/apt/lists/*

RUN curl -fsSL --retry 3 \
        https://github.com/bazelbuild/bazelisk/releases/download/v1.31.0/bazelisk-linux-amd64 \
        -o /usr/local/bin/bazelisk && \
    echo '37c6c243a5a0d2cb6a16a74012c108c47ae9eb5c0455251881e66e7f393a4ce1  /usr/local/bin/bazelisk' | sha256sum -c - && \
    chmod 0755 /usr/local/bin/bazelisk

WORKDIR /workspaces

# Keep the archive, unpack tools and unused LLVM components out of both images.
FROM base AS unpack
ARG LLVM_VERSION
# Same release and SHA-256 as toolchains_llvm/toolchain/distributions/github.jsonc.
ARG LLVM_SHA256=113b54c397adb2039fa45e38dc8107b9ec5a0baead3a3bac8ccfbb65b2340caa

RUN apt-get update && apt-get install -y --no-install-recommends xz-utils && \
    name="LLVM-${LLVM_VERSION}-Linux-X64" && \
    curl -fsSL --retry 3 "https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VERSION}/$name.tar.xz" -o llvm.tar.xz && \
    echo "$LLVM_SHA256  llvm.tar.xz" | sha256sum -c - && \
    mkdir /opt/llvm && \
    tar -xJf llvm.tar.xz -C /opt/llvm --strip-components=1 \
        --exclude='*/lib/libLLVM*.a' --exclude='*/lib/libMLIR*.a' \
        --exclude='*/lib/libclang*.a' --exclude='*/lib/liblld*.a' \
        "$name/include" "$name/lib" \
        "$name/bin/clang" "$name/bin/clang++" "$name/bin/clang-cpp" \
        "$name/bin/clang-${LLVM_VERSION%%.*}" "$name/bin/ld.lld" "$name/bin/lld" \
        "$name/bin/llvm-ar" "$name/bin/llvm-cov" "$name/bin/llvm-dwp" \
        "$name/bin/llvm-nm" "$name/bin/llvm-objcopy" "$name/bin/llvm-objdump" \
        "$name/bin/llvm-profdata" "$name/bin/llvm-ranlib" "$name/bin/llvm-strip" && \
    rm llvm.tar.xz

FROM base AS llvm
COPY --from=unpack /opt/llvm /opt/llvm
ARG LLVM_VERSION
# Exercise the driver, linker and C++ runtime without changing the host PATH.
RUN /opt/llvm/bin/clang++ --version | grep -F "clang version $LLVM_VERSION" && \
    /opt/llvm/bin/llvm-ar --version && \
    printf '#include <vector>\nint main() { return std::vector<int>{0}[0]; }\n' | \
    /opt/llvm/bin/clang++ -std=c++20 -stdlib=libc++ -fuse-ld=lld \
        -rtlib=compiler-rt -nostdlib++ -x c++ - -o /tmp/check \
        -L/opt/llvm/lib/x86_64-unknown-linux-gnu -L/opt/llvm/lib \
        -l:libc++.a -l:libc++abi.a -l:libunwind.a -lpthread -ldl && \
    /tmp/check && rm /tmp/check
