# CI is intentionally separate from .devcontainer/dockerfile.
# Keep download tools and temporary archives out of all published images.
FROM ubuntu:24.04 AS fetch

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils && \
    rm -rf /var/lib/apt/lists/*

FROM fetch AS bazel
ARG BAZEL_VERSION
# Update with .bazelversion. Digest of the official bazel-8.7.0-linux-x86_64.
ARG BAZEL_SHA256=d7606e679b78067c811096fb3d6cf135225b528835ca396e3a4dddf957859544
RUN curl -fsSL --retry 3 \
        https://github.com/bazelbuild/bazelisk/releases/download/v1.31.0/bazelisk-linux-amd64 \
        -o /usr/local/bin/bazelisk && \
    echo '37c6c243a5a0d2cb6a16a74012c108c47ae9eb5c0455251881e66e7f393a4ce1  /usr/local/bin/bazelisk' | sha256sum -c - && \
    curl -fsSL --retry 3 \
        "https://github.com/bazelbuild/bazel/releases/download/${BAZEL_VERSION}/bazel-${BAZEL_VERSION}-linux-x86_64" \
        -o /usr/local/bin/bazel && \
    echo "$BAZEL_SHA256  /usr/local/bin/bazel" | sha256sum -c - && \
    chmod 0755 /usr/local/bin/bazelisk /usr/local/bin/bazel

FROM ubuntu:24.04 AS base
# Bazel resolves pinned archives itself. Checkout and publication run on the host.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        binutils ca-certificates g++ libxml2 patch && \
    rm -rf /var/lib/apt/lists/*

COPY --from=bazel /usr/local/bin/bazel /usr/local/bin/bazelisk /usr/local/bin/
ARG BAZEL_VERSION
ENV USE_BAZEL_VERSION=/usr/local/bin/bazel
RUN --network=none bazelisk --version | grep -Fx "bazel $BAZEL_VERSION" && \
    printf '#include <vector>\nint main() { return std::vector<int>{0}[0]; }\n' | \
    g++ -std=c++20 -x c++ - -o /tmp/check && /tmp/check && rm /tmp/check

WORKDIR /workspaces

# Keep the archive, unpack tools and unused LLVM components out of both images.
FROM fetch AS unpack
ARG LLVM_VERSION
# Same release and SHA-256 as toolchains_llvm/toolchain/distributions/github.jsonc.
ARG LLVM_SHA256=113b54c397adb2039fa45e38dc8107b9ec5a0baead3a3bac8ccfbb65b2340caa

RUN name="LLVM-${LLVM_VERSION}-Linux-X64" && \
    curl -fsSL --retry 3 "https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VERSION}/$name.tar.xz" -o llvm.tar.xz && \
    echo "$LLVM_SHA256  llvm.tar.xz" | sha256sum -c - && \
    mkdir /opt/llvm && \
    tar -xJf llvm.tar.xz -C /opt/llvm --strip-components=1 \
        --exclude='*/lib/libLLVM*.a' --exclude='*/lib/libMLIR*.a' \
        --exclude='*/lib/libclang*.a' --exclude='*/lib/liblld*.a' \
        "$name/include" "$name/lib" \
        "$name/bin/clang" "$name/bin/clang++" "$name/bin/clang-cpp" \
        "$name/bin/clang-${LLVM_VERSION%%.*}" "$name/bin/ld.lld" "$name/bin/lld" \
        "$name/bin/llvm-ar" "$name/bin/llvm-ranlib" "$name/bin/llvm-strip" \
        "$name/bin/llvm-nm" "$name/bin/llvm-objcopy" && \
    rm llvm.tar.xz

# Resolve shared libraries in the same environment as the final image.
# Mount the unpacked distribution only while selecting runtime files.
FROM base AS trim
ARG LLVM_VERSION
COPY slim-llvm.sh /tmp/slim-llvm.sh
RUN --mount=type=bind,from=unpack,source=/opt/llvm,target=/opt/llvm \
    bash /tmp/slim-llvm.sh /opt/llvm /runtime "$LLVM_VERSION"

FROM base AS slim
COPY --from=trim /runtime/ /opt/llvm/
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
