# The published LLVM image is the source, not a runtime layer.
ARG FULL_IMAGE=scratch
ARG BASE_IMAGE=scratch
FROM ${FULL_IMAGE} AS extract
ARG LLVM_VERSION
COPY slim-llvm.sh /tmp/slim-llvm.sh
RUN bash /tmp/slim-llvm.sh /opt/llvm /runtime "$LLVM_VERSION"

FROM ${BASE_IMAGE}
COPY --from=extract /runtime/ /opt/llvm/
ARG LLVM_VERSION
RUN /opt/llvm/bin/clang++ --version | grep -F "clang version $LLVM_VERSION" && \
    /opt/llvm/bin/ld.lld --version && /opt/llvm/bin/llvm-ar --version
