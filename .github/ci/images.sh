#!/usr/bin/env bash
# Run from the repository root. Never upload source files as build context.
set -euo pipefail

version=$(sed -n 's/^LLVM_VERSION = "\([0-9.]*\)"$/\1/p' MODULE.bazel)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
recipe=$( { cat .github/ci/Dockerfile; echo "$version"; } | sha256sum | cut -d' ' -f1)
repo="ghcr.io/${GITHUB_REPOSITORY,,}-ci"
base="$repo:base-$recipe"
llvm="$repo:llvm-$recipe"

# Keep package credentials outside the checkout and all cache directories.
export DOCKER_CONFIG
DOCKER_CONFIG=$(mktemp -d)
trap 'rm -rf "$DOCKER_CONFIG"' EXIT
if [[ -n ${GH_TOKEN:-} ]]; then
    if ! printf '%s' "$GH_TOKEN" | docker login ghcr.io -u "$GITHUB_ACTOR" --password-stdin; then
        [[ $1 == prepare && $PHASE == ci ]] || exit 1
        echo "::warning::GHCR login failed. Trying an anonymous pull."
    fi
    unset GH_TOKEN
fi

build() {
    docker build --build-arg "LLVM_VERSION=$version" \
        --label "org.opencontainers.image.source=$GITHUB_SERVER_URL/$GITHUB_REPOSITORY" \
        "$@" .github/ci
}

if [[ $1 == publish ]]; then
    [[ $GITHUB_REF == refs/heads/main && $GITHUB_EVENT_NAME != pull_request ]]
    if [[ $GITHUB_EVENT_NAME == push ]] &&
        docker manifest inspect "$base" >/dev/null 2>&1 &&
        docker manifest inspect "$llvm" >/dev/null 2>&1; then
        echo "Both images already exist for this recipe."
        exit 0
    fi
    build --pull --target base -t "$base"
    docker push "$base"
    build --target llvm -t "$llvm"
    docker push "$llvm"
    exit 0
fi

# Pull the requested image. PRs and a first push can precede publication.
# The benchmark must never silently substitute a local build or another arm.
[[ $1 == prepare ]]
image=$base
strategy=cache
if [[ $CI_COMPILER == clang && $LLVM_SOURCE == image ]]; then
    image=$llvm
    strategy=image
fi
if ! docker pull "$image"; then
    if [[ $PHASE != ci ]]; then
        echo "::error::Run Prebuild CI images on main before comparing LLVM."
        exit 1
    fi
    echo "::warning::CI image unavailable. Building the base locally with Bazel-managed dependencies."
    image=mdtensor-ci:local
    strategy=cache
    build --target base -t "$image"
fi

id=$(docker image inspect --format '{{.Id}}' "$image")
echo "Using $image ($id)"
echo "image=$id" >> "$GITHUB_OUTPUT"
echo "strategy=$strategy" >> "$GITHUB_OUTPUT"
echo "recipe=$recipe" >> "$GITHUB_OUTPUT"
