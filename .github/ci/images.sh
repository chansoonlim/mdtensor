#!/usr/bin/env bash
# Run from the repository root. Never upload source files as build context.
set -euo pipefail

version=$(sed -n 's/^LLVM_VERSION = "\([0-9.]*\)"$/\1/p' MODULE.bazel)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
recipe=$( { cat .github/ci/Dockerfile; echo "$version"; } | sha256sum | cut -d' ' -f1)
repo="ghcr.io/${GITHUB_REPOSITORY,,}-ci"
base="$repo:base-$recipe"
llvm="$repo:llvm-$recipe"
# A trim-only change must not invalidate the base image or the GCC caches.
slim_recipe=$( { echo "$recipe"; cat .github/ci/slim.Dockerfile .github/ci/slim-llvm.sh; } | sha256sum | cut -d' ' -f1)
slim="$repo:slim-$slim_recipe"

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
        if docker manifest inspect "$slim" >/dev/null 2>&1; then
            echo "All images already exist for this recipe."
            exit 0
        fi
        docker pull "$base"
        docker pull "$llvm"
    else
        build --pull --target base -t "$base"
        build --target llvm -t "$llvm"
        docker push "$base"
        docker push "$llvm"
    fi

    full_id=$(docker image inspect --format '{{.Id}}' "$llvm")
    base_layers=$(docker image inspect --format '{{len .RootFS.Layers}}' "$base")
    build -f .github/ci/slim.Dockerfile -t "$slim" \
        --build-arg "BASE_IMAGE=$base" --build-arg "FULL_IMAGE=$llvm" \
        --label "io.mdtensor.llvm.base-layers=$base_layers" \
        --label "io.mdtensor.llvm.full-id=$full_id"
    full_size=$(docker image inspect --format '{{.Size}}' "$llvm")
    slim_size=$(docker image inspect --format '{{.Size}}' "$slim")
    echo "Docker image size in bytes, full=$full_size slim=$slim_size"
    (( slim_size > 0 && slim_size < full_size ))

    # Verify the actual Bazel toolchain on a clean modular suite before
    # publishing. The checkout and Bazel outputs only exist in this container.
    docker run --rm --init \
        --mount "type=bind,source=$GITHUB_WORKSPACE,target=/src,readonly" \
        "$slim" bash -euc '
            cp -a /src/. /workspaces/mdtensor
            cd /workspaces/mdtensor
            bazelisk test //tests/... -c opt --config=clang-ci \
                --nocache_test_results --test_output=errors
        '
    docker push "$slim"
    exit 0
fi

# Normal CI may run before publication. Comparisons require the exact image.
[[ $1 == prepare ]]
image=$base
strategy=cache
if [[ $CI_COMPILER == clang ]]; then
    case $LLVM_SOURCE in
        slim) image=$slim; strategy=slim ;;
        image) image=$llvm; strategy=image ;;
        cache) ;;
        *) echo "::error::Unknown LLVM source"; exit 1 ;;
    esac
fi
if ! docker pull "$image"; then
    if [[ $PHASE != ci ]]; then
        echo "::error::Run Prebuild CI images on main before comparing LLVM."
        exit 1
    fi
    if [[ $strategy == slim ]] && docker pull "$llvm"; then
        echo "::warning::Slim image unavailable. Using the full LLVM image."
        image=$llvm
        strategy=image
    else
        echo "::warning::CI image unavailable. Building the base locally with Bazel-managed dependencies."
        image=mdtensor-ci:local
        strategy=cache
        build --target base -t "$image"
    fi
fi

id=$(docker image inspect --format '{{.Id}}' "$image")
echo "Using $image ($id)"
echo "image=$id" >> "$GITHUB_OUTPUT"
echo "strategy=$strategy" >> "$GITHUB_OUTPUT"
echo "recipe=$recipe" >> "$GITHUB_OUTPUT"
