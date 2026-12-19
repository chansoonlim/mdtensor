#!/usr/bin/env bash
# Run from the repository root. Never upload source files as build context.
set -euo pipefail

version=$(sed -n 's/^LLVM_VERSION = "\([0-9.]*\)"$/\1/p' MODULE.bazel)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
bazel_version=$(<.bazelversion)
[[ $bazel_version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
recipe=$( { cat .github/ci/Dockerfile; echo "$version"; echo "$bazel_version"; } | sha256sum | cut -d' ' -f1)
repo="ghcr.io/${GITHUB_REPOSITORY,,}-ci"
base="$repo:base-$recipe"
# A trim-only change must not invalidate the base image or the GCC caches.
slim_recipe=$( { echo "$recipe"; cat .github/ci/slim-llvm.sh; } | sha256sum | cut -d' ' -f1)
slim="$repo:slim-$slim_recipe"

# Keep package credentials outside the checkout and all cache directories.
case "$1" in
    publish)
        [[ $GITHUB_REF == refs/heads/main && ( $GITHUB_EVENT_NAME == push || $GITHUB_EVENT_NAME == workflow_dispatch ) ]]
        export DOCKER_CONFIG
        DOCKER_CONFIG=$(mktemp -d)
        trap 'rm -rf "$DOCKER_CONFIG"' EXIT ;;
    plan|local)
        : "${DOCKER_CONFIG:?Provided by prepare-ci}"
        case "$COMPILER" in
            gcc) target=base; tag=$base ;;
            clang) target=slim; tag=$slim ;;
            *) exit 2 ;;
        esac ;;
    *) exit 2 ;;
esac
if [[ -n ${GH_TOKEN:-} ]]; then
    if ! printf '%s' "$GH_TOKEN" | docker login ghcr.io -u "$GITHUB_ACTOR" --password-stdin; then
        [[ $1 == plan ]] || exit 1
        echo "::warning::GHCR login failed. Trying an anonymous pull."
    fi
    unset GH_TOKEN
fi

build() {
    docker build --build-arg "LLVM_VERSION=$version" --build-arg "BAZEL_VERSION=$bazel_version" \
        --label "org.opencontainers.image.source=$GITHUB_SERVER_URL/$GITHUB_REPOSITORY" \
        "$@" .github/ci
}

if [[ $1 == plan ]]; then
    jq -n --arg recipe "$recipe" --arg tag "$tag" \
        '{recipe: $recipe, tag: $tag}' > "$DOCKER_CONFIG/plan.json"
elif [[ $1 == local ]]; then
    build --target "$target" -t mdtensor-ci:local
else
    # A manual rebuild refreshes both images. Pushes only publish missing tags.
    for target in base slim; do
        tag=$base
        if [[ $target == slim ]]; then tag=$slim; fi
        if [[ $GITHUB_EVENT_NAME == push ]] && docker manifest inspect "$tag" >/dev/null 2>&1; then
            continue
        fi
        build --pull --target "$target" -t "$tag"
        docker push "$tag"
    done
fi
