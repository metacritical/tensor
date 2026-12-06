#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ $# != 1 ]]; then
  printf 'Usage: %s {macos|linux/arm64|linux/amd64}\n' "$0" >&2
  exit 2
fi

case "$1" in
  macos)
    if [[ $(uname -s) != Darwin ]]; then
      printf 'Metal verification requires a macOS host with a supported GPU.\n' >&2
      exit 2
    fi
    exec "${RUBY:-ruby}" "$root/scripts/check-target.rb" metal
    ;;
  linux/arm64|linux/amd64)
    # Use the target image's own Ruby, headers, compiler and linker. The
    # bind mount is read-only, and the test script builds in a temp directory.
    exec "${CONTAINER_ENGINE:-docker}" run --rm --platform "$1" \
      --mount "type=bind,src=$root,dst=/source,readonly" \
      "${TENSOR_RUBY_IMAGE:-ruby:3.4}" ruby /source/scripts/check-target.rb portable
    ;;
  *)
    printf 'Unknown target %s (expected macos, linux/arm64 or linux/amd64).\n' "$1" >&2
    exit 2
    ;;
esac
