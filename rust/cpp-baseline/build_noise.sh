#!/usr/bin/env bash
# Build & run the FastNoiseLite dumper, regenerating the C++ golden dump
# consumed by voxel-core's `fastnoise_parity` test.
#
# The dumper compiles the REAL upstream `thirdparty/fast_noise/FastNoiseLite.h`
# (the engine behind upstream's `ZN_FastNoiseLite`), so the printed values are
# what upstream's C++ gives, not a hand copy.
#
# Usage:
#   ./build_noise.sh            # default: g++, output to voxel-core golden dir
#   CXX=clang++ ./build_noise.sh
#   NOISE_BASELINE_ONLY_BUILD=1 ./build_noise.sh   # build, print nothing
#
# Requirements: a C++17 compiler (g++ or clang++).

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"          # godot_voxel repo root
BUILD="$HERE/build"
CXX="${CXX:-g++}"

mkdir -p "$BUILD/thirdparty/fast_noise"

# The C++ runtime sources are gone from the working tree (the Rust port is the
# source of truth), so extract the pinned upstream header from the git object
# recorded in rust/voxel-gdext/api/port_status.json. Requires the object to be
# present in the local clone.
PINNED_UPSTREAM="44ef4bf1e9914fed7c02b5577c494ff11342d2d2"
UPSTREAM_HEADER_PATH="thirdparty/fast_noise/FastNoiseLite.h"
if ! git cat-file -t "$PINNED_UPSTREAM" >/dev/null 2>&1; then
	echo "ERROR: pinned upstream commit $PINNED_UPSTREAM is not present in the local clone." >&2
	echo "       Run: git fetch upstream $PINNED_UPSTREAM (or clone with full history)." >&2
	exit 1
fi
git cat-file -p "${PINNED_UPSTREAM}:${UPSTREAM_HEADER_PATH}" > "$BUILD/thirdparty/fast_noise/FastNoiseLite.h"

# -O2 as upstream's release build: without fast-math it changes no result.
"$CXX" -std=c++17 -O2 -I"$BUILD" "$HERE/dump_noise.cpp" -o "$BUILD/dump_noise"

OUT="$REPO/rust/voxel-core/tests/golden/fastnoise_lite_cpp.txt"
"$BUILD/dump_noise" > "$OUT"
echo "wrote $OUT ($(wc -l < "$OUT") lines)"
