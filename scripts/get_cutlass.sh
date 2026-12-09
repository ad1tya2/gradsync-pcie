#!/usr/bin/env bash
# Fetch pinned CUTLASS headers into third_party/cutlass (include/ + LICENSE only).
# Shallow sparse clone of one tag; the .git directory is not kept.
#
# Run from anywhere with internet access (e.g. a cluster login node).
#
#   bash scripts/get_cutlass.sh            # default tag (the one that compiled with nvcc 12.6)
#   bash scripts/get_cutlass.sh v3.5.1
set -euo pipefail

TAG="${1:-v3.5.1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/cutlass"
MARK="$DEST/include/cutlass/gemm/device/gemm.h"

if [ -f "$DEST/VERSION" ] && [ "$(tr -d '[:space:]' < "$DEST/VERSION")" = "$TAG" ] && [ -f "$MARK" ] && [ -f "$DEST/LICENSE" ]; then
    echo "cutlass $TAG already at $DEST"
    exit 0
fi

tmpdir="$(mktemp -d)"
cleanup() { rm -rf "$tmpdir"; }
trap cleanup EXIT

echo "cloning CUTLASS $TAG (headers only) ..."
git clone --depth 1 --branch "$TAG" --filter=blob:none --sparse https://github.com/NVIDIA/cutlass.git "$tmpdir/src"
# Root checkout has LICENSE.txt. Switching the sparse set to include/ drops it from the worktree.
cp -a "$tmpdir/src/LICENSE.txt" "$tmpdir/LICENSE.txt"
git -C "$tmpdir/src" sparse-checkout set include

rm -rf "$DEST"
mkdir -p "$DEST"
cp -a "$tmpdir/src/include" "$DEST/include"
cp -a "$tmpdir/LICENSE.txt" "$DEST/LICENSE"
printf '%s\n' "$TAG" > "$DEST/VERSION"
echo "cutlass $TAG -> $DEST"
du -sh "$DEST"
