#!/bin/bash
# Build the StatLean modules that the AutoEIF bridge needs but whose prebuilt
# oleans do not correspond to the pinned revision.
#
# STRICTLY READ-ONLY with respect to external trees: sources are read from the
# pinned clone, prebuilt oleans are read from the prebuilt tree
# (AUTOEIF_LEAN_PREBUILT), and every output goes into this checkout's
# lean/build/lib. No lake, no fetching, no
# mutation of anything outside the repository.
#
# Usage: bash lean/scripts/build_pinned.sh <Module.Name> [...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
. "$HERE/leanenv.sh"
autoeif_require_pinned_source "$REPO"

PIN="$AUTOEIF_STATLEAN_SRC"
OUT="$REPO/lean/build/lib"
for target in "$REPO/lean" "$REPO/lean/build" "$OUT"; do
  [ ! -L "$target" ] || { echo "refusing a symlinked build output: $target" >&2; exit 1; }
done
mkdir -p "$OUT"

# The freshly built (pinned) oleans must SHADOW the prebuilt ones, so they go
# first on the search path.
export LEAN_PATH="$OUT:$LEAN_PATH"

# `lean` requires its input to sit under the directory it is invoked from, so
# the script runs from the pinned clone. That is a read-only `cd`: every artifact is written
# to $OUT inside this checkout via an absolute -o path.
cd "$PIN" || exit 1

for mod in "$@"; do
  if [[ ! "$mod" =~ ^StatLean(\.[A-Za-z_][A-Za-z_0-9]*)+$ ]]; then
    echo "invalid StatLean module name: $mod" >&2
    exit 1
  fi
  rel="${mod//.//}"
  src="$PIN/$rel.lean"
  dst="$OUT/$rel.olean"
  target="$OUT"
  IFS=/ read -r -a components <<< "$rel"
  for component in "${components[@]}"; do
    target="$target/$component"
    [ ! -L "$target" ] || { echo "refusing a symlinked build path: $target" >&2; exit 1; }
  done
  [ ! -L "$dst" ] || { echo "refusing a symlinked olean: $dst" >&2; exit 1; }
  if [ ! -f "$src" ]; then
    echo "MISSING SOURCE: $src" >&2
    exit 1
  fi
  # File mtimes do not establish which source an existing olean came from.
  # Rebuild each explicitly requested module against the measured pin.
  mkdir -p "$(dirname "$dst")"
  echo "building    $mod"
  if ! lean -o "$dst" "$rel.lean"; then
    echo "FAILED      $mod" >&2
    exit 1
  fi
done
echo "all requested modules built into $OUT"
