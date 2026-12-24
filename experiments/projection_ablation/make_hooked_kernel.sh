#!/bin/bash
# Build the M3-removed kernel: a copy of the repository's src/ with the experiment switch (hook.patch) applied.
# The repository itself is never modified.   usage: make_hooked_kernel.sh REPO_ROOT DEST_DIR     then PYTHONPATH=DEST_DIR/src:DEST_DIR
# hook.patch adds one early return to `_project_if_needed` in src/autoeif/pipeline.py, taken only when AUTOEIF_M3_OFF=1 is set in the environment;
# with the variable unset the hooked kernel behaves exactly as the release kernel.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
REPO=${1:?repo root}; DEST=${2:?destination}
rm -rf "$DEST"; mkdir -p "$DEST"
cp -r "$REPO/src" "$DEST/src"
# everything else (lean/, benchmarks/, examples/, experiments/ ...) is shared with the repository by symlink: the kernel locates it relative to src/
for f in "$REPO"/* "$REPO"/.[!.]*; do [ -e "$f" ] && [ "$(basename "$f")" != src ] && [ "$(basename "$f")" != .git ] && ln -s "$(readlink -f "$f")" "$DEST/$(basename "$f")"; done || true
(cd "$DEST" && patch -p1 < "$HERE/hook.patch")
echo "hooked kernel at $DEST/src"
