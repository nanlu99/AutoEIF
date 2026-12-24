#!/bin/bash
# Build the arm-C2 kernel: a copy of the repository's src/ with the six-line derivative-replacement hook (hook.patch) applied.
# The repository itself is never modified.   usage: make_hooked_kernel.sh REPO_ROOT DEST_DIR     then PYTHONPATH=DEST_DIR/src
# hook.patch adds a module global `pipeline.DERIVATIVE_REPLACEMENT = None` and, in `_run_checked` right after the derivation, the lines
#   if DERIVATIVE_REPLACEMENT is not None: raw, _res.compiled_derivative = DERIVATIVE_REPLACEMENT(spec, raw, _res); _res.raw = raw
# With the global left at None the kernel is unchanged.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
REPO=${1:?repo root}; DEST=${2:?destination}
rm -rf "$DEST"; mkdir -p "$DEST"
cp -r "$REPO/src" "$DEST/src"
# everything else (lean/ audit driver, benchmarks/, examples/ ...) is shared with the repository by symlink
for f in "$REPO"/* "$REPO"/.[!.]*; do [ -e "$f" ] && [ "$(basename "$f")" != src ] && [ "$(basename "$f")" != .git ] && ln -s "$(readlink -f "$f")" "$DEST/$(basename "$f")"; done || true
(cd "$DEST" && patch -p1 < "$HERE/hook.patch")
echo "hooked kernel at $DEST/src"
