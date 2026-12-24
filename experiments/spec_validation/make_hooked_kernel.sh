#!/bin/bash
# Build the M1-replaced-by-an-LLM system: a copy of the repository's src/ with the experiment switch (hook.patch) applied.
# The repository itself is never modified.   usage: make_hooked_kernel.sh REPO_ROOT DEST_DIR     then PYTHONPATH=REPO_ROOT:DEST_DIR/src
# hook.patch adds `autoeif.spec._M1_ABLATION` (default None), `_legality()` (replacing the legality `raise SpecError` sites) and
# a small bypass of the adjudication stop in `pipeline.run`; all of it is inert while `_M1_ABLATION` is None.
set -euo pipefail
HERE=$(dirname "$(readlink -f "$0")")
REPO=${1:?repo root}; DEST=${2:?destination}
rm -rf "$DEST"; mkdir -p "$DEST"
cp -r "$REPO/src" "$DEST/src"
# everything else (lean/, benchmarks/, examples/ ...) is shared with the repository by symlink: the kernel locates it relative to src/
for f in "$REPO"/* "$REPO"/.[!.]*; do [ -e "$f" ] && [ "$(basename "$f")" != src ] && [ "$(basename "$f")" != .git ] && ln -s "$(readlink -f "$f")" "$DEST/$(basename "$f")"; done || true
(cd "$DEST" && patch -p1 < "$HERE/hook.patch")
echo "hooked kernel at $DEST/src"
