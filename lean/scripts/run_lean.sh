#!/bin/bash
# Usage: run_lean.sh <file.lean> [extra LEAN_PATH entries...]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/leanenv.sh" || exit "$?"
F="$1"; shift || true
for extra in "$@"; do
  LEAN_PATH="$LEAN_PATH:$extra"
done
export LEAN_PATH
exec lean "$F"
