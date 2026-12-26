#!/bin/bash
# One-command AutoEIF setup.
#
#   bash scripts/bootstrap.sh
#
# Synchronizes uv.lock into the checkout's .venv, including maintainer extras,
# and hands off to scripts/doctor.sh. Set AUTOEIF_BOOTSTRAP_PYTHON to select an
# existing interpreter or version, and AUTOEIF_UV to select the uv executable.
#
# What this does NOT do
# ---------------------
# It never touches a Lean toolchain, a mathlib checkout, or a StatLean clone.
# AutoEIF only reads those: `lake build` in a tree treats `.lake/packages` as
# disposable and may delete and re-clone mathlib, so AutoEIF compiles with
# `lean` plus an explicit `LEAN_PATH` and never runs lake in them.
#
# Lean is REQUIRED for a normal run (exit 15 without it): build it once with
# `bash scripts/setup_lean.sh <dir>` (see lean/README.md). Only an explicit
# --no-formal runs without it, and that produces no certificate.
set -eu

REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$REPO/.venv"
UV="${AUTOEIF_UV:-uv}"
# The only accepted argument is the project-local `.venv`; a shared or external
# environment is never synced.
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != ".venv" ] && [ "$1" != "$VENV" ]; }; then
  echo "usage: bash scripts/bootstrap.sh [ .venv ] (project-local environment only)" >&2
  exit 2
fi
for target in "$VENV" "$REPO/.cache" "$REPO/.cache/uv" "$REPO/.cache/uv-python"; do
  if [ -L "$target" ]; then
    echo "refusing to write through a symlinked environment/cache: $target" >&2
    exit 1
  fi
done
export UV_PROJECT_ENVIRONMENT="$VENV"
export UV_CACHE_DIR="$REPO/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$REPO/.cache/uv-python"

echo "AutoEIF bootstrap"
echo "  repository : $REPO"
echo "  virtualenv : $VENV"
echo

if ! command -v "$UV" >/dev/null 2>&1; then
  echo "error: uv not found; install uv or set AUTOEIF_UV to its executable." >&2
  exit 1
fi
UV="$(command -v "$UV")"
case "$UV" in
  */*) UV="$(cd "$(dirname "$UV")" && pwd -P)/$(basename "$UV")" ;;
esac
if [ ! -f "$REPO/uv.lock" ]; then
  echo "error: uv.lock is missing; generate and review it before bootstrapping." >&2
  exit 1
fi

uv_args=()
if [ -n "${AUTOEIF_BOOTSTRAP_PYTHON:-}" ]; then
  bootstrap_python="$AUTOEIF_BOOTSTRAP_PYTHON"
  case "$bootstrap_python" in
    */*) bootstrap_python="$(cd "$(dirname "$bootstrap_python")" && pwd -P)/$(basename "$bootstrap_python")" ;;
  esac
  uv_args=(--python "$bootstrap_python")
fi

echo "==> synchronizing the locked project environment"
cd "$REPO"
# bash 3.2 (macOS) counts an empty array as unset, which `set -u` refuses.
"$UV" sync --locked --all-extras ${uv_args[@]+"${uv_args[@]}"}

echo
echo "==> checking the environment"
AUTOEIF_PYTHON="$VENV/bin/python" bash "$REPO/scripts/doctor.sh"

# The suggested run: a normal run needs Lean (exit 15 without it), so without
# Lean the suggestion is the --no-formal form.
lean_status="$("$VENV/bin/python" -c 'from autoeif.formal.config import DEFAULT_CONFIG as c; print("AVAILABLE" if c.available() else "MISSING")' 2>/dev/null || echo MISSING)"
if [ "$lean_status" = "AVAILABLE" ]; then
  run_cmd="autoeif derive-report --spec examples/specs/variance.json"
else
  run_cmd="autoeif derive-report --no-formal --spec examples/specs/variance.json   # Lean is missing; a normal run exits 15"
fi

cat <<EOF

Next steps
  source $VENV/bin/activate
  autoeif list
  $run_cmd

Docs: docs/getting-started.md
EOF
