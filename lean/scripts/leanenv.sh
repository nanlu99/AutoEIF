#!/bin/bash
# Source this file before changing cwd. All external trees are read-only.
# Relative environment values refer to the caller's initial working directory.
autoeif_abs_dir() {
  if [ ! -d "$1" ]; then
    echo "missing configured directory: $1" >&2
    return 1
  fi
  (cd "$1" && pwd -P)
}

if [ -n "${AUTOEIF_LEAN_BIN:-}" ]; then
  LEAN_BIN="$(autoeif_abs_dir "$AUTOEIF_LEAN_BIN")" || return 1
else
  _autoeif_lean="$(command -v lean)" || {
    echo "set AUTOEIF_LEAN_BIN or put the pinned lean executable on PATH" >&2
    return 1
  }
  LEAN_BIN="$(autoeif_abs_dir "$(dirname "$_autoeif_lean")")" || return 1
fi
if [ ! -x "$LEAN_BIN/lean" ]; then
  echo "no executable lean in $LEAN_BIN" >&2
  return 1
fi
export AUTOEIF_LEAN_BIN="$LEAN_BIN"
export PATH="$LEAN_BIN:$PATH"

STATLEAN_BUILT=""
if [ -n "${AUTOEIF_LEAN_PREBUILT:-}" ]; then
  STATLEAN_BUILT="$(autoeif_abs_dir "$AUTOEIF_LEAN_PREBUILT")" || return 1
  export AUTOEIF_LEAN_PREBUILT="$STATLEAN_BUILT"
fi
if [ -n "${AUTOEIF_STATLEAN_SRC:-}" ]; then
  AUTOEIF_STATLEAN_SRC="$(autoeif_abs_dir "$AUTOEIF_STATLEAN_SRC")" || return 1
  export AUTOEIF_STATLEAN_SRC
fi
LP=""
if [ -n "${AUTOEIF_LEAN_LOCAL_BUILD:-}" ]; then
  AUTOEIF_LEAN_LOCAL_BUILD="$(autoeif_abs_dir "$AUTOEIF_LEAN_LOCAL_BUILD")" || return 1
  export AUTOEIF_LEAN_LOCAL_BUILD
  LP="$AUTOEIF_LEAN_LOCAL_BUILD"
fi
if [ -n "${LEAN_PATH:-}" ]; then
  IFS=: read -r -a _autoeif_entries <<< "$LEAN_PATH"
  for _autoeif_entry in "${_autoeif_entries[@]}"; do
    [ -n "$_autoeif_entry" ] || continue
    d="$(autoeif_abs_dir "$_autoeif_entry")" || return 1
    LP="${LP:+$LP:}$d"
  done
elif [ -n "$STATLEAN_BUILT" ]; then
  for p in mathlib batteries aesop Qq proofwidgets importGraph plausible LeanSearchClient Cli; do
    d="$STATLEAN_BUILT/.lake/packages/$p/.lake/build/lib/lean"
    if [ -d "$d" ]; then LP="${LP:+$LP:}$d"; fi
  done
  d="$STATLEAN_BUILT/.lake/build/lib/lean"
  if [ -d "$d" ]; then LP="${LP:+$LP:}$d"; fi
fi
if [ -z "$LP" ]; then
  echo "set AUTOEIF_LEAN_PREBUILT or LEAN_PATH to existing compiled dependencies" >&2
  return 1
fi
export LEAN_PATH="$LP"

# Build helpers call this explicitly; ordinary rechecking may have no sources.
autoeif_require_pinned_source() {
  local repo="$1" expected observed dirty top
  if [ -z "${AUTOEIF_STATLEAN_SRC:-}" ] || [ ! -e "$AUTOEIF_STATLEAN_SRC/.git" ]; then
    echo "AUTOEIF_STATLEAN_SRC must name the pinned source checkout" >&2
    return 1
  fi
  expected="$(sed -n 's/^STATLEAN_REV = "\([^"]*\)"/\1/p' "$repo/src/autoeif/formal/config.py")"
  [ -n "$expected" ] || { echo "cannot read the requested StatLean revision" >&2; return 1; }
  top="$(git -C "$AUTOEIF_STATLEAN_SRC" rev-parse --show-toplevel)" || return 1
  top="$(autoeif_abs_dir "$top")" || return 1
  [ "$top" = "$AUTOEIF_STATLEAN_SRC" ] || { echo "source path is not the checkout root" >&2; return 1; }
  observed="$(git -C "$AUTOEIF_STATLEAN_SRC" rev-parse HEAD)" || return 1
  dirty="$(git -C "$AUTOEIF_STATLEAN_SRC" status --porcelain --untracked-files=all)" || return 1
  if [ "$observed" != "$expected" ] || [ -n "$dirty" ]; then
    echo "source checkout must be clean at $expected; measured $observed" >&2
    return 1
  fi
}
