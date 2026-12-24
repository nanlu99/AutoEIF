#!/usr/bin/env bash
# check.sh <proof-file.lean>
#
# Verdict on a candidate proof of the frozen statement `target_derivative`
# (case A09_quantile).  Prints the individual checks and a final line
#     PASS
# or  FAIL: <reason>
# and exits 0 / 1.
#
#   1. the candidate's text up to and including the theorem statement is
#      byte-identical to frozen/prefix.lean, and the text after the proof is
#      byte-identical to frozen/suffix.lean (both pinned by statement.sha256);
#   2. the proof region contains no sorry/admit/sorryAx/axiom and starts no new
#      command (so nothing can be declared between the frozen statement and the
#      frozen joined theorem);
#   3. Lean (v4.29.1 + StatLean, on a compute node) compiles the file;
#   4. Lean reports no `sorry`, and `#print axioms` of `target_derivative`,
#      `joined_certificate` and its type witness is within
#      {propext, Classical.choice, Quot.sound}.
#
# Environment:
#   CHECK_LOCAL=1        run Lean on this machine instead of submitting a job
#   CHECK_MINUTES=N      time limit of the Lean job (default 60)
#   CHECK_SKIP_STATIC=1  SELF-TEST ONLY: skip steps 1-2, to show that Lean
#                        itself (steps 3-4) also rejects a cheat.  A run with
#                        this flag never prints PASS.
#   CHECK_FROZEN_DIR=dir SELF-TEST ONLY: use another frozen prefix/suffix (the
#                        toy case that exercises the PASS path).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -eq 1 ] || { echo "usage: check.sh <proof-file.lean>"; exit 2; }
CAND="$(readlink -f "$1")"
FROZEN="$(readlink -f "${CHECK_FROZEN_DIR:-$HERE/frozen}")"
PY=${PYTHON:-python3}
[ -f "$CAND" ] || { echo "FAIL: no such file: $1"; exit 1; }

if [ "${CHECK_SKIP_STATIC:-0}" != 1 ]; then
  msg="$($PY "$HERE/check.py" static "$FROZEN" "$CAND")"; rc=$?
  echo "$msg" | grep '^OK' || true
  if [ $rc -ne 0 ]; then echo "FAIL: $(echo "$msg" | sed -n 's/^REASON: //p')"; exit 1; fi
else
  echo "NOTE: CHECK_SKIP_STATIC=1 -- byte-identity and region lint skipped (self-test mode)"
fi

mkdir -p "$HERE/logs"
OUT="$(mktemp -p "$HERE/logs" check.XXXXXX.out)"
if [ "${CHECK_LOCAL:-0}" = 1 ]; then
  bash "$HERE/lean_local.sh" "$CAND" > "$OUT" 2>&1; lrc=$?
else
  bash "$HERE/lean_slurm.sh" "$CAND" "${CHECK_MINUTES:-60}" > "$OUT" 2>&1; lrc=$?
fi
echo "Lean output: $OUT"
msg="$($PY "$HERE/check.py" output "$FROZEN" "$OUT" "$lrc")"; rc=$?
echo "$msg" | grep '^OK' || true
if [ $rc -ne 0 ]; then echo "FAIL: $(echo "$msg" | sed -n 's/^REASON: //p')"; exit 1; fi
if [ "${CHECK_SKIP_STATIC:-0}" = 1 ]; then
  echo "FAIL: Lean accepted the file, but CHECK_SKIP_STATIC=1 never yields PASS (statement identity not checked)"
  exit 1
fi
echo "PASS"
