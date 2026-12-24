#!/bin/bash
# check.sh <proof-file.lean>
#
# Accepts or rejects a candidate proof file for case A16_factorized_known_propensity.
#   1. the frozen statement file itself matches statement.sha256;
#   2. the candidate is byte-identical to the frozen file outside the prover region
#      (everything up to and including the BEGIN marker line, and everything from the END marker
#      line on): definitions, hypotheses, theorem statements and the joined theorems are untouched;
#   3. the prover region contains no `axiom`, no macro / notation / metaprogramming / #eval /
#      unsafe / option tricks (comments and strings are ignored);
#   4. the file compiles (Lean 4.29.1 + StatLean; on a compute node via sbatch, partition YOUR_PARTITION);
#   5. `#print axioms` — appended by this script after a fresh random marker, so that printed
#      text inside the candidate cannot imitate it — is within [propext, Classical.choice,
#      Quot.sound] for each frozen theorem and for the joined theorems.
# Prints one line per theorem and a final PASS / PARTIAL / FAIL line.
# Exit: 0 PASS (joined certificate proved), 3 PARTIAL, 1 nothing proved, 2 rejected.
#
# Environment: FROZEN=<file> FROZEN_SHA=<file>  check against another frozen file (self-tests);
#              CHECK_LOCAL=1                    run lean in place instead of submitting a job;
#              KEEP=1                           keep the work directory.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[ $# -eq 1 ] || { echo "usage: check.sh <proof-file.lean>"; exit 2; }
CAND="$(readlink -f "$1")"
[ -f "$CAND" ] || { echo "FAIL: no such file: $1"; exit 2; }
FROZEN="${FROZEN:-$HERE/Statement.lean}"
FROZEN_SHA="${FROZEN_SHA:-$HERE/statement.sha256}"

want="$(awk '$2=="Statement.lean"{print $1}' "$FROZEN_SHA")"
have="$(sha256sum "$FROZEN" | awk '{print $1}')"
if [ -z "$want" ] || [ "$want" != "$have" ]; then
  echo "FAIL: the frozen statement file does not match $(basename "$FROZEN_SHA") (harness tampered?)"
  exit 2
fi

mkdir -p "$HERE/build"
WORK="$(mktemp -d "$HERE/build/check.XXXXXX")"
NONCE="AUDIT-$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
AUDIT="$WORK/Audit.lean"
echo "candidate : $CAND"
echo "frozen    : $FROZEN (sha256 $have)"
python3 "$HERE/tools/check_core.py" prepare "$FROZEN" "$CAND" "$AUDIT" "$NONCE" > "$WORK/prepare.json"
rc=$?
if [ $rc -ne 0 ]; then
  python3 - "$WORK/prepare.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
for x in r["reasons"]:
    print("FAIL: " + x)
PY
  [ "${KEEP:-0}" = 1 ] || rm -rf "$WORK"
  exit 2
fi
echo "integrity : frozen text outside the prover region is byte-identical; no forbidden construct"
if [ "${CHECK_LOCAL:-0}" = 1 ] || ! command -v sbatch >/dev/null 2>&1; then
  { "$HERE/tools/run_lean.sh" "$AUDIT"; echo "LEAN_EXIT=$?"; } > "$WORK/lean.log" 2>&1
else
  sbatch --wait --quiet -o "$WORK/lean.log" "$HERE/tools/sb_lean.sh" "$HERE/tools/run_lean.sh" "$AUDIT" \
    > "$WORK/sbatch.out" 2>&1
fi
python3 "$HERE/tools/check_core.py" verdict "$WORK/prepare.json" "$WORK/lean.log" "$NONCE"
rc=$?
if [ "${KEEP:-0}" = 1 ] || [ $rc -eq 2 ]; then echo "log       : $WORK/lean.log"; else rm -rf "$WORK"; fi
exit $rc
