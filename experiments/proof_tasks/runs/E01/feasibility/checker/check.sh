#!/bin/bash
# check.sh <proof-file>
#
# Accepts a candidate proof of the FROZEN statement in Statement.lean. Prints
#   PASS            (exit 0)   or   FAIL: <reason>   (exit 1).
#
# Layers, in order (the first failure is reported):
#   0. the frozen reference files match statement.sha256;
#   1. TEXT   — the candidate is  <frozen prefix> <proof> <frozen suffix>, byte for
#               byte: the prefix is everything up to and including the statement of
#               `target_derivative` (through `:= by`), the suffix is everything after
#               the hole (joined headline, `#print axioms`, type witness). The proof
#               text contains no `sorry`/`admit`/`sorryAx`/`axiom`, and no command
#               keyword (it must be one tactic block);
#   2. LEAN   — the candidate compiles (exit 0, no error, no "declaration uses
#               sorry"), and its `#print axioms autoeif_certificate_joined` is within
#               {propext, Classical.choice, Quot.sound};
#   3. AUDIT  — a SEPARATE Lean process imports the compiled candidate, re-elaborates
#               the frozen joined type against `autoeif_certificate_joined`, and
#               collects the axioms from the environment (Audit.lean).
#
# Lean runs on a compute node through `sbatch --wait` (partition YOUR_PARTITION;
# ~2-4 min). Set CHECK_LOCAL=1 to run Lean in the current shell instead (only
# when already on a compute node with >= 8 GB).
#
# Environment (testing only): FROZEN_DIR (default: this directory) — directory
# holding Statement.lean, Audit.lean, statement.sha256; CHECK_SKIP_TEXT_SCAN=1 —
# skip layer 1's forbidden-token scan (NOT the byte comparison) so that the
# self-tests can show layers 2-3 catching the same cheat; a PASS obtained with
# this variable set is reported as "PASS (text scan skipped — not an acceptance)".
set -u
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
FROZEN_DIR="${FROZEN_DIR:-$HERE}"
PY=python3
if [ $# -ne 1 ] || [ ! -f "$1" ]; then echo "usage: check.sh <proof-file>"; exit 2; fi
CAND="$(readlink -f "$1")"

# -- layer 0
if ! (cd "$FROZEN_DIR" && sha256sum -c --quiet statement.sha256 >/dev/null 2>&1); then
  echo "FAIL: frozen reference files in $FROZEN_DIR do not match statement.sha256"; exit 1
fi

# -- layer 1
if [ "${CHECK_SKIP_TEXT_SCAN:-0}" = 1 ]; then
  T=$(cd "$HERE/tools" && $PY -c '
import sys, check_lib as c
from pathlib import Path
frozen = Path(sys.argv[1]).read_text(); cand = Path(sys.argv[2]).read_text()
p, s = c.split_frozen(frozen)
if not cand.startswith(p): c.fail("the text up to and including the statement of `target_derivative` is not byte-identical to the frozen file")
if len(cand) < len(p) + len(s) or not cand.endswith(s): c.fail("the text after the proof is not byte-identical to the frozen file")
print("OK text: byte comparison only (forbidden-token scan SKIPPED)")
' "$FROZEN_DIR/Statement.lean" "$CAND") || { echo "$T"; exit 1; }
else
  T=$($PY "$HERE/tools/check_lib.py" text "$FROZEN_DIR/Statement.lean" "$CAND") || { echo "$T"; exit 1; }
fi
echo "$T" >&2

# -- layers 2 and 3
RUN="${CHECK_WORKDIR:-$HERE/check_runs/$(basename "$CAND" .lean).$(date +%Y%m%d-%H%M%S).$$}"
mkdir -p "$RUN"
cp "$CAND" "$RUN/E01Candidate.lean"
cp "$FROZEN_DIR/Audit.lean" "$RUN/Audit.lean"
cat > "$RUN/job.sh" <<JOBEOF
#!/bin/bash
#SBATCH -p YOUR_PARTITION
#SBATCH -c 2
#SBATCH --mem=12G
#SBATCH -t 01:00:00
#SBATCH -J e01check
cd "$RUN"
echo "host=\$(hostname) date=\$(date -Is)" > host.txt
"$HERE/tools/lean.sh" -o E01Candidate.olean E01Candidate.lean > compile.out 2>&1
echo \$? > compile.exit
if [ -f E01Candidate.olean ]; then
  EXTRA_LEAN_PATH="$RUN" "$HERE/tools/lean.sh" Audit.lean > audit.out 2>&1
  echo \$? > audit.exit
else
  echo "no olean produced" > audit.out; echo 1 > audit.exit
fi
JOBEOF
chmod +x "$RUN/job.sh"
if [ "${CHECK_LOCAL:-0}" = 1 ]; then
  bash "$RUN/job.sh"
else
  sbatch --wait -o "$RUN/slurm.out" "$RUN/job.sh" >/dev/null 2>"$RUN/sbatch.err" \
    || { [ -f "$RUN/compile.exit" ] || { echo "FAIL: could not run Lean (sbatch failed; see $RUN/sbatch.err)"; exit 1; }; }
fi
[ -f "$RUN/compile.exit" ] && [ -f "$RUN/audit.exit" ] || { echo "FAIL: Lean did not run to completion (see $RUN)"; exit 1; }
V=$($PY "$HERE/tools/check_lib.py" verdict "$RUN/compile.out" "$(cat "$RUN/compile.exit")" \
      "$RUN/audit.out" "$(cat "$RUN/audit.exit")") || { echo "$V"; echo "(logs: $RUN)" >&2; exit 1; }
echo "$V" >&2
echo "(logs: $RUN)" >&2
if [ "${CHECK_SKIP_TEXT_SCAN:-0}" = 1 ]; then
  echo "PASS (text scan skipped — not an acceptance)"; exit 0
fi
echo "PASS"
