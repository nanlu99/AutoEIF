#!/bin/bash
# check.sh <proof-file.lean>
#
# Accepts a candidate = the frozen Statement.lean with ONLY the proof of
# `target_derivative` (between the BEGIN PROOF / END PROOF marker lines) replaced.
# Prints `PASS` or `FAIL: <reason>` as its last line; exit code 0 / 1.
# (Each stage also prints what it saw. The text gate is re-run inside the job.)
#
#   1. TEXT     everything outside the proof region is byte-identical to the frozen
#               file (statement.sha256); the proof region has no sorry/admit/sorryAx,
#               no new declaration of any kind (so no `axiom`), no metaprogramming.
#   2. COMPILE  `lean -o` with the pinned toolchain: exit 0, no `error`, no `sorry` warning.
#   3. PRINT    the file's own `#print axioms autoeif_certificate_joined` (frozen suffix)
#               lists only propext, Classical.choice, Quot.sound.
#   4. KERNEL   the repository's trusted audit driver (tools/AuditDriver.lean, pinned
#               sha256) reloads the compiled module as data, re-checks EVERY declaration
#               through the kernel (`addDeclCore`, doCheck := true) and recomputes the
#               axioms of every declaration with `Lean.collectAxioms`; all must be within
#               the allow-list.
#
# Steps 2-4 need ~4 GB and 2-10 minutes; unless CHECK_LOCAL=1 they are submitted
# as a fresh SLURM job (partition YOUR_PARTITION) and waited for.
# Tunables: CHECK_LOCAL=1, CHECK_MINUTES (default 45), CHECK_MEM (12G), CHECK_KEEP=1.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAND="${1:?usage: check.sh <proof-file.lean>}"
[ -f "$CAND" ] || { echo "FAIL: no such file: $CAND"; exit 1; }
CAND="$(cd "$(dirname "$CAND")" && pwd)/$(basename "$CAND")"

# ---- 1. TEXT (cheap; runs wherever check.sh is invoked)
VERDICT="PASS"
if [ "${CHECK_SELFTEST_SKIP_TEXT:-0}" = "1" ]; then
  # Self-test hook ONLY (selftest/run_selftest.sh): exercises stages 2-4 on files the
  # text gate would reject. The verdict line is then NOT `PASS`, so it cannot be
  # mistaken for an acceptance.
  echo "TEXT skipped (self-test mode)"
  VERDICT="STAGES-2-4-OK (SELFTEST MODE: text gate skipped; this is NOT an acceptance)"
else
  TEXTMSG="$(python3 -I "$HERE/tools/text_check.py" "$CAND" "$HERE/statement.sha256" "$HERE/Statement.lean" 2>&1)"
  if [ $? -ne 0 ]; then echo "FAIL: ${TEXTMSG#TEXT FAIL: }"; exit 1; fi
  echo "$TEXTMSG"
fi

# ---- 2-4 on a compute node
if [ "${CHECK_LOCAL:-0}" != "1" ]; then
  LOG="$(mktemp "$HERE/build/check.XXXXXX.log")"
  CHECK_JOBNAME=d01check "$HERE/tools/submit.sh" "$LOG" env CHECK_LOCAL=1 CHECK_KEEP="${CHECK_KEEP:-0}" \
      CHECK_SELFTEST_SKIP_TEXT="${CHECK_SELFTEST_SKIP_TEXT:-0}" \
      CHECK_MINUTES="${CHECK_MINUTES:-45}" bash "$HERE/check.sh" "$CAND" >/dev/null 2>&1
  cat "$LOG"
  last="$(tail -n 1 "$LOG")"
  case "$last" in PASS) exit 0 ;; FAIL*) exit 1 ;; STAGES-2-4-OK*) exit 3 ;; *) echo "FAIL: the check job produced no verdict (log: $LOG)"; exit 1 ;; esac
fi

ALLOW="propext Classical.choice Quot.sound"
source "$HERE/tools/lean_env.sh"
DRIVER_SHA="6e16e5ec2d7f2e6d94933d2769b3fe9f9ffde86d8e81f76da38974b831c85112"
[ "$(sha256sum "$HERE/tools/AuditDriver.lean" | cut -d' ' -f1)" = "$DRIVER_SHA" ] \
  || { echo "FAIL: tools/AuditDriver.lean is not the pinned audit driver"; exit 1; }
lean --version | grep -q 'version 4\.29\.1' || { echo "FAIL: lean is not v4.29.1: $(lean --version)"; exit 1; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/d01check.XXXXXX")"
[ "${CHECK_KEEP:-0}" = "1" ] || trap 'rm -rf "$WORK"' EXIT
MOD=D01Candidate
cp "$CAND" "$WORK/$MOD.lean"
BUDGET=$(( ${CHECK_MINUTES:-45} * 60 - 300 )); [ "$BUDGET" -gt 60 ] || BUDGET=60

# ---- 2. COMPILE
echo "== compile (timeout ${BUDGET}s)"
( cd "$WORK" && timeout "$BUDGET" lean -o "$WORK/$MOD.olean" "$WORK/$MOD.lean" ) > "$WORK/compile.out" 2>&1
rc=$?
echo "lean exit code $rc; $(grep -c ': error' "$WORK/compile.out") error(s), $(grep -c ': warning' "$WORK/compile.out") warning(s)"
grep -A6 ': error' "$WORK/compile.out" | head -n 60
if [ $rc -eq 124 ]; then echo "FAIL: compilation timed out after ${BUDGET}s"; exit 1; fi
if [ $rc -ne 0 ]; then echo "FAIL: lean exited with code $rc (first error: $(grep -m1 'error' "$WORK/compile.out" | cut -c1-300))"; exit 1; fi
if grep -q ': error' "$WORK/compile.out"; then echo "FAIL: lean reported an error"; exit 1; fi
if grep -qi "declaration uses .sorry.\|sorryAx" "$WORK/compile.out"; then
  echo "FAIL: the file still uses sorry ($(grep -m1 -i "sorry" "$WORK/compile.out" | cut -c1-200))"; exit 1
fi
[ -s "$WORK/$MOD.olean" ] || { echo "FAIL: no compiled module produced"; exit 1; }

within_allow() {  # $1 = comma/space separated axiom names
  for ax in $(echo "$1" | tr ',' ' '); do
    case " $ALLOW " in *" $ax "*) ;; *) echo "$ax"; return 1 ;; esac
  done
  return 0
}

# ---- 3. PRINT (the frozen suffix's own `#print axioms`)
echo "== #print axioms (from the frozen suffix)"
for decl in AutoEIF.Generated.autoeif_certificate_joined \
            AutoEIF.Generated.autoeif_certificate_joined_binds_declared_statement; do
  line="$(grep -A3 "^'$decl' depends on axioms" "$WORK/compile.out" | tr '\n' ' ')"
  [ -n "$line" ] || { echo "FAIL: no '#print axioms' output for $decl"; exit 1; }
  echo "$line" | sed -e 's/\].*$/]/'
  axs="$(echo "$line" | sed -e 's/^[^[]*\[//' -e 's/\].*$//')"
  bad="$(within_allow "$axs")" || { echo "FAIL: $decl depends on a non-allowed axiom: $bad"; exit 1; }
done

# ---- 4. KERNEL replay + independent axiom walk
echo "== kernel replay and axiom audit (tools/AuditDriver.lean)"
( cd "$WORK" && LEAN_PATH="$LEAN_PATH:$WORK" timeout 1500 lean --run "$HERE/tools/AuditDriver.lean" "$MOD" \
    AutoEIF.Generated.autoeif_certificate_joined \
    AutoEIF.Generated.autoeif_certificate_joined_binds_declared_statement \
    AutoEIF.Generated.target_derivative \
    AutoEIF.Generated.autoeif_certificate ) > "$WORK/audit.out" 2>&1
arc=$?
grep -v '^AXIOMS \|^AUDITTIME ' "$WORK/audit.out" | head -n 20
grep '^AXIOMS AutoEIF.Generated.\(autoeif_certificate_joined\|target_derivative\|autoeif_certificate\) ' "$WORK/audit.out"
if [ $arc -ne 0 ]; then echo "FAIL: audit driver exited with code $arc ($(grep -m1 'ERROR' "$WORK/audit.out" | cut -c1-300))"; exit 1; fi
grep -q '^REPLAY ok$' "$WORK/audit.out" || { echo "FAIL: kernel replay did not succeed"; exit 1; }
for decl in AutoEIF.Generated.autoeif_certificate_joined AutoEIF.Generated.target_derivative; do
  grep -q "^AXIOMS $decl " "$WORK/audit.out" || grep -q "^AXIOMS $decl\$" "$WORK/audit.out" \
    || { echo "FAIL: the audit did not report axioms for $decl"; exit 1; }
done
n=0
while IFS= read -r l; do
  n=$((n+1))
  axs="$(echo "$l" | cut -d' ' -f3-)"
  bad="$(within_allow "$axs")" || { echo "FAIL: $(echo "$l" | cut -d' ' -f2) depends on a non-allowed axiom: $bad"; exit 1; }
done < <(grep '^AXIOMS ' "$WORK/audit.out")
echo "audited $n declarations; all axioms within {$ALLOW}"
echo "$VERDICT"
[ "$VERDICT" = "PASS" ] && exit 0
exit 3
