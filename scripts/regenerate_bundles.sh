#!/bin/bash
# Regenerate the committed proof bundles under examples/bundles/.
#
# Each bundle is self-contained evidence: spec, canonical IR, candidate,
# certificate.lean, axioms, reports (md/json/pdf), manifest.json with every
# version and hash, and REPRODUCE.md with the literal re-check command.
#
# Usage: bash scripts/regenerate_bundles.sh [python [name ...]]
#
# With no names, all six bundles are regenerated one after another; naming
# bundles regenerates only those (for example one per task of a job array).
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${1:-python3}"
shift || true
ALL="constant_functional nonparametric_mean second_moment variance mar_mean_aipw covariance"
NAMES="${*:-$ALL}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src

for name in $NAMES; do
  spec="examples/specs/$name.json"
  [ -f "$spec" ] || { echo "skip (no spec): $name"; continue; }
  echo "=== $name ==="
  rm -rf "examples/bundles/$name"
  "$PY" -m autoeif.cli derive-report \
      --spec "$spec" \
      --out-dir "examples/bundles/$name" \
      --format json --pdf --bundle 2>&1 | grep -E 'bundle verdict|warning' | head -2
done

# A bundle that could not typeset its documents still exits 0: `write_bundle`
# records the failure in <name>_pdf_error.txt and carries on, so presentation
# cannot change a verdict. A zero exit code therefore says nothing about
# whether the documents exist: this script looks for the error files.
rc=0
for name in $NAMES; do
  for f in "examples/bundles/$name"/*_pdf_error.txt; do
    [ -e "$f" ] || continue
    echo "!!! typesetting failed: $f"
    tail -12 "$f"
    rc=1
  done
done
if [ "$rc" = 0 ]; then
  echo "all bundles typeset their documents"
fi
exit "$rc"
