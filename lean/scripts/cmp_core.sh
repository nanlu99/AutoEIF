#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
: "${AUTOEIF_STATLEAN_SRC:?set AUTOEIF_STATLEAN_SRC to the pinned checkout}"
: "${AUTOEIF_LEAN_PREBUILT:?set AUTOEIF_LEAN_PREBUILT to the prebuilt checkout}"
SOURCE="$(cd "$AUTOEIF_STATLEAN_SRC" && pwd -P)"
[ -e "$SOURCE/.git" ] || { echo "source path must be a Git checkout root" >&2; exit 1; }
EXPECTED="$(sed -n 's/^STATLEAN_REV = "\([^"]*\)"/\1/p' "$REPO/src/autoeif/formal/config.py")"
[ -n "$EXPECTED" ] || { echo "cannot read the requested StatLean revision" >&2; exit 1; }
OBSERVED="$(git -C "$SOURCE" rev-parse HEAD)"
TOPLEVEL="$(git -C "$SOURCE" rev-parse --show-toplevel)"
[ "$(cd "$TOPLEVEL" && pwd -P)" = "$SOURCE" ] || {
  echo "source path must be the checkout root" >&2; exit 1;
}
DIRTY="$(git -C "$SOURCE" status --porcelain --untracked-files=all)"
if [ "$OBSERVED" != "$EXPECTED" ] || [ -n "$DIRTY" ]; then
  echo "source checkout must be clean at $EXPECTED; measured $OBSERVED" >&2
  exit 1
fi
P="$SOURCE/StatLean/AsymptoticStatistics"
D="$(cd "$AUTOEIF_LEAN_PREBUILT" && pwd -P)/StatLean/AsymptoticStatistics"
echo "SOURCE comparison only; this does not authenticate compiled .olean bytes"
status=0
for f in Core/Hilbert.lean Core/CandidateIF.lean Core/Pathwise.lean Core/EIF.lean \
         Core/QMDPath.lean Core/MassMethod.lean Core/TangentAbstract.lean \
         Core/LinearFunctional.lean Core/BoundedLinearFunctional.lean \
         Examples/MARMean/Model.lean Examples/MARMean/Tangent.lean Examples/MARMean/EIF.lean; do
  if [ ! -f "$P/$f" ]; then
    echo "MISSING-IN-SOURCE $f"
    status=1
  elif [ ! -f "$D/$f" ]; then
    echo "MISSING-IN-BUILT  $f"
    status=1
  elif diff -q "$P/$f" "$D/$f" >/dev/null 2>&1; then
    echo "IDENTICAL         $f"
  else
    echo "DIFFERS           $f"
    status=1
  fi
done
exit "$status"
