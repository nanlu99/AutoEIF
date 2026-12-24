#!/bin/bash
# AutoEIF environment check.
#
# Reports PASS / WARN / FAIL for every component the pipeline can use, and says
# what each one gates. Nothing here installs, downloads, or modifies anything —
# run `scripts/bootstrap.sh` for that.
#
# Exit status is 0 unless a component that gates the *core* pipeline is missing.
# A missing Lean or LaTeX is a WARN, not a FAIL: the numerical layers still run
# and a numerical PASS remains NUMERICALLY_VERIFIED_ONLY, not a proof.
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
# The python checked: AUTOEIF_PYTHON, else the python on PATH (the active
# venv's), else this checkout's .venv.
if [ -n "${AUTOEIF_PYTHON:-}" ]; then PY="$AUTOEIF_PYTHON"
elif command -v python3 >/dev/null 2>&1; then PY="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then PY="$(command -v python)"
elif [ -x "$REPO/.venv/bin/python" ]; then PY="$REPO/.venv/bin/python"
else PY="python3"
fi
fails=0

say() { printf '  %-6s %-22s %s\n' "$1" "$2" "$3"; }
pass() { say "PASS" "$1" "$2"; }
warn() { say "WARN" "$1" "$2"; }
fail() { say "FAIL" "$1" "$2"; fails=$((fails + 1)); }

echo "AutoEIF doctor"
echo "repository: $REPO"
echo

# ---------------------------------------------------------------------------
echo "Core (required — the derivation and numerical layers)"
# ---------------------------------------------------------------------------
if ! command -v "$PY" >/dev/null 2>&1; then
  fail "python" "'$PY' not found; set AUTOEIF_PYTHON to your interpreter"
else
  v=$("$PY" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null)
  ok=$("$PY" -c 'import sys; print(1 if sys.version_info[:2] >= (3, 10) else 0)' 2>/dev/null)
  if [ "$ok" = "1" ]; then pass "python" "$v ($PY)"
  else fail "python" "$v is too old; AutoEIF needs 3.10+"; fi
fi

check_import () {   # name  import  gate  required
  local label="$1" mod="$2" gate="$3" required="$4"
  local ver
  ver=$("$PY" -c "import $mod, sys; print(getattr($mod, '__version__', '?'))" 2>/dev/null)
  if [ -n "$ver" ]; then
    pass "$label" "$ver"
  elif [ "$required" = "yes" ]; then
    fail "$label" "not importable — $gate"
  else
    warn "$label" "not importable — $gate"
  fi
}

check_import sympy    sympy      "symbolic derivation"                    yes
check_import numpy    numpy      "continuous numerical verification"      yes
check_import autoeif  autoeif    "the package itself (run scripts/bootstrap.sh)" yes

# ---------------------------------------------------------------------------
echo
echo "Testing (optional — needed only to run the suite)"
# ---------------------------------------------------------------------------
check_import pytest     pytest     "running the test suite"        no
check_import hypothesis hypothesis "the property-based tests"      no

# ---------------------------------------------------------------------------
echo
echo "Formal verification (required — a normal run stops without it; --no-formal skips it)"
# ---------------------------------------------------------------------------
lean_report=$("$PY" - <<'EOF' 2>/dev/null
try:
    from autoeif.formal.config import DEFAULT_CONFIG as c
    from autoeif.formal.runner import toolchain_matches
    provenance = c.source_provenance()
    print("AVAILABLE" if c.available() else "MISSING")
    print(c.lean_exe)
    print(c.statlean_rev)
    print(c.toolchain)
    print((toolchain_matches(c) or "MATCH") if c.available() else "UNAVAILABLE")
    print(provenance["statlean_source_rev"] or "unmeasured")
    print(provenance["statlean_source_status"])
except Exception as exc:
    print("ERROR")
    print(exc)
EOF
)
lean_status=$(echo "$lean_report" | sed -n 1p)
case "$lean_status" in
  AVAILABLE)
    if [ "$(echo "$lean_report" | sed -n 5p)" = "MATCH" ]; then
      pass "lean" "version matches $(echo "$lean_report" | sed -n 4p)"
    else
      warn "lean" "$(echo "$lean_report" | sed -n 5p)"
    fi
    if [ "$(echo "$lean_report" | sed -n 7p)" = "matches_requested" ]; then
      pass "statlean source" "clean checkout at $(echo "$lean_report" | sed -n 6p)"
    else
      warn "statlean source" "$(echo "$lean_report" | sed -n 7p); measured revision $(echo "$lean_report" | sed -n 6p), requested $(echo "$lean_report" | sed -n 3p)"
    fi
    warn "compiled libraries" ".olean bytes are not authenticated by source-revision checks"
    ;;
  MISSING)
    warn "lean" "toolchain or prebuilt oleans not found"
    warn "statlean" "REQUIRED: run bash scripts/setup_lean.sh <dir> and source <dir>/env.sh; a normal run exits 15 without it (only --no-formal runs, with no certificate)"
    ;;
  *)
    warn "lean" "could not query config: $(echo "$lean_report" | sed -n 2p)"
    ;;
esac

# ---------------------------------------------------------------------------
echo
echo "Reporting (optional — gates the PDF certificate)"
# ---------------------------------------------------------------------------
engine=""
for e in xelatex lualatex; do
  if command -v "$e" >/dev/null 2>&1; then engine="$e"; break; fi
done
if [ -n "$engine" ]; then pass "pdf engine" "$engine"
else warn "pdf engine" "no xelatex/lualatex; --pdf unavailable, Markdown/JSON still work"; fi

echo
if [ "$fails" -eq 0 ]; then
  if [ "$lean_status" = "AVAILABLE" ]; then
    echo "Core pipeline is ready. Try:  autoeif derive-report --spec examples/specs/variance.json"
  else
    echo "Core pipeline is ready; Lean is missing, so a normal run exits 15."
    echo "Try:  autoeif derive-report --no-formal --spec examples/specs/variance.json"
  fi
  exit 0
fi
echo "$fails core component(s) missing. Run scripts/bootstrap.sh, or see docs/getting-started.md."
exit 1
