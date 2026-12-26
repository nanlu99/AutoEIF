#!/bin/bash
# Re-check an AutoEIF reproduction bundle from scratch.
#
#   bash verify_bundle.sh <bundle-dir>
#
# This script re-checks a bundle independently of the run that produced it,
# without the AutoEIF checkout. It takes a bundle directory and re-establishes
# that
#
#   1. the bundle's bytes are the ones its manifest was written about;
#   2. the Lean TOOLCHAIN in front of you is the pinned one -- the StatLean
#      revision is checked only when you supply a source tree in
#      AUTOEIF_STATLEAN_SRC, and the script says so plainly when you do not.
#      The Mathlib revision is never checked, and no `.olean` bytes on the
#      search path are authenticated by anything here: module names beginning
#      `StatLean` or `Mathlib` establish a name, not a provenance;
#   3. the certificate still compiles, still proves the theorem the manifest
#      names, and still reports no `sorryAx`;
#   4. the axioms the KERNEL attributes to the headline theorem — read out of
#      the compiled module by `AuditDriver.lean`, not from anything the
#      certificate printed about itself — stay inside Lean's three standard
#      axioms; and the certificate's own `#print axioms` transcript AGREES with
#      the kernel, so a certificate that describes itself falsely is caught by
#      the disagreement rather than believed;
#   5. the candidate hash inside the certificate is the hash of the formula the
#      report displays;
#   6. the typed witness that binds the headline theorem to a DECLARED
#      statement is present in the source and was accepted by the kernel — or,
#      where it is absent, that the manifest does not claim it.
#
# It does not re-derive the candidate; that would re-run AutoEIF itself.
#
# RE-DERIVED HERE versus REPORTED BY THE MANIFEST. This distinction is the
# point of the script and it is printed in the result. Re-derived: hashes,
# compilation, the axiom allow-list over every reassembled record, the
# uniqueness of the headline record, the candidate hash inside the Lean source,
# and the presence and kernel-acceptance of the typed witness. Reported: the
# proof-scope dimensions in `manifest.json`, and whether the statement the
# witness binds is the right statement for the estimand in `spec.json`. A
# manifest is a text file; supplying the strongest value for every scope
# dimension makes its `certified_eif_relative_to_compiled_derivative` come out
# `true` with nothing behind it. So this script never announces scope from that
# Boolean. It recomputes the Boolean from the reported dimensions, and gates the
# strong announcement on the evidence it re-derived for itself.
#
# WHAT IS *NOT* CHECKED HERE: that Psi -> DPsi is correct. In the core
# certificate that step is AutoEIF's symbolic compiler, and Lean verification of
# the core certificate begins at the compiled derivative (docs/trust-model.md).
# The manifest's `functional_derivative_lean` says whether Lean also proved it
# (the end-to-end certificate); the verdict does not require it.
#
# A copy of this script is shipped inside every bundle, and generated
# certificates inline their `AutoEIF.PsiDeriv` prelude, so no AutoEIF file is
# needed to run the check. One prerequisite remains, and the bundle states it: a
# certificate importing a StatLean module whose prebuilt oleans are
# not audited against the pin also needs that module built from pinned source.
# `PINNED_BUILD_REQUIRED.txt` lists those, and section 3 below prints them
# BEFORE compiling, so the symptom is a stated prerequisite rather than an
# unknown-identifier error inside someone else's proof.
#
# EXIT CODES
#   0  the kernel re-accepted the certificate
#   1  a check failed — hashes, compilation, axioms, or a forbidden token
#   2  usage error
#   3  prerequisites missing (no pinned `lean`, no olean search path, no
#      AuditDriver.lean in the bundle, or no theorem name in the manifest). The
#      Lean re-check did not run; this is a failure, not a pass.
#   4  the bundle ships no certificate, so there is no formal claim to re-check
#
# A bundle written by `autoeif lean-assist` (manifest `bundle_kind` = llm_lean_assist) holds a Statement.lean and a
# Proof.lean written by a language model: an LLM-assisted result, not a deterministic certificate. It is re-checked by this
# same script, with the same exit codes: hashes; Proof.lean equals Statement.lean outside the lemma block and the proof
# region; a source lint of the added text; the compile; the kernel's axioms of the headline; the headline's elaborated type
# against the recorded one. It says nothing about whether the statement is faithful.
#
# ENVIRONMENT (all optional; see docs/reproduction.md)
#   LEAN_PATH                 explicit search roots; relative entries resolve
#                             against the caller's cwd before compilation
#   AUTOEIF_LEAN_BIN          directory holding the pinned `lean` binary
#   AUTOEIF_LEAN_PREBUILT     StatLean checkout whose `.lake` tree holds the
#                             built oleans for StatLean and its dependencies
#   AUTOEIF_LEAN_LOCAL_BUILD  extra olean root, searched FIRST (used for the
#                             StatLean modules built from the pinned source)
#   AUTOEIF_STATLEAN_SRC      pinned StatLean *source* checkout, audited against
#                             the revision recorded in the manifest
#   AUTOEIF_ALLOW_UNCONTAINED=1    compile without the sandbox (bubblewrap on
#                                  Linux, sandbox-exec on macOS) when it is
#                                  unavailable (the result says so)
#   AUTOEIF_DISABLE_CONTAINMENT=1  do not use the sandbox even where it is
#                                  available (test use)
set -u

BUNDLE="${1:-}"
if [ -z "$BUNDLE" ] || [ "$BUNDLE" = "-h" ] || [ "$BUNDLE" = "--help" ]; then
  sed -n '2,/^set -u$/p' "$0" | sed '$d'   # the header, through ENVIRONMENT
  exit 2
fi
if [ ! -d "$BUNDLE" ]; then
  echo "not a directory: $BUNDLE" >&2
  exit 2
fi
BUNDLE="$(cd "$BUNDLE" && pwd)"
MANIFEST="$BUNDLE/manifest.json"
if [ ! -f "$MANIFEST" ]; then
  echo "no manifest.json in $BUNDLE — not an AutoEIF bundle" >&2
  exit 2
fi

fail() { echo; echo "RESULT: FAILED — $1"; exit 1; }
# Exit 3. Sections 1 and 2 (hashes, source lint) have run by then; the Lean
# re-check (sections 4 to 6) has not, so the result must say exactly that.
prereq_missing() {
  echo
  echo "RESULT: PREREQUISITES MISSING — the Lean re-check (sections 4-6) did not run."
  echo "        Only the integrity checks and the source lint above ran; that is not a"
  echo "        verification of the certificate."
  exit 3
}

# Linux has `sha256sum`, macOS has `shasum`; both read and write the same format.
if command -v sha256sum >/dev/null 2>&1; then SHA256=(sha256sum); else SHA256=(shasum -a 256); fi
sha_of() { "${SHA256[@]}" "$1" | cut -d' ' -f1; }

# Read one scalar from the manifest. The manifest is written by
# `autoeif.bundle` with json.dumps(indent=2, sort_keys=True), so each scalar
# sits alone on its line in a fixed shape; `tests/test_bundle.py` pins that
# format. Deliberately no jq and no python: the only tool this script may
# require is the one that does the actual checking.
mfield() {
  sed -n "s/^  \"$1\": \"\\(.*\\)\",\\{0,1\\}$/\\1/p" "$MANIFEST" | head -1
}
mbool() {
  sed -nE "s/^  \"$1\": (true|false),?\$/\\1/p" "$MANIFEST" | head -1
}
mnum() {
  sed -n "s/^  \"$1\": \\([0-9][0-9]*\\),\\{0,1\\}$/\\1/p" "$MANIFEST" | head -1
}
# One level deeper: the keys inside the nested "proof_scope" object, which
# json.dumps(indent=2) writes at four spaces. The scope's dimension names
# cannot collide with the other four-space block ("files", whose keys are
# filenames), so no state machine is needed to tell them apart.
sfield() {
  sed -n "s/^    \"$1\": \"\\(.*\\)\",\\{0,1\\}$/\\1/p" "$MANIFEST" | head -1
}
sbool() {
  sed -nE "s/^    \"$1\": (true|false),?\$/\\1/p" "$MANIFEST" | head -1
}

#: The proof-scope vocabulary this script knows how to interpret. A bundle
#: written under a different contract has values whose MEANING may differ, so
#: they are printed verbatim and never interpreted — the same rule
#: `ProofScope.from_dict` enforces in Python.
SCOPE_CONTRACT_UNDERSTOOD=3
#: Set only where the contract is understood; an unknown contract never
#: recomputes either interpretation as true.
TEMPLATE_RECOMPUTED="false"
#: Appended by the runner to the headline theorem's name. Hardcoded rather than
#: read from the manifest on purpose: this is the script's own, independent
#: derivation of what the witness must be called, so a manifest cannot point it
#: at some other declaration.
WITNESS_SUFFIX="_binds_declared_statement"

VERDICT="$(mfield verdict)"
THEOREM="$(mfield theorem)"
ESTIMAND="$(mfield estimand)"
MODEL="$(mfield model)"
ROUTE="$(mfield proof_route)"
STATLEAN_REV="$(mfield statlean_rev)"
TOOLCHAIN="$(mfield lean_toolchain)"
MATHLIB_REV="$(mfield mathlib_rev)"
CERT_SHA="$(mfield certificate_sha256)"
CAND_SHA="$(mfield candidate_sha256)"
CERTIFIED="$(mbool certified_eif_relative_to_compiled_derivative)"
TYPE_CHECKED="$(mbool certificate_type_checked)"
# The two structural-binding facts. REPORTED: this script prints them and
# holds the manifest to consistency with them, but does not repeat the
# out-of-artifact elaboration that produced them. Empty when the manifest
# does not record them.
CAND_BOUND="$(mbool candidate_bound)"
DERIV_BOUND="$(mbool derivative_bound)"
TEMPLATE_CLAIM="$(mbool certified_eif_relative_to_estimand_template)"
CONTAINED="$(mbool elaboration_contained)"
CONTAINMENT="$(mfield containment_mechanism)"
SCOPE_CONTRACT="$(mnum scope_contract_version)"

# The bundle layout (file set and manifest fields) this script reads. A
# manifest without `bundle_layout_version` is read as layout 1;
# any other value is refused rather than read with the wrong expectations.
BUNDLE_LAYOUT_UNDERSTOOD=1
BUNDLE_LAYOUT="$(mnum bundle_layout_version)"
if [ -z "$BUNDLE_LAYOUT" ] && grep -q '^  "bundle_layout_version":' "$MANIFEST"; then
  fail "manifest.json has a bundle_layout_version that is not a plain integer"
fi
BUNDLE_LAYOUT="${BUNDLE_LAYOUT:-1}"
if [ "$BUNDLE_LAYOUT" != "$BUNDLE_LAYOUT_UNDERSTOOD" ]; then
  fail "bundle layout version $BUNDLE_LAYOUT; this script reads layout $BUNDLE_LAYOUT_UNDERSTOOD.
  Use the verify_bundle.sh shipped inside that bundle, or a newer AutoEIF."
fi

# A bundle of `autoeif lean-assist`: a model-written statement and proof, an LLM-assisted result.
C3=0
if [ "$(mfield bundle_kind)" = "llm_lean_assist" ]; then
  C3=1
  LLM_STATUS="$(mfield llm_lean_status)"
  STATEMENT_SHA="$(mfield statement_sha256)"
  PROOF_SHA="$(mfield proof_sha256)"
  CONF_MODE="$(mfield confirmation_mode)"
  CONF_PERSON="$(mbool statement_confirmed_by_person)"
  CERT_SHA="$PROOF_SHA"
fi

# The scope dimensions, as REPORTED. Read so the Boolean above can be
# recomputed from them rather than believed; never used as evidence.
SC_SYMBOLIC="$(sfield symbolic_derivative)"
SC_NUMERIC="$(sfield symbolic_derivative_numeric_check)"
SC_REPR="$(sfield candidate_representation)"
SC_TANGENT="$(sfield tangent_connection)"
SC_MEMBER="$(sfield candidate_membership)"
SC_AXIOMS="$(sfield axiom_audit)"
SC_PSI_LEAN="$(sfield functional_derivative_lean)"
SC_TYPECHECKED="$(sbool lean_typechecked)"
SC_NESTED_CERT="$(sbool certified_eif_relative_to_compiled_derivative)"
SC_BINDING="$(sfield retained_derivative_binding)"
SC_NESTED_TEMPLATE="$(sbool certified_eif_relative_to_estimand_template)"

if [ "$C3" = "1" ]; then
echo "=== What this bundle REPORTS =============================="
echo "  (read out of manifest.json; not evidence)"
echo "  LLM-ASSISTED RESULT: the statement in Statement.lean was written by a model; its confirmation"
echo "  is reported below; this script cannot judge the statement."
echo "  estimand       : $ESTIMAND"
echo "  model          : $MODEL"
echo "  system verdict : $VERDICT   (the system's own result for the candidate; unchanged)"
echo "  llm_lean status: ${LLM_STATUS:-(not recorded)}"
echo "  statement      : sha256 ${STATEMENT_SHA:-(not recorded)}"
echo "  confirmation   : ${CONF_MODE:-none} (confirmed by a person: ${CONF_PERSON:-(not recorded)})"
echo "  theorem        : ${THEOREM:-(not recorded)}"
echo "  pins           : StatLean $STATLEAN_REV / $TOOLCHAIN / mathlib $MATHLIB_REV"
else
echo "=== What this bundle REPORTS =============================="
echo "  (everything in this block is read out of manifest.json and is not"
echo "   evidence; the checks below are what this script establishes itself)"
echo "  estimand : $ESTIMAND"
echo "  model    : $MODEL"
echo "  verdict  : $VERDICT"
echo "  theorem  : ${THEOREM:-(not recorded)}"
echo "  route    : $ROUTE"
echo "  pins     : StatLean $STATLEAN_REV / $TOOLCHAIN / mathlib $MATHLIB_REV"
echo "  bindings : candidate_bound=${CAND_BOUND:-(not recorded)}" \
     "derivative_bound=${DERIV_BOUND:-(not recorded)}" \
     "-- REPORTED by manifest.json; this script does not re-elaborate them"
echo "  contained: ${CONTAINED:-(not recorded)} (${CONTAINMENT:-not recorded})" \
     "-- REPORTED: how the PRODUCING run was boxed; this script boxes its own"
# Every value below is REPORTED BY THE MANIFEST, not checked. The word is on
# the same line as the values because a reader skimming for "PASS" will see the
# token before they see the section heading, and `axiom_audit=PASS` here is a
# claim the bundle makes about itself. Section 6 is where it is re-derived.
echo "  scope    : contract ${SCOPE_CONTRACT:-(not recorded)} (REPORTED by manifest.json; recomputed and gated in section 6)"
echo "             symbolic_derivative=${SC_SYMBOLIC:-(not recorded)}" \
     "numeric_check=${SC_NUMERIC:-(not recorded)}"
echo "             candidate_representation=${SC_REPR:-(not recorded)}" \
     "tangent_connection=${SC_TANGENT:-(not recorded)}"
echo "             candidate_membership=${SC_MEMBER:-(not recorded)}" \
     "axiom_audit=${SC_AXIOMS:-(not recorded)}"
echo "             lean_typechecked=${SC_TYPECHECKED:-(not recorded)}" \
     "functional_derivative_lean=${SC_PSI_LEAN:-(not recorded)}"
echo "  claims a certified EIF relative to the COMPILED derivative:" \
     "${CERTIFIED:-(not recorded)}"
# Whether the headline theorem itself contains a Lean proof of Psi -> DPsi: the
# rule of `report.target_derivative_certificate_obtained` (PROVED_DECLARED_MODEL,
# or a statement-bound headline), applied to the REPORTED values.
SC_PSI_BOUND="$(sbool functional_derivative_statement_bound)"
if [ "$SC_PSI_LEAN" = "PROVED_DECLARED_MODEL" ] || [ "$SC_PSI_BOUND" = "true" ]; then
echo "  (Psi -> DPsi is AutoEIF's symbolic compiler step. The manifest reports a"
echo "   Lean proof of it: functional_derivative_lean=$SC_PSI_LEAN. That proof is"
echo "   part of the headline theorem this script re-compiles below, and it covers"
echo "   only the paths that value names. See docs/trust-model.md.)"
else
echo "  (Psi -> DPsi is AutoEIF's symbolic compiler step. The manifest reports no"
echo "   Lean proof of it in the headline theorem:"
echo "   functional_derivative_lean=${SC_PSI_LEAN:-(not recorded)}. Nothing this"
echo "   script checks covers that step; the verdict does not require it. See"
echo "   docs/trust-model.md.)"
fi
fi
echo

# --- 1. integrity ---------------------------------------------------------
echo "=== 1. Bundle integrity ==================================="
if [ -f "$BUNDLE/SHA256SUMS" ]; then
  if ! SUMS_OUT="$(cd "$BUNDLE" && "${SHA256[@]}" -c SHA256SUMS 2>&1)"; then
    printf '%s\n' "$SUMS_OUT" | grep -v ': OK$'
    fail "a bundle file does not match the hash recorded for it"
  fi
  echo "  OK  $(grep -c . "$BUNDLE/SHA256SUMS") file(s) match SHA256SUMS"
else
  echo "  --  no SHA256SUMS in this bundle; the certificate hash is still"
  echo "      checked below"
fi

CERT="$BUNDLE/certificate.lean"
if [ "$C3" = "1" ]; then
  CERT="$BUNDLE/Proof.lean"
  if [ ! -f "$CERT" ]; then
    echo
    echo "RESULT: NO PROOF. This bundle ships no Proof.lean (llm_lean status ${LLM_STATUS:-unknown}), so there is"
    echo "        nothing for the kernel to re-check."
    exit 4
  fi
elif [ ! -f "$CERT" ]; then
  echo
  echo "RESULT: NO CERTIFICATE. This bundle ships no Lean proof, so there is"
  echo "        nothing for the kernel to re-check. Whatever it records is at"
  echo "        most numerical evidence, which is never a proof."
  exit 4
fi
ACTUAL_CERT_SHA="$(sha_of "$CERT")"
if [ -n "$CERT_SHA" ] && [ "$ACTUAL_CERT_SHA" != "$CERT_SHA" ]; then
  echo "  certificate.lean sha256 $ACTUAL_CERT_SHA"
  echo "  manifest says           $CERT_SHA"
  fail "$(basename "$CERT") is not the file the manifest was written about"
fi
echo "  OK  $(basename "$CERT") matches its recorded SHA-256"

# PROVENANCE, not a binding of the term. The hash lives in the certificate as a
# comment; Lean never reads it. Its ABSENCE is conclusive — a certificate that
# does not carry the candidate it was generated for is refused here — but its
# presence says only that this file was emitted for this candidate. A generator
# fault that emitted a different definition while keeping the comment would pass
# this check.
#
# What binds the definition to the displayed formula is the structural equality
# the audit elaborates outside the artifact, and only the routes that supply one
# get it; `candidate_bound` in the report says which.
if [ -n "$CAND_SHA" ] && ! grep -q "$CAND_SHA" "$CERT"; then
  fail "the candidate hash in the manifest does not appear in $(basename "$CERT")"
fi
echo "  OK  candidate hash appears in $(basename "$CERT")"

# --- 1b. a model-written proof of a model-written statement ---------------------
# Only for an `autoeif lean-assist` bundle. Re-derived here from the files: that Statement.lean is the statement the
# manifest names, and that Proof.lean is that statement with ONLY the lemma block and the proof region replaced.
strip_comments_awk() {
  awk 'BEGIN{b=0} { line=$0; out="";
    while (length(line) > 0) {
      if (b) { i=index(line,"-/"); if (i==0) { line=""; } else { line=substr(line,i+2); b=0 } }
      else { i=index(line,"/-"); j=index(line,"--");
        if (j>0 && (i==0 || j<i)) { out=out substr(line,1,j-1); line="" }
        else if (i>0) { out=out substr(line,1,i-1); line=substr(line,i+2); b=1 }
        else { out=out line; line="" } } }
    print out }' "$1"
}
outside_regions_awk() {
  awk '
    /^[ \t]*-- BEGIN PROVER LEMMAS[ \t]*$/ { print "<<LEMMAS>>"; skip=1; next }
    /^[ \t]*-- END PROVER LEMMAS[ \t]*$/ { skip=0; next }
    /^[ \t]*-- BEGIN PROOF[ \t]*$/ { print; print "<<PROOF>>"; skip=2; next }
    /^[ \t]*-- END PROOF[ \t]*$/ { skip=0; print; next }
    skip==0 { print }' "$1" | sed -e '/^#print axioms /d' | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}'
}
region_awk() {
  # $1 file, $2 begin pattern, $3 end pattern: the lines strictly between the two marker lines
  awk -v b="$2" -v e="$3" '$0 ~ b {on=1; next} $0 ~ e {on=0; next} on {print}' "$1"
}
LINT_SRC="$CERT"
if [ "$C3" = "1" ]; then
  echo
  echo "=== 1b. Statement and proof (written by a language model) =="
  STMT="$BUNDLE/Statement.lean"
  [ -f "$STMT" ] || fail "the bundle ships no Statement.lean"
  ACTUAL_STMT_SHA="$(sha_of "$STMT")"
  if [ -n "$STATEMENT_SHA" ] && [ "$ACTUAL_STMT_SHA" != "$STATEMENT_SHA" ]; then
    fail "Statement.lean is not the statement the manifest names"
  fi
  echo "  OK  Statement.lean matches its recorded SHA-256 ($ACTUAL_STMT_SHA)"
  LIB_SHA="$(mfield library_sha256)"
  if [ -n "$LIB_SHA" ]; then
    # the frozen library block: the text between its header line and its closing marker, pasted after the prelude
    LIB_TEXT="$(mktemp)"
    awk '/^\/-! ## Library block/ {on=1} on {print} /^-- END LIBRARY BLOCK[ \t]*$/ {on=0}' "$STMT" > "$LIB_TEXT"
    [ -s "$LIB_TEXT" ] || { rm -f "$LIB_TEXT"; fail "the manifest names a library block ($LIB_SHA) but Statement.lean contains none"; }
    GOT_LIB_SHA="$(sha_of "$LIB_TEXT")"
    if [ "$GOT_LIB_SHA" != "$LIB_SHA" ] || ! cmp -s "$LIB_TEXT" "$BUNDLE/Library.lean"; then
      rm -f "$LIB_TEXT"
      fail "the library block in Statement.lean is not the pinned one (manifest $LIB_SHA, found $GOT_LIB_SHA) or differs from Library.lean"
    fi
    rm -f "$LIB_TEXT"
    echo "  OK  the frozen library block ($(mfield library_name) version $(mfield library_version)) is in Statement.lean and equals Library.lean ($LIB_SHA)"
  fi
  for f in "$STMT" "$CERT"; do
    for mk in 'BEGIN PROVER LEMMAS' 'END PROVER LEMMAS' 'BEGIN PROOF' 'END PROOF'; do
      n="$(grep -cE "^[[:space:]]*-- $mk[[:space:]]*$" "$f")"
      [ "$n" = "1" ] || fail "$(basename "$f"): the marker '-- $mk' occurs $n times (expected exactly once)"
    done
  done
  if ! diff <(outside_regions_awk "$STMT") <(outside_regions_awk "$CERT") >/dev/null; then
    fail "Proof.lean differs from Statement.lean outside the lemma block and the proof region: the headline, a
      definition or a hypothesis was changed"
  fi
  echo "  OK  Proof.lean equals Statement.lean outside the lemma block and the proof region"
  ADDED="$(mktemp)"
  { region_awk "$CERT" '^[ \t]*-- BEGIN PROVER LEMMAS[ \t]*$' '^[ \t]*-- END PROVER LEMMAS[ \t]*$'
    region_awk "$CERT" '^[ \t]*-- BEGIN PROOF[ \t]*$' '^[ \t]*-- END PROOF[ \t]*$'; } | strip_comments_awk /dev/stdin > "$ADDED"
  if [ ! -s "$ADDED" ] || [ "$(tr -d '[:space:]' < "$ADDED")" = "sorry" ]; then
    fail "the lemma block and the proof region of Proof.lean hold no proof"
  fi
  if grep -nE '\bsorry\b|\badmit\b|\baxiom\b|native_decide|implemented_by|@\[extern|\bunsafe\b|\bopaque\b|^ *(macro|syntax|elab|notation|instance|attribute|variable|local|scoped|namespace|section|end|export|universe)\b|^ *#eval|^ *import\b|run_cmd|run_tac' "$ADDED" | head -5 | grep -q .; then
    grep -nE '\bsorry\b|\badmit\b|\baxiom\b|native_decide|implemented_by|@\[extern|\bunsafe\b|\bopaque\b|^ *(macro|syntax|elab|notation|instance|attribute|variable|local|scoped|namespace|section|end|export|universe)\b|^ *#eval|^ *import\b|run_cmd|run_tac' "$ADDED" | head -5
    rm -f "$ADDED"
    fail "the text added to the statement (lemma block, proof) contains a forbidden construct"
  fi
  rm -f "$ADDED"
  echo "  OK  the added text contains none of the forbidden constructs (lint only)"
  LINT_SRC="$(mktemp)"
  strip_comments_awk "$CERT" > "$LINT_SRC"
fi

# --- 2. no self-granted power --------------------------------------------
# THIS IS LINT, NOT THE LOAD-BEARING CHECK. Everything below is a grep over
# text the proposing layer wrote, so it can only catch constructs that name
# themselves. `native_decide` is here because the word is usually present, but
# a proof can rest on a compiled-code axiom without it: the axiom shows up in
# `#print axioms` and nowhere in the source. The audit in section 4 is what
# actually decides, by reading the kernel's own answer, including an axiom
# list that `#print axioms` wraps over several lines.
echo
echo "=== 2. Source lint: the certificate grants itself nothing =="
for tok in '\bsorry\b' '\badmit\b' '^ *axiom ' 'native_decide' '^ *#eval\b'; do
  if grep -nE "$tok" "$LINT_SRC" >/dev/null; then
    grep -nE "$tok" "$LINT_SRC" | head -5
    fail "$(basename "$CERT") contains a forbidden construct ($tok)"
  fi
done
echo "  OK  no sorry, admit, bespoke axiom, native_decide, or #eval"
echo "      (lint only — the axiom audit in section 4 is the real check)"

# --- 3. prerequisites -----------------------------------------------------
echo
echo "=== 3. Pinned environment ================================="
# Resolve explicit inputs before the compile/audit change their cwd. There is
# no fallback to the machine on which this bundle was generated.
absolute_dir() {
  (cd "$1" 2>/dev/null && pwd -P)
}
for setting in AUTOEIF_LEAN_BIN AUTOEIF_LEAN_PREBUILT AUTOEIF_STATLEAN_SRC AUTOEIF_LEAN_LOCAL_BUILD; do
  value="${!setting:-}"
  [ -n "$value" ] || continue
  if ! resolved="$(absolute_dir "$value")"; then
    echo "  $setting names a missing directory: $value"
    prereq_missing
  fi
  printf -v "$setting" '%s' "$resolved"
done
PREBUILT="${AUTOEIF_LEAN_PREBUILT:-}"

if [ -n "${AUTOEIF_LEAN_BIN:-}" ] && [ ! -x "$AUTOEIF_LEAN_BIN/lean" ]; then
  # An explicit request that cannot be honoured. Falling back to some other
  # `lean` would check the certificate against a toolchain nobody asked for.
  echo "  AUTOEIF_LEAN_BIN=$AUTOEIF_LEAN_BIN holds no executable \`lean\`."
  prereq_missing
fi
if [ -n "${AUTOEIF_LEAN_BIN:-}" ]; then
  LEAN="$AUTOEIF_LEAN_BIN/lean"
elif command -v lean >/dev/null 2>&1; then
  found="$(command -v lean)"
  LEAN="$(absolute_dir "$(dirname "$found")")/$(basename "$found")"
else
  echo "  no \`lean\` binary. Set AUTOEIF_LEAN_BIN to the directory holding the"
  echo "  pinned toolchain ($TOOLCHAIN), or put it on PATH."
  prereq_missing
fi

LEAN_VERSION="$("$LEAN" --version 2>&1 | head -1)"
echo "  lean     : $LEAN_VERSION"
# "leanprover/lean4:v4.29.1" -> "4.29.1"
WANT_VERSION="${TOOLCHAIN##*:v}"
case "$LEAN_VERSION" in
  *"$WANT_VERSION"*) echo "  OK  toolchain matches the pin ($TOOLCHAIN)" ;;
  *) fail "toolchain mismatch: the certificate was checked with $TOOLCHAIN" ;;
esac

# Auditing the pin, not just recording it: if a StatLean *source* checkout is
# available, check it really is at the revision the manifest names. A pin
# nobody compared against the tree is a string in a JSON file.
if [ -n "${AUTOEIF_STATLEAN_SRC:-}" ]; then
  if [ ! -e "$AUTOEIF_STATLEAN_SRC/.git" ]; then
    fail "AUTOEIF_STATLEAN_SRC is not a Git source checkout; the pin cannot be audited"
  fi
  HAVE_REV="$(git -C "$AUTOEIF_STATLEAN_SRC" rev-parse HEAD 2>/dev/null)" \
    || fail "could not measure AUTOEIF_STATLEAN_SRC revision"
  SOURCE_ROOT="$(git -C "$AUTOEIF_STATLEAN_SRC" rev-parse --show-toplevel 2>/dev/null)" \
    || fail "could not locate AUTOEIF_STATLEAN_SRC checkout root"
  [ "$(absolute_dir "$SOURCE_ROOT")" = "$AUTOEIF_STATLEAN_SRC" ] \
    || fail "AUTOEIF_STATLEAN_SRC must name the source checkout root"
  SOURCE_DIRTY="$(git -C "$AUTOEIF_STATLEAN_SRC" status --porcelain --untracked-files=all 2>/dev/null)" \
    || fail "could not inspect AUTOEIF_STATLEAN_SRC working tree"
  [ -z "$SOURCE_DIRTY" ] || fail "AUTOEIF_STATLEAN_SRC has uncommitted source changes"
  if [ "$HAVE_REV" = "$STATLEAN_REV" ]; then
    echo "  OK  StatLean source is clean at the pinned revision"
    echo "      This source check does not authenticate any compiled .olean bytes."
  else
    fail "AUTOEIF_STATLEAN_SRC is at $HAVE_REV, pinned is $STATLEAN_REV"
  fi
else
  echo "  --  StatLean source not supplied (AUTOEIF_STATLEAN_SRC); the"
  echo "      revision pin $STATLEAN_REV was NOT audited against a tree"
fi

if [ -z "${LEAN_PATH:-}" ]; then
  LP=""
  if [ -n "${AUTOEIF_LEAN_LOCAL_BUILD:-}" ] && [ -d "$AUTOEIF_LEAN_LOCAL_BUILD" ]; then
    LP="$AUTOEIF_LEAN_LOCAL_BUILD"
  fi
  if [ -n "$PREBUILT" ]; then
    for p in mathlib batteries aesop Qq proofwidgets importGraph plausible \
             LeanSearchClient Cli; do
      d="$PREBUILT/.lake/packages/$p/.lake/build/lib/lean"
      [ -d "$d" ] && LP="${LP:+$LP:}$d"
    done
    d="$PREBUILT/.lake/build/lib/lean"
    [ -d "$d" ] && LP="${LP:+$LP:}$d"
  fi
  LEAN_PATH="$LP"
fi
LP=""
IFS=: read -r -a path_entries <<< "$LEAN_PATH"
for entry in ${path_entries[@]+"${path_entries[@]}"}; do   # bash 3.2 (macOS): an empty array counts as unset
  [ -n "$entry" ] || continue
  if ! resolved="$(absolute_dir "$entry")"; then
    echo "  LEAN_PATH names a missing directory: $entry"
    prereq_missing
  fi
  LP="${LP:+$LP:}$resolved"
done
LEAN_PATH="$LP"
if [ -z "$LEAN_PATH" ]; then
  echo "  no olean search path. Set AUTOEIF_LEAN_PREBUILT to a StatLean"
  echo "  checkout built at $STATLEAN_REV, or set LEAN_PATH directly."
  prereq_missing
fi
export LEAN_PATH
echo "  LEAN_PATH: $(echo "$LEAN_PATH" | tr ':' '\n' | grep -c .) entr(ies)"
# `lean` only, never `lake`: lake treats .lake/packages as disposable and would
# try to fetch or rebuild the dependencies instead of using the pinned build.

# Some certificates import StatLean modules whose PREBUILT oleans are not
# audited against the pinned source. Those must be compiled from the pin first.
# Said here, as a prerequisite, rather than met later as an unknown-identifier
# error twenty lines into someone else's proof.
# One module per line; lines starting with '#' (the file's header) and blank
# lines are not modules.
NEEDS_PINNED=""
if [ -f "$BUNDLE/PINNED_BUILD_REQUIRED.txt" ]; then
  NEEDS_PINNED="$(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' \
                    "$BUNDLE/PINNED_BUILD_REQUIRED.txt" || true)"
fi
if [ -n "$NEEDS_PINNED" ]; then
  echo
  echo "  PREREQUISITE. This certificate imports StatLean modules whose"
  echo "  prebuilt oleans do NOT correspond to the pinned revision:"
  echo "$NEEDS_PINNED" | sed 's/^/      /'
  echo "  They must be built from StatLean at $STATLEAN_REV into a directory"
  echo "  named by AUTOEIF_LEAN_LOCAL_BUILD, which is searched first."
  if [ -z "${AUTOEIF_LEAN_LOCAL_BUILD:-}" ]; then
    echo "  AUTOEIF_LEAN_LOCAL_BUILD is NOT set, so the compile below will very"
    echo "  probably fail against the divergent prebuilt copies."
  else
    echo "  Using AUTOEIF_LEAN_LOCAL_BUILD=$AUTOEIF_LEAN_LOCAL_BUILD"
  fi
elif [ -f "$BUNDLE/PINNED_BUILD_REQUIRED.txt" ]; then
  echo "  OK  every StatLean module imported is audited byte-identical to the"
  echo "      pin, so the prebuilt oleans suffice"
fi

# --- 4. the kernel --------------------------------------------------------
echo
echo "=== 4. Re-running the Lean kernel ========================="
# COMPILING THE CERTIFICATE EXECUTES IT. Lean elaboration can perform IO, and
# this script is about to elaborate a file you may not have written. Where the
# host provides bubblewrap with unprivileged user namespaces, the compile and
# the audit below run behind a read-only root with exactly one writable
# directory ($WORK), no network and a private PID namespace. On macOS the same
# rules are a `sandbox-exec` profile (sandbox_exec_args below). Where the host
# has neither, this script REFUSES unless AUTOEIF_ALLOW_UNCONTAINED=1 is set --
# and then says, in the result, that the run was uncontained.
# The namespace contains ONLY: /usr and /etc (read-only, with the merged-/usr
# symlinks), the Lean toolchain and every LEAN_PATH entry (read-only), and the
# one writable directory passed as $1. An allow-list, not "/ read-only": the
# recursive remount of the whole root fails on hosts whose mount table carries
# an entry that refuses it, and this mirrors `autoeif.formal.containment`.
box_flags() {
  local w="$1" p
  # --clearenv FIRST: bubblewrap keeps only variables set by LATER --setenv
  # options, so a --clearenv after the TMPDIR/HOME settings below would clear
  # them.
  printf '%s\n' --clearenv --unshare-all --die-with-parent --new-session --dev /dev --proc /proc --tmpfs /tmp
  [ -d /usr ] && printf '%s\n' --ro-bind /usr /usr
  [ -d /etc ] && printf '%s\n' --ro-bind /etc /etc
  for pair in "usr/bin:/bin" "usr/sbin:/sbin" "usr/lib:/lib" "usr/lib64:/lib64"; do
    if [ -L "${pair#*:}" ]; then printf '%s\n' --symlink "${pair%%:*}" "${pair#*:}"
    elif [ -d "${pair#*:}" ]; then printf '%s\n' --ro-bind "${pair#*:}" "${pair#*:}"; fi
  done
  # Bound at the LOGICAL name (what $LEAN and $LEAN_PATH say) and, where a
  # symlinked component makes it differ, at the resolved name too: the
  # namespace root is empty, so a path exists inside only where it is bound.
  bind_both() {
    local given="$1" real
    real="$(readlink -f "$given" 2>/dev/null || printf '%s' "$given")"
    [ -e "$real" ] || return 0
    printf '%s\n' --ro-bind "$real" "$given"
    [ "$real" != "$given" ] && printf '%s\n' --ro-bind "$real" "$real"
    return 0
  }
  bind_both "$(cd "$(dirname "$LEAN")/.." && pwd)"
  local IFS=:
  for p in $LEAN_PATH; do [ -n "$p" ] && bind_both "$p"; done
  printf '%s\n' --bind "$w" "$w" --chdir "$w" --setenv TMPDIR "$w" --setenv HOME "$w"
}
# macOS: the arguments of `sandbox-exec`, one per line, for the writable
# directory $1 and the program $2 (both without symlinks). The same profile as
# `_profile_args` in `autoeif.formal.containment`; a test compares the two. The
# process may read the system libraries, the toolchain and the LEAN_PATH entries,
# write in $1, and start no other program; every path goes in as a parameter.
sandbox_exec_args() {
  local p i=0 reads="" above=""
  printf '%s\n' -D "WORKDIR=$1" -D "PROGRAM=$2"
  while IFS= read -r p; do
    printf '%s\n' -D "READ$i=$p"
    reads="$reads (subpath (param \"READ$i\"))"; i=$((i + 1))
  done < <(readable_paths)
  i=0
  while IFS= read -r p; do
    printf '%s\n' -D "ABOVE$i=$p"
    above="$above (literal (param \"ABOVE$i\"))"; i=$((i + 1))
  done < <({ printf '%s\n' "$1" "$2"; readable_paths; } | with_parents | LC_ALL=C sort -u)
  printf '%s\n' -p "(version 1) (deny default) (import \"system.sb\") (allow sysctl-read)\
 (allow signal (target self)) (allow process-exec (literal (param \"PROGRAM\")))\
 (allow file-read* (literal (param \"PROGRAM\"))) (allow file-read* file-map-executable$reads)\
 (allow file-read-metadata$above) (allow file-read* file-write* (subpath (param \"WORKDIR\")))\
 (deny process-fork) (deny network*)"
}
readable_paths() {   # the toolchain and every LEAN_PATH entry, each once
  { absolute_dir "$(dirname "$LEAN")/.."; echo "$LEAN_PATH" | tr ':' '\n'; } | awk 'NF && !seen[$0]++'
}
with_parents() {
  local p
  while IFS= read -r p; do
    while [ "$p" != / ]; do printf '%s\n' "$p"; p="$(dirname "$p")"; done
    echo /
  done
}
# Lines on stdin into the array ARGS (macOS ships bash 3.2, which has no `mapfile`).
read_args() { local a; ARGS=(); while IFS= read -r a; do ARGS+=("$a"); done; }
# The command that runs its arguments inside the box with $1 writable: into BOX.
box_for() {
  local path; path="$(dirname "$LEAN"):/usr/bin:/bin"
  BOX=()
  if [ "$BOX_STATE" = "bwrap" ]; then
    read_args < <(box_flags "$1")
    BOX=(bwrap "${ARGS[@]}" --setenv LEAN_PATH "$LEAN_PATH:$1" --setenv PATH "$path" --)
  elif [ "$BOX_STATE" = "sandbox-exec" ]; then
    read_args < <(sandbox_exec_args "$1" "$LEAN")
    # LEAN_SYSROOT: without it the audit starts a second `lean` only to ask where it is installed.
    BOX=(env -i LEAN_PATH="$LEAN_PATH:$1" PATH="$path" TMPDIR="$1" HOME="$1"
         LEAN_SYSROOT="$(absolute_dir "$(dirname "$LEAN")/..")" "$SANDBOX_EXEC" "${ARGS[@]}")
  fi
}
BOX=()
BOX_STATE="uncontained"
if [ "${AUTOEIF_DISABLE_CONTAINMENT:-}" != "1" ] && [ "$(uname -s)" = Darwin ] \
   && SANDBOX_EXEC="$(command -v sandbox-exec)"; then
  PROBE_DIR="$(absolute_dir "$(mktemp -d)")"; mkdir -p "$PROBE_DIR/work"; echo private > "$PROBE_DIR/private"
  PROBE_CHECK=""
  while IFS= read -r _p; do PROBE_CHECK="$PROBE_CHECK[ -e '$_p' ] && "; done < <(readable_paths)
  # Shell built-ins only, and the attempt to start a program last: a shell that
  # cannot fork gives up on the rest of its script.
  read_args < <(sandbox_exec_args "$PROBE_DIR/work" /bin/bash)
  PROBE_OUT="$(cd "$PROBE_DIR/work" && env -i PATH=/usr/bin:/bin HOME="$PROBE_DIR/work" TMPDIR="$PROBE_DIR/work" \
    "$SANDBOX_EXEC" "${ARGS[@]}" /bin/bash -c "if ${PROBE_CHECK}true; then echo x > '$PROBE_DIR/outside'
      read -r line < '$PROBE_DIR/private' && echo READ_OUTSIDE
      echo x > inside && echo PROBE_OK; /bin/ls / && echo STARTED_A_PROGRAM; fi" 2>/dev/null)"
  BOX_STATE="sandbox-exec"; box_for "$PROBE_DIR/work"
  if ! { echo "$PROBE_OUT" | grep -q PROBE_OK && ! echo "$PROBE_OUT" | grep -qE 'READ_OUTSIDE|STARTED_A_PROGRAM' \
         && [ ! -e "$PROBE_DIR/outside" ] && [ -e "$PROBE_DIR/work/inside" ] \
         && ( cd "$PROBE_DIR/work" && "${BOX[@]}" "$LEAN" --version ) >/dev/null 2>&1; }; then
    BOX_STATE="uncontained"
  fi
  rm -rf "$PROBE_DIR"
elif [ "${AUTOEIF_DISABLE_CONTAINMENT:-}" != "1" ] && command -v bwrap >/dev/null 2>&1; then
  PROBE_DIR="$(mktemp -d)"; mkdir -p "$PROBE_DIR/work"
  read_args < <(box_flags "$PROBE_DIR/work"); PROBE_FLAGS=("${ARGS[@]}")
  # An exact rehearsal of the real invocation: box_flags already leads with
  # --clearenv (a second one here would clear the HOME/TMPDIR it sets), and
  # the command inside checks, by the names
  # a real run will use, that every bound path exists and HOME/TMPDIR are set,
  # before proving a write outside does not land and a write inside does.
  PROBE_PATHS="$(cd "$(dirname "$LEAN")/.." && pwd)"
  IFS=: read -r -a _lp <<< "$LEAN_PATH"
  for _p in "${_lp[@]}"; do [ -n "$_p" ] && PROBE_PATHS="$PROBE_PATHS
$_p"; done
  PROBE_CHECK=""
  while IFS= read -r _p; do [ -n "$_p" ] && PROBE_CHECK="$PROBE_CHECK[ -e '$_p' ] && "; done <<< "$PROBE_PATHS"
  if bwrap "${PROBE_FLAGS[@]}" --setenv PATH /usr/bin:/bin \
       -- /bin/sh -c "if ${PROBE_CHECK}[ -n \"\$HOME\" ] && [ -n \"\$TMPDIR\" ]; then touch '$PROBE_DIR/outside' 2>/dev/null; touch inside && echo PROBE_OK; fi" 2>/dev/null \
       | grep -q PROBE_OK \
     && [ ! -e "$PROBE_DIR/outside" ] && [ -e "$PROBE_DIR/work/inside" ]; then
    BOX_STATE="bwrap"
  fi
  rm -rf "$PROBE_DIR"
fi
if [ "$BOX_STATE" = "uncontained" ] && [ "${AUTOEIF_ALLOW_UNCONTAINED:-}" != "1" ]; then
  fail "no elaboration containment on this host (Linux: bubblewrap with
      unprivileged user namespaces; macOS: sandbox-exec). Compiling a certificate
      executes it, so this script will not do so unprotected. Install bwrap (Linux)
      or run this script from Terminal (macOS), or set
      AUTOEIF_ALLOW_UNCONTAINED=1 to proceed uncontained (the result will say so)"
fi
echo "  containment for THIS re-check: $BOX_STATE"
LOG="$(mktemp)"
# The certificate is compiled AS A MODULE, into a throwaway directory, because
# the audit in section 4b loads the resulting `.olean` at runtime. Compiling it
# once and inspecting that exact artifact is what makes the audit an audit of
# this certificate, rather than of a second, separately elaborated copy of the
# same bytes under a different filename.
WORK="$(absolute_dir "$(mktemp -d)")"
AUDIT=""
trap 'rm -f "$LOG"; rm -rf "$WORK"; [ -n "$AUDIT" ] && rm -rf "$AUDIT"' EXIT
cp "$CERT" "$WORK/AutoEIFCert.lean"
if [ "$C3" = "1" ]; then
  [ -n "$THEOREM" ] || fail "the manifest names no headline theorem"
  # Lean also prints the headline's type with every name and instance elaborated, so it can be compared (below).
  printf '\nset_option pp.all true in\n#check @%s\n' "$THEOREM" >> "$WORK/AutoEIFCert.lean"
fi
START=$(date +%s)
# $WORK is created AFTER the boundary is chosen and is the single writable
# path inside it; TMPDIR/HOME point there so Lean has somewhere to scratch.
box_for "$WORK"
( cd "$WORK" && LEAN_PATH="$LEAN_PATH:$WORK" \
    ${BOX[@]+"${BOX[@]}"} "$LEAN" -o "$WORK/AutoEIFCert.olean" "$WORK/AutoEIFCert.lean" ) >"$LOG" 2>&1
RC=$?
ELAPSED=$(( $(date +%s) - START ))
if [ $RC -ne 0 ]; then
  echo "--- lean output ---"
  cat "$LOG"
  if [ -n "$NEEDS_PINNED" ] && [ -z "${AUTOEIF_LEAN_LOCAL_BUILD:-}" ]; then
    echo
    echo "  Most likely cause: the modules listed under PREREQUISITE above were"
    echo "  resolved against prebuilt oleans that do not match the pin. Build"
    echo "  them from StatLean at $STATLEAN_REV and point"
    echo "  AUTOEIF_LEAN_LOCAL_BUILD at the result (see docs/reproduction.md)."
  fi
  fail "the certificate did not compile (lean exit $RC)"
fi
if grep -q "sorryAx" "$LOG"; then
  cat "$LOG"
  fail "the axiom list contains sorryAx — the theorem is NOT proved"
fi
echo "  OK  compiled in ${ELAPSED}s with no errors"
if [ "$C3" = "1" ]; then
  REF="$BUNDLE/headline-type.txt"
  [ -f "$REF" ] || fail "the bundle ships no headline-type.txt (the headline's elaborated type, recorded when the statement was compiled)"
  GOT="$(awk -v pat="^@?${THEOREM}([.][{][^}]*[}])? :" '$0 ~ pat {p=1} p' "$LOG" | sed 's/[[:space:]]*$//')"
  WANT="$(sed 's/[[:space:]]*$//' "$REF")"
  [ -n "$GOT" ] || fail "Lean printed no type for the headline $THEOREM"
  if [ "$GOT" != "$WANT" ]; then
    fail "the headline's elaborated type differs from the one recorded for the statement: something in the added text
      changed what the headline means"
  fi
  echo "  OK  the headline's elaborated type equals the one recorded for the statement (headline-type.txt: REPORTED)"
fi

# WHAT FOLLOWS IS THE CERTIFICATE'S OWN ACCOUNT OF ITSELF.
#
# `#print axioms` output is produced BY the file under examination, so it is a
# claim, not evidence. Section 4b re-reads the same question from the compiled
# environment with `AuditDriver.lean` and requires the two to agree. Parsing the
# transcript is kept precisely so that there is something to disagree WITH: a
# certificate that misreports its own axioms is then caught by the mismatch,
# which is a louder and more specific failure than quietly preferring the kernel
# and never looking at what the file said.
#
# A certificate prints axioms MORE THAN ONCE: the inlined `AutoEIF.PsiDeriv`
# prelude audits its own lemmas. Taking whichever line comes first would audit a
# lemma and report it as the result — the same class of mistake as a theorem
# that compiles while stating something else. So: every RECORD must be clean,
# and the record for the headline theorem must be present exactly once.
#
# "RECORD", not "line". Lean WRAPS a long axiom list across several lines:
#
#     'AutoEIF.Contrast.isEfficientInfluenceFunction_linear_combination'
#         depends on axioms: [propext,
#       Classical.choice, Quot.sound]
#
# A match on `grep "depends on axioms"` sees only the first physical line, so
# an axiom that wraps onto a continuation line would never be compared against
# the allow-list. A list of exactly three names fits on one line; a fourth,
# forbidden one is precisely what wraps.
#
# The reassembly below accumulates continuation lines until the closing `]`, so
# an entry is one record regardless of how Lean broke it. A record that never
# closes is reported as truncated rather than audited.
AXIOM_RECORDS="$(awk '
  {
    if (acc != "") {
      acc = acc " " $0
      if (index($0, "]") > 0) { print acc; acc = "" }
      next
    }
    if (index($0, "depends on axioms:") > 0) {
      if (index($0, "]") > 0) { print $0 } else { acc = $0 }
      next
    }
    # A declaration rests on nothing at all. Lean says so in a different
    # sentence, with no brackets; it is an EMPTY list, not a missing record.
    if (index($0, "does not depend on any axioms") > 0) { print $0; next }
  }
  END { if (acc != "") print "UNCLOSED-AXIOM-RECORD " acc }
' "$LOG")"

if [ -z "$AXIOM_RECORDS" ]; then
  cat "$LOG"
  fail "no '#print axioms' output at all; the certificate audited nothing"
fi
if echo "$AXIOM_RECORDS" | grep -q "^UNCLOSED-AXIOM-RECORD "; then
  echo "$AXIOM_RECORDS"
  fail "an axiom record was never closed by ']'; the transcript is truncated
      and cannot be audited"
fi

N_RECORDS="$(echo "$AXIOM_RECORDS" | grep -c .)"

if [ -n "$THEOREM" ]; then
  # Fixed-string match INCLUDING both quotes, so `'cert'` cannot be satisfied
  # by a decoy named `cert_decoy`. Two records claiming the headline name is an
  # ambiguous transcript: refuse it rather than choosing one.
  N_HEADLINE="$(echo "$AXIOM_RECORDS" | grep -cF "'$THEOREM'")"
  if [ "$N_HEADLINE" -eq 0 ]; then
    echo "$AXIOM_RECORDS"
    fail "the headline theorem $THEOREM printed no axioms; the certificate may
      declare a different theorem than the manifest records"
  fi
  if [ "$N_HEADLINE" -gt 1 ]; then
    echo "$AXIOM_RECORDS"
    fail "$N_HEADLINE records claim to be the axiom audit of $THEOREM; an
      ambiguous transcript is no answer, not a choice between two"
  fi
  AXIOM_RECORD="$(echo "$AXIOM_RECORDS" | grep -F "'$THEOREM'")"
  echo "  headline : $AXIOM_RECORD"
else
  # No theorem name in the manifest. Say so rather than picking a record and
  # calling it the result.
  AXIOM_RECORD=""
  echo "  --  no theorem name in the manifest; every axiom record is audited,"
  echo "      but which one is the headline cannot be confirmed from here"
fi

# The allow-list, over the UNION of every record. Trusting the headline's own
# record would mean trusting that no other record is the real one — and a
# forged "does not depend" line cannot erase a genuine one printed beside it.
EXTRA="$(echo "$AXIOM_RECORDS" \
  | grep -F '[' \
  | sed 's/.*\[//; s/\].*//' | tr ',' '\n' \
  | sed 's/[[:space:]]//g' | grep -v '^$' \
  | grep -vx 'propext' | grep -vx 'Classical.choice' | grep -vx 'Quot.sound' \
  | sort -u)"
if [ -n "$EXTRA" ]; then
  echo "$AXIOM_RECORDS"
  echo "  unexpected axioms: $EXTRA"
  fail "the proof depends on axioms beyond Lean's three standard ones"
fi
# Every axiom the manifest recorded must still be there — checked against the
# headline's record when one could be identified, and against the union
# otherwise, because without a theorem name no record can be identified as
# the result.
AXIOM_HAYSTACK="${AXIOM_RECORD:-$AXIOM_RECORDS}"
for ax in propext Classical.choice Quot.sound; do
  grep -q "\"$ax\"" "$MANIFEST" || continue
  case "$AXIOM_HAYSTACK" in
    *"$ax"*) ;;
    *) fail "recorded axiom $ax is absent from the re-check" ;;
  esac
done
echo "  OK  all $N_RECORDS axiom record(s), wrapped lines reassembled, are"
echo "      within [propext, Classical.choice, Quot.sound] AS PRINTED BY THE"
echo "      CERTIFICATE — section 4b asks the kernel the same question"

# --- 4b. the same question, asked of the kernel ---------------------------
#
# Everything above reads output the certificate produced about itself. That is
# exactly the arrangement a dishonest certificate would want: a file that
# redefines `#print axioms` prints whatever it likes, and a script that reads
# that output believes it.
# Running the command from a second file that imports the artifact does not
# help: importing makes the artifact's elaborator extensions active while the
# importing file is elaborated, so the redefinition would apply to the auditor
# too.
#
# `AuditDriver.lean` avoids both by never IMPORTING the certificate. It loads
# the compiled module with `importModules` at runtime and walks dependencies
# with `Lean.collectAxioms`, so any syntax or elaborator the certificate defines
# is inert data inside an environment being inspected rather than active syntax
# in the file doing the inspecting.
echo
echo "=== 4b. Re-reading the axioms FROM THE KERNEL =============="
# The auditor is EXECUTED (`lean --run`), and it arrives inside the bundle. A
# bundle that shipped a doctored driver — one that prints a clean audit whatever
# the module contains — would defeat this section completely, so the driver is
# pinned by hash to the one this script was written against.
#
# Be clear about what that does and does not buy. It does NOT make a bundle
# self-certifying: someone who forges the bundle can forge `verify_bundle.sh`
# too, and then the pin is whatever they chose. What it buys is that a reader
# using a `verify_bundle.sh` they trust — from the repository, or from a release
# they checked — gets a driver they trust, whatever the bundle contains. That is
# the situation this script is actually for.
#
# This is the SHA-256 of `lean/audit/AuditDriver.lean`;
# `tests/test_bundle.py::test_the_verifier_pins_the_driver_it_is_about_to_execute`
# checks that the two agree.
EXPECTED_DRIVER_SHA256="6e16e5ec2d7f2e6d94933d2769b3fe9f9ffde86d8e81f76da38974b831c85112"
DRIVER="$BUNDLE/AuditDriver.lean"
if [ ! -f "$DRIVER" ]; then
  echo "  This bundle contains no AuditDriver.lean, so the axioms can only be"
  echo "  read from what the certificate printed about itself — which is a"
  echo "  claim, not evidence."
  echo
  echo "  A bundle exported without the trusted audit driver is in this state."
  echo "  There is no option to continue without it. Write the bundle again with"
  echo "  \`autoeif derive-report --bundle\`, which ships the driver."
  echo
  echo "RESULT: CANNOT VERIFY — no AuditDriver.lean in this bundle"
  exit 3
fi
if [ -z "$THEOREM" ]; then
  echo "  The manifest records no theorem name, so there is nothing to ask the"
  echo "  kernel about by name."
  echo
  echo "RESULT: CANNOT VERIFY — the manifest names no headline theorem"
  exit 3
fi

# THE AUDIT RUNS IN A DIRECTORY THE CERTIFICATE NEVER HAD. $WORK is
# certificate-controlled: the boxed compile could not write outside it, but it
# could leave SYMLINKS in it named `AuditDriver.lean` or `AutoEIFCert.olean`
# pointing at your files, and a `cp` onto such a name would be made by THIS
# script, outside the box, through the link. So the compiled module is checked
# to be a regular file (not a link), copied by content into $AUDIT -- created
# here, now, after the compile -- and the driver is copied there too, the COPY
# hashed and executed. The audit is boxed with $AUDIT as its only writable path.
OLEAN="$WORK/AutoEIFCert.olean"
if [ -L "$OLEAN" ] || [ ! -f "$OLEAN" ]; then
  fail "the compiled module is not a regular file; a certificate that leaves
      something other than its own olean under that name is refused"
fi
AUDIT="$(absolute_dir "$(mktemp -d)")"
cat "$OLEAN" > "$AUDIT/AutoEIFCert.olean"
DRIVER_RUN="$AUDIT/AuditDriver.lean"
cp "$DRIVER" "$DRIVER_RUN"
ACTUAL_DRIVER_SHA256="$(sha_of "$DRIVER_RUN")"
if [ "$ACTUAL_DRIVER_SHA256" != "$EXPECTED_DRIVER_SHA256" ]; then
  echo "  expected AuditDriver.lean sha256 $EXPECTED_DRIVER_SHA256"
  echo "  found                           $ACTUAL_DRIVER_SHA256"
  fail "the bundle's AuditDriver.lean is not the auditor this script pins; it
      is not executed"
fi
echo "  OK  AuditDriver.lean is the pinned auditor (sha256 matches)"

# Only declarations that are actually in the file may be requested: the driver
# fails when asked for a name it cannot find, and that failure should mean "the
# audit did not run", never "the witness is missing".
WITNESS="${THEOREM}${WITNESS_SUFFIX}"
WITNESS_SHORT="${WITNESS##*.}"

# A declaration may be written with its namespace or without it, and BOTH are
# real: inside `namespace AutoEIF.Generated` a theorem can be declared short,
# and the generator emits the fully qualified name, so both spellings are
# accepted.
#
# The optional prefix must end in `.`, so `x_autoeif_certificate_binds…` is not
# accepted as a match for `autoeif_certificate_binds…`.
WITNESS_DECL_RE="^[[:space:]]*theorem[[:space:]]+([A-Za-z_][A-Za-z0-9_.']*\.)?${WITNESS_SHORT}([[:space:]]|:|$)"

AUDIT_DECLS="$THEOREM"
if grep -qE "$WITNESS_DECL_RE" "$CERT"; then
  AUDIT_DECLS="$AUDIT_DECLS $WITNESS"
fi

# `lean --run` spawns `lean`, so the toolchain has to be reachable by name too.
# Boxed with $AUDIT -- not $WORK -- as the one writable path.
box_for "$AUDIT"
AUDIT_OUT="$(cd "$AUDIT" && LEAN_PATH="$LEAN_PATH:$AUDIT" \
  PATH="$(dirname "$LEAN"):$PATH" \
  ${BOX[@]+"${BOX[@]}"} "$LEAN" --run "$DRIVER_RUN" AutoEIFCert $AUDIT_DECLS 2>&1)"
AUDIT_RC=$?
if [ $AUDIT_RC -ne 0 ]; then
  echo "$AUDIT_OUT" | sed 's/^/      /'
  fail "the kernel audit did not run (exit $AUDIT_RC)"
fi

# The audit's line about the declaration $1, compared as plain text.
axioms_line() { echo "$AUDIT_OUT" | WANT="AXIOMS $1" awk '$0 == ENVIRON["WANT"] || index($0, ENVIRON["WANT"] " ") == 1'; }
KERNEL_LINE="$(axioms_line "$THEOREM")"
if [ -z "$KERNEL_LINE" ]; then
  echo "$AUDIT_OUT" | sed 's/^/      /'
  fail "the kernel reported nothing for $THEOREM; the declaration the manifest
      names is not in the compiled module"
fi
KERNEL_AXIOMS="$(echo "$KERNEL_LINE" | sed "s/^AXIOMS $THEOREM//" \
  | tr ',' '\n' | sed 's/[[:space:]]//g' | grep -v '^$' | sort -u)"
printf '  kernel   : %s\n' "$(echo "${KERNEL_AXIOMS:-<none>}" | tr '\n' ' ')"

KERNEL_EXTRA="$(echo "$KERNEL_AXIOMS" \
  | grep -vx 'propext' | grep -vx 'Classical.choice' | grep -vx 'Quot.sound' \
  | grep -v '^$' || true)"
if [ -n "$KERNEL_EXTRA" ]; then
  echo "  unexpected axioms, per the kernel: $KERNEL_EXTRA"
  fail "the proof depends on axioms beyond Lean's three standard ones"
fi

# The two accounts must MATCH. Either one alone can be made to look clean — the
# transcript by a certificate that misreports itself, the kernel by a
# certificate whose headline theorem is honest while what it printed is not.
# Requiring agreement makes a discrepancy visible rather than resolved in
# somebody's favour.
if [ -n "$AXIOM_RECORD" ]; then
  PRINTED_AXIOMS="$(echo "$AXIOM_RECORD" | grep -F '[' \
    | sed 's/.*\[//; s/\].*//' | tr ',' '\n' \
    | sed 's/[[:space:]]//g' | grep -v '^$' | sort -u)"
  if [ "$PRINTED_AXIOMS" != "$KERNEL_AXIOMS" ]; then
    printf '      printed by the certificate: %s\n' \
      "$(echo "${PRINTED_AXIOMS:-<none>}" | tr '\n' ' ')"
    printf '      read from the kernel      : %s\n' \
      "$(echo "${KERNEL_AXIOMS:-<none>}" | tr '\n' ' ')"
    fail "the certificate's own axiom audit disagrees with the kernel's"
  fi
  echo "  OK  the certificate's printed audit AGREES with the kernel"
fi
echo "  OK  the kernel attributes $THEOREM to no axiom outside"
echo "      [propext, Classical.choice, Quot.sound]"

# --- result of an `autoeif lean-assist` bundle -----------------------------
# An LLM-assisted result, never described as a deterministic certificate: sections 5 and 6 (the typed witness and the
# proof scope) belong to the certificate path and are not applicable here.
if [ "$C3" = "1" ]; then
  echo
  echo "=== RESULT ================================================"
  echo "PASS: the Lean kernel re-accepted the language-model-written proof, from this bundle, against the pinned"
  echo "      toolchain."
  if [ "$CONF_PERSON" = "true" ]; then
    echo "LLM-ASSISTED RESULT: the Lean kernel re-accepted the proof of the statement in Statement.lean, which a model wrote"
    echo "      and a person confirmed; this script cannot judge the statement."
  else
    echo "LLM-ASSISTED RESULT: the Lean kernel re-accepted the proof of the statement in Statement.lean, which a model wrote"
    echo "      and no person confirmed (the run used --yes); this script cannot judge the statement."
  fi
  echo
  echo "RE-DERIVED HERE: file hashes; Proof.lean equals Statement.lean outside the lemma block and the proof region;"
  echo "      the added text contains no forbidden construct (lint); compilation under the pinned toolchain; the axioms"
  echo "      of the headline within [propext, Classical.choice, Quot.sound], read from the kernel; the headline's"
  echo "      elaborated type equals the recorded one."
  echo "REPORTED, NOT VERIFIED HERE: that the statement is the one the user confirmed (confirmation: ${CONF_MODE:-none},"
  echo "      by a person: ${CONF_PERSON:-unknown}), and above all whether Statement.lean says that the candidate is the"
  echo "      efficient influence function of the functional in the model. Read Statement.lean: only you can judge that."
  exit 0
fi

# --- 5. which proposition? ------------------------------------------------
# Compilation and a clean axiom audit answer "is this proof valid?". They do
# not answer "WHICH proposition?" — a file containing `theorem c : True := by
# trivial` passes every check above. The binding is a declaration inside the
# artifact:
#
#     theorem <thm>_binds_declared_statement : <declared type> := @<thm>
#
# It elaborates only if the headline theorem really has the type the route
# declared, and `@` forces every implicit binder to be explicit, so a theorem
# quantified over more or less than declared is rejected. That is re-derivable
# here, from the source and the transcript, without trusting the manifest: the
# witness name is built from $THEOREM and this script's own suffix.
echo
echo "=== 5. Which proposition was proved ======================="
BINDING_EVIDENCE="none"
if [ -z "$THEOREM" ]; then
  echo "  --  no theorem name in the manifest, so the witness cannot be named"
  echo "      and the binding cannot be re-derived here"
else
  # $WITNESS, $WITNESS_SHORT and $WITNESS_DECL_RE were derived in section 4b.
  # Declared in the file?  (either spelling — see the note on $WITNESS_DECL_RE)
  if grep -qE "$WITNESS_DECL_RE" "$CERT"; then
    # Accepted by the kernel?  Asked of the COMPILED MODULE, not of the
    # transcript: `collectAxioms` answering about a declaration is proof that
    # the declaration is in the environment, which is to say that it elaborated.
    # A printed record would only be proof that the file printed something.
    if [ -n "$(axioms_line "$WITNESS")" ]; then
      BINDING_EVIDENCE="kernel_checked"
      echo "  OK  the typed witness $WITNESS_SHORT is declared in"
      echo "      certificate.lean and the kernel audited it, so the headline"
      echo "      theorem provably has the type the route declared"
      echo "      RE-DERIVED here. What is NOT re-derivable locally: whether"
      echo "      that declared type is the right statement for spec.json."
    else
      echo "$AUDIT_OUT" | sed 's/^/      /'
      fail "the typed witness $WITNESS_SHORT is in the source but the kernel
      has no such declaration; the binding cannot be confirmed"
    fi
  else
    BINDING_EVIDENCE="unbound"
    echo "  --  NO typed witness in certificate.lean. This artifact compiled"
    echo "      and its axioms are clean, so SOMETHING was proved — nothing"
    echo "      here establishes WHAT. Read the theorem statement in"
    echo "      certificate.lean yourself; no claim about the candidate"
    echo "      follows from this re-check."
  fi
fi

# The manifest may understate the evidence (harmless) but never overstate it.
if [ "$TYPE_CHECKED" = "true" ] && [ "$BINDING_EVIDENCE" != "kernel_checked" ]; then
  fail "manifest.json reports certificate_type_checked=true, but no
      kernel-accepted typed witness is present in this artifact"
fi
if [ "$SC_TYPECHECKED" = "true" ] && [ "$BINDING_EVIDENCE" != "kernel_checked" ]; then
  fail "the reported proof scope says lean_typechecked=true, but no
      kernel-accepted typed witness is present in this artifact"
fi

# --- 6. the scope claim, recomputed and then gated on evidence ------------
# Two separate things, kept separate on purpose.
#
#   (i)  RECOMPUTE. The manifest's
#        `certified_eif_relative_to_compiled_derivative` is derived data. It is
#        recomputed here from the dimensions beside it, using the same rule as
#        `ProofScope.certified_eif_relative_to_compiled_derivative`, and a
#        disagreement is a failure: a payload whose Boolean contradicts its own
#        dimensions has been edited.
#
#   (ii) GATE. Recomputation is not evidence — a hand-written manifest can
#        supply the strongest value for every dimension and the recomputation
#        will agree with it, honestly and uselessly. So the strong announcement
#        additionally requires the evidence THIS SCRIPT re-derived: a certificate
#        that compiled, an axiom audit within the allow-list, the candidate hash
#        inside the Lean source, and a kernel-accepted typed witness. Without
#        all four the claim is reported as unsupported, whatever the file says.
#
# `functional_derivative_lean` plays no part in either: whether Lean
# additionally proved Psi -> DPsi (the end-to-end certificate) is not required.
# The core certificate starts at the compiled derivative, so requiring it here
# would fail every core certificate (docs/trust-model.md).
echo
echo "=== 6. Scope: reported, recomputed, and gated ============="
if [ -z "$SCOPE_CONTRACT" ]; then
  echo "  --  this bundle records no proof-scope contract version; its scope"
  echo "      values are printed above and are NOT interpreted here"
  RECOMPUTED="unknown"
elif [ "$SCOPE_CONTRACT" != "$SCOPE_CONTRACT_UNDERSTOOD" ]; then
  echo "  --  proof-scope contract $SCOPE_CONTRACT, which this script does not"
  echo "      interpret (it understands $SCOPE_CONTRACT_UNDERSTOOD). The values"
  echo "      may not mean what the same words mean now, so they are printed"
  echo "      verbatim above and NOT reinterpreted. Re-measure the bundle"
  echo "      rather than translating it."
  RECOMPUTED="unknown"
else
  RECOMPUTED="false"
  TEMPLATE_RECOMPUTED="false"
  DOWNSTREAM="false"
  if [ "$SC_TYPECHECKED" = "true" ] &&
     [ "$SC_AXIOMS" = "PASS" ] &&
     [ "$SC_REPR" = "PROVED" ] &&
     [ "$SC_MEMBER" = "PROVED" ] &&
     { [ "$SC_TANGENT" = "PROVED" ] || [ "$SC_TANGENT" = "STRUCTURAL" ] ||
       [ "$SC_TANGENT" = "DECLARED" ]; }; then
    DOWNSTREAM="true"
  fi
  # STRICT, as ProofScope: only a derivative SHOWN to be the compiled one
  # (retained_derivative_binding=BOUND) licenses certification relative to the
  # compiled derivative. A template-defined derivative is a separately named
  # interpretation; a missing or refused binding licenses neither.
  if [ "$DOWNSTREAM" = "true" ] && [ "$SC_BINDING" = "BOUND" ]; then
    RECOMPUTED="true"
  fi
  # The pipeline grants the template binding only after the kernel elaborated
  # both bindings (otherwise it records REFUSED), so the template
  # interpretation requires both reported true -- not merely "not false".
  if [ "$DOWNSTREAM" = "true" ] && [ "$SC_BINDING" = "ESTIMAND_TEMPLATE_BY_DESIGN" ] &&
     [ "$CAND_BOUND" = "true" ] && [ "$DERIV_BOUND" = "true" ]; then
    TEMPLATE_RECOMPUTED="true"
  fi
  echo "  retained-derivative binding reported: ${SC_BINDING:-(not recorded)}"
  echo "  recomputed (compiled derivative): $RECOMPUTED"
  echo "  recomputed (estimand template, separate interpretation): $TEMPLATE_RECOMPUTED"
  if [ "$CERTIFIED" = "true" ] && [ -z "$SC_BINDING" ]; then
    fail "manifest.json claims certified_eif_relative_to_compiled_derivative=true
      but records no retained-derivative binding; a certified bundle must
      record a BOUND binding. Re-measure the bundle."
  fi
  if [ -n "$TEMPLATE_CLAIM" ] && [ "$TEMPLATE_CLAIM" != "$TEMPLATE_RECOMPUTED" ]; then
    fail "manifest.json says certified_eif_relative_to_estimand_template=$TEMPLATE_CLAIM
      but its own scope dimensions, binding and bound flags recompute to
      $TEMPLATE_RECOMPUTED; the payload has been edited"
  fi
  if [ -n "$SC_NESTED_TEMPLATE" ] && [ "$SC_NESTED_TEMPLATE" != "$TEMPLATE_RECOMPUTED" ]; then
    fail "the nested proof_scope.certified_eif_relative_to_estimand_template=$SC_NESTED_TEMPLATE
      contradicts its own dimensions and binding, which recompute to $TEMPLATE_RECOMPUTED"
  fi
  # A manifest may understate the binding facts (harmless) but never claim the
  # certification without both: the rule that produces the Boolean requires
  # candidate_bound AND derivative_bound, so `true` beside a `false` is a
  # manifest that overstates itself, whatever the scope dimensions say.
  if [ "$CERTIFIED" = "true" ]; then
    if [ "$CAND_BOUND" = "false" ] || [ "$DERIV_BOUND" = "false" ]; then
      fail "manifest.json says certified_eif_relative_to_compiled_derivative=true
      but reports candidate_bound=${CAND_BOUND:-?} derivative_bound=${DERIV_BOUND:-?};
      the certification rule requires both"
    fi
  fi
  if [ -n "$CERTIFIED" ] && [ "$CERTIFIED" != "$RECOMPUTED" ]; then
    fail "manifest.json says certified_eif_relative_to_compiled_derivative=$CERTIFIED
      but its own scope dimensions recompute to $RECOMPUTED; the payload has
      been edited"
  fi
  if [ -n "$SC_NESTED_CERT" ] && [ "$SC_NESTED_CERT" != "$RECOMPUTED" ]; then
    fail "the nested proof_scope.certified_eif_relative_to_compiled_derivative=$SC_NESTED_CERT
      contradicts its own dimensions, which recompute to $RECOMPUTED"
  fi
fi

# --- verdict --------------------------------------------------------------
echo
echo "=== RESULT ================================================"
echo "PASS: the Lean kernel re-accepted this certificate, from this bundle,"
echo "      against the pinned toolchain."
echo
echo "RE-DERIVED HERE: file hashes; compilation under the pinned toolchain;"
echo "      every axiom record within [propext, Classical.choice, Quot.sound];"
echo "      exactly one audit record for the headline theorem; the candidate"
echo "      hash inside certificate.lean; the typed witness ($BINDING_EVIDENCE)."
echo "REPORTED, NOT VERIFIED HERE: the proof-scope dimensions in manifest.json,"
echo "      and whether the statement the witness binds is the right statement"
echo "      for the estimand in spec.json. Read certificate.lean to check that."
echo
if [ "$RECOMPUTED" = "true" ] && [ "$BINDING_EVIDENCE" = "kernel_checked" ]; then
  echo "SCOPE: the reported scope meets the certification rule, and the evidence"
  echo "       this script re-derived supports a reading about the CERTIFICATE'S"
  echo "       OWN definitions: the headline theorem is bound to a declared"
  echo "       statement the kernel accepted, and that statement names the"
  echo "       artifact's own \`candidate\` and \`deriv\`."
  echo
  echo "       WHAT THIS SCRIPT DOES NOT CHECK. It does not re-elaborate the two"
  echo "       structural equations that tie those definitions to the candidate"
  echo "       and representer AutoEIF displayed --- \`(candidate ...).raw = <IR"
  echo "       term>\` and \`hRepr ... = <representer>\`. The in-process audit"
  echo "       does, and manifest.json reports the outcome as candidate_bound"
  echo "       and derivative_bound (printed under REPORTS above); here those"
  echo "       are REPORTED, not"
  echo "       re-derived. A bundle whose definitions differ from the displayed"
  echo "       formulas, with the hash comment and the manifest updated to"
  echo "       match, reaches this line. Read certificate.lean, or re-run the"
  echo "       pipeline, if that possibility matters to you."
  echo
  echo "       Subject to those caveats, Lean certified the candidate as the"
  echo "       efficient influence function RELATIVE TO the compiled derivative"
  echo "       and the tangent-space specification. The core certificate starts"
  echo "       at the compiled derivative: Psi -> DPsi is AutoEIF's symbolic"
  echo "       calculation, proved in Lean only by the target-derivative"
  echo "       certificate (requested by default in the CLI) where it was obtained,"
  echo "       along the bounded affine score paths dP_t = (1 + t g) dP."
  echo "       functional_derivative_lean records it (PROVED_BOUNDED_SCORE_PATH_CLASS"
  echo "       [_IN_MODEL], relative to that path class, or PROVED_DECLARED_MODEL);"
  echo "       here it reads ${SC_PSI_LEAN:-(not recorded)}. Without it, this is NOT"
  echo "       'Lean verified the derivation from the input estimand'. See"
  echo "       docs/trust-model.md and REPRODUCE.md section 4."
elif [ "$TEMPLATE_RECOMPUTED" = "true" ] && [ "$BINDING_EVIDENCE" = "kernel_checked" ]; then
  echo "SCOPE: the reported scope meets the TEMPLATE-DEFINED certification rule"
  echo "       (retained_derivative_binding = ESTIMAND_TEMPLATE_BY_DESIGN), and"
  echo "       the headline theorem is bound to a declared statement the kernel"
  echo "       accepted. This is NOT certification relative to a compiled"
  echo "       derivative: none was compiled on this route. The derivative is"
  echo "       the coordinate the route's estimand template assigns on the"
  echo "       model's generators, keyed to the estimand's declarations; that it"
  echo "       is the estimand's pathwise derivative is the route's stated"
  echo "       design (docs/trust-model.md), not machine-checked. The same"
  echo "       REPORTED-not-re-derived caveats as for compiled bundles apply to"
  echo "       candidate_bound and derivative_bound."
elif [ "$RECOMPUTED" = "true" ] || [ "$TEMPLATE_RECOMPUTED" = "true" ]; then
  echo "SCOPE: the manifest REPORTS a certified candidate, but this artifact"
  echo "       carries no kernel-accepted typed witness, so nothing establishes"
  echo "       which proposition was proved. The reported claim is NOT supported"
  echo "       by the evidence re-derived here. Treat this as a compiled"
  echo "       artifact with an unchecked statement."
elif [ "$BINDING_EVIDENCE" = "kernel_checked" ]; then
  echo "SCOPE: the kernel accepted the theorem the route stated, and the typed"
  echo "       witness confirms the theorem really has that statement — but the"
  echo "       reported scope does not meet the certification rule. REPRODUCE.md"
  echo "       section 4 lists the open items."
else
  echo "SCOPE: this is NOT a proof about the candidate at all. The kernel"
  echo "       accepted the file, but with no typed witness nothing establishes"
  echo "       which proposition it proved. REPRODUCE.md section 4 lists what"
  echo "       the route intended; none of it is in force here."
fi
exit 0
