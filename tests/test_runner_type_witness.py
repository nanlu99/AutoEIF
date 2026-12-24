"""Compiling is not the same as proving *the right thing*.

A runner that only checks that a source compiles and prints no non-standard
axioms would accept a source containing only
`theorem unrelated_certificate : True := by trivial`
and its axiom print as `VERIFIED`:

    status : VERIFIED
    axioms : []

Conditions 1-4 of `runner.check_artifact` answer "was something proved?". None
of them answers "which proposition?". A certificate is supposed to bind a
candidate to a declared functional, tangent space and model; an empty axiom list
cannot do that, and neither can a regex over the source, because the source is
written by the same layer whose output is under suspicion.

The binding is a **kernel-checked typed witness** appended to the artifact:

    theorem <thm>_binds_declared_statement : <expected_type> := @<thm>

It elaborates only if the headline theorem really has that type, and it lives
inside the certificate, so a third party re-checking the file with `lean`
re-checks the binding without trusting this runner.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.prelude_pin import binding_heads
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    _scan_source,
    audit_built_module,
    axiom_report,
    check_artifact,
    parse_axioms,
    restricted_language_violation,
    type_witness,
)

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

#: The attack: a true proposition with nothing to do with any EIF.
ATTACK = (
    "theorem unrelated_certificate : True := by trivial\n\n"
    "#print axioms unrelated_certificate\n"
)

#: A theorem whose type is exactly the claimed one. `rfl` rather than
#: `norm_num` so the file needs no Mathlib import and the test stays fast.
HONEST = (
    "theorem two_plus_two : 2 + 2 = 4 := rfl\n\n"
    "#print axioms two_plus_two\n"
)


# ---------------------------------------------------------------------------
# The witness text itself
# ---------------------------------------------------------------------------
def test_the_witness_uses_at_so_implicit_binders_cannot_drift():
    """`@thm` makes every implicit binder explicit, so `expected_type` must be
    the full ∀-type. A witness that tolerated a different binder structure would
    accept a theorem quantified over strictly more, or less, than declared."""
    w = type_witness("my_thm", "2 + 2 = 4")
    assert "@my_thm" in w
    assert "my_thm_binds_declared_statement" in w


def test_the_witness_travels_inside_the_artifact():
    """Not an external check. A reader re-checking the `.lean` file re-checks
    the binding, which is the difference between evidence and a claim about
    evidence."""
    w = type_witness("my_thm", "2 + 2 = 4")
    assert "#print axioms my_thm_binds_declared_statement" in w


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------
@lean_available
@pytest.mark.slow
def test_an_unrelated_proposition_is_rejected_when_a_type_is_declared(tmp_path):
    """An unrelated proposition that compiles is refused when a type is declared."""
    res = check_artifact(ATTACK, "unrelated_certificate", tmp_path / "attack.lean",
                         timeout=900, expected_type="2 + 2 = 4")
    assert res.status != "VERIFIED", (
        "an unrelated true proposition was accepted as a certificate; the typed "
        "witness is not load-bearing"
    )
    # For the INTENDED reason: the witness declaration failed to elaborate.
    # A rejection for any other cause (say, a broken fixture that never
    # compiled) would pass the assertion above while proving nothing.
    assert res.status == "PROOF_FAILED", res.reason
    assert "binds_declared_statement" in (res.stderr or "") + (res.stdout or ""), (
        "the failure did not occur at the type witness")
    # The accepted control under identical configuration is
    # `test_a_matching_type_still_verifies` below.


@lean_available
@pytest.mark.slow
def test_a_matching_type_still_verifies(tmp_path):
    """The witness must not reject honest certificates — otherwise it would be
    disabled the first time it was inconvenient."""
    res = check_artifact(HONEST, "two_plus_two", tmp_path / "ok.lean",
                         timeout=900, expected_type="2 + 2 = 4")
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[:2000]}"
    assert res.type_checked is True
    assert res.expected_type == "2 + 2 = 4"


@lean_available
@pytest.mark.slow
def test_without_a_declared_type_the_result_says_so(tmp_path):
    """The hole is not silently closed. A route that does not declare its
    statement still gets VERIFIED — Lean did prove something — but the result
    records `type_checked=False`, and the reporting layer is entitled to treat
    that as an undischarged link rather than a complete proof."""
    res = check_artifact(ATTACK, "unrelated_certificate", tmp_path / "unbound.lean",
                         timeout=900)
    assert res.status == "VERIFIED"
    assert res.type_checked is False
    assert res.expected_type == ""


# ---------------------------------------------------------------------------
# The witness is not a way to smuggle things past the source scan
# ---------------------------------------------------------------------------
def test_a_declared_type_carrying_sorry_is_refused(tmp_path):
    """`expected_type` is attacker-reachable in the sense that a buggy route
    could put anything in it. It is appended BEFORE the forbidden-construct
    scan, so `sorry` in a declared type is rejected like `sorry` anywhere else."""
    res = check_artifact(HONEST, "two_plus_two", tmp_path / "sneaky.lean",
                         timeout=900, expected_type="(by sorry : Prop)")
    assert res.status == "REJECTED"
    assert "sorry" in res.reason


def test_the_witness_is_covered_by_the_certificate_hash(tmp_path):
    """`certificate_sha` must cover the bytes Lean actually read, witness
    included — otherwise the hash would attest to a file that was not checked."""
    unbound = check_artifact(HONEST, "two_plus_two", tmp_path / "a.lean",
                             timeout=900)
    bound = check_artifact(HONEST, "two_plus_two", tmp_path / "b.lean",
                           timeout=900, expected_type="2 + 2 = 4")
    if not DEFAULT_CONFIG.available():
        pytest.skip("needs the pinned Lean environment")
    assert unbound.certificate_sha != bound.certificate_sha
    assert "binds_declared_statement" in Path(bound.artifact_path).read_text()


# ---------------------------------------------------------------------------
# A certificate may rest only on Lean's three standard axioms
# ---------------------------------------------------------------------------
#: `check_artifact` must enforce `STANDARD_AXIOMS` itself, not only
#: `tests/test_hand_proofs.py`. Rejecting `sorryAx` and nothing else would let a
#: fabricated axiom produce a VERIFIED certificate with the axiom sitting
#: visibly in the list:
#:
#:     private axiom fake : 2 + 2 = 5
#:     theorem cert : 2 + 2 = 5 := fake
#:     -> status=VERIFIED  axioms=['fake']

PRIVATE_AXIOM = (
    "private axiom fake : 2 + 2 = 5\n\n"
    "theorem cert : 2 + 2 = 5 := fake\n\n"
    "#print axioms cert\n"
)

#: The realistic threat, and the one that proves the allow-list is not
#: redundant with the lint: `native_decide` discharges a goal by running
#: compiled code and trusting it. The word `axiom` never appears in the source,
#: so no regex over the text can see it. `#print axioms` can.
NATIVE_DECIDE = (
    "theorem cert : (2 : Nat) + 2 = 4 := by native_decide\n\n"
    "#print axioms cert\n"
)


def test_the_lint_catches_a_modifier_prefixed_axiom():
    """`private`, `protected`, `noncomputable` and attributes may all sit
    between the line start and the keyword. A pattern anchored as `^\\s*axiom\\s`
    matches none of them."""
    # The restricted language refuses this on `axiom` — the declaration
    # form — rather than on the `private` modifier or on a spelling, which
    # is why `addDecl`-style evasions and comment prefixes cannot slip past
    # it the way they slipped past the keyword anchors.
    why = _scan_source(PRIVATE_AXIOM)
    assert why is not None and "axiom" in why, why
    assert _scan_source("@[simp] private axiom f : True") is not None
    assert _scan_source("  protected axiom g : True") is not None
    # Still not a false positive on ordinary prose or identifiers.
    assert _scan_source("-- the axiomatic method\ntheorem t : True := trivial") is None


@lean_available
@pytest.mark.slow
def test_a_fabricated_axiom_cannot_produce_a_certificate(tmp_path):
    res = check_artifact(PRIVATE_AXIOM, "cert", tmp_path / "fake.lean", timeout=900)
    assert res.status == "REJECTED", res.status
    # The lint catches it first (`private axiom`); that is the intended site.
    assert "axiom" in res.reason, res.reason


@lean_available
@pytest.mark.slow
def test_the_axiom_allow_list_catches_what_the_lint_cannot(tmp_path):
    """**The reason the structural check exists.**

    Regex checks are lint and defence in depth, and cannot
    detect every alias. Here is a case that proves it: the lint returns `None`
    — there is nothing in the text to find — and the kernel's own axiom list is
    the only thing standing between a compiler-trusting proof and a VERIFIED
    verdict.
    """
    assert _scan_source(NATIVE_DECIDE) is None, (
        "if the lint ever starts catching this, the test no longer demonstrates "
        "that the allow-list is independently necessary"
    )
    res = check_artifact(NATIVE_DECIDE, "cert", tmp_path / "native.lean", timeout=900)
    assert res.status == "REJECTED"
    assert res.axioms, "the axiom list should be recorded verbatim, not emptied"
    assert not set(res.axioms) <= STANDARD_AXIOMS
    assert "non-standard axioms" in res.reason


@lean_available
@pytest.mark.slow
def test_the_three_standard_axioms_are_still_accepted(tmp_path):
    """The allow-list must not narrow real coverage. Every case in the
    corpus reports exactly these three, and they are recorded verbatim rather
    than pretended away."""
    res = check_artifact(HONEST, "two_plus_two", tmp_path / "std.lean", timeout=900)
    assert res.status == "VERIFIED"
    assert set(res.axioms) <= STANDARD_AXIOMS


# ---------------------------------------------------------------------------
# The shape the real routes actually use
# ---------------------------------------------------------------------------
#: Every route sets `theorem_name="AutoEIF.Generated.autoeif_certificate"`, and
#: the witness is appended at the END of the file — after `end AutoEIF.Generated`.
#: A bare name would not resolve there. This pins the combination so that
#: wiring `expected_type` into the routes cannot silently break on it.
NAMESPACED = (
    "namespace AutoEIF.Generated\n\n"
    "theorem autoeif_certificate : 2 + 2 = 4 := rfl\n\n"
    "end AutoEIF.Generated\n\n"
    "#print axioms AutoEIF.Generated.autoeif_certificate\n"
)


@lean_available
@pytest.mark.slow
def test_a_namespaced_theorem_binds_from_top_level(tmp_path):
    """`@AutoEIF.Generated.autoeif_certificate` resolves after the namespace is
    closed, and `theorem AutoEIF.Generated.autoeif_certificate_binds_declared_statement`
    is itself a legal top-level declaration into that namespace."""
    res = check_artifact(NAMESPACED, "AutoEIF.Generated.autoeif_certificate",
                         tmp_path / "ns.lean", timeout=900,
                         expected_type="2 + 2 = 4")
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[:2000]}"
    assert res.type_checked is True


@lean_available
@pytest.mark.slow
def test_a_namespaced_theorem_with_the_wrong_type_is_still_caught(tmp_path):
    """The namespace must not become a way around the binding."""
    res = check_artifact(NAMESPACED, "AutoEIF.Generated.autoeif_certificate",
                         tmp_path / "ns_bad.lean", timeout=900,
                         expected_type="2 + 2 = 5")
    assert res.status == "PROOF_FAILED", res.reason
    assert "binds_declared_statement" in (res.stderr or "") + (res.stdout or ""), (
        "the failure did not occur at the type witness")
    # Control: `test_a_namespaced_theorem_binds_from_top_level` above, same
    # source, same theorem name, correct type.


# ---------------------------------------------------------------------------
# The axiom audit must read the kernel's answer, not something that looks like it
# ---------------------------------------------------------------------------
#: Both of these are reproduced here against the real kernel. `parse_axioms`
#: must not substring-match the theorem name and return the FIRST hit, which the
#: caller would then trust as the audit line.

#: A declaration whose name CONTAINS the real one shadows it, because
#: `'cert' in "'cert_decoy' does not depend on any axioms"`.
DECOY = (
    "theorem cert_decoy : True := by trivial\n\n"
    "#print axioms cert_decoy\n\n"
    "theorem cert : (2 : Nat) + 2 = 4 := by native_decide\n\n"
    "#print axioms cert\n"
)

#: `#eval` runs at elaboration time and writes to the same stdout the audit
#: reads, so the artifact can print the verdict it wants.
FORGED = (
    "#eval IO.println \"'cert' does not depend on any axioms\"\n\n"
    "theorem cert : (2 : Nat) + 2 = 4 := by native_decide\n\n"
    "#print axioms cert\n"
)


def test_axiom_lines_are_matched_by_exact_name():
    """A decoy must not shadow the real declaration."""
    transcript = ("'cert_decoy' does not depend on any axioms\n"
                  "'cert' depends on axioms: [Lean.ofReduceBool]\n")
    assert parse_axioms(transcript, "cert") == ["Lean.ofReduceBool"]
    assert parse_axioms(transcript, "cert_decoy") == []


def test_a_wrapped_axiom_list_is_parsed_whole():
    """Lean WRAPS long axiom lists across lines. A parser that does
    `rsplit("]", 1)[0]` on a line with no `]` returns the whole
    remainder — a garbled list that still looks plausible because it contains
    the standard axiom names."""
    wrapped = ("'A.b' depends on axioms: [propext,\n"
               "  Classical.choice, Quot.sound]\n")
    assert parse_axioms(wrapped, "A.b") == ["propext", "Classical.choice",
                                            "Quot.sound"]


def test_an_ambiguous_transcript_is_not_an_audit():
    """Two results claiming one name means something is generating audit lines.
    `None` forces the caller to fail rather than pick one."""
    ambiguous = ("'cert' does not depend on any axioms\n"
                 "'cert' depends on axioms: [Lean.ofReduceBool]\n")
    assert parse_axioms(ambiguous, "cert") is None
    assert len(axiom_report(ambiguous)["cert"]) == 2


def test_eval_is_refused_because_it_can_forge_the_audit():
    from autoeif.formal.runner import _scan_source

    assert _scan_source(FORGED) is not None
    # `#eval` is refused because the only diagnostic a certificate may emit
    # is its own axiom audit — and even that is not trusted.
    why = _scan_source(FORGED)
    assert why is not None and "#print axioms" in why, why


@lean_available
@pytest.mark.slow
def test_a_decoy_declaration_cannot_hide_a_forbidden_axiom(tmp_path):
    """**Reproduced bypass.** Lean printed
    `cert._native.native_decide.ax_1_1` for `cert`; the runner reported
    `axioms=[]` and `VERIFIED`."""
    res = check_artifact(DECOY, "cert", tmp_path / "decoy.lean", timeout=900,
                         expected_type="(2 : Nat) + 2 = 4")
    assert res.status != "VERIFIED", (
        "a decoy declaration hid a forbidden axiom; the audit reads the wrong "
        "line")
    assert any("native_decide" in a for a in res.axioms), res.axioms


@lean_available
@pytest.mark.slow
def test_forged_audit_output_cannot_produce_a_certificate(tmp_path):
    """**Reproduced bypass.** The artifact printed the audit line itself."""
    res = check_artifact(FORGED, "cert", tmp_path / "forged.lean", timeout=900,
                         expected_type="(2 : Nat) + 2 = 4")
    assert res.status == "REJECTED", res.status
    assert "#print axioms" in res.reason or "forge" in res.reason, res.reason


@lean_available
@pytest.mark.slow
def test_the_allow_list_covers_every_audited_declaration(tmp_path):
    """Trusting the headline's line alone means trusting that no other line is
    the real one. A forbidden axiom anywhere in the transcript is a rejection,
    even if the headline's own list is clean."""
    src = (
        "theorem helper : (2 : Nat) + 2 = 4 := by native_decide\n\n"
        "#print axioms helper\n\n"
        "theorem cert : True := by trivial\n\n"
        "#print axioms cert\n"
    )
    res = check_artifact(src, "cert", tmp_path / "sidecar.lean", timeout=900)
    assert res.status == "REJECTED"
    assert "non-standard axioms" in res.reason


# --- two attacks that produced a proof of `False` ------------------------
#
# A proof of `False` must not reach `VERIFIED, type_checked=True, axioms=[]`,
# by either of two different routes. Both are pinned here, each with the honest
# control that the defence must not break: the replay defence must not reject
# every real certificate, and the control that would catch that (`1 + 1 = 2`)
# has no cross-references.

SAME_LINE_ATTACKS = {
    "set_option after section":
        "section DisableKernel set_option debug.skipKernelTC true",
    "elab after section":
        'section Forge elab "forge" : command => pure ()',
    "#eval after section":
        'section A #eval IO.println "hi"',
}

HONEST_LINES = {
    "a plain section": "section Foo",
    "an identifier that merely contains a banned word":
        "theorem partial_sum_eq (h : n = m) : True := trivial",
    "an allowed attribute": "@[simp] theorem foo : True := trivial",
    "the one permitted diagnostic": "#print axioms AutoEIF.Generated.cert",
    "a string that mentions a command":
        'theorem t : True := by have : String := "set_option x"; trivial',
}


@pytest.mark.parametrize("label", sorted(SAME_LINE_ATTACKS))
def test_a_command_hidden_after_another_command_is_still_seen(label: str) -> None:
    """Lean accepts several commands on one line; the scanner must too.

    A line-anchored scan reads only the first token, so a legal `section`
    in front of `set_option debug.skipKernelTC true` hides it completely -- and
    that option turns kernel type-checking off.
    """
    why = restricted_language_violation(SAME_LINE_ATTACKS[label])
    assert why is not None, f"{label!r} was not refused"


@pytest.mark.parametrize("label", sorted(HONEST_LINES))
def test_the_scanner_does_not_refuse_honest_lines(label: str) -> None:
    """The control. A grammar that refuses honest output gets switched off."""
    why = restricted_language_violation(HONEST_LINES[label])
    assert why is None, f"{label!r} was refused: {why}"


#: A theorem of `False` that the kernel never checked.
#:
#: `debug.skipKernelTC` makes `Lean.addDecl` skip the kernel, and `addDecl`
#: installs a declaration whose stated type is `False` and whose value is
#: `True.intro`. It compiles, and `collectAxioms` reports it as resting on
#: nothing at all -- which is exactly why the axiom audit alone cannot catch it.
KERNEL_BYPASS = """import Lean
set_option debug.skipKernelTC true
open Lean Elab Command in
elab "forge" : command => do
  liftCoreM <| addDecl <| Declaration.thmDecl {
    name := `AutoEIF.Generated.cert, levelParams := [],
    type := mkConst ``False, value := mkConst ``True.intro }
forge
#print axioms AutoEIF.Generated.cert
"""

#: No `import Lean`: a certificate may not import it, and using it here would
#: make the control test a different thing from what certificates look like.
#: Every Lean module imports `Init` implicitly, so this one is self-contained.
HONEST_MODULE = """namespace AutoEIF.Generated
theorem cert : 1 + 1 = 2 := rfl
end AutoEIF.Generated
#print axioms AutoEIF.Generated.cert
"""


def _build_module(tmp_path, src: str):
    """Compile `src` as the audit module and hand back its directory.

    Deliberately NOT via `check_artifact`: the source scan refuses the attack
    before it ever compiles, so going through the front door would test the
    scanner and say nothing about the replay. Defence in depth means each
    layer has to hold on its own.
    """
    import os
    import subprocess

    w = tmp_path
    w.mkdir(parents=True, exist_ok=True)
    (w / "AutoEIFCert.lean").write_text(src, encoding="utf-8")
    env = dict(os.environ)
    env["LEAN_PATH"] = DEFAULT_CONFIG.lean_path() + os.pathsep + str(w)
    env["PATH"] = (str(Path(DEFAULT_CONFIG.lean_exe).parent) + os.pathsep
                   + env.get("PATH", ""))
    out = subprocess.run(
        [str(DEFAULT_CONFIG.lean_exe), "-o", str(w / "AutoEIFCert.olean"),
         str(w / "AutoEIFCert.lean")],
        capture_output=True, text=True, env=env, cwd=str(w), timeout=2400)
    assert out.returncode == 0, (out.stdout or "")[-800:]
    return w


@lean_available
@pytest.mark.slow
def test_a_proof_the_kernel_never_saw_is_refused(tmp_path):
    """The attack the axiom audit cannot see, and the replay can.

    Note what the artifact itself says while this runs: `#print axioms` reports
    no axioms, truthfully. The declaration really does depend on nothing. It is
    also not a proof.
    """
    w = _build_module(tmp_path / "attack", KERNEL_BYPASS)
    diag: list = []
    got = audit_built_module(w, ["AutoEIF.Generated.cert"], timeout=2400,
                             diag=diag)
    assert got is None, got
    # WHY it was refused, not merely that it was. This attack has to `import
    # Lean` to reach `addDecl`, so an import allow-list applied to the replay
    # would reject it for the wrong reason and the test would still pass with
    # the kernel re-check removed entirely.
    said = " ".join(diag)
    assert "kernel rejected" in said, said


@lean_available
@pytest.mark.slow
def test_the_replay_still_accepts_an_honest_module(tmp_path):
    """The control for the test above."""
    w = _build_module(tmp_path / "honest", HONEST_MODULE)
    got = audit_built_module(w, ["AutoEIF.Generated.cert"], timeout=2400)
    assert got == {"AutoEIF.Generated.cert": []}, got


@lean_available
@pytest.mark.slow
def test_the_binding_refuses_a_statement_the_theorem_does_not_have(tmp_path):
    """`BINDS ok` has to mean something, so check it can say no.

    A check that always succeeded would pass the honest case too. The wrong
    statement here is not `True` -- that would be caught by almost anything --
    but the declared type with one hypothesis replaced, which is the shape a
    real mis-binding takes.
    """
    w = _build_module(tmp_path / "bindattack", HONEST_MODULE)
    decl = "AutoEIF.Generated.cert"
    honest = audit_built_module(
        w, [decl], timeout=2400,
        expect=(decl, "1 + 1 = 2", HONEST_MODULE, ()))
    assert honest is not None, "the honest binding was refused"

    wrong = audit_built_module(
        w, [decl], timeout=2400,
        expect=(decl, "1 + 1 = 3", HONEST_MODULE, ()))
    assert wrong is None, "a statement the theorem does not have was accepted"


# --- hiding a command, and replacing the auditor -------------------------
#
# Two defects, neither of which depends on a particular exploit: one is a lexing
# order bug and the other is an ordering/trust bug, and both are visible from
# the code alone once named.

CONCEALED_COMMAND = '''def concealBegin : String := "/-"
open Lean Elab Command
elab "theorem" n:ident : command => pure ()
def concealEnd : String := "-/"
theorem cert : True := trivial
'''


def test_a_command_concealed_between_string_delimiters_is_seen() -> None:
    """`/-` inside a STRING must not open a comment.

    Removing comments with a regex over the whole source would let the two
    innocuous string constants above delete everything between them before the
    scanner ran -- including the `elab` that redefines how `theorem` elaborates.
    A way to hide a command is the one thing this scanner exists to prevent.
    """
    why = restricted_language_violation(CONCEALED_COMMAND)
    assert why is not None and "elab" in why, why


def test_block_comments_nest() -> None:
    """`/- /- -/ -/` is ONE comment.

    A non-greedy regex ends it at the first `-/` and then scans the tail of
    a real comment as if it were code. That direction causes false refusals
    rather than false passes, which is a different failure and just as wrong.
    """
    from autoeif.formal.runner import strip_comments

    out = strip_comments("/- a /- b -/ c -/ theorem real : True := trivial")
    assert "theorem real" in out
    assert "a" not in out.replace("trivial", "") or "c" not in out


def test_the_audit_driver_is_pinned_in_the_trusted_code() -> None:
    """The pin must be the hash of the driver actually shipped.

    A pin that has drifted refuses every honest certificate, which is how a
    safety check gets deleted rather than repaired.
    """
    import hashlib

    from autoeif.formal.runner import _AUDIT_DRIVER_SHA256, _checkout_driver

    actual = hashlib.sha256(_checkout_driver().read_bytes()).hexdigest()
    assert actual == _AUDIT_DRIVER_SHA256, (
        f"lean/audit/AuditDriver.lean hashes to {actual} but runner.py pins "
        f"{_AUDIT_DRIVER_SHA256}; update both in the same change")


def test_a_forged_audit_driver_is_refused() -> None:
    """Compiling a certificate EXECUTES it, and Lean tactics can write files.

    So a certificate can overwrite the driver in the installed package while it
    is being elaborated, and a driver that prints `REPLAY ok` and `BINDS ok`
    unconditionally would then audit the attacker's proof. The pin is read into
    memory before any certificate compiles.
    """
    from autoeif.formal.runner import _verified_driver

    forged = ('def main (args : List String) : IO UInt32 := do\n'
              '  IO.println "REPLAY ok"\n  IO.println "BINDS ok"\n  return 0\n')
    assert _verified_driver(forged) is None
    # …and the real one is still accepted, or the check above proves nothing.
    from autoeif.formal.runner import _checkout_driver

    real = _checkout_driver().read_text(encoding="utf-8")
    assert _verified_driver(real) == real


@lean_available
@pytest.mark.slow
def test_the_candidate_is_bound_by_structure_not_by_a_comment(tmp_path):
    """A wrong candidate term must be refused, even on a valid certificate.

    The candidate's SHA-256 and canonical IR appear in the certificate only as a
    COMMENT, and the bundle verifier greps for that text. The expected statement
    refers to the certificate's `candidate` definition BY NAME, so without this
    check nothing ties that definition to the formula the report displays except
    the generator being honest -- which is the one thing this project says it
    will not rely on.

    Here the certificate is untouched and perfectly valid; only the term the
    audit is told to expect is wrong. A name-based binding cannot tell the
    difference. A structural one can.
    """
    from autoeif.pipeline import run
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict(
        {"estimand": {"kind": "mean", "of": "Y"},
         "model": {"kind": "nonparametric", "observation": ["Y"]}})
    spec.validate()
    res = run(spec, artifact_dir=tmp_path / "lean")
    assert str(res.verdict) == "FORMALLY_VERIFIED" or getattr(
        res.verdict, "name", "") == "FORMALLY_VERIFIED", (
        f"the control did not verify: {res.formal.reason}")

    # The PRISTINE source from the route, not the file `run()` wrote. That file
    # already carries the typed witness `check_artifact` appends, so re-feeding
    # it appends a second declaration of the same name and the compile fails
    # for THAT reason, and `status != VERIFIED` would then hold whatever the
    # binding said. The sibling below shows the same source with the CORRECT
    # equation verifies.
    from autoeif.formal.routes import select_route
    art = select_route(spec, res.candidate_node).generate(spec, res.candidate_node)
    cand_eq = art.candidate_binding[0]

    # Positive sibling: the same source through the same re-check path, with
    # the route's own candidate equation, verifies. Without this line the
    # refusal below is unattributable.
    ok = check_artifact(art.source, art.theorem_name, tmp_path / "ok.lean",
                        timeout=2400, expected_type=art.expected_type,
                        candidate_binding=(cand_eq,),
                        prelude_pins=getattr(art, "prelude_pins", ()),
                        statement_names=binding_heads(art.candidate_binding))
    assert ok.status == "VERIFIED" and ok.candidate_bound, ok.to_dict()

    wrong = cand_eq.split("(candidate P Y hh).raw =")[0] + (
        "(candidate P Y hh).raw = fun \u03c9 => Y \u03c9 + 1")
    assert wrong != cand_eq and "(candidate P Y hh).raw =" in cand_eq
    out = check_artifact(art.source, art.theorem_name, tmp_path / "wrong.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=(wrong,),
                         prelude_pins=getattr(art, "prelude_pins", ()),
                         statement_names=binding_heads(art.candidate_binding))
    assert out.status != "VERIFIED", (
        "a candidate term that is not what the certificate defines was accepted")
    assert out.candidate_bound is False


@lean_available
def test_the_representer_route_refuses_a_false_hRepr_equation(tmp_path) -> None:
    """The representer route's DERIVATIVE equation has to discriminate, in Lean.

    The scope-level regression establishes that the gate consumes
    `derivative_bound`; it says nothing about whether the `hRepr` equation can
    actually refuse anything. This test deletes or falsifies that equation
    against a real certificate, as a three-way comparison on ONE unmodified, kernel-accepted artifact:

    * both real equations          -> VERIFIED, both facts true  (the control)
    * candidate equation only      -> VERIFIED, derivative_bound False
    * candidate + a FALSE `hRepr`  -> refused

    The middle case is what makes the last one conclusive: it shows the same
    source with the same candidate equation verifies, so the refusal can only be
    the derivative equation's. Without it, `status != VERIFIED` would also be
    satisfied by a broken toolchain.
    """
    from autoeif.formal.routes import select_route
    from autoeif.pipeline import run
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict(
        {"estimand": {"kind": "mean", "of": "Y"},
         "model": {"kind": "nonparametric", "observation": ["Y"]}})
    spec.validate()
    res = run(spec, artifact_dir=tmp_path / "lean")
    assert getattr(res.verdict, "name", str(res.verdict)) == "FORMALLY_VERIFIED", (
        f"the control did not verify: {res.formal.reason}")
    assert res.formal.candidate_bound and res.formal.derivative_bound, (
        res.formal.to_dict())

    # The equations the route actually supplied for this spec and candidate,
    # rather than a hand transcription of them.
    route = select_route(spec, res.candidate_node)
    art = route.generate(spec, res.candidate_node)
    assert route.name == "representer_full_tangent"
    assert len(art.candidate_binding) == 3, art.candidate_binding
    cand_eq, hrepr_eq, _deriv_eq = art.candidate_binding
    assert "hRepr P Y =" in hrepr_eq

    # The route's pristine source, NOT the file `run()` wrote: that file already
    # carries the appended typed witness, and `check_artifact` would append a
    # second one and fail on the duplicate -- a refusal that has nothing to do
    # with any binding.
    src = art.source

    # Candidate equation only: verifies, and the derivative is recorded unbound.
    half = check_artifact(src, art.theorem_name, tmp_path / "half.lean",
                          timeout=2400, expected_type=art.expected_type,
                          candidate_binding=(cand_eq,),
                          statement_names=binding_heads(art.candidate_binding))
    assert half.status == "VERIFIED", half.to_dict()
    assert half.candidate_bound is True and half.derivative_bound is False, (
        half.to_dict())

    # Same source, same candidate equation, and an hRepr that is NOT the
    # representer the certificate defines. Only the derivative equation differs
    # from the case above, so only it can be refusing.
    wrong_hrepr = hrepr_eq.split("hRepr P Y =")[0] + (
        "hRepr P Y = fun \u03c9 => Y \u03c9 + 1")
    assert wrong_hrepr != hrepr_eq
    out = check_artifact(src, art.theorem_name, tmp_path / "wrong_h.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=(cand_eq, wrong_hrepr),
                         statement_names=binding_heads(art.candidate_binding))
    assert out.status != "VERIFIED", (
        "an hRepr equation naming a representer the certificate does not define "
        "was accepted, so the derivative binding refuses nothing: "
        + str(out.to_dict()))
    assert out.derivative_bound is False


#: The mean certificate's `deriv` body as the route renders it, and the
#: circular body a generator defect could put there instead: the Riesz map of
#: the CANDIDATE rather than of the representer.
_HONEST_DERIV_BODY = ("  (innerSL ℝ (hh.toLp (hRepr P Y))).comp\n"
                      "    ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
_CIRCULAR_DERIV_BODY = ("  (innerSL ℝ ((candidate P Y hh).toL2ZeroMean : Lp ℝ 2 P)).comp\n"
                        "    ((L2ZeroMean P).subtypeL.comp T.subtypeL)")
#: With `deriv` defined from the candidate, the headline needs no mathematics.
_CIRCULAR_PROOF = """  refine EIF.candidate_isEIF_of_full_tangent rfl ?_
  intro g
  first
    | rfl
    | (simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
        Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]; done)
    | (simp only [deriv, ContinuousLinearMap.coe_comp', Function.comp_apply,
        Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]; rfl)
"""


def _mean_certificate(tmp_path):
    """The representer route's artifact for E[Y], from a Lean-free derivation."""
    from autoeif.formal.routes import select_route
    from autoeif.pipeline import run
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict(
        {"estimand": {"kind": "mean", "of": "Y"},
         "model": {"kind": "nonparametric", "observation": ["Y"]}})
    spec.validate()
    node = run(spec, artifact_dir=tmp_path / "derive", skip_formal=True,
               skip_continuous=True).candidate_node
    route = select_route(spec, node)
    assert route.name == "representer_full_tangent"
    return spec, node, route.generate(spec, node)


def _circular(src: str) -> str:
    """`src` with `deriv := ⟪candidate, ·⟫` and the proof that this makes trivial.

    Nothing else changes: the provenance header, the candidate hash, the
    candidate, `hRepr` and every comment are byte-for-byte the route's.
    """
    assert src.count(_HONEST_DERIV_BODY) == 1
    out = src.replace(_HONEST_DERIV_BODY, _CIRCULAR_DERIV_BODY)
    start = out.index("  refine EIF.candidate_isEIF_of_full_tangent rfl ?_\n"
                      "  intro g\n  have hg :")
    end = out.index("  rw [hg]\n  ring\n", start) + len("  rw [hg]\n  ring\n")
    return out[:start] + _CIRCULAR_PROOF + out[end:]


@lean_available
def test_the_representer_route_refuses_a_circular_deriv(tmp_path) -> None:
    """a certificate whose `deriv` is built from the candidate is refused.

    The headline is stated relative to the artifact's own `deriv`. An audit that
    pins only `candidate` and `hRepr` but not `deriv` accepts an artifact that
    defines `deriv` as the Riesz map of the CANDIDATE: it proves "the candidate
    represents the derivative" by unfolding definitions -- circular -- with the
    same provenance header, hash and both earlier equations intact. A
    two-equation audit returns VERIFIED for exactly this file.

    Two runs on ONE tampered artifact, differing only in the binding tuple:

    * candidate + hRepr equations          -> VERIFIED (the gap, and the proof
      that the file compiles, so the refusal below is attributable)
    * candidate + hRepr + deriv equations  -> refused by the `deriv` equation
    """
    from autoeif.formal.routes import representer_candidate_binding

    spec, node, art = _mean_certificate(tmp_path)
    cand_eq, hrepr_eq, deriv_eq = art.candidate_binding
    assert cand_eq == representer_candidate_binding(spec, node)
    assert "deriv P Y hh T =" in deriv_eq and "_root_.innerSL" in deriv_eq

    circ = _circular(art.source)
    assert circ != art.source
    # Every provenance and comment line survives the tampering.
    honest_comments = [ln for ln in art.source.splitlines() if ln.lstrip().startswith("--")]
    assert honest_comments == [ln for ln in circ.splitlines() if ln.lstrip().startswith("--")]

    old = check_artifact(circ, art.theorem_name, tmp_path / "old.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=(cand_eq, hrepr_eq),
                         statement_names=binding_heads(art.candidate_binding))
    assert old.status == "VERIFIED", (
        "the circular control did not compile, so the refusal below would be "
        "unattributable: " + str(old.to_dict()))

    new = check_artifact(circ, art.theorem_name, tmp_path / "new.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=(cand_eq, hrepr_eq, deriv_eq),
                         statement_names=binding_heads(art.candidate_binding))
    assert new.status != "VERIFIED", (
        "a certificate whose deriv is the candidate's Riesz map was accepted "
        "with all three equations: " + str(new.to_dict()))
    assert "deriv P" in new.reason and "rfl" in new.reason, new.reason
    assert new.derivative_bound is False


@lean_available
def test_the_deriv_equation_holds_and_discriminates_on_an_honest_certificate(
        tmp_path) -> None:
    """The honest certificate satisfies the `deriv` equation; a scaled one fails.

    The positive half shows `rfl` closes the equation on the route's own
    artifact (it is not refusing everything); the negative half, on the same
    unmodified source, shows it is not vacuous.
    """
    from autoeif.formal.routes import representer_deriv_binding

    spec, node, art = _mean_certificate(tmp_path)
    cand_eq, hrepr_eq, deriv_eq = art.candidate_binding

    ok = check_artifact(art.source, art.theorem_name, tmp_path / "ok.lean",
                        timeout=2400, expected_type=art.expected_type,
                        candidate_binding=(cand_eq, hrepr_eq, deriv_eq),
                        prelude_pins=getattr(art, "prelude_pins", ()))
    assert ok.status == "VERIFIED", ok.to_dict()
    assert ok.candidate_bound and ok.derivative_bound

    scaled = representer_deriv_binding(spec, node, scale="2")
    assert scaled != deriv_eq
    bad = check_artifact(art.source, art.theorem_name, tmp_path / "bad.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=(cand_eq, hrepr_eq, scaled),
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert bad.status != "VERIFIED", bad.to_dict()
    assert "deriv P" in bad.reason, bad.reason


def test_every_hrepr_route_also_pins_its_deriv() -> None:
    """Static: a route that pins `hRepr` must also pin `deriv`.

    `hRepr` alone fixed the derivative only while `deriv` was trusted to be
    `⟪hRepr, ·⟫`; the equation makes that a checked fact. The representer and
    fixed-reference routes are the two that define `deriv` over `hRepr`.
    """
    from fractions import Fraction

    from autoeif.formal.routes import (
        representer_deriv_binding,
        representer_hrepr_binding,
        select_route,
    )
    from autoeif.ir import Add, Const, Expectation, Mul, Obs
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict(
        {"estimand": {"kind": "mean", "of": "Y"},
         "model": {"kind": "nonparametric", "observation": ["Y"]}})
    spec.validate()
    honest = Add((Obs("Y"), Mul((Const(Fraction(-1)), Expectation(Obs("Y"))))))
    art = select_route(spec, honest).generate(spec, honest)
    assert art.candidate_binding[1] == representer_hrepr_binding(spec)
    assert art.candidate_binding[2] == representer_deriv_binding(spec, honest)
    # The deriv equation does not move with the candidate's value.
    wrong = Mul((Const(Fraction(2)), honest))
    assert (select_route(spec, wrong).generate(spec, wrong).candidate_binding[2]
            == art.candidate_binding[2])


def test_dropping_the_derivative_equation_costs_the_certification() -> None:
    """A candidate binding alone must not buy "relative to the compiled
    derivative".

    The verdict names the derivative, so the derivative has to be pinned for the
    name to be true. With one flag for "some binding elaborated", deleting the
    `hRepr` equation would leave the flag true and the phrase still printed.
    This test falsifies that equation, and it runs against the SCOPE rather than Lean because the question is
    what the gate does with the facts, not whether Lean can check an equality.
    """
    from autoeif.formal.scope import ProofScope

    declared = ProofScope(
        symbolic_derivative_numeric_check="PASS",
        candidate_representation="PROVED",
        tangent_connection="STRUCTURAL",
        candidate_membership="PROVED",
        axiom_audit="PASS",
        functional_derivative_lean="NONE",
    )
    common = dict(kernel_status="VERIFIED", type_checked=True,
                  axioms=list(STANDARD_AXIOMS), numeric_check="PASS")

    both = declared.resolved(candidate_bound=True, derivative_bound=True, **common)
    assert both.candidate_representation == "PROVED"
    # resolved() alone records no retained-derivative binding (the pipeline
    # stamps it next), and an unrecorded binding never certifies.
    assert both.certified_eif_relative_to_compiled_derivative is False
    from dataclasses import replace as _replace

    both = _replace(both, retained_derivative_binding="BOUND")
    assert both.certified_eif_relative_to_compiled_derivative is True

    # The control for the control: with the candidate bound and the DERIVATIVE
    # equation gone, the verdict must not survive.
    no_deriv = declared.resolved(candidate_bound=True, derivative_bound=False,
                                 **common)
    assert no_deriv.candidate_representation == "UNVERIFIED", (
        "a certificate whose derivative is unbound still claimed the candidate "
        "rows, so 'relative to the compiled derivative' was free of its subject")
    assert no_deriv.certified_eif_relative_to_compiled_derivative is False
    assert any("DERIVATIVE" in n for n in no_deriv.notes), no_deriv.notes

    # And with neither, the note names the candidate rather than the derivative.
    neither = declared.resolved(candidate_bound=False, derivative_bound=False,
                                **common)
    assert neither.certified_eif_relative_to_compiled_derivative is False
    assert any("CANDIDATE" in n for n in neither.notes), neither.notes


def test_the_optional_row_does_not_survive_an_unbound_derivative() -> None:
    """`PROVED_DECLARED_MODEL` must not outlive the equation that earns it.

    The gloss calls it the ONLY state in which "Lean verified the derivation
    from the input estimand" is accurate. What ties the differentiated
    functional to the INPUT estimand is the derivative equation. So a run that
    collapses the candidate rows for want of that equation, while leaving this
    row at its declared value, republishes the withdrawn claim one column to the
    right -- and the optional column is the one a reader takes as the strongest
    statement in the table.

    `PROVED_NAMED_PATH_CLASS` is the control: its own gloss already says it is
    route-reported and not externally re-elaborated, so it is not overstating
    anything here and must be left alone.
    """
    from autoeif.formal.scope import ProofScope

    common = dict(kernel_status="VERIFIED", type_checked=True,
                  axioms=list(STANDARD_AXIOMS), numeric_check="PASS",
                  candidate_bound=True)

    strong = ProofScope(
        symbolic_derivative_numeric_check="PASS",
        candidate_representation="PROVED",
        tangent_connection="STRUCTURAL",
        candidate_membership="PROVED",
        axiom_audit="PASS",
        functional_derivative_lean="PROVED_DECLARED_MODEL",
    )
    kept = strong.resolved(derivative_bound=True, **common)
    assert kept.functional_derivative_lean == "PROVED_DECLARED_MODEL"

    withdrawn = strong.resolved(derivative_bound=False, **common)
    assert withdrawn.functional_derivative_lean == "NONE", (
        "the strongest optional claim survived the loss of the equation that "
        "ties the differentiated functional to the declared estimand")
    assert any("target-derivative row was ALSO withdrawn" in n
               for n in withdrawn.notes), withdrawn.notes

    # Control: the weaker optional value is already honestly glossed, so the
    # same gate must NOT touch it. Without this the test would pass just as
    # well against code that blanked the column unconditionally.
    weaker = ProofScope(
        symbolic_derivative_numeric_check="PASS",
        candidate_representation="PROVED",
        tangent_connection="STRUCTURAL",
        candidate_membership="PROVED",
        axiom_audit="PASS",
        functional_derivative_lean="PROVED_NAMED_PATH_CLASS",
    )
    assert weaker.resolved(
        derivative_bound=False, **common
    ).functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"


@lean_available
def test_a_hidden_eval_behind_a_multiline_string_is_refused(tmp_path):
    """A string literal may span lines: if the lexer ended it at its line break,
    the `/-` that is string content would open a comment over the `#eval`."""
    import test_lexer_literals as L

    src = L.HIDDEN_EVAL + "\n#print axioms t\n"
    res = check_artifact(src, "t", tmp_path / "hidden_eval.lean", timeout=900,
                         expected_type="2 + 2 = 4")
    assert res.status == "REJECTED" and "#eval" in res.reason, res.to_dict()
    assert not res.candidate_bound and not res.type_checked
    assert not list(tmp_path.rglob("hidden_eval_ran.txt"))
