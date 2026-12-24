"""Positive-first mutation controls for F01's trajectory SOURCE certificate.

Mutate the engine's own artifact for the real original one-stage input. Wrong
declared types test the external statement witness; false binding equations test
the audit driver's ``intros; rfl``; source-body changes test the source bridge.
Separate retained-derivative controls keep the candidate and source fixed and
regenerate the expected contract from the perturbed derivative.

No negative counts unless the unmutated certificate verified in this session.
Malformed terms, unresolved names and syntax errors never count as mathematical
controls. Only the exact missing appended-witness diagnostic is a removable
cascade, even when the runner flattens several diagnostics into one line.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

# These are errors in the mutant TERM, not refusals of a wrong proposition.
# Keep the metavariable/application guards: bare "type mismatch" is too broad.
_NOT_A_CONTROL = (
    "unknown identifier",
    "unknown constant",
    "unexpected token",
    "expected term",
    "could not synthesize",
    "failed to synthesize",
    "function expected at",
    "application type mismatch",
    "?m.",
)

_CASCADE_WITNESS = (
    "AutoEIF.Generated.autoeif_source_certificate_binds_declared_statement"
)
# A failed appended witness is followed by
#   Unknown constant `AutoEIF.Generated.…_binds_declared_statement`
# Remove only that diagnostic fragment, with its paired backticks.
# Other delimiters and unquoted names are not treated as a cascade.
# Neither another missing name nor any other error sharing its line is a
# consequence that may be discarded.
_CASCADE_DIAGNOSTIC = re.compile(
    r"(?i:\bunknown (?:constant|identifier))\s+`"
    + re.escape(_CASCADE_WITNESS)
    + r"`"
)

# Statement/binding refusals reported by Lean. Do not add speculative
# algebra-tactic markers; the derivative controls below attribute the actual
# compiler error by its source location inside the retained-derivative theorem.
_REAL_REFUSALS = ("type mismatch", "`rfl` failed", "rfl failed")
_LEAN_ERROR = re.compile(
    r"\.lean:(\d+):\d+:\s*error(?:\([^)]*\))?:([^\n]*)", re.IGNORECASE)
# Actual candidate_plus_one transcript. This marker is accepted
# only at the candidate equality gate, not as a generic failed Lean proof.
_CANDIDATE_REFUSAL = "ring failed, ring expressions not equal"


def _strip_cascade(transcript: str) -> str:
    """Remove only the exact missing appended-witness diagnostic fragment."""
    return _CASCADE_DIAGNOSTIC.sub("", transcript)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _transcript(res, tag: str) -> str:
    transcript = "\n".join(
        getattr(res, field, "") or "" for field in ("stdout", "stderr", "reason")
    )
    dump = os.environ.get("AUTOEIF_MUTANT_TRANSCRIPTS")
    if dump:
        Path(dump).mkdir(parents=True, exist_ok=True)
        (Path(dump) / f"{tag}.txt").write_text(
            f"status={res.status}\n\n{transcript}", encoding="utf-8")
    return transcript


def _assert_no_malformed_diagnostics(transcript: str, name: str) -> str:
    low = _strip_cascade(transcript).lower()
    for bad in _NOT_A_CONTROL:
        assert bad not in low, (
            f"{name} was rejected for {bad!r}, a malformed term/name/syntax "
            f"failure, so it is not a mathematical control.\n{transcript}"
        )
    return low


def _assert_real_refusal(transcript: str, name: str) -> None:
    low = _assert_no_malformed_diagnostics(transcript, name)
    assert any(marker in low for marker in _REAL_REFUSALS), (
        f"{name} needs a measured proposition/binding refusal; "
        f"do not guess a new diagnostic marker.\n{transcript}"
    )


def _assert_error_in_declaration(
        source: str, transcript: str, declaration: str, end_marker: str) -> str:
    """Return the first error message, requiring its location in this theorem.

    No diagnostic is discarded except the exact appended-witness cascade.
    Malformed errors elsewhere in the transcript still invalidate a control.
    """
    _assert_no_malformed_diagnostics(transcript, declaration)
    start = source.index(declaration)
    end = source.index(end_marker, start)
    first_line = source.count("\n", 0, start) + 1
    last_line = source.count("\n", 0, end) + 1
    errors = list(_LEAN_ERROR.finditer(transcript))
    assert errors, (
        "no compiler error location was captured; inspect the actual kernel "
        f"diagnostic before changing this contract.\n{transcript}"
    )
    line = int(errors[0].group(1))
    assert first_line <= line < last_line, (
        f"rejection did not originate in {declaration}: "
        f"first error line {line}, expected [{first_line}, {last_line}).\n"
        f"{transcript}"
    )
    return errors[0].group(2).strip().lower()


def _assert_statement_witness_refusal(
        source: str, theorem: str, expected_type: str, transcript: str) -> None:
    """The target must elaborate before the actual external witness fails.

    Reconstruct only the runner's appended witness for location attribution.
    Requiring its exact proof-term line, and its FIRST primary Type mismatch,
    excludes target elaboration failures followed by a cascade.
    """
    from autoeif.formal.runner import type_witness

    witness = theorem + "_binds_declared_statement"
    compiled_source = source + type_witness(theorem, expected_type)
    declaration = f"theorem {witness} :"
    primary = _assert_error_in_declaration(
        compiled_source, transcript, declaration, f"#print axioms {witness}")
    first = _LEAN_ERROR.search(transcript)
    start = compiled_source.index(declaration)
    proof = compiled_source.index(f"\n  @{theorem}\n", start) + 1
    proof_line = compiled_source.count("\n", 0, proof) + 1
    assert first is not None and int(first.group(1)) == proof_line, (
        "the statement must elaborate before its witness proof fails; "
        f"expected first error at proof line {proof_line}.\n{transcript}"
    )
    assert primary == "type mismatch", (
        "the first witness error must be the actual theorem/declared-type "
        f"mismatch, not a later diagnostic.\n{transcript}"
    )


def _assert_error_in_retained_derivative(source: str, transcript: str) -> None:
    # No guessed algebra marker: the first actual error must be in THIS
    # obligation, with all malformed-diagnostic guards still enforced.
    _assert_error_in_declaration(
        source, transcript, "theorem retained_derivative_ae_eq ",
        "#print axioms retained_derivative_ae_eq")


def _artifact():
    """The engine's own artifact for the real F01 original input."""
    from autoeif.formal.trajectory_source_codegen import generate_trajectory_artifact
    from autoeif.lift import lift_dsl_estimand, run_lifted
    from autoeif.mdp import mdp_dr_ope_model

    lift = lift_dsl_estimand(mdp_dr_ope_model(horizon=1).estimand)
    spec = lift.spec()
    with tempfile.TemporaryDirectory() as tmp:
        result = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    candidate = result.candidate_node
    derivative = result.derivative_node
    assert derivative is not None, (
        "the compiled derivative must be retained separately; "
        "the candidate is not a fallback representer")
    assert candidate is not derivative, (
        "the candidate and compiled derivative must be separate objects")
    return spec, candidate, derivative, generate_trajectory_artifact(
        spec, candidate, derivative)


def _check(source, theorem, expected_type, bindings, statement_names, root, tag):
    from autoeif.formal import bounded_path_codegen
    from autoeif.formal.prelude_pin import inline_prelude, pin_source, recording
    from autoeif.formal.runner import check_artifact
    from autoeif.formal.trajectory_source_codegen import SOURCE_CLAUSE_PROOF_FILES

    # A mutated body gets pins rebuilt from its OWN bytes.
    with recording() as rec:
        for name in SOURCE_CLAUSE_PROOF_FILES:
            inline_prelude(name, "strip_imports_and_axiom_prints")
        # The artifact also inlines the bounded-score path-class bridge its final
        # clause is proved from (generate_trajectory_artifact); without its pin the
        # reference environment lacks `boundedScoreCone` and the declared
        # statement cannot elaborate there.
        bounded_path_codegen.bridge_prelude()
    return check_artifact(
        source, theorem, root / f"{tag}.lean", timeout=3000,
        expected_type=expected_type, candidate_binding=tuple(bindings),
        statement_names=tuple(statement_names), prelude_pins=pin_source(source, rec),
    )


def _preflight_statement(source: str, expected_type: str, root: Path, tag: str) -> None:
    """Compile the mutated proposition as data BEFORE testing its false proof.

    All quantifiers belong to expected_type. No proof, axiom or new assumption
    is supplied for it: expectedProp is a definition whose value has type Prop.
    The unchanged positive artifact supplies the same declarations/imports.
    This uses the existing contained compiler helper, not a new runner, and
    does not replace the hardened certificate check that follows it.
    """
    from test_joined_condexp_integrable_path import _compile, _save

    from autoeif.formal import containment

    stage = root / f"statement_preflight_{tag}"
    stage.mkdir()  # Each statement gets independent, fresh compilation evidence.
    proposition = stage / "ExpectedProp.lean"
    text = (source + "\nnamespace AutoEIF.Generated\n"
            "noncomputable def expectedProp : Prop :=\n"
            + expected_type + "\nend AutoEIF.Generated\n")
    proposition.write_text(text, encoding="utf-8")
    lean_path = DEFAULT_CONFIG.lean_path()
    boundary = containment.probe(
        containment.lean_ro_paths(DEFAULT_CONFIG.lean_exe, lean_path))
    helper = Path(_compile.__code__.co_filename).resolve()
    report = {
        "scope": "STATEMENT_PROPOSITION_ELABORATION_ONLY",
        "complete": False, "proposition_status": "NOT_RUN", "mutation": tag,
        "source_revision": os.environ.get("AUTOEIF_FROZEN_SOURCE_SHA", "UNKNOWN"),
        "positive_artifact_sha256": _digest(source),
        "expected_type_sha256": _digest(expected_type),
        "proposition_source_sha256": _digest(text),
        "compile_helper_sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
        "lean_executable": str(DEFAULT_CONFIG.lean_exe), "lean_path": lean_path,
        "contained": boundary.available, "containment": boundary.mechanism,
        "containment_reason": boundary.reason, "stages": {},
    }
    _save(stage, report)
    try:
        assert boundary.available, boundary.reason
        _compile(stage, proposition, label="proposition", timeout=1200,
                 lean_path=lean_path, boundary=boundary, report=report)
        report.update(complete=True, proposition_status="WELL_TYPED")
        _save(stage, report)
    finally:
        if not report["complete"]:
            report["proposition_status"] = report["stages"].get(
                "proposition", {}).get("status", "PRECHECK_FAILED")
            _save(stage, report)
        # Keep per-statement source, diagnostics and hash receipts even when
        # compilation fails. Exclusive destinations preserve earlier evidence.
        dump = os.environ.get("AUTOEIF_MUTANT_TRANSCRIPTS")
        if dump:
            destination = Path(dump) / f"statement_preflight_{tag}"
            destination.mkdir(parents=True)
            retained = {}
            for name in ("ExpectedProp.lean", "proposition.stdout.txt",
                         "proposition.stderr.txt", "receipt.json"):
                item = stage / name
                if item.is_file():
                    data = item.read_bytes()
                    (destination / name).write_bytes(data)
                    retained[name] = hashlib.sha256(data).hexdigest()
            (destination / "retention.json").write_text(
                json.dumps(retained, indent=2) + "\n", encoding="utf-8")


def _replace_once(text: str, needle: str, replacement: str) -> str:
    assert needle in text, needle
    return text.replace(needle, replacement, 1)


def _double_source_policy(text: str) -> str:
    return _replace_once(
        text, "obs_pi_e (obs_A0 ω) (obs_S0 ω)",
        "((2 : ℝ) * obs_pi_e (obs_A0 ω) (obs_S0 ω))")


def _source_bridge_tactic(source: str) -> str:
    """Use tactic-level reflexivity only in this local copy's source bridge.

    Syntactic := rfl gets an implicit @[defeq] check (Lean/DefEqAttrib.lean).
    On a wrong source that check fails, followed by a term-rfl metavariable
    cascade. apply_rfl directly reports a tactic refusal
    (Lean/Meta/Tactic/Rfl.lean); it does not infer a standalone rfl term.
    The proof-only copy must itself verify before the source mutant counts.
    """
    start = source.index("theorem psiFun_eq_renderedSource ")
    end = source.index("end TrajectorySourceClause", start)
    bridge = _replace_once(source[start:end], ":=\n  rfl", ":= by\n  apply_rfl")
    return source[:start] + bridge + source[end:]


def _double_psiFun_policy(source: str) -> str:
    """Alter only psiFun's integrand, leaving its bridge and hypotheses intact."""
    start = source.index("noncomputable def psiFun ")
    end = source.index("theorem psiFun_eq_renderedSource ", start)
    return source[:start] + _double_source_policy(source[start:end]) + source[end:]


def _replace_last(text: str, needle: str, replacement: str) -> str:
    cut = text.rfind(needle)
    assert cut != -1, needle
    return text[:cut] + replacement + text[cut + len(needle):]


def _drop_line(text: str, needle: str) -> str:
    """Drop a binder line, preserving the comma that terminates the ∀ list."""
    kept: list[str] = []
    assert needle in text, needle
    for line in text.splitlines():
        if needle in line:
            if line.rstrip().endswith(","):
                for i in range(len(kept) - 1, -1, -1):
                    if kept[i].strip():
                        if not kept[i].rstrip().endswith(","):
                            kept[i] = kept[i].rstrip() + ","
                        break
            continue
        kept.append(line)
    return "\n".join(kept)


# Every entry changes a proposition or a well-typed source value; a mutant that
# only breaks a label or the syntax is not a control.
_MUTANTS = {
    "declared_rate_doubled": (
        "statement",
        # Twice the source's rate is a different rate. Multiplying at the END
        # preserves the rate's type and hits its last occurrence only.
        lambda t: _replace_last(t, "gTan) 0", "gTan * 2) 0")),
    "declared_source_at_baseline_not_tilt": (
        "statement",
        # A constant REAL curve has zero derivative, not this score pairing.
        # The explicit binder is essential: removing the only use of t lets
        # the literal endpoint 0 infer a Nat domain.
        lambda t: _replace_once(
            t, "HasDerivAt (fun t => psiFun (AutoEIF.CondExpPath.affinePath P s t)",
            "HasDerivAt (fun (t : ℝ) => psiFun P")),
    "declared_comap_pin_dropped": (
        "statement",
        # Claims the theorem for abstract history sigma-algebras.
        lambda t: _drop_line(t, "(hSsig : sS = MeasurableSpace.comap")),
    "declared_score_centering_dropped": (
        "statement",
        # Without centering the tilt need not be a probability measure.
        lambda t: _drop_line(t, "(hzero :")),
    "declared_after_action_positivity_dropped": (
        "statement",
        # Removes the nonvanishing needed for source-weight identification.
        lambda t: _drop_line(t, "(hposA :")),
    "binding_source_drops_reward": (
        "binding",
        # Weighted constant-one source instead of weighted reward.
        lambda b: _replace_once(b, "((obs_R ω) * ", "(")),
    "binding_source_policy_value_doubled": (
        "binding",
        # Scale the REAL policy value without swapping state/action domains.
        _double_source_policy),
    "binding_source_product_reference_measure_doubled": (
        "binding",
        # A different reference changes the after-action density. The domain
        # remains σ × α; replacing it with ν alone would be ill-typed.
        lambda b: _replace_once(
            b, "(ν.prod μA)", "((2 : ℝ≥0∞) • (ν.prod μA))")),
    "source_psiFun_body_policy_doubled": (
        "source",
        # Double the weight via a real policy scalar INSIDE psiFun. Its bridge
        # still asserts equality with the original renderedSource.
        _double_psiFun_policy),
}


@pytest.fixture(scope="module")
def certificate_kernel():
    """Build the engine's artifact and run the positive check once."""
    spec, candidate, derivative, art = _artifact()
    root = Path(tempfile.mkdtemp(prefix="tsc-"))
    res = _check(art.source, art.theorem_name, art.expected_type,
                 art.candidate_binding, art.statement_names, root, "positive")
    report = {
        "artifact_sha256": _digest(art.source),
        "artifact_bytes": len(art.source),
        "theorem": art.theorem_name,
        "bindings": len(tuple(art.candidate_binding)),
        "complete": True,
        "positive_passed": res.status == "VERIFIED",
        "positive_status": res.status,
        "positive_axioms": list(getattr(res, "axioms", []) or []),
        "positive_contained": bool(getattr(res, "contained", False)),
        "positive_type_checked": bool(getattr(res, "type_checked", False)),
        "positive_candidate_bound": bool(getattr(res, "candidate_bound", False)),
        "positive_derivative_bound": bool(getattr(res, "derivative_bound", False)),
    }
    (root / "receipt.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    _transcript(res, "positive")
    yield root, art, report, spec, candidate, derivative


def _positive_first(report) -> None:
    assert report["complete"] and report["positive_passed"], (
        "a mutant proves nothing unless the unmutated certificate verified "
        "in this same session", report)


@lean_available
def test_the_positive_certificate_verifies_under_the_hardened_runner(certificate_kernel):
    _root, art, report, _spec, _candidate, _derivative = certificate_kernel
    _positive_first(report)
    assert report["positive_type_checked"], report
    assert report["positive_candidate_bound"], report
    assert report["positive_derivative_bound"], report
    assert report["positive_contained"], report
    from autoeif.formal.runner import STANDARD_AXIOMS

    assert set(report["positive_axioms"]) <= set(STANDARD_AXIOMS), report
    assert report["bindings"] == 4, report
    assert art.theorem_name == "AutoEIF.Generated.autoeif_source_certificate"


@lean_available
@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_a_wrong_certificate_is_rejected_by_the_kernel(name, certificate_kernel):
    root, art, positive, _spec, _candidate, _derivative = certificate_kernel
    _positive_first(positive)
    kind, transform = _MUTANTS[name]
    source, expected = art.source, art.expected_type
    bindings = list(art.candidate_binding)
    if kind == "statement":
        expected = transform(expected)
        assert expected != art.expected_type, name
        _preflight_statement(source, expected, root, name)
    elif kind == "binding":
        # All binding mutants own only the fourth, SOURCE binding. Applying a
        # source transform to earlier bindings can hit an unrelated IR term.
        bindings[3] = transform(bindings[3])
        assert bindings[3] != art.candidate_binding[3], name
        assert tuple(bindings[:3]) == tuple(art.candidate_binding[:3])
    else:
        # Positive-first also covers the local proof-tactic instrumentation.
        # The unmodified ENGINE artifact was already checked by the fixture.
        proof_only = _source_bridge_tactic(art.source)
        assert proof_only != art.source
        proof_positive = _check(
            proof_only, art.theorem_name, expected, bindings,
            art.statement_names, root, "source_bridge_tactic_positive")
        proof_transcript = _transcript(proof_positive, "source_bridge_tactic_positive")
        assert proof_positive.status == "VERIFIED", proof_transcript
        assert proof_positive.type_checked, proof_transcript
        assert proof_positive.candidate_bound, proof_transcript
        assert proof_positive.derivative_bound, proof_transcript
        assert proof_positive.contained, proof_transcript
        from autoeif.formal.runner import STANDARD_AXIOMS

        assert set(proof_positive.axioms) <= set(STANDARD_AXIOMS), proof_transcript
        source = transform(proof_only)
        assert source != proof_only, name
    res = _check(source, art.theorem_name, expected, bindings,
                 art.statement_names, root, f"mutant_{name}")
    transcript = _transcript(res, name)
    # Binding equations are checked in the trusted audit AFTER compilation;
    # their measured refusal is REJECTED. False declarations/source proofs
    # instead fail the certificate compilation and report PROOF_FAILED.
    expected_status = "REJECTED" if kind == "binding" else "PROOF_FAILED"
    assert res.status == expected_status, (name, res.status, transcript)
    _assert_real_refusal(transcript, name)
    if kind == "statement":
        _assert_statement_witness_refusal(source, art.theorem_name, expected, transcript)
    if kind == "source":
        first_message = _assert_error_in_declaration(
            source, transcript, "theorem psiFun_eq_renderedSource ",
            "end TrajectorySourceClause")
        assert any(marker in first_message for marker in ("`rfl` failed", "rfl failed")), (
            "the source bridge must report the measured tactic-level "
            f"reflexivity refusal, not an unrelated failure.\n{transcript}"
        )


@lean_available
def test_a_compiler_regression_in_the_CANDIDATE_is_rejected(certificate_kernel):
    """A candidate plus a constant must fail the candidate/centering gate.

    This guards candidate_raw_ae_eq and mean-zero
    transport. It supplies NO derivative-only evidence: the retained derivative
    remains fixed, and separate tests below perturb only that retained node.
    """
    from fractions import Fraction

    from autoeif.formal.trajectory_source_codegen import generate_trajectory_artifact
    from autoeif.ir import Add, Const, serialize

    root, art, positive, spec, candidate, derivative = certificate_kernel
    _positive_first(positive)
    wrong = Add(args=(candidate, Const(Fraction(1, 1))))
    assert serialize(wrong) != serialize(candidate)
    bad = generate_trajectory_artifact(spec, wrong, derivative)
    assert bad.source != art.source
    res = _check(bad.source, bad.theorem_name, bad.expected_type,
                 bad.candidate_binding, bad.statement_names, root, "candidate_plus_one")
    transcript = _transcript(res, "candidate_plus_one")
    assert res.status == "PROOF_FAILED", (res.status, transcript)
    assert not getattr(res, "candidate_bound", False), transcript
    first_message = _assert_error_in_declaration(
        bad.source, transcript, "theorem candidate_raw_ae_eq ",
        "/-- AutoEIF's candidate as a StatLean")
    assert first_message == _CANDIDATE_REFUSAL, (
        "the candidate must fail the actual centering equality with the "
        f"measured ring refusal.\n{transcript}"
    )


@lean_available
@pytest.mark.parametrize("mutation", ("sign_reversed", "reward_dependent_scale"))
def test_a_wrong_retained_DERIVATIVE_is_rejected(mutation, certificate_kernel):
    """Hold candidate/source fixed; reject a nonconstant derivative error.

    Sign reversal and multiplication by 1 + R² change the retained function,
    not merely its centering constant. Rebuild the mutant's OWN expected type:
    a failure against the positive's stale contract would test the witness
    instead of retained_derivative_ae_eq. Equality of generated contracts is
    an isolation assertion, not a scientific oracle; the kernel must refuse
    the retained-derivative theorem itself.
    """
    from fractions import Fraction

    from autoeif.formal.policy_value_codegen import body
    from autoeif.formal.trajectory_source_codegen import (
        generate_trajectory_artifact,
        source_clause_lean,
        source_reward,
        trajectory_source_contract,
    )
    from autoeif.ir import Add, Const, Mul, Obs, Pow, serialize

    root, art, positive, spec, candidate, derivative = certificate_kernel
    _positive_first(positive)
    if mutation == "sign_reversed":
        scale = Const(Fraction(-1, 1))
    else:
        scale = Add(args=(Const(Fraction(1, 1)),
                          Pow(base=Obs(source_reward(spec)), exp=2)))
    wrong = Mul(args=(scale, derivative))
    assert serialize(wrong) != serialize(derivative)
    candidate_before = serialize(candidate)
    bad = generate_trajectory_artifact(spec, candidate, wrong)
    contract = trajectory_source_contract(spec, candidate, wrong)
    assert serialize(candidate) == candidate_before
    assert bad.expected_type == contract.expected_type
    assert bad.expected_type != art.expected_type
    assert tuple(bad.candidate_binding) == tuple(contract.bindings)
    assert tuple(bad.candidate_binding) == tuple(art.candidate_binding)
    assert tuple(bad.statement_names) == tuple(contract.statement_names)
    # Byte-identical accepted candidate body and original source definition.
    for fixed in (body(spec, candidate), source_clause_lean(spec)):
        assert fixed in art.source and fixed in bad.source

    tag = f"retained_derivative_{mutation}"
    res = _check(bad.source, bad.theorem_name, contract.expected_type,
                 contract.bindings, contract.statement_names, root, tag)
    transcript = _transcript(res, tag)
    assert res.status == "PROOF_FAILED", (tag, res.status, transcript)
    _assert_no_malformed_diagnostics(transcript, tag)
    _assert_error_in_retained_derivative(bad.source, transcript)


@pytest.mark.parametrize("flattened", (False, True))
def test_cascade_filter_removes_only_the_missing_witness_fragment(flattened):
    transcript = (
        "/tmp/tsc/_audit/run/AutoEIFCert.lean:4464:2: error: Type mismatch\n"
        "  @autoeif_source_certificate has type A but is expected to have type B\n"
        "/tmp/tsc/_audit/run/AutoEIFCert.lean:4466:14: "
        "error(lean.unknownIdentifier): Unknown constant "
        f"`{_CASCADE_WITNESS}`\n"
        "Lean reported errors; the generated proof does not check"
    )
    if flattened:
        transcript = transcript.replace("\n", " ")
    filtered = _strip_cascade(transcript)
    assert "type mismatch" in filtered.lower()
    assert "has type A but is expected to have type B" in filtered
    assert _CASCADE_WITNESS not in filtered
    assert "unknown constant" not in filtered.lower()
    _assert_real_refusal(transcript, "genuine_statement_refusal")


@pytest.mark.parametrize("flattened", (False, True))
@pytest.mark.parametrize("bad_diagnostic, marker", (
    ("Unknown constant `AutoEIF.Generated.unrelated_missing_name`", "unknown constant"),
    ("Unknown identifier 'unrelated_missing_name'", "unknown identifier"),
    ("Application type mismatch: The argument ω' has type ?m.11", "application type mismatch"),
    ("unexpected token '⊤'; expected term", "unexpected token"),
    ("Function expected at obs_pi_e", "function expected at"),
))
def test_cascade_filter_preserves_unrelated_malformed_errors(
        flattened, bad_diagnostic, marker):
    transcript = (
        "/tmp/run/AutoEIFCert.lean:4464:2: error: Type mismatch\n"
        f"/tmp/run/AutoEIFCert.lean:4465:2: error: {bad_diagnostic}\n"
        "/tmp/run/AutoEIFCert.lean:4466:14: error(lean.unknownIdentifier): "
        f"Unknown constant `{_CASCADE_WITNESS}`"
    )
    if flattened:
        transcript = transcript.replace("\n", " ")
    assert marker in _strip_cascade(transcript).lower()
    with pytest.raises(AssertionError, match="not a mathematical control"):
        _assert_real_refusal(transcript, "malformed_control")


def test_cascade_filter_does_not_match_a_longer_constant_name():
    transcript = f"Unknown constant `{_CASCADE_WITNESS}_different`"
    assert _strip_cascade(transcript) == transcript


def test_cascade_filter_preserves_a_primed_constant_name():
    transcript = f"Unknown constant `{_CASCADE_WITNESS}'`"
    assert _strip_cascade(transcript) == transcript


@pytest.mark.parametrize("opening, closing", (("`", "'"), ("'", "`"), ("`", '"')))
def test_cascade_filter_preserves_mismatched_delimiters(opening, closing):
    transcript = f"Unknown constant {opening}{_CASCADE_WITNESS}{closing}"
    assert _strip_cascade(transcript) == transcript


def test_error_location_accepts_the_actual_candidate_ring_diagnostic():
    source = (
        "theorem unrelated : True := by trivial\n"
        "theorem candidate_raw_ae_eq : True := by\n"
        "  ring\n"
        "/-- AutoEIF's candidate as a StatLean -/\n"
    )
    transcript = (
        "/tmp/run/AutoEIFCert.lean:3:2: error: "
        "ring failed, ring expressions not equal\n"
        "⊢ 1 = 0\n"
    )
    assert _assert_error_in_declaration(
        source, transcript, "theorem candidate_raw_ae_eq ",
        "/-- AutoEIF's candidate as a StatLean") == _CANDIDATE_REFUSAL


@pytest.mark.parametrize("line", (1, 4))
def test_error_location_rejects_an_unrelated_first_error(line):
    source = (
        "theorem unrelated : True := by trivial\n"
        "theorem candidate_raw_ae_eq : True := by\n"
        "  ring\n"
        "/-- AutoEIF's candidate as a StatLean -/\n"
    )
    transcript = (
        f"/tmp/run/AutoEIFCert.lean:{line}:2: error: Type mismatch\n"
        "/tmp/run/AutoEIFCert.lean:3:2: error: "
        "ring failed, ring expressions not equal\n"
    )
    with pytest.raises(AssertionError, match="did not originate"):
        _assert_error_in_declaration(
            source, transcript, "theorem candidate_raw_ae_eq ",
            "/-- AutoEIF's candidate as a StatLean")


@pytest.mark.parametrize("unrelated", (
    "Unknown constant `AutoEIF.Generated.unrelated_missing_name`",
    "Application type mismatch: The argument ω has type ?m.17",
))
def test_error_location_does_not_hide_later_malformed_errors(unrelated):
    source = (
        "theorem candidate_raw_ae_eq : True := by\n"
        "  ring\n"
        "/-- AutoEIF's candidate as a StatLean -/\n"
    )
    transcript = (
        "/tmp/run/AutoEIFCert.lean:2:2: error: "
        "ring failed, ring expressions not equal\n"
        f"/tmp/run/AutoEIFCert.lean:4:2: error: {unrelated}\n"
    )
    with pytest.raises(AssertionError, match="not a mathematical control"):
        _assert_error_in_declaration(
            source, transcript, "theorem candidate_raw_ae_eq ",
            "/-- AutoEIF's candidate as a StatLean")


def _statement_refusal_fixture():
    # Only text is constructed here: no Lean subprocess or compiler IR.
    from autoeif.formal.runner import type_witness

    theorem = "AutoEIF.Generated.autoeif_source_certificate"
    source = (
        "namespace AutoEIF.Generated\n"
        "theorem autoeif_source_certificate : True := by trivial\n"
        "end AutoEIF.Generated\n"
    )
    expected = "False"
    compiled = source + type_witness(theorem, expected)
    proof = compiled.index(f"\n  @{theorem}\n") + 1
    line = compiled.count("\n", 0, proof) + 1
    return source, theorem, expected, line


def test_statement_refusal_requires_the_first_error_at_the_witness_proof():
    source, theorem, expected, line = _statement_refusal_fixture()
    transcript = f"/tmp/AutoEIFCert.lean:{line}:2: error: Type mismatch\n"
    _assert_statement_witness_refusal(source, theorem, expected, transcript)


def test_instance_failure_cannot_count_despite_a_later_type_mismatch():
    source, theorem, expected, line = _statement_refusal_fixture()
    # Primary shape of the constant-curve mutant's refusal.
    transcript = (
        f"/tmp/AutoEIFCert.lean:{line - 2}:6: error(lean.synthInstanceFailed): "
        "failed to synthesize instance of type class\n"
        "  NontriviallyNormedField ℕ\n"
        f"/tmp/AutoEIFCert.lean:{line}:2: error: Type mismatch\n"
    )
    with pytest.raises(AssertionError, match="not a mathematical control"):
        _assert_real_refusal(transcript, "instance_then_mismatch")
    with pytest.raises(AssertionError, match="not a mathematical control"):
        _assert_statement_witness_refusal(source, theorem, expected, transcript)


def test_later_type_mismatch_cannot_replace_an_unrelated_witness_primary():
    source, theorem, expected, line = _statement_refusal_fixture()
    transcript = (
        f"/tmp/AutoEIFCert.lean:{line}:2: error: unrelated primary\n"
        f"/tmp/AutoEIFCert.lean:{line}:2: error: Type mismatch\n"
    )
    with pytest.raises(AssertionError, match="first witness error"):
        _assert_statement_witness_refusal(source, theorem, expected, transcript)


def test_the_mutation_table_is_not_silently_empty():
    assert len(_MUTANTS) == 9, sorted(_MUTANTS)
    assert "declared_rate_doubled" in _MUTANTS
    kinds = {kind for kind, _ in _MUTANTS.values()}
    assert kinds == {"statement", "binding", "source"}, kinds
    for kind in kinds:
        assert sum(1 for entry_kind, _ in _MUTANTS.values() if entry_kind == kind) >= 1


def test_the_generator_refuses_a_horizon_it_has_not_proved():
    """Two stages must be refused with a reason, never rendered."""
    import importlib

    from autoeif.formal.trajectory_source_codegen import (
        is_trajectory_family,
        trajectory_source_reason,
        uses_trajectory_source,
    )
    from autoeif.lift import lift_dsl_estimand
    from autoeif.symbols import reset_registry

    reset_registry()
    module = importlib.import_module("benchmarks.literature_eif.specs.F05_finite_h2_nmdp")
    spec2 = lift_dsl_estimand(module.CASE.build().estimand).spec()
    assert is_trajectory_family(spec2)
    reason = trajectory_source_reason(spec2)
    assert reason, "a horizon with no proved source equivalence must be refused"
    assert "one stage" in reason and "declares 2" in reason, reason
    assert not uses_trajectory_source(spec2)
