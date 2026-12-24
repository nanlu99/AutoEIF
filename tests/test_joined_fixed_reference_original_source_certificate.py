"""Original B07 opt-in capability gate.

Run with the pinned Lean environment:
  AUTOEIF_REQUIRE_LEAN=1 python -m pytest -q -ra -m formal_resource \\
    tests/test_joined_fixed_reference_original_source_certificate.py

Exactly five hardened-runner calls: original positive FIRST, then isolated
candidate, retained derivative, source body and external source-binding controls.
No literature EIF, numeric reference, new production handler or formula enters
the derivative. The independent visitor below reads the actual retained IR.

Scope: a finite FIXED reference table, full nonparametric tangent declaration,
measurable bounded outcome, nonzero selected masses at positive-weight rows,
and bounded measurable mean-zero affine scores. This is not all QMD paths.
The DSL bundle has model=None; the existing semantic lift supplies its model.
That agrees with the manifest, but is not a kernel proof of model translation.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoeif import pipeline, symbols
from autoeif.formal import runner
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, Const, Indicator, Mul, Nuisance, Obs, Pow, candidate_hash

CASE_FILE = "benchmarks/literature_eif/specs/B07_reference_population_mean_discrete.py"
CASE_SHA = "e1bbe970d96be9a00eac149817081b4c8de6bc59b2abc1cd8de80cfdc763d4d5"
CANDIDATE_SHA = "2eb68de47451f270eba22fbb90e9a010d0dc8c2d9016c5eae9be4e13709f58dd"
TABLE = ((F(0), F(1, 2)), (F(1), F(1, 4)), (F(2), F(1, 4)))
THEOREM = "AutoEIF.Generated.autoeif_certificate"
COORD = "χ0 χ1 χ2"
SELECTOR = "(fun o => (if (χ1 o) = (1 : ℝ) then (1 : ℝ) else (0 : ℝ)))"
TOP = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
ERROR = re.compile(r"\.lean:(\d+):\d+:\s*error(?:\([^)]*\))?:", re.I)
MALFORMED = (
    "unknown identifier", "unknown constant", "unexpected token", "expected term",
    "expected token", "unbound", "invalid field", "invalid binder annotation",
    "failed to synthesize", "could not synthesize", "function expected at",
    "application type mismatch", "?m.", "?m_", "metavariable",
)
RESOURCE_ERRORS = (
    "timeout", "timed out", "heartbeats", "maximum recursion depth", "stack overflow",
    "out of memory", "killed", "interrupted", "allocation failed",
    "unsupported", "plugin", "setup error", "no such file", "permission denied",
    "failed to load", "unknown package", "cannot find",
)
MEASURED_CANDIDATE_ERROR = "`ring_nf` made no progress on goal"


def _sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def _rat(value):
    value = F(value)
    if value.denominator == 1:
        return f"({value.numerator} : ℝ)"
    return f"(({value.numerator} : ℝ) / ({value.denominator} : ℝ))"


def _event(binder):
    return f"({SELECTOR} {binder})"


def _cell(binder, point):
    return "{" + binder + f" | (χ0 {binder}) = {_rat(point)}" + "}"


def _source(measure, *, multiplier=1):
    # An independently written literal interpretation of the ORIGINAL table.
    # Both selected numerator and selected denominator use the ARGUMENT law.
    terms = []
    for point, weight in TABLE:
        cell = _cell("ω", point)
        terms.append(
            f"({_rat(weight * multiplier)} * "
            f"((∫ ω in {cell}, {_event('ω')} * (χ2 ω) ∂({measure})) / "
            f"(∫ ω in {cell}, {_event('ω')} ∂({measure}))))")
    return "(" + " + ".join(terms) + ")"


def _ir(node, binder="ω"):
    """Independent bounded visitor; never invent a gradient from source data."""
    if isinstance(node, Const):
        return _rat(node.value)
    if isinstance(node, Obs):
        assert node.name in ("X", "R", "Y"), node
        return f"(χ{('X', 'R', 'Y').index(node.name)} {binder})"
    if isinstance(node, Indicator):
        assert node.target == Obs("R") and node.value == F(1), node
        return _event(binder)
    if isinstance(node, Nuisance):
        if node == Nuisance("p_0", (Obs("X"),)):
            return ("(AutoEIF.LiteralFixedReferenceSource.referenceDensity "
                    f"3 sourceWeights sourceLevels (χ0 {binder}))")
        cell = "{ξ | (χ0 ξ) = (χ0 " + binder + ")}"
        mass = f"(∫ ξ in {cell}, {_event('ξ')} ∂P)"
        if node == Nuisance("f_X_R", (Obs("X"), Const(F(1)))):
            return mass
        assert node == Nuisance("y", (Obs("X"),)), node
        return f"((∫ ξ in {cell}, {_event('ξ')} * (χ2 ξ) ∂P) / {mass})"
    if isinstance(node, (Add, Mul)):
        separator = " + " if isinstance(node, Add) else " * "
        return "(" + separator.join(_ir(child, binder) for child in node.args) + ")"
    if isinstance(node, Pow):
        base = _ir(node.base, binder)
        if node.exp == -1:
            return f"({base})⁻¹"
        assert node.exp >= 0, node
        return f"(({base}) ^ ({node.exp} : ℕ))"
    raise AssertionError(f"original B07 IR grammar changed: {node!r}")


NDP = "AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt"
NDT = "AsymptoticStatistics.Core.NondominatedTangent"
BSC = "AutoEIF.BoundedScorePath.boundedScoreCone"


def _contract(candidate, derivative):
    """Independent headline/bindings; imports no codegen contract or renderer."""
    regularity = (
        f" (K : ℝ) (hX : Measurable χ0)\n    (hI : Measurable {SELECTOR})"
        "\n    (hg : Measurable χ2) (hgb : ∀ ω, |χ2 ω| ≤ K)"
        + "".join(f"\n    (hcell{i} : (∫ ω in {_cell('ω', point)}, "
                  f"{_event('ω')} ∂P) ≠ 0)" for i, (point, _) in enumerate(TABLE)))
    prefix = ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) "
              f"[IsProbabilityMeasure P] ({COORD} : Ω → ℝ)")
    args = f"P {COORD} K hX hI hg hgb hcell0 hcell1 hcell2"
    expected = (
        prefix + regularity + ",\n"
        f"  Pathwise.IsEfficientInfluenceFunction P {TOP}\n"
        f"    (deriv {args} {TOP}) (candidate {args}).toL2ZeroMean ∧\n"
        f"  (∀ (g : ↥{TOP}) (s : Ω → ℝ)\n"
        "    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)\n"
        "    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)\n"
        "    (hmeas : Measurable s) (hintegrable : Integrable s P)"
        " (hzero : ∫ ω, s ω ∂P = 0),\n"
        "    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧\n"
        "    (∀ t : ℝ, |t| < 1 / cM →\n"
        "      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧\n"
        "      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧\n"
        f"    HasDerivAt (fun t => {_source('AutoEIF.PsiDeriv.affinePath P s t')})\n"
        f"      (deriv {args} {TOP} g) 0) ∧\n"
        # The bounded-score bridge clause, written out independently of the codegen.
        f"  (Nonempty ({NDP} P ({BSC} P)\n"
        f"      (fun Q : Measure Ω => {_source('Q')})) ∧\n"
        f"    {NDT}.tangentSpace ({BSC} P) = ⊤ ∧\n"
        f"    ∀ (hpd : {NDP} P ({BSC} P)\n"
        f"      (fun Q : Measure Ω => {_source('Q')})),\n"
        f"      Pathwise.IsEfficientInfluenceFunction P ({NDT}.tangentSpace ({BSC} P))\n"
        f"        hpd.derivative (candidate {args}).toL2ZeroMean ∧\n"
        f"      ∀ (v : ↥({NDT}.tangentSpace ({BSC} P))),\n"
        f"        hpd.derivative v = (deriv {args} {TOP}) ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩)")
    bindings = (
        prefix + regularity + f",\n  (candidate {args}).raw = (fun ω => {_ir(candidate)})",
        prefix + regularity + " (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        + f"  deriv {args} T = (_root_.innerSL ℝ\n"
        + f"    ((hRepr_memLp {args}).toLp (hRepr P {COORD}))).comp\n"
        + "      ((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        prefix + f",\n  hRepr P {COORD} = (fun ω => {_ir(derivative)})",
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({COORD} : Ω → ℝ),\n"
        f"  psiFun Q {COORD} = {_source('Q')}",
    )
    return expected, bindings


def _span(source, name, next_name):
    start = source.index(name)
    end = source.index(next_name, start)
    return source.count("\n", 0, start) + 1, source.count("\n", 0, end) + 1


def _assert_rejected(result, transcript, *, span=None, gate):
    assert result.status == ("PROOF_FAILED" if span else "REJECTED"), transcript
    # No cascade exceptions: these controls do not change the headline type.
    for bad in MALFORMED + RESOURCE_ERRORS:
        assert bad not in transcript.lower(), f"malformed control ({bad}):\n{transcript}"
    if span:
        first = ERROR.search(transcript)
        assert first and span[0] <= int(first.group(1)) < span[1], (span, transcript)
        primary = transcript[first.end():].partition("\n")[0].strip()
        assert primary, (gate, "missing primary Lean error message", transcript)
        if gate == "candidate_plus_one":
            # The candidate_plus_one control fails at candidate_raw_eq: require
            # THIS primary error at THIS gate. A matching warning or later error earns no credit.
            assert primary == MEASURED_CANDIDATE_ERROR, (gate, primary, transcript)
        # Other source/retained-IR controls require their own first-error span
        # and intact malformed/resource guards. Their primary
        # messages are recorded as evidence; no global marker is used as an oracle.
    else:
        assert "BINDS-ERROR" in transcript, transcript


def test_measured_candidate_primary_error_is_accepted_only_at_its_span():
    result = SimpleNamespace(status="PROOF_FAILED")
    _assert_rejected(result, f"/tmp/Cert.lean:2991:23: error: {MEASURED_CANDIDATE_ERROR}\n",
                     span=(2981, 2993), gate="candidate_plus_one")


@pytest.mark.parametrize("transcript", (
    f"/tmp/Cert.lean:200:1: error: {MEASURED_CANDIDATE_ERROR}\n",
    f"/tmp/Cert.lean:2991:23: error: unrelated primary\n{MEASURED_CANDIDATE_ERROR}\n",
    f"/tmp/Cert.lean:200:1: error: unrelated primary\n"
    f"/tmp/Cert.lean:2991:23: error: {MEASURED_CANDIDATE_ERROR}\n",
    f"/tmp/Cert.lean:2991:23: error: {MEASURED_CANDIDATE_ERROR}\nUnknown identifier `x`",
    f"/tmp/Cert.lean:2991:23: error: {MEASURED_CANDIDATE_ERROR}\nmaximum heartbeats reached",
    f"/tmp/Cert.lean:2991:23: error: {MEASURED_CANDIDATE_ERROR}\n?m.123",
))
def test_candidate_discriminator_rejects_wrong_primary_location_or_unrelated_failure(transcript):
    with pytest.raises(AssertionError):
        _assert_rejected(SimpleNamespace(status="PROOF_FAILED"), transcript,
                         span=(2981, 2993), gate="candidate_plus_one")


@pytest.mark.formal_resource
def test_original_b07_optin_positive_and_four_discriminating_controls(tmp_path, monkeypatch):
    """One sequence prevents mutation credit without this session's positive."""
    if not DEFAULT_CONFIG.available():
        pytest.skip("pinned Lean not available")
    requested_root = Path(os.environ.get("AUTOEIF_B07_CAPTURE", str(tmp_path)))
    assert not requested_root.is_symlink()
    root = requested_root.resolve()
    assert not root.exists() or not any(root.iterdir()), (
        "capture directory must be fresh; preserve old evidence and select a new directory", root)
    root.mkdir(parents=True, exist_ok=True)
    assert not root.is_symlink()
    repo = Path(pipeline.__file__).resolve().parents[2]
    source_file = repo / CASE_FILE
    assert _sha(source_file.read_bytes()) == CASE_SHA
    from autoeif import derive
    from autoeif.bundle import spec_record
    from autoeif.density_binding import seal
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from benchmarks.literature_eif.specs import B07_reference_population_mean_discrete as b07

    symbols.reset_registry()
    bundle = b07.CASE.build()  # The original input, never a test-authored target.
    assert bundle.model is None  # Disclose the actual original model boundary.
    assert tuple(b07.G0.items()) == TABLE
    lift = lift_dsl_estimand(bundle.estimand)
    assert lift.kind == "fixed_reference_selected_mean"
    assert lift.spec_dict["model"] == {
        "kind": "nonparametric", "observation": ["X", "R", "Y"]}
    assert any("compiler.lower(DSL) ==" in check for check in lift.checks)
    assert any("carried verbatim" in check for check in lift.checks)
    spec = lift.spec()
    assert spec.estimand.params["reference_measure"] == "counting"
    assert tuple(spec.estimand.params["reference_law"]) == TABLE
    original = derive(bundle.estimand)
    original_table = seal(original.density_bindings)
    _json(root / "original-density-table.json", original_table)
    real_check = runner.check_artifact
    real_audit = runner.audit_built_module
    captured = {}
    active_tag = ["positive"]

    def retain_audit(*args, **kwargs):
        # Observe/copy actual audit bytes BEFORE the runner deletes its workdir.
        result = real_audit(*args, **kwargs)
        tag = active_tag[0]
        retained = root / f"{tag}-retained-replay"
        shutil.copytree(Path(args[0]), retained)
        transcript = "\n".join(kwargs.get("diag") or ())
        (root / f"{tag}-audit.txt").write_text(transcript, encoding="utf-8")
        _json(root / f"{tag}-audit-result.json", result)
        return result

    def observe_check(source, theorem, path, **kwargs):
        # Preserve all caller keywords; budget is the sole operational change.
        assert not captured, "expected exactly one public certificate call"
        captured.update(source=source, theorem=theorem, options=dict(kwargs))
        kwargs.setdefault("timeout", 3000)
        return real_check(source, theorem, path, **kwargs)

    monkeypatch.setattr(runner, "audit_built_module", retain_audit)
    with monkeypatch.context() as public:
        public.setattr(pipeline, "check_artifact", observe_check)
        result = run_lifted(lift, prove_target_derivative=True, skip_formal=False,
                            artifact_dir=root / "public", skip_continuous=True)
    _json(root / "public-result.json", result.to_dict())
    assert captured, (result.verdict, result.error, result.route_unsupported_reason)
    assert result.derivative_node is not None
    candidate, derivative = result.candidate_node, result.derivative_node
    assert candidate_hash(candidate) == result.candidate_sha == CANDIDATE_SHA
    assert candidate_hash(derivative) == result.derivative_sha
    assert candidate is not derivative, "separately retained compiler objects required"
    expected, bindings = _contract(candidate, derivative)
    # This textual equality checks independent visitor/contract agreement before
    # interpreting the real kernel positive. No proposer contract is used as the oracle.
    assert captured["options"]["expected_type"] == expected
    assert tuple(captured["options"]["candidate_binding"]) == bindings
    assert tuple(captured["options"]["statement_names"]) == ("psiFun",)
    assert captured["theorem"] == THEOREM
    formal = result.formal
    assert formal is not None and formal.status == "VERIFIED", result.to_dict()
    # A valid component theorem cannot stand in for a clean public outcome.
    # The independent numeric verifier directly evaluates the declared fixed
    # reference source; its current schema has no separate source-check flag.
    # Unsupported/unevaluable sources or skipped laws/directions block this gate.
    numerical = result.numerical
    assert numerical is not None and numerical.status == "PASS", (
        "public B07 numerical/source corroboration did not PASS; a formal component "
        "alone does not pass this public capability gate", result.to_dict())
    assert numerical.laws and numerical.step_sizes and numerical.n_directions > 0, (
        "no numerical source/derivative directions were checked", numerical.to_dict())
    assert set(numerical.paths) == {"point_mass", "model_scores"}, numerical.to_dict()
    assert numerical.exact_arithmetic and numerical.converged, numerical.to_dict()
    assert not numerical.failures and not numerical.law_skips, numerical.to_dict()
    assert not any("skip" in warning.lower() for warning in numerical.warnings), numerical.to_dict()
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, (
        "public acceptance requires clean FORMALLY_VERIFIED, independently of the "
        "formal-component result", result.to_dict())
    assert formal.type_checked and formal.candidate_bound and formal.derivative_bound
    assert formal.contained and set(formal.axioms) == set(runner.STANDARD_AXIOMS)
    assert formal.prelude_reference.get("statements"), formal.to_dict()
    audit = (root / "positive-audit.txt").read_text(encoding="utf-8")
    assert "REPLAY ok" in audit and "BINDS ok" in audit and "REFCHECK ok" in audit
    assert result.proof_scope.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    alignment = align_candidates(lift, original.raw, original.density_bindings,
                                 result.candidate_sympy)
    assert alignment["aligned"], alignment
    source = captured["source"]
    (root / "generated-original.lean").write_text(source, encoding="utf-8")
    _json(root / "independent-contract.json", {
        "expected_type": expected, "bindings": bindings, "statement_names": ["psiFun"]})
    _json(root / "identities-and-scope.json", {
        "source_file": CASE_FILE, "source_file_sha256": CASE_SHA,
        "implementation_sha256": {
            name: _sha((repo / name).read_bytes()) for name in (
                "src/autoeif/pipeline.py", "src/autoeif/lift.py",
                "src/autoeif/formal/selected_reference_codegen.py",
                "src/autoeif/formal/runner.py")},
        "typed_source": spec_record(spec), "lift_checks": lift.checks,
        "original_model": None, "lifted_model": lift.spec_dict["model"],
        "original_density_table_sha256": original_table["table_sha256"],
        "candidate_ir": candidate.serialize(), "candidate_sha256": result.candidate_sha,
        "retained_derivative_ir": derivative.serialize(),
        "retained_derivative_sha256": result.derivative_sha,
        "source_lean": _source("Q"), "generated_source_sha256": _sha(source),
        "kernel_certificate_sha256": formal.certificate_sha,
        "assumptions": result.assumptions, "scope": result.proof_scope.to_dict(),
        "model_source_binding_gap": "DSL model=None; model supplied by existing lift; "
        "manifest nonparametric statement agrees. DSL lowering and counting-symbol "
        "denotation are not covered by a kernel proof; binaries remain unauthenticated.",
        "report_axes": {"source_derivative": formal.status,
                        "numeric_falsification": result.numerical.to_dict(),
                        "candidate_efficiency": result.proof_scope.to_dict(),
                        "literature_reference": "NOT_EVALUATED; not an acceptance gate"},
    })

    control_outcomes = []
    control_failures = []
    _json(root / "complete.json", {"complete": False,
                                   "kernel_execution": "CONTROL_CHECKS_PENDING"})

    def check(tag, src, expected_type, binding, pins, span=None):
        active_tag[0] = tag
        outcome = real_check(src, THEOREM, root / f"{tag}.lean", timeout=3000,
                             expected_type=expected_type, candidate_binding=binding,
                             statement_names=("psiFun",), prelude_pins=pins)
        transcript = "\n".join((outcome.stdout, outcome.stderr, outcome.reason))
        if (root / f"{tag}-audit.txt").exists():
            transcript += "\n" + (root / f"{tag}-audit.txt").read_text(encoding="utf-8")
        (root / f"{tag}-transcript.txt").write_text(transcript, encoding="utf-8")
        _json(root / f"{tag}-result.json", outcome.to_dict())
        first = ERROR.search(transcript)
        control_outcomes.append({
            "gate": tag, "status": outcome.status,
            "first_error_line": int(first.group(1)) if first else None,
            "first_error_message": transcript[first.end():].partition("\n")[0].strip()
            if first else None,
        })
        try:
            _assert_rejected(outcome, transcript, span=span, gate=tag)
        except AssertionError as exc:
            # Record a failed discriminator and execute the remaining
            # independent controls. Nothing is accepted by this catch.
            control_failures.append({"gate": tag, "failure": str(exc)})
        _json(root / "control-progress.json", {
            "outcomes": control_outcomes, "failures": control_failures,
            "complete": False,
        })

    from autoeif.formal.selected_reference_codegen import generate_selected_reference_artifact

    wrong_candidate = Add((candidate, Const(F(1))))
    art = generate_selected_reference_artifact(spec, wrong_candidate, derivative)
    exp, bind = _contract(wrong_candidate, derivative)
    assert art.expected_type == exp and tuple(art.candidate_binding) == bind
    assert bind[2:] == bindings[2:]  # retained derivative and original source fixed
    check("candidate_plus_one", art.source, exp, bind, art.prelude_pins,
          _span(art.source, "theorem candidate_raw_eq ", "noncomputable def candidate "))

    wrong_derivative = Mul((Const(F(-1)), derivative))
    art = generate_selected_reference_artifact(spec, candidate, wrong_derivative)
    exp, bind = _contract(candidate, wrong_derivative)
    assert art.expected_type == exp and tuple(art.candidate_binding) == bind
    assert bind[0] == bindings[0] and bind[3] == bindings[3]
    assert bind[2] != bindings[2]  # mutant's OWN retained-IR external contract
    check("retained_derivative_sign", art.source, exp, bind, art.prelude_pins,
          _span(art.source, "theorem hRepr_eq_source ", "theorem source_integrable "))

    # Mutate only the source definition AFTER every pinned repository/helper
    # block, leaving its bridge theorem and all external bindings unchanged.
    start = source.index("noncomputable def psiFun ")
    end = source.index("theorem psiFun_eq_selectedReferenceMean ", start)
    block = source[start:end]
    assert block.count(_source("Q")) == 1
    corrupted = source[:start] + block.replace(_source("Q"), _source("Q", multiplier=2)) + source[end:]
    check("source_body_double", corrupted, expected, bindings,
          captured["options"]["prelude_pins"],
          _span(corrupted, "theorem psiFun_eq_selectedReferenceMean ", "noncomputable def hRepr "))

    wrong_bindings = (*bindings[:3], bindings[3].replace(_source("Q"), _source("Q", multiplier=2)))
    assert wrong_bindings[3] != bindings[3]
    check("external_source_binding_double", source, expected, wrong_bindings,
          captured["options"]["prelude_pins"])
    _json(root / "complete.json", {"formal_component": formal.status,
                                   "public_verdict": result.verdict,
                                   "discrete_numerical": numerical.status,
                                   "controls": 4, "runner_calls": 5,
                                   "kernel_execution": "COMPLETED",
                                   "complete": not control_failures,
                                   "control_outcomes": control_outcomes,
                                   "control_failures": control_failures})
    assert not control_failures, control_failures
