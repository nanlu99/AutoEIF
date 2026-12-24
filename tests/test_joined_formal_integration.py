"""Opt-in target-to-derivative integration; never fake kernel acceptance.

The wiring controls stop at an explicitly UNAVAILABLE runner. Real proof and
mutation controls are separate and run only in the pinned Lean environment.
"""
import json
import os
import tempfile
from dataclasses import replace
from fractions import Fraction

import pytest

from autoeif import pipeline
from autoeif.formal import functional_codegen as FC
from autoeif.formal import routes as R
from autoeif.formal import runner as lean_runner
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.lean_names import lean_name, naming_scope
from autoeif.formal.prelude_pin import reference_source
from autoeif.formal.runner import STANDARD_AXIOMS, LeanResult, check_artifact, parse_axioms
from autoeif.formal.scope import ProofScope
from autoeif.ir import Add, Const, Expectation, Mul, Obs
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec


def _moment(power=1):
    body = {"op": "coord", "name": "Y"}
    if power != 1:
        body = {"op": "pow", "base": body, "power": power}
    return {"op": "expectation", "law": "P", "over": ["Y"], "body": body}


def _spec(body=None, definitions=None):
    if body is None:
        body = {"op": "add", "args": [
            _moment(2), {"op": "pow", "base": {"op": "ref", "name": "mu"}, "power": 3}]}
        definitions = {"mu": {"op": "ref", "name": "base"}, "base": _moment()}
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": definitions or {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    })


def _law():
    return DiscreteLaw(("Y",), ((Fraction(1),), (Fraction(3),)),
                       (Fraction(1, 4), Fraction(3, 4)))


def _capture_unavailable(monkeypatch):
    seen = {}

    def unavailable(source, theorem, path, **kwargs):
        seen.update(source=source, theorem=theorem, path=path, **kwargs)
        return LeanResult(status="UNAVAILABLE", theorem=theorem,
                          reason="test wiring only; no kernel run")

    monkeypatch.setattr(pipeline, "check_artifact", unavailable)
    return seen


def test_default_expression_route_keeps_compiled_derivative_boundary(monkeypatch, tmp_path):
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(_spec(), laws=[_law()], artifact_dir=tmp_path,
                          skip_continuous=True)
    assert result.route == "expression_representer_full_tangent", result.to_dict()
    assert "psiFun" not in seen["source"]
    assert len(seen["candidate_binding"]) == 3
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert "functional_derivative_statement_bound" not in result.proof_scope.to_dict()


def test_opt_in_reaches_source_bound_conjunctive_route(monkeypatch, tmp_path):
    """With prove_target_derivative=True the public path selects the source-bound
    conjunctive route; the runner stays unavailable, so nothing is verified."""
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(_spec(), laws=[_law()], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.route == "expression_target_derivative_full_tangent", result.to_dict()
    expected = seen["expected_type"]
    assert expected and "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    assert "affinePath" in expected and "= 0" in expected
    assert len(seen["candidate_binding"]) == 4
    assert "_root_.innerSL" in seen["candidate_binding"][1]
    assert "hRepr" in seen["candidate_binding"][2]
    assert "psiFun" in seen["candidate_binding"][3]
    assert "psiFun" in " ".join(seen["statement_names"])
    # Merely generating the stronger proposition never upgrades the result.
    assert result.formal.status == "UNAVAILABLE"
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.verdict is not pipeline.Verdict.FORMALLY_VERIFIED


def test_opt_in_does_not_fall_back_for_unsupported_negative_power(monkeypatch, tmp_path):
    seen = _capture_unavailable(monkeypatch)
    # Scalar division is supported with an explicit denominator premise.
    # Negative powers remain outside the bounded v1 source grammar even when
    # the ordinary symbolic compiler can differentiate this reciprocal.
    spec = _spec({"op": "pow", "base": _moment(), "power": -1})
    result = pipeline.run(spec, laws=[_law()], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert not seen, "an unsupported stronger request reached a weaker formal route"
    assert result.formal is None
    assert "negative power" in result.route_unsupported_reason.lower()
    assert result.proof_scope is None  # established no-formal-route representation


@pytest.mark.parametrize("mutation", ["empty_type", "source_binding", "derivative_binding"])
def test_opt_in_missing_binding_metadata_fails_closed(monkeypatch, tmp_path, mutation):
    generate = R.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def broken(self, spec, candidate, derivative):
        artifact = generate(self, spec, candidate, derivative)
        if mutation == "empty_type":
            return replace(artifact, expected_type="")
        bindings = list(artifact.candidate_binding)
        if mutation == "source_binding":
            bindings.pop()
        else:
            bindings[1] = ""
        return replace(artifact, candidate_binding=tuple(bindings))

    monkeypatch.setattr(R.ExpressionTargetDerivativeFullTangent, "generate_with_derivative", broken)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(_spec(), laws=[_law()], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert not seen, "an incomplete stronger contract reached the runner"
    assert result.formal.status == "REJECTED", result.to_dict()
    assert "independently required" in result.formal.reason
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert "functional_derivative_statement_bound" not in result.proof_scope.to_dict()


def test_independent_contract_does_not_read_proposer_source_strings(monkeypatch, tmp_path):
    derived = pipeline.run(_spec(), laws=[_law()], artifact_dir=tmp_path,
                           skip_formal=True, skip_continuous=True)
    contract = R.target_derivative_contract(_spec(), derived.candidate_node,
                                            derived.derivative_node)

    def forbidden(*args, **kwargs):
        raise AssertionError("independent statement attempted to read the proposer")

    monkeypatch.setattr(FC, "expression_source_for", forbidden)
    monkeypatch.setattr(FC, "_source_node", forbidden)
    monkeypatch.setattr(FC, "functional_block_for", forbidden)
    assert R.target_derivative_contract(_spec(), derived.candidate_node,
                                        derived.derivative_node) == contract
    assert "HasDerivAt (fun t =>" in contract.expected_type
    assert "psiFun" not in contract.expected_type  # actual source curve is expanded


@pytest.mark.parametrize("name", ["s", "g", "P", "Q", "hRepr", "hcszero"])
def test_bound_variable_collisions_are_spelled_apart(name):
    """A coordinate named like a binder of the generated file is not refused: the
    certificate spells it with a suffix, and the contract is stated with it."""
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": {
                "op": "expectation", "law": "P", "over": [name],
                "body": {"op": "coord", "name": name}}}},
        "model": {"kind": "nonparametric", "observation": [name]},
    })
    assert R.ExpressionTargetDerivativeFullTangent._target_reason(spec) == ""
    derived = pipeline.run(spec, artifact_dir=tempfile.mkdtemp(), skip_formal=True,
                           skip_continuous=True)
    with naming_scope("expression_target_derivative_full_tangent"):
        contract = R.target_derivative_contract(spec, derived.candidate_node, derived.derivative_node)
        spelled = lean_name(name)
    assert spelled == name + "_c"
    assert f"({spelled} : Ω → ℝ)" in contract.expected_type


def test_partial_moment_is_not_a_full_joint_moment_certificate():
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": _moment()}},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
    })
    assert "full observation" in R.ExpressionTargetDerivativeFullTangent._target_reason(spec)


def test_source_only_coordinate_survives_the_binding_layout(monkeypatch, tmp_path):
    # Z is declared and jointly redrawn, but simplifies out of both IR objects.
    # All source and external-binding declarations must still agree on Y,Z.
    body = _moment()
    body["over"] = ["Y", "Z"]
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
    })
    law = DiscreteLaw(("Y", "Z"), ((Fraction(1), Fraction(2)), (Fraction(3), Fraction(4))),
                      (Fraction(1, 4), Fraction(3, 4)))
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[law], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.route == "expression_target_derivative_full_tangent", result.to_dict()
    assert "(Y Z : Ω → ℝ)" in seen["expected_type"]
    assert all("(Y Z : Ω → ℝ)" in equation for equation in seen["candidate_binding"])
    assert "psiFun Q Y Z" in seen["candidate_binding"][3]


_REQUIRE_D_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="REQUIRE_LEAN=1 not set: the kernel controls need the pinned Lean environment",
)


def _record_runner(monkeypatch, evidence):
    evidence.mkdir(parents=True, exist_ok=True)
    real_check = check_artifact
    real_audit = lean_runner.audit_built_module

    def audit(*args, **kwargs):
        try:
            return real_audit(*args, **kwargs)
        finally:
            (evidence / "audit.txt").write_text(
                "\n\n".join(kwargs.get("diag", ())), encoding="utf-8")

    def check(source, theorem, path, **kwargs):
        (evidence / "source.lean").write_text(source, encoding="utf-8")
        (evidence / "reference.lean").write_text(
            reference_source(kwargs.get("prelude_pins", ())), encoding="utf-8")
        (evidence / "expected.txt").write_text(kwargs.get("expected_type", ""), encoding="utf-8")
        (evidence / "bindings.json").write_text(
            json.dumps(kwargs.get("candidate_binding", ()), indent=2, ensure_ascii=False),
            encoding="utf-8")
        # Callers may already supply a timeout. Preserve it rather
        # than passing two keywords and failing before the real runner starts.
        timeout = kwargs.pop("timeout", 1800)
        result = real_check(source, theorem, path, timeout=timeout, **kwargs)
        (evidence / "result.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        (evidence / "stdout.txt").write_text(result.stdout, encoding="utf-8")
        (evidence / "stderr.txt").write_text(result.stderr, encoding="utf-8")
        return result

    monkeypatch.setattr(lean_runner, "audit_built_module", audit)
    monkeypatch.setattr(pipeline, "check_artifact", check)
    return check


def _derived(tmp_path):
    result = pipeline.run(_spec(), laws=[_law()], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    return result


def _artifact(result, spec=None, candidate=None, derivative=None):
    return R.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec or _spec(), result.candidate_node if candidate is None else candidate,
        result.derivative_node if derivative is None else derivative)


def _check_artifact(check, artifact, path):
    return check(artifact.source, artifact.theorem_name, path,
                 expected_type=artifact.expected_type,
                 candidate_binding=artifact.candidate_binding,
                 prelude_pins=artifact.prelude_pins,
                 statement_names=artifact.statement_names)


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_real_lean_public_polynomial_target_and_candidate(monkeypatch, tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires the pinned Lean environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    result = pipeline.run(_spec(), laws=[_law()], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.status == "VERIFIED" and result.formal.type_checked
    assert result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert result.proof_scope.symbolic_derivative == "TRUSTED_COMPILER"
    assert result.proof_scope.candidate_representation == "PROVED"
    assert result.proof_scope.candidate_membership == "PROVED"
    assert result.proof_scope.functional_derivative_statement_bound
    assert result.proof_scope.to_dict()["functional_derivative_statement_bound"] is True
    assert ProofScope.from_dict(result.proof_scope.to_dict()) == result.proof_scope
    assert "independently statement-bound headline" in result.proof_scope.headline()
    assert "not independently statement-bound" not in result.proof_scope.headline()


@_REQUIRE_D_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["sign", "constant_shift"])
def test_real_lean_wrong_candidate_is_not_the_derivative(monkeypatch, tmp_path, mutation):
    baseline = _derived(tmp_path / "derive")
    candidate = (Mul((Const(Fraction(-1)), baseline.candidate_node)) if mutation == "sign"
                 else Add((baseline.candidate_node, Const(Fraction(7)))))
    _record_runner(monkeypatch, tmp_path / mutation)
    result = pipeline.run(_spec(), laws=[_law()], artifact_dir=tmp_path / "bad",
                          skip_continuous=True, prove_target_derivative=True,
                          candidate_override=candidate)
    assert result.derivative_sha == baseline.derivative_sha
    assert result.numerical.status == "FAIL"
    assert result.formal.status == "PROOF_FAILED", result.to_dict()
    assert result.formal.returncode != 0
    assert result.proof_scope.functional_derivative_lean == "NONE"


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_real_lean_other_targets_derivative_fails_source_bridge(monkeypatch, tmp_path):
    baseline = _derived(tmp_path / "derive")
    # Candidate and representer agree perfectly for a DIFFERENT source E[Y].
    # The existing EIF clause is valid; only Ψ=E[Y²]+E[Y]³ must reject them.
    wrong_h = Obs("Y")
    wrong_candidate = Add((wrong_h, Mul((Const(Fraction(-1)), Expectation(wrong_h)))))
    artifact = _artifact(baseline, candidate=wrong_candidate, derivative=wrong_h)
    artifact = replace(artifact, source=artifact.source.replace(
        "#print axioms autoeif_certificate", "#print axioms eif_clause\n#print axioms autoeif_certificate"))
    check = _record_runner(monkeypatch, tmp_path / "wrong-source-derivative")
    rejected = _check_artifact(check, artifact, tmp_path / "wrong-derivative.lean")
    assert rejected.status == "PROOF_FAILED" and rejected.returncode != 0, rejected.to_dict()
    output = rejected.stdout + rejected.stderr
    assert "psiFun_representer" in artifact.source and "unsolved goals" in output
    # The downstream EIF clause for the wrong source is nevertheless valid.
    # Its clean dependency set locates rejection upstream, at the source link.
    downstream_axioms = parse_axioms(output, "AutoEIF.Generated.eif_clause")
    assert downstream_axioms is not None and set(downstream_axioms) <= STANDARD_AXIOMS


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_real_lean_removing_headline_derivative_is_rejected(monkeypatch, tmp_path):
    baseline = _derived(tmp_path / "derive")
    artifact = _artifact(baseline)
    # Keep all proved source helpers but expose ONLY the weaker EIF clause as
    # the headline. The independently expected full conjunction must reject it.
    weak_expected = R.representer_expected_type(
        _spec(), baseline.candidate_node, representer=baseline.derivative_node)
    source = artifact.source.replace("theorem autoeif_certificate ",
                                     "theorem saved_stronger_certificate ", 1)
    # Lean theorem declarations require an explicit type, even for an alias.
    source = source.replace("#print axioms autoeif_certificate", f"""
theorem autoeif_certificate : {weak_expected} := @eif_clause
#print axioms autoeif_certificate
""", 1)
    with monkeypatch.context() as patch:
        check = _record_runner(patch, tmp_path / "weaker-control")
        weaker = replace(artifact, source=source, expected_type=weak_expected)
        accepted = _check_artifact(check, weaker, tmp_path / "weaker.lean")
    assert accepted.status == "VERIFIED", accepted.to_dict()
    assert accepted.type_checked and accepted.candidate_bound and accepted.derivative_bound
    check = _record_runner(monkeypatch, tmp_path / "removed-clause")
    rejected = _check_artifact(check, replace(artifact, source=source), tmp_path / "removed.lean")
    assert rejected.status in {"PROOF_FAILED", "REJECTED"}, rejected.to_dict()
    assert not rejected.type_checked


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_real_lean_source_constant_mutation_cannot_rebind_input(monkeypatch, tmp_path):
    baseline = _derived(tmp_path / "derive")
    honest = _artifact(baseline)
    original = _spec().estimand.params["program"].to_dict()
    changed = _spec({"op": "add", "args": [original["body"], {"op": "const", "value": 7}]},
                    original["definitions"])
    shifted = _artifact(baseline, spec=changed)
    assert shifted.candidate_binding[:3] == honest.candidate_binding[:3]
    assert shifted.candidate_binding[3] != honest.candidate_binding[3]
    with monkeypatch.context() as patch:
        check = _record_runner(patch, tmp_path / "shifted-valid-control")
        accepted = _check_artifact(check, shifted, tmp_path / "shifted-valid.lean")
    assert accepted.status == "VERIFIED", accepted.to_dict()
    check = _record_runner(monkeypatch, tmp_path / "wrong-input-binding")
    attack = replace(shifted, expected_type=honest.expected_type,
                     candidate_binding=honest.candidate_binding)
    rejected = _check_artifact(check, attack, tmp_path / "wrong-input.lean")
    assert rejected.status in {"PROOF_FAILED", "REJECTED"}, rejected.to_dict()
    assert not rejected.type_checked


@_REQUIRE_D_LEAN
@pytest.mark.slow
def test_real_lean_nonzero_finite_law_source_witness(monkeypatch, tmp_path):
    baseline = _derived(tmp_path / "derive")
    artifact = _artifact(baseline)
    # Reuse the established finite probability law and its actual nonzero
    # score, not a fresh path law with assumed probability or mean zero.
    psi_source = FC.proof_source("PsiDeriv.lean")
    start = psi_source.index("namespace Example")
    end = psi_source.index("/-- **The instantiated derivative.**", start)
    example = psi_source[start:end].replace(
        "instance : IsProbabilityMeasure coin", "instance coin_probability : IsProbabilityMeasure coin")
    example += "\nend Example\n"
    kernel_arguments = " (Example.integrable_coin _)" * (
        2 * len(FC.expression_regularity_kernels(_spec(), baseline.derivative_node)))
    witness = """
namespace AutoEIF.Generated
""" + example + """
theorem finite_coin_memLp (f : Bool → ℝ) : MemLp f 2 Example.coin := by
  apply MemLp.of_bound (Measurable.of_discrete.aestronglyMeasurable)
    (max ‖f true‖ ‖f false‖)
  exact Filter.Eventually.of_forall (fun b => by
    cases b
    · exact le_max_right _ _
    · exact le_max_left _ _)

theorem d3_nonzero_source_path :
    Example.sCoin true ≠ 0 ∧
    (∫ b, Example.sCoin b ∂Example.coin) = 0 ∧
    MemLp (hRepr Example.coin Example.yCoin) 2 Example.coin ∧
    HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath Example.coin Example.sCoin t) Example.yCoin)
      ((7 : ℝ) / 8) 0 ∧
    (∀ t : ℝ, |t| < 1 →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath Example.coin Example.sCoin t) ∧
      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath Example.coin Example.sCoin t) Example.coin) := by
  refine ⟨Example.sCoin_ne_zero, Example.sCoin_mean_zero, finite_coin_memLp _, ?_, ?_⟩
  · have hd := psiFun_hasDerivAt Example.coin Example.yCoin Example.sCoin
      one_pos Example.sCoin_bounded Measurable.of_discrete
""" + "      " + kernel_arguments.strip() + """
    convert hd using 1 <;>
      norm_num [AutoEIF.PsiDeriv.psiMean, Example.integral_coin, Example.yCoin, Example.sCoin]
  · intro t ht
    refine ⟨AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure Measurable.of_discrete
      (Example.integrable_coin _) Example.sCoin_mean_zero one_pos
      Example.sCoin_bounded (by simpa using ht), ?_⟩
    exact withDensity_absolutelyContinuous Example.coin _

#print axioms d3_nonzero_source_path
end AutoEIF.Generated
"""
    # Independent fixture statement: the ORIGINAL polynomial source, with no
    # call to either source renderer and no psiFun name in the rate clause.
    expected = """Example.sCoin true ≠ 0 ∧
    (∫ b, Example.sCoin b ∂Example.coin) = 0 ∧
    MemLp (@hRepr Bool _ Example.coin Example.coin_probability Example.yCoin) 2 Example.coin ∧
    HasDerivAt (fun t =>
      (∫ b, (Example.yCoin b) ^ 2 ∂(AutoEIF.PsiDeriv.affinePath Example.coin Example.sCoin t))
      + (∫ b, Example.yCoin b ∂(AutoEIF.PsiDeriv.affinePath Example.coin Example.sCoin t)) ^ 3)
      ((7 : ℝ) / 8) 0 ∧
    (∀ t : ℝ, |t| < 1 →
      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath Example.coin Example.sCoin t) ∧
      Measure.AbsolutelyContinuous
        (AutoEIF.PsiDeriv.affinePath Example.coin Example.sCoin t) Example.coin)"""
    probe = replace(
        artifact, source=artifact.source + witness,
        theorem_name="AutoEIF.Generated.d3_nonzero_source_path", expected_type=expected,
        candidate_binding=artifact.candidate_binding + (
            "Example.coin = (1/2 : ℝ≥0∞) • Measure.dirac true "
            "+ (1/2 : ℝ≥0∞) • Measure.dirac false",
            "Example.sCoin = (fun b : Bool => if b then (1 : ℝ) else -1)",
            "Example.yCoin = (fun b : Bool => if b then (1 : ℝ) else 0)",
        ),
        statement_names=artifact.statement_names + (
            "Example.coin", "Example.coin_probability", "Example.sCoin", "Example.yCoin",
            "Example.integrable_coin", "Example.integral_coin", "Example.sCoin_ne_zero",
            "Example.sCoin_mean_zero", "Example.sCoin_bounded", "Example.yCoin_sCoin_integral",
            "finite_coin_memLp"),
    )
    check = _record_runner(monkeypatch, tmp_path / "nonzero-finite-law")
    checked = _check_artifact(check, probe, tmp_path / "nonzero.lean")
    assert checked.status == "VERIFIED" and checked.type_checked, checked.to_dict()
    assert checked.candidate_bound and checked.derivative_bound
    assert set(checked.axioms) <= STANDARD_AXIOMS
