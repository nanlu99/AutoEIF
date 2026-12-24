"""Public bounded conditional-square source proof, using the actual compiler.

The unavailable-runner tests measure wiring only. They never manufacture a
successful kernel result or replace the independently compiled derivative.
"""
import os
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
from itertools import product

import pytest

from autoeif import pipeline
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.functional_codegen import proof_source
from autoeif.formal.prelude_pin import TRANSFORMS, reference_source
from autoeif.formal.runner import STANDARD_AXIOMS, LeanResult
from autoeif.ir import Add, Const, Mul, Obs, Pow
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec


def _source(*, given=("X",), outcome="Y", kernel="coordinate", alias=True,
            fixed_outer=False, nested=False):
    observation = (*given, outcome)
    value = {"op": "coord", "name": outcome}
    if kernel != "coordinate":
        square = {"op": "pow", "base": value, "power": 2}
        value = square if kernel == "square" else {"op": "add", "args": [square, value]}
    if nested:
        value = {"op": "conditional_expectation", "body": value,
                 "given": list(given), "law": "P"}
    conditional = {"op": "conditional_expectation", "body": value,
                   "given": list(given), "law": "P"}
    definitions = {"regression": conditional} if alias else {}
    mean = {"op": "ref", "name": "regression"} if alias else conditional
    program = {
        "version": 1, "definitions": definitions,
        "body": {"op": "expectation", "over": list(given),
                 "law": "Q" if fixed_outer else "P",
                 "body": {"op": "pow", "base": mean, "power": 2}},
    }
    if fixed_outer:
        support = list(product((0, 1), repeat=len(given)))
        program["laws"] = {"Q": {
            "kind": "fixed_finite", "coordinates": list(given),
            "support": [list(row) for row in support],
            "weights": [str(F(1, len(support)))] * len(support),
        }}
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program},
        "model": {"kind": "nonparametric", "observation": list(observation),
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name} for name in observation]]},
    })


def _law(spec, *, outcome_values=(0, 3)):
    coordinates = tuple(spec.model.observation)
    support = tuple(tuple(map(F, row)) for row in product(
        *((0, 1) for _ in coordinates[:-1]), outcome_values))
    total = sum(range(1, len(support) + 1))
    return DiscreteLaw(coordinates, support,
                       tuple(F(index + 1, total) for index in range(len(support))))


def _capture_unavailable(monkeypatch):
    seen = {}

    def unavailable(source, theorem, path, **kwargs):
        seen.update(source=source, theorem=theorem, path=path, **kwargs)
        return LeanResult(status="UNAVAILABLE", theorem=theorem,
                          reason="conditional source wiring only; no kernel run")

    monkeypatch.setattr(pipeline, "check_artifact", unavailable)
    return seen


@pytest.mark.parametrize("options", [
    {},
    {"given": ("U", "W"), "outcome": "V", "kernel": "square", "alias": False},
    {"kernel": "polynomial"},
], ids=["conditional-alias", "renamed-two-given-square", "polynomial-kernel"])
def test_public_conditional_square_reaches_bound_source_route(monkeypatch, tmp_path, options):
    spec = _source(**options)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    # Print the emitted representation in the test log.
    print("conditional candidate:", result.candidate_ir)
    print("conditional compiler derivative:",
          result.derivative_node.serialize() if result.derivative_node is not None else None)
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.route == "expression_target_derivative_full_tangent", result.to_dict()
    expected = seen["expected_type"]
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "MeasurableSpace.comap" in expected and "affinePath" in expected
    assert "psiFun" not in expected, "the external proposition must expand the actual source"
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    bindings = seen["candidate_binding"]
    assert len(bindings) == 4
    assert ".raw =" in bindings[0]
    assert "_root_.innerSL" in bindings[1]
    assert "hRepr" in bindings[2] and "MeasurableSpace.comap" in bindings[2]
    assert "psiFun" in bindings[3] and "MeasurableSpace.comap" in bindings[3]
    assert "psiFun" in seen["statement_names"]
    assert result.formal.status == "UNAVAILABLE"
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.verdict is not pipeline.Verdict.FORMALLY_VERIFIED


def test_conditional_source_proof_never_recovers_derivative_from_candidate(monkeypatch, tmp_path):
    build = pipeline._build_and_derive

    def omit_derivative(*args, **kwargs):
        raw, nuisances, parameters, result = build(*args, **kwargs)
        result.compiled_derivative = None
        return raw, nuisances, parameters, result

    monkeypatch.setattr(pipeline, "_build_and_derive", omit_derivative)
    seen = _capture_unavailable(monkeypatch)
    spec = _source()
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert not seen
    assert result.derivative_node is None
    assert "compiled derivative" in result.route_unsupported_reason
    assert result.verdict is not pipeline.Verdict.FORMALLY_VERIFIED


def test_conditional_source_extension_does_not_change_default_route(monkeypatch, tmp_path):
    seen = _capture_unavailable(monkeypatch)
    spec = _source()
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True)
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert not seen and result.formal is None
    assert result.verdict is not pipeline.Verdict.FORMALLY_VERIFIED


def test_raw_conditional_source_cannot_borrow_compact_binding(monkeypatch, tmp_path):
    seen = _capture_unavailable(monkeypatch)
    spec = _source()
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, refold=False, prove_target_derivative=True)
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert not seen and result.formal is None
    assert result.dependency_contract["raw_semantics"]
    assert "raw" in result.route_unsupported_reason.lower()


@pytest.mark.parametrize("options", [{"nested": True}], ids=["moving-conditional-child"])
def test_unproved_conditional_constructions_remain_outside_source_route(options):
    spec = _source(**options)
    route = routes.ExpressionTargetDerivativeFullTangent()
    assert not route.applies(spec, Const(F(0)))
    assert route.why_not(spec, Const(F(0)))


def test_fixed_q_conditional_source_has_explicit_opt_in_admission():
    spec = _source(fixed_outer=True)
    route = routes.ExpressionTargetDerivativeFullTangent()
    assert route.applies(spec, Const(F(0)))
    assert route.name == "expression_target_derivative_full_tangent"
    assert "compiled derivative" in route.compiled_derivative_unsupported_reason(
        spec, Const(F(0)), None)


def test_conditional_external_contract_does_not_read_proposed_proof(monkeypatch, tmp_path):
    from autoeif.formal import conditional_target_codegen as conditional

    spec = _source()
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    contract = routes.target_derivative_contract(spec, result.candidate_node,
                                                 result.derivative_node)

    def forbidden(*args, **kwargs):
        raise AssertionError("external contract read the proposed proof generator")

    monkeypatch.setattr(conditional, "generate_conditional_artifact", forbidden)
    assert routes.target_derivative_contract(spec, result.candidate_node,
                                             result.derivative_node) == contract
    assert "psiFun" not in contract.expected_type


def test_conditional_reference_keeps_namespace_opens_before_extracted_prelude(tmp_path):
    spec = _source()
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec, result.candidate_node, result.derivative_node)
    # PsiDeriv's extracted block relies on these commands in its calling
    # context. They must precede it in the independently rebuilt reference as
    # well as the candidate file; commands after the block cannot supply them.
    for source in (artifact.source, reference_source(artifact.prelude_pins)):
        start = source.index("namespace AutoEIF.PsiDeriv")
        assert source.index("open MeasureTheory") < start
        assert source.index("open AsymptoticStatistics.Core.Hilbert") < start
        assert source.index("open scoped ENNReal") < start


def test_conditional_sigma_binder_does_not_capture_coordinate_z(monkeypatch, tmp_path):
    spec = _source(given=("z",))
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.route == "expression_target_derivative_full_tangent", result.to_dict()
    assert "MeasurableSpace.comap (fun ω => (z ω))" in seen["source"]
    assert "MeasurableSpace.comap (fun z => (z z))" not in seen["source"]
    assert "(z ω" in seen["candidate_binding"][3]
    assert result.formal.status == "UNAVAILABLE"
    assert result.proof_scope.functional_derivative_lean == "NONE"


def test_additive_components_cover_source_expansion_without_candidate_input():
    from autoeif.formal.conditional_target_codegen import (
        ConditionalSquare,
        additive_components,
    )

    # Boundedness of (U + V)² does NOT bound U², UV or V². All three must
    # therefore remain separate disclosed source-component obligations.
    shape = ConditionalSquare(Pow(Add((Obs("U"), Obs("V"))), 2), ("X",))
    components = additive_components(shape)
    assert {(coefficient, child.serialize()) for coefficient, child in components} == {
        (F(1), Pow(Obs("U"), 2).serialize()),
        (F(2), Mul((Obs("U"), Obs("V"))).serialize()),
        (F(1), Pow(Obs("V"), 2).serialize()),
    }
    assert additive_components(ConditionalSquare(Pow(Obs("Y"), 2), ("X",))) == ()


@pytest.mark.parametrize("options,accepted_sha,migrated_sha", [
    ({}, "028c8801cef248dd2f7bd3005cb3ff53a5ea6852e2a6770660cc35ebc63d0ea3",
     "c43af0d8c5e03adddf1072001f8d411c2e6e6bff150caff31a76c36b4cf5c321"),
    ({"given": ("U", "W"), "outcome": "V", "kernel": "square", "alias": False},
     "4c5c53f16c6051db0184ba964e4bb688cfe4e5ad4bf91a9a840194ce174b1922",
     "29f331be95e43dc44f3a674731a834b37c5fda33a2809b30a9d8dbe5785db69c"),
])
def test_additive_extension_preserves_accepted_monomial_source(
        tmp_path, options, accepted_sha, migrated_sha):
    # Two anchors per case: the pinned source with the original scope-header
    # comment of CondExpPath and the generated source with the present one.
    # They differ solely in that comment; proof bodies, expected.txt and
    # bindings are byte-identical.
    spec = _source(**options)
    derived = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                           skip_formal=True, skip_continuous=True)
    assert derived.numerical.status == "PASS", derived.to_dict()
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec, derived.candidate_node, derived.derivative_node)
    generated = artifact.source.encode("utf-8")
    assert sha256(generated).hexdigest() == migrated_sha
    current_comment = """    bounded conditional-square theorem below supplies differentiation under the
    integral for its fixed-coefficient rational curve and proves the outer
    scalar derivative of that bounded target. It does not prove differentiation
    in L² or a moving-integrand conditional rule. The separate residual-square
    functional `Ψ(P) = E[(Y − m_P(Z))²]` is not claimed here.
  * GENERATION SCOPE. This lemma file alone is not a certificate for arbitrary
    input. A generated instance must bind the actual source, path, derivative
    and candidate, and establish the required outer scalar argument within its
    declared scope.
"""
    accepted_comment = """    bounded conditional-square theorem below supplies that additional scalar
    argument. It does not prove differentiation in L² or a moving-integrand
    conditional rule. The residual-square functional is not claimed here.
  * Nothing here is wired into a generated certificate.
"""
    proof = proof_source("CondExpPath.lean")
    assert sha256(proof.encode("utf-8")).hexdigest() == (
        "6f103081a724f04297d3df4c61604909c71c602feed67659d0cd8ffd232d083f")
    assert proof.count(current_comment) == 1 and accepted_comment not in proof
    assert proof.index(current_comment) < proof.index("-/")
    earlier_proof = proof.replace(current_comment, accepted_comment, 1)
    assert sha256(earlier_proof.encode("utf-8")).hexdigest() == (
        "9478bd30905e4d10446b0ef9995916def06408c2a27c1c20e22aa2167eabcb00")
    # Restrict the sole reversal to the actual pinned prelude byte span. No
    # mathematical text, other prelude, generated code, or external pin record
    # is normalized.
    pins = [pin for pin in artifact.prelude_pins
            if pin.source == "lean/proofs/CondExpPath.lean"]
    assert len(pins) == 1
    pin = pins[0]
    assert pin.transform == "strip_imports_and_axiom_prints"
    assert pin.file_sha256 == sha256(proof.encode("utf-8")).hexdigest()
    block = generated[pin.offset:pin.offset + pin.length]
    assert sha256(block).hexdigest() == pin.block_sha256
    assert block == TRANSFORMS[pin.transform](proof, pin.source).encode("utf-8")
    assert block.count(current_comment.encode("utf-8")) == 1
    old_block = block.replace(current_comment.encode("utf-8"), accepted_comment.encode("utf-8"), 1)
    earlier_source = generated[:pin.offset] + old_block + generated[pin.offset + pin.length:]
    assert sha256(earlier_source).hexdigest() == accepted_sha
    assert "κ0" not in artifact.expected_type
    assert "hRepr_ae_source" not in artifact.source
    assert not any("component regularity" in text for text in artifact.assumptions)


def test_additive_regularity_is_disclosed_and_independently_source_bound(monkeypatch, tmp_path):
    from autoeif.formal import conditional_target_codegen as conditional
    from autoeif.formal.lean_codegen import lean_lambda

    spec = _source(kernel="polynomial")
    derived = pipeline.run(spec, laws=[_law(spec, outcome_values=(0, 1, 3))],
                           artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert derived.numerical.status == "PASS", derived.to_dict()
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec, derived.candidate_node, derived.derivative_node)
    contract = routes.target_derivative_contract(spec, derived.candidate_node,
                                                 derived.derivative_node)
    components = conditional.additive_components(conditional.source_shape(spec))
    assert len(components) == 2
    for index, (_, child) in enumerate(components):
        term = lean_lambda(child)
        bound = f"(hgb{index} : ∀ ω, |({term}) ω| ≤ κ{index})"
        assert bound in artifact.source and bound in contract.expected_type
        assert bound in contract.bindings[0] and bound in contract.bindings[1]
        assert any(child.serialize() in assumption and "additional conditional hypothesis" in assumption
                   for assumption in artifact.assumptions)
    assert "hRepr_ae_source" in artifact.source and "integral_congr_ae" in artifact.source
    assert "hRepr_eq_source" not in artifact.source
    assert "almost everywhere" in " ".join(artifact.scope.notes)
    assert "hRepr_ae_source" not in contract.expected_type
    # Mutating candidate/derivative cannot manufacture new source obligations.
    changed = routes.target_derivative_contract(
        spec, Mul((Const(F(-1)), derived.candidate_node)),
        Mul((Const(F(-1)), derived.derivative_node)))
    assert changed.expected_type == contract.expected_type

    def forbidden(*args, **kwargs):
        raise AssertionError("external additive contract consulted the proof generator")

    monkeypatch.setattr(conditional, "_additive_bridge", forbidden)
    assert routes.target_derivative_contract(spec, derived.candidate_node,
                                             derived.derivative_node) == contract


_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="conditional source kernel checks require the pinned Lean environment",
)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("options", [
    {}, {"given": ("U", "W"), "outcome": "V", "kernel": "square", "alias": False},
], ids=["conditional-alias", "renamed-two-given-square"])
def test_real_lean_public_conditional_source_candidate_derivative(monkeypatch, tmp_path, options):
    from test_joined_formal_integration import _record_runner

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    spec = _source(**options)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.type_checked and result.formal.candidate_bound
    assert result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    assert result.proof_scope.symbolic_derivative == "TRUSTED_COMPILER"


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_public_additive_conditional_kernel(monkeypatch, tmp_path):
    from test_joined_formal_integration import _record_runner

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    spec = _source(kernel="polynomial")
    # Three outcome values ensure Y² + Y is not merely proportional to Y on
    # this numerical law. The formal theorem must still be universal in P.
    result = pipeline.run(spec, laws=[_law(spec, outcome_values=(0, 1, 3))],
                          artifact_dir=tmp_path, skip_continuous=True,
                          prove_target_derivative=True)
    print("additive conditional candidate:", result.candidate_ir)
    print("additive conditional compiler derivative:",
          result.derivative_node.serialize() if result.derivative_node is not None else None)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.type_checked and result.formal.candidate_bound
    assert result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    assert result.proof_scope.symbolic_derivative == "TRUSTED_COMPILER"


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["candidate", "derivative"])
def test_real_lean_additive_bridge_rejects_wrong_ir(monkeypatch, tmp_path, mutation):
    from test_joined_formal_integration import _check_artifact, _record_runner

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _source(kernel="polynomial")
    derived = pipeline.run(spec, laws=[_law(spec, outcome_values=(0, 1, 3))],
                           artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert derived.numerical.status == "PASS", derived.to_dict()
    candidate, derivative = derived.candidate_node, derived.derivative_node
    if mutation == "candidate":
        candidate = Mul((Const(F(-1)), candidate))
    else:
        derivative = Mul((Const(F(-1)), derivative))
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec, candidate, derivative)
    assert "hRepr_ae_source" in artifact.source
    check = _record_runner(monkeypatch, tmp_path / "evidence")
    result = _check_artifact(check, artifact, tmp_path / f"wrong-{mutation}.lean")
    assert result.status == "PROOF_FAILED" and result.returncode != 0, result.to_dict()


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_additive_component_bound_cannot_be_discarded(monkeypatch, tmp_path):
    from test_joined_formal_integration import _record_runner

    from autoeif.formal import conditional_target_codegen as conditional
    from autoeif.formal.lean_codegen import lean_lambda

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _source(kernel="polynomial")
    child = conditional.additive_components(conditional.source_shape(spec))[0][1]
    bound = f"(hgb0 : ∀ ω, |({lean_lambda(child)}) ω| ≤ κ0)"
    generate = conditional.generate_conditional_artifact

    def discard_bound(*args, **kwargs):
        artifact = generate(*args, **kwargs)
        assert bound in artifact.source and bound in artifact.expected_type
        # Erase the mathematical content of this component bound everywhere
        # in the proposed file. The independently rebuilt input contract is
        # not altered; neither algebra nor boundedness of the sum supplies it.
        return replace(artifact, source=artifact.source.replace(bound, "(hgb0 : True)"))

    monkeypatch.setattr(conditional, "generate_conditional_artifact", discard_bound)
    _record_runner(monkeypatch, tmp_path / "evidence")
    result = pipeline.run(spec, laws=[_law(spec, outcome_values=(0, 1, 3))],
                          artifact_dir=tmp_path, skip_continuous=True,
                          prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.formal.status == "PROOF_FAILED", result.to_dict()
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["candidate_sign", "candidate_offset", "derivative_sign"])
def test_real_lean_conditional_bridge_rejects_actual_ir_mutations(monkeypatch, tmp_path, mutation):
    from test_joined_formal_integration import _check_artifact, _record_runner

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _source()
    derived = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                           skip_formal=True, skip_continuous=True)
    assert derived.numerical.status == "PASS", derived.to_dict()
    candidate, derivative = derived.candidate_node, derived.derivative_node
    if mutation == "candidate_sign":
        candidate = Mul((Const(F(-1)), candidate))
    elif mutation == "candidate_offset":
        candidate = Add((candidate, Const(F(7))))
    else:
        derivative = Mul((Const(F(-1)), derivative))
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec, candidate, derivative)
    check = _record_runner(monkeypatch, tmp_path / "evidence")
    result = _check_artifact(check, artifact, tmp_path / f"{mutation}.lean")
    assert result.status == "PROOF_FAILED" and result.returncode != 0, result.to_dict()


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_conditional_source_binding_rejects_other_conditioning(monkeypatch, tmp_path):
    from test_joined_formal_integration import _check_artifact, _record_runner

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _source()
    derived = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                           skip_formal=True, skip_continuous=True)
    assert derived.numerical.status == "PASS", derived.to_dict()
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec, derived.candidate_node, derived.derivative_node)
    # The proof, headline type, actual candidate and retained derivative stay
    # exactly those of the positive control. Only the external source equation
    # is rebuilt from another typed program: E[(E[X | Y])²], not E[(E[Y | X])²].
    # The coordinate binder layout is identical after sorting, so rejection
    # must check the changed functional/conditioning rather than missing names.
    other = _source(given=("Y",), outcome="X")
    changed = routes.target_derivative_contract(
        other, derived.candidate_node, derived.derivative_node)
    assert artifact.candidate_binding[3] != changed.bindings[3]
    attacked = replace(artifact, candidate_binding=(
        *artifact.candidate_binding[:3], changed.bindings[3]))
    assert attacked.source == artifact.source
    assert attacked.expected_type == artifact.expected_type
    assert attacked.candidate_binding[:3] == artifact.candidate_binding[:3]
    check = _record_runner(monkeypatch, tmp_path / "evidence")
    result = _check_artifact(check, attacked, tmp_path / "wrong-source-binding.lean")
    assert result.status in {"PROOF_FAILED", "REJECTED"}, result.to_dict()
    assert not result.candidate_bound
