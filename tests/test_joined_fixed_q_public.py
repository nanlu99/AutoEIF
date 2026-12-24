"""Opt-in fixed-Q public wiring; only REQUIRE_LEAN checks establish proofs.

Ordinary tests derive through the real public compiler and stop at an explicitly
unavailable checker. Actual kernel controls retain source, reference, complete
external contract and audit records.
"""
import json
import os
from dataclasses import replace
from fractions import Fraction as F

import pytest
from _artifact_dir import create_artifact_dir
from test_joined_conditional_integration import _capture_unavailable, _law, _source
from test_joined_formal_integration import _record_runner

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.formal import conditional_target_codegen as codegen
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.prelude_pin import binding_heads
from autoeif.formal.runner import STANDARD_AXIOMS
from autoeif.ir import Add, Const, Density, Mul, Obs, RawBound, candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec

ROUTE = "expression_target_derivative_full_tangent"


def _public_source(variant="ordinary"):
    options = ({"given": ("z",), "outcome": "response", "kernel": "polynomial"}
               if variant == "renamed-arithmetic" else
               {"given": ("P",), "outcome": "M"} if variant == "binder-collision" else {})
    spec = _source(fixed_outer=True, **options)
    if variant in {"zero-Q-row", "renamed-arithmetic"}:
        record = spec_record(spec)
        program = record["estimand"]["program"]
        law = program["laws"].pop("Q")
        law["support"].append(["2"])
        law["weights"].append("0")
        program["laws"]["Reference"] = law
        program["body"]["law"] = "Reference"
        spec = ProblemSpec.from_dict(record)
    return spec


def _public_law(spec, variant="ordinary"):
    if variant == "OTHER-P-mass":
        support = tuple((F(x), F(y)) for x in (0, 1, 2) for y in (0, 1, 3))
        return DiscreteLaw(spec.model.observation, support, (F(1, 9),) * 9)
    return _law(spec, outcome_values=(0, 1, 3))


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    spec = _public_source()
    result = pipeline.run(spec, laws=[_public_law(spec)], skip_formal=True,
                          skip_continuous=True, artifact_dir=tmp_path_factory.mktemp("fixedq-public"))
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.candidate_node is not None and result.derivative_node is not None
    return spec, result


@pytest.fixture(scope="module")
def compiled_arithmetic(tmp_path_factory):
    spec = _public_source("renamed-arithmetic")
    result = pipeline.run(spec, laws=[_public_law(spec)], skip_formal=True,
                          skip_continuous=True,
                          artifact_dir=tmp_path_factory.mktemp("fixedq-arithmetic"))
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.candidate_node is not None and result.derivative_node is not None
    return spec, result


def test_fixed_q_component_obligations_are_source_derived_and_independently_bound(
        monkeypatch, compiled_arithmetic):
    from autoeif.formal.lean_codegen import CoordMap, lean_lambda

    spec, derived = compiled_arithmetic
    shape = codegen.fixed_q_source_shape(spec)
    components = codegen.additive_components(codegen.ConditionalSquare(shape.kernel, (shape.coordinate,)))
    assert len(components) == 2
    coords = CoordMap(obs={name: f"(χ{i} {{o}})" for i, name in enumerate(shape.observation)})
    obligations = [f"(hpart{i} : Integrable ({lean_lambda(child, coords=coords)}) P)"
                   for i, (_, child) in enumerate(components)]
    artifact = codegen.generate_fixed_q_conditional_artifact(
        spec, derived.candidate_node, derived.derivative_node)
    contract = routes.target_derivative_contract(spec, derived.candidate_node, derived.derivative_node)
    assert artifact.expected_type == contract.expected_type
    assert artifact.candidate_binding == contract.bindings and len(contract.bindings) == 4
    for obligation in obligations:
        assert obligation in artifact.source and obligation in contract.expected_type
        assert all(obligation in binding for binding in contract.bindings[:2])
        assert all(obligation not in binding for binding in contract.bindings[2:])
    for _, child in components:
        assert any("component integrability" in text and child.serialize() in text
                   for text in artifact.assumptions)
    assert any("baseline integrability" in note for note in artifact.scope.notes)
    assert "hpart0.restrict" in artifact.source and "hpart1.restrict" in artifact.source
    assert "integral_add" in artifact.source and "integral_const_mul" in artifact.source
    assert "hcell_linearity2" in artifact.source and "(hcell2 :" not in artifact.source
    assert "(κ0 :" not in artifact.source  # No new component boundedness premise.
    mutated = routes.target_derivative_contract(
        spec, Add((derived.candidate_node, Const(F(7)))), Mul((Const(F(-1)), derived.derivative_node)))
    assert mutated.expected_type == contract.expected_type
    assert mutated.bindings[3] == contract.bindings[3]

    def forbidden(*args, **kwargs):
        raise AssertionError("required source obligations consulted proposed proof")

    monkeypatch.setattr(codegen, "_fixed_q_cell_linearity", forbidden)
    monkeypatch.setattr(codegen, "generate_fixed_q_conditional_artifact", forbidden)
    assert routes.target_derivative_contract(spec, derived.candidate_node, derived.derivative_node) == contract


def test_nonadditive_fixed_q_has_no_component_integrability_premises(compiled):
    spec, derived = compiled
    artifact = codegen.generate_fixed_q_conditional_artifact(
        spec, derived.candidate_node, derived.derivative_node)
    contract = routes.target_derivative_contract(spec, derived.candidate_node, derived.derivative_node)
    assert "hpart" not in artifact.source and "hpart" not in contract.expected_type
    assert "hsource_split" not in artifact.source and "hcell_linearity" not in artifact.source
    assert not any("component integrability" in text for text in artifact.assumptions)
    assert not any("additive cell-integral" in text for text in artifact.scope.notes)


def test_public_pipeline_rejects_erased_component_contract(monkeypatch, tmp_path):
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def erased(self, spec, candidate, derivative):
        artifact = generate(self, spec, candidate, derivative)
        assert "(hpart0 : Integrable" in artifact.expected_type
        # Keep the real proof and other bindings; lie only about a required premise.
        expected = "\n".join("    (hpart0 : True)" if "(hpart0 : Integrable" in line else line
                             for line in artifact.expected_type.split("\n"))
        return replace(artifact, expected_type=expected)

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent, "generate_with_derivative", erased)
    seen = _capture_unavailable(monkeypatch)
    spec = _public_source("renamed-arithmetic")
    result = pipeline.run(spec, laws=[_public_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert not seen and result.formal.status == "REJECTED"
    assert "independently required" in result.formal.reason
    assert not result.proof_scope.functional_derivative_statement_bound


@pytest.mark.parametrize("variant", ["ordinary", "renamed-arithmetic", "binder-collision",
                                     "zero-Q-row", "OTHER-P-mass"])
def test_actual_public_pipeline_uses_independent_fixed_q_contract(
        monkeypatch, tmp_path, variant):
    spec = _public_source(variant)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_public_law(spec, variant)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.route == ROUTE and result.formal.status == "UNAVAILABLE", result.to_dict()
    contract = routes.target_derivative_contract(spec, result.candidate_node, result.derivative_node)
    assert contract == codegen.fixed_q_conditional_contract(
        spec, result.candidate_node, result.derivative_node)
    assert seen["expected_type"] == contract.expected_type
    assert seen["candidate_binding"] == contract.bindings and len(contract.bindings) == 4
    assert seen["statement_names"] == contract.statement_names == ("psiFun",)
    assert set(binding_heads(contract.bindings)) == {"candidate", "deriv", "hRepr", "psiFun"}
    assert "HasDerivAt" in contract.expected_type and "IsEfficientInfluenceFunction" in contract.expected_type
    assert "psiFun" not in contract.expected_type and "∫ ω in" in contract.expected_type
    assert "MeasurableSpace.comap" not in contract.expected_type
    assert result.candidate_sha == candidate_hash(result.candidate_node)
    assert result.derivative_sha == candidate_hash(result.derivative_node)
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.proof_scope.candidate_representation != "PROVED"
    assert result.proof_scope.candidate_membership != "PROVED"


def test_default_and_raw_public_requests_do_not_borrow_fixed_q_certificate(monkeypatch, tmp_path):
    spec = _public_source()
    seen = _capture_unavailable(monkeypatch)
    default = pipeline.run(spec, laws=[_public_law(spec)], artifact_dir=tmp_path / "default",
                           skip_continuous=True)
    assert default.numerical.status == "PASS", default.to_dict()
    assert not seen and default.formal is None
    assert default.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    raw = pipeline.run(spec, laws=[_public_law(spec)], artifact_dir=tmp_path / "raw",
                       skip_continuous=True, refold=False, prove_target_derivative=True)
    assert raw.numerical.status == "PASS", raw.to_dict()
    assert not seen and raw.formal is None
    assert raw.dependency_contract["raw_semantics"]
    assert "raw" in raw.route_unsupported_reason.lower()


def test_missing_derivative_never_falls_back_to_actual_candidate(monkeypatch, tmp_path):
    build = pipeline._build_and_derive

    def omit(*args, **kwargs):
        raw, nuisances, parameters, result = build(*args, **kwargs)
        result.compiled_derivative = None
        return raw, nuisances, parameters, result

    monkeypatch.setattr(pipeline, "_build_and_derive", omit)
    seen = _capture_unavailable(monkeypatch)
    spec = _public_source()
    result = pipeline.run(spec, laws=[_public_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert not seen and result.formal is None and result.derivative_node is None
    assert "compiled derivative" in result.route_unsupported_reason


@pytest.mark.parametrize("change", ["restricted", "moving-child", "continuous-X", "multi-given",
                                    "extra-law", "current-P-outer", "cube", "nine-rows"])
def test_unsupported_fixed_law_sources_fail_before_current_p_fallback(change):
    spec = _source(fixed_outer=True, given=("X", "W") if change == "multi-given" else ("X",),
                   nested=change == "moving-child")
    record = spec_record(spec)
    program, model = record["estimand"]["program"], record["model"]
    if change == "restricted":
        model.update(kind="score_span", generator={"of": "Y"})
    elif change == "continuous-X":
        model["structured_assumptions"] = [{"kind": "iid"}, {"kind": "discrete", "of": "Y"}]
    elif change == "extra-law":
        program["laws"]["Unused"] = dict(program["laws"]["Q"])
    elif change == "current-P-outer":
        program["body"]["law"] = "P"
    elif change == "cube":
        program["body"]["body"]["power"] = 3
    elif change == "nine-rows":
        program["laws"]["Q"].update(support=[[str(i)] for i in range(9)], weights=["1/9"] * 9)
    spec = ProblemSpec.from_dict(record)
    route = routes.ExpressionTargetDerivativeFullTangent()
    reason = codegen.fixed_q_source_reason(spec)
    assert reason and route._target_reason(spec) == reason
    assert not route.applies(spec, Const(F(0)))
    with pytest.raises(ValueError, match="."):
        route.generate_with_derivative(spec, Const(F(0)), Const(F(0)))


@pytest.mark.parametrize("missing", ["PsiDeriv.lean", "CondExpPath.lean", "CondExpFixedWeight.lean",
                                     "FiniteFixedLawLift.lean", "FiniteConditionalFixedLaw.lean",
                                     "FiniteReferenceCells.lean", "FiniteReferenceGradient.lean"])
def test_every_fixed_q_proof_dependency_is_required(monkeypatch, missing):
    seen = []

    def available(*names):
        seen.extend(names)
        return missing not in names

    monkeypatch.setattr(codegen, "proof_sources_available", available)
    reason = routes.ExpressionTargetDerivativeFullTangent._target_reason(_public_source())
    assert missing in seen and len(seen) == 7
    assert "unavailable" in reason


@pytest.mark.parametrize("bad", [RawBound("raw", "Y"), Density("X", Const(F(0))), Obs("unknown")])
@pytest.mark.parametrize("label", ["candidate", "compiled derivative"])
def test_fixed_q_ir_refusal_is_used_for_both_compiler_objects(bad, label):
    spec = _public_source()
    route = routes.ExpressionTargetDerivativeFullTangent()
    assert label in route._ir_reason(spec, bad, label)
    candidate, derivative = (bad, Const(F(0))) if label == "candidate" else (Const(F(0)), bad)
    assert label in route.compiled_derivative_unsupported_reason(spec, candidate, derivative)


def test_external_fixed_q_contract_never_reads_proposed_artifact(monkeypatch, compiled):
    spec, derived = compiled
    expected = routes.target_derivative_contract(spec, derived.candidate_node, derived.derivative_node)

    def forbidden(*args, **kwargs):
        raise AssertionError("external contract consulted proposed artifact/current-P contract")

    monkeypatch.setattr(codegen, "generate_fixed_q_conditional_artifact", forbidden)
    monkeypatch.setattr(codegen, "generate_conditional_artifact", forbidden)
    monkeypatch.setattr(codegen, "conditional_contract", forbidden)
    assert routes.target_derivative_contract(spec, derived.candidate_node, derived.derivative_node) == expected


@pytest.mark.parametrize("which", ["candidate", "derivative", "source"])
def test_public_contract_mutations_bind_the_actual_changed_input(compiled, which):
    spec, derived = compiled
    candidate, derivative = derived.candidate_node, derived.derivative_node
    original = routes.target_derivative_contract(spec, candidate, derivative)
    if which == "candidate":
        candidate = Add((candidate, Const(F(7))))
    elif which == "derivative":
        derivative = Mul((Const(F(-1)), derivative))
    else:
        record = spec_record(spec)
        record["estimand"]["program"]["laws"]["Q"]["weights"] = ["3/4", "1/4"]
        spec = ProblemSpec.from_dict(record)
    changed = routes.target_derivative_contract(spec, candidate, derivative)
    index = {"candidate": 0, "derivative": 2, "source": 3}[which]
    assert original.bindings[index] != changed.bindings[index]
    if which != "source":
        assert changed.bindings[3] == original.bindings[3]
        assert changed.expected_type == original.expected_type
    else:
        assert changed.expected_type != original.expected_type


@pytest.mark.parametrize("mutation", ["headline", "candidate", "derivative-action", "representer",
                                      "source", "statement-names"])
def test_public_pipeline_rejects_proposer_metadata_mutations(monkeypatch, tmp_path, mutation):
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def broken(self, spec, candidate, derivative):
        artifact = generate(self, spec, candidate, derivative)
        if mutation == "headline":
            return replace(artifact, expected_type="True")
        if mutation == "statement-names":
            return replace(artifact, statement_names=())
        bindings = list(artifact.candidate_binding)
        bindings[{"candidate": 0, "derivative-action": 1, "representer": 2, "source": 3}[mutation]] = "True"
        return replace(artifact, candidate_binding=tuple(bindings))

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent, "generate_with_derivative", broken)
    seen = _capture_unavailable(monkeypatch)
    spec = _public_source()
    result = pipeline.run(spec, laws=[_public_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert not seen and result.formal.status == "REJECTED"
    assert "independently required" in result.formal.reason
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound


_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="public fixed-Q proof checks require the pinned Lean environment",
)


def _evidence(tmp_path, variant):
    return create_artifact_dir(__file__, variant) or tmp_path / "evidence"


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_fixed_q_component_integrability_cannot_be_discarded(monkeypatch, tmp_path):
    from autoeif.formal.lean_codegen import CoordMap, lean_lambda

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _public_source("renamed-arithmetic")
    shape = codegen.fixed_q_source_shape(spec)
    components = codegen.additive_components(codegen.ConditionalSquare(shape.kernel, (shape.coordinate,)))
    coords = CoordMap(obs={name: f"(χ{i} {{o}})" for i, name in enumerate(shape.observation)})
    obligation = f"(hpart0 : Integrable ({lean_lambda(components[0][1], coords=coords)}) P)"
    generate = codegen.generate_fixed_q_conditional_artifact

    def discard(*args, **kwargs):
        artifact = generate(*args, **kwargs)
        assert obligation in artifact.source and obligation in artifact.expected_type
        # Erase only the mathematical content, keeping argument names/arity.
        # The independently rebuilt contract remains unchanged.
        return replace(artifact, source=artifact.source.replace(obligation, "(hpart0 : True)"))

    monkeypatch.setattr(codegen, "generate_fixed_q_conditional_artifact", discard)
    _record_runner(monkeypatch, _evidence(tmp_path, "component-integrability"))
    result = pipeline.run(spec, laws=[_public_law(spec)], artifact_dir=tmp_path / "derive",
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.formal.status == "PROOF_FAILED", result.to_dict()
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("variant", ["ordinary", "renamed-arithmetic"])
def test_real_lean_public_fixed_q_source_candidate_and_derivative(monkeypatch, tmp_path, variant):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    evidence = _evidence(tmp_path, variant)
    _record_runner(monkeypatch, evidence)
    spec = _public_source(variant)
    result = pipeline.run(spec, laws=[_public_law(spec, variant)], artifact_dir=tmp_path / "derive",
                          skip_continuous=True, prove_target_derivative=True)
    (evidence / "inputs.json").write_text(json.dumps({
        "source": spec_record(spec), "candidate_sha": result.candidate_sha,
        "derivative_sha": result.derivative_sha,
        "candidate": result.candidate_node.serialize() if result.candidate_node else None,
        "derivative": result.derivative_node.serialize() if result.derivative_node else None,
        "scope": "public opt-in; named bounded affine paths; structural full tangent",
    }, indent=2), encoding="utf-8")
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.route == ROUTE and result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.type_checked and result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS and "sorryAx" not in result.formal.axioms
    assert result.proof_scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    assert result.proof_scope.tangent_connection == "STRUCTURAL"
    assert result.proof_scope.candidate_representation == result.proof_scope.candidate_membership == "PROVED"
    assert result.proof_scope.symbolic_derivative == "TRUSTED_COMPILER"


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["candidate-sign", "candidate-shift", "derivative-sign", "source-binding"])
def test_real_lean_public_route_rejects_wrong_objects(monkeypatch, tmp_path, compiled, mutation):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec, derived = compiled
    candidate, derivative = derived.candidate_node, derived.derivative_node
    if mutation == "candidate-sign":
        candidate = Mul((Const(F(-1)), candidate))
    elif mutation == "candidate-shift":
        candidate = Add((candidate, Const(F(1))))
    elif mutation == "derivative-sign":
        derivative = Mul((Const(F(-1)), derivative))
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(spec, candidate, derivative)
    contract = routes.target_derivative_contract(spec, candidate, derivative)
    bindings = contract.bindings
    if mutation == "source-binding":
        record = spec_record(spec)
        record["estimand"]["program"]["laws"]["Q"]["weights"] = ["3/4", "1/4"]
        changed = routes.target_derivative_contract(ProblemSpec.from_dict(record), candidate, derivative)
        assert changed.bindings[3] != bindings[3]
        bindings = (*bindings[:3], changed.bindings[3])
    evidence = _evidence(tmp_path, mutation)
    check = _record_runner(monkeypatch, evidence)
    (evidence / "inputs.json").write_text(json.dumps({
        "mutation": mutation, "source": spec_record(spec),
        "candidate_sha": candidate_hash(candidate), "derivative_sha": candidate_hash(derivative),
        "candidate": candidate.serialize(), "derivative": derivative.serialize(),
    }, indent=2), encoding="utf-8")
    result = check(artifact.source, artifact.theorem_name, tmp_path / "wrong.lean",
                   expected_type=contract.expected_type, candidate_binding=bindings,
                   prelude_pins=artifact.prelude_pins, statement_names=contract.statement_names)
    assert result.status in {"PROOF_FAILED", "REJECTED"}, result.to_dict()
    assert not result.candidate_bound
