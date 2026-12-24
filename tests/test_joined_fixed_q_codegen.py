"""Fixed-Q proposal/independent contract controls, not kernel acceptance.

Only the conditional-square fixture of test_joined_conditional_integration.py enters
the real compiler.
Mutations below check frozen binding inputs; they never manufacture a formal
PASS or weaken the requirement for later real Lean mutation rejection.
"""
from fractions import Fraction as F

import pytest
from test_joined_conditional_integration import _law, _source

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.formal import conditional_target_codegen as codegen
from autoeif.formal import prelude_pin, routes
from autoeif.ir import Const, Density, EventCondExp, Mul, Obs, RawBound, candidate_hash
from autoeif.spec import ProblemSpec


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    spec = _source(fixed_outer=True)
    result = pipeline.run(spec, laws=[_law(spec)], prove_target_derivative=True,
                          skip_formal=True, skip_continuous=True, refold=True,
                          artifact_dir=tmp_path_factory.mktemp("fixed-q-proposal"))
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.candidate_node is not None and result.derivative_node is not None
    assert candidate_hash(result.candidate_node) == result.candidate_sha
    assert candidate_hash(result.derivative_node) == result.derivative_sha
    return spec, result


@pytest.fixture(scope="module")
def proposed(compiled):
    spec, result = compiled
    return codegen.generate_fixed_q_conditional_artifact(
        spec, result.candidate_node, result.derivative_node)


def test_real_compiler_objects_are_bound_independently_on_opt_in_route(compiled, proposed):
    spec, result = compiled
    contract = codegen.fixed_q_conditional_contract(spec, result.candidate_node,
                                                   result.derivative_node)
    assert proposed.expected_type == contract.expected_type
    assert proposed.candidate_binding == contract.bindings and len(contract.bindings) == 4
    assert set(prelude_pin.binding_heads(contract.bindings)) == {
        "candidate", "deriv", "hRepr", "psiFun"}
    assert ".raw =" in contract.bindings[0] and "_root_.innerSL" in contract.bindings[1]
    assert "hRepr P χ0 χ1 =" in contract.bindings[2]
    assert "psiFun Q χ0 χ1 =" in contract.bindings[3]
    assert "∫ ω in {ω | (χ0 ω) = (0 : ℝ)}, (χ1 ω) ∂(Q)" in contract.bindings[3]
    assert "((1 : ℝ) / (2 : ℝ))" in contract.bindings[3]
    assert result.formal is None and result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert routes.ExpressionTargetDerivativeFullTangent().applies(spec, result.candidate_node)
    assert proposed.route == "expression_target_derivative_full_tangent"
    assert routes.target_derivative_contract(
        spec, result.candidate_node, result.derivative_node) == contract


def test_contract_is_rebuilt_without_reading_proposed_generator(monkeypatch, compiled):
    spec, result = compiled
    expected = codegen.fixed_q_conditional_contract(spec, result.candidate_node,
                                                   result.derivative_node)

    def forbidden(*args, **kwargs):
        raise AssertionError("external contract consulted the proposer")

    monkeypatch.setattr(codegen, "generate_fixed_q_conditional_artifact", forbidden)
    assert codegen.fixed_q_conditional_contract(
        spec, result.candidate_node, result.derivative_node) == expected


def test_every_bounded_affine_score_and_actual_source_are_in_external_type(proposed):
    expected = proposed.expected_type
    assert "∀ (g : ↥" in expected and "(s : Ω → ℝ)" in expected
    assert "(hrep :" in expected and "=ᵐ[P] s" in expected
    assert "(M : ℝ) (hM : 0 ≤ M)" in expected
    assert "(cM : ℝ) (hpositive : 0 < cM)" in expected
    assert "(hzero : ∫ ω, s ω ∂P = 0)" in expected
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    # The headline expands the source instead of accepting proposed aliases.
    assert all(name not in expected for name in (
        "psiFun", "sourceWeights", "sourceLevels", "eventGradient", "sourceSquare"))
    assert "AutoEIF.PsiDeriv.affinePath P s t" in expected and "∫ ω in" in expected


def test_proposal_reconciles_both_inputs_without_candidate_correctness_premise(proposed):
    source = proposed.source
    start = source.index("namespace AutoEIF.Generated")
    generated = source[start:]
    assert "theorem hRepr_eq_source" in generated
    assert "theorem candidate_raw_eq" in generated
    assert "eventGradient_memLp_zero" in generated
    assert "hasDerivAt_sourceSquare" in generated
    assert "source_overlap" in generated and "field_simp" in generated
    signature = generated.split("theorem hRepr_eq_source", 1)[1].split(":= by", 1)[0]
    assert "(hcorrect" not in signature and "(hcandidate" not in signature
    assert "sorry" not in generated and "admit" not in generated
    assert "source derivative is restricted" in proposed.assumptions[0] and "bounded affine" in proposed.assumptions[0]
    assert proposed.scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"


@pytest.mark.parametrize("which", ["candidate", "derivative"])
def test_sign_mutation_changes_its_own_external_binding_not_the_other(compiled, which):
    spec, result = compiled
    candidate, derivative = result.candidate_node, result.derivative_node
    original = codegen.fixed_q_conditional_contract(spec, candidate, derivative)
    if which == "candidate":
        candidate = Mul((Const(F(-1)), candidate))
    else:
        derivative = Mul((Const(F(-1)), derivative))
    changed = codegen.fixed_q_conditional_contract(spec, candidate, derivative)
    changed_index, preserved_index = (0, 2) if which == "candidate" else (2, 0)
    assert changed.bindings[changed_index] != original.bindings[changed_index]
    assert changed.bindings[preserved_index] == original.bindings[preserved_index]
    assert changed.bindings[3] == original.bindings[3]
    assert changed.expected_type == original.expected_type
    # Python may propose the wrong expression; actual Lean rejection remains
    # required, not replaced by a formula whitelist or a simulated PASS here.
    proposed = codegen.generate_fixed_q_conditional_artifact(spec, candidate, derivative)
    assert proposed.candidate_binding == changed.bindings


@pytest.mark.parametrize("field", ["weights", "support", "kernel"])
def test_original_source_mutation_changes_full_source_binding(field):
    original = _source(fixed_outer=True)
    record = spec_record(original)
    program = record["estimand"]["program"]
    if field == "weights":
        program["laws"]["Q"]["weights"] = ["3/4", "1/4"]
    elif field == "support":
        program["laws"]["Q"]["support"] = [["1"], ["0"]]
    else:
        program["definitions"]["regression"]["body"] = {
            "op": "pow", "power": 2, "base": {"op": "coord", "name": "Y"}}
    zero = Const(F(0))
    before = codegen.fixed_q_conditional_contract(original, zero, zero)
    after = codegen.fixed_q_conditional_contract(ProblemSpec.from_dict(record), zero, zero)
    assert before.bindings[3] != after.bindings[3]
    assert before.expected_type != after.expected_type


def _zero_row_source():
    record = spec_record(_source(fixed_outer=True))
    law = record["estimand"]["program"]["laws"]["Q"]
    law["support"].append(["2"])
    law["weights"].append("0")
    return ProblemSpec.from_dict(record)


def test_zero_q_rows_are_bound_without_unused_positivity(compiled):
    _, result = compiled
    spec = _zero_row_source()
    contract = codegen.fixed_q_conditional_contract(spec, result.candidate_node,
                                                   result.derivative_node)
    assert "(hcell0 :" in contract.expected_type and "(hcell1 :" in contract.expected_type
    assert "hcell2" not in contract.expected_type
    assert "(0 : ℝ) *" in contract.bindings[3] and "= (2 : ℝ)" in contract.bindings[3]
    artifact = codegen.generate_fixed_q_conditional_artifact(
        spec, result.candidate_node, result.derivative_node)
    assert "sourceWeights : Fin 3" in artifact.source
    assert "norm_num [sourceWeights] at hi" in artifact.source
    used_zero = EventCondExp(Obs("Y"), (("X", Const(F(2))),))
    extra = codegen.fixed_q_conditional_contract(spec, used_zero, result.derivative_node)
    assert "(hcell2 :" in extra.expected_type
    assert extra.bindings[2] == contract.bindings[2]


def test_source_coordinate_names_cannot_capture_measure_or_bound_parameters():
    spec = _source(given=("P",), outcome="M", kernel="polynomial", fixed_outer=True)
    zero = Const(F(0))
    contract = codegen.fixed_q_conditional_contract(spec, zero, zero)
    assert "(P : Measure Ω) [IsProbabilityMeasure P] (χ0 χ1 : Ω → ℝ)" in contract.expected_type
    assert "Measurable χ0" in contract.expected_type
    assert "(χ1 ω)" in contract.bindings[3] and "(χ0 ω)" in contract.bindings[3]


def test_all_inlined_dependencies_are_pinned_and_reference_has_no_proposed_definitions(proposed):
    expected = {"PsiDeriv.lean", "CondExpPath.lean", "CondExpFixedWeight.lean",
                "FiniteFixedLawLift.lean", "FiniteConditionalFixedLaw.lean",
                "FiniteReferenceCells.lean", "FiniteReferenceGradient.lean"}
    assert {pin.source.removeprefix("lean/proofs/") for pin in proposed.prelude_pins} == expected
    assert prelude_pin.prelude_violation(proposed.source, proposed.prelude_pins) is None
    reference = prelude_pin.reference_source(proposed.prelude_pins)
    assert "namespace AutoEIF.FiniteReferenceGradient" in reference
    assert "namespace AutoEIF.Generated" not in reference
    assert "noncomputable def hRepr" not in reference
    assert reference.index("open MeasureTheory") < reference.index("namespace AutoEIF.PsiDeriv")


@pytest.mark.parametrize("bad", [None, RawBound("raw", "Y"), Density("X", Const(F(0)))])
def test_missing_derivative_and_raw_density_ir_refuse(bad):
    spec = _source(fixed_outer=True)
    with pytest.raises(ValueError):
        codegen.fixed_q_conditional_contract(spec, Const(F(0)), bad)
    with pytest.raises(ValueError):
        codegen.generate_fixed_q_conditional_artifact(spec, Const(F(0)), bad)


def test_resource_bound_is_formal_engineering_only():
    record = spec_record(_source(fixed_outer=True))
    law = record["estimand"]["program"]["laws"]["Q"]
    law["support"] = [[str(i)] for i in range(9)]
    law["weights"] = ["1/9"] * 9
    spec = ProblemSpec.from_dict(record)
    assert len(codegen.fixed_q_source_shape(spec).law.support) == 9
    with pytest.raises(ValueError, match="at most 8 literal rows"):
        codegen.fixed_q_conditional_contract(spec, Const(F(0)), Const(F(0)))
