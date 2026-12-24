"""Retained-IR/template registration for the existing strict selector family.

Two non-corpus inputs vary arm levels, coordinates, observation order and
ambient dimension. The derivative is always the actual separately retained
compiler node; the candidate and a reconstructed answer are never fallbacks.
"""
import json
from dataclasses import fields, is_dataclass, replace
from fractions import Fraction
from itertools import product

import pytest

from autoeif.formal.request_contract import request_contract
from autoeif.formal.retained_template_bridge import bind_retained_derivative
from autoeif.formal.routes import OptimalRuleValueStrict
from autoeif.ir import Add, Const, IRNode, Mul, StrictStep, candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec


@pytest.fixture(params=[
    (("Reward", "Action", "Stratum"), ["3/2", "-2/3"], ["Action", "Stratum", "Reward"]),
    (("Loss", "Decision", "Context"), ["5/3", "-7/4"], ["Extra", "Loss", "Context", "Decision"]),
], ids=["fractional_arms", "auxiliary_coordinate"])
def selector_request(request, tmp_path):
    (outcome, treatment, covariate), levels, observation = request.param
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "optimal_rule_value", "outcome": outcome,
                     "treatment": treatment, "covariate": covariate, "levels": levels,
                     "hypotheses": ["unique_argmax_almost_surely"]},
        "model": {"kind": "nonparametric", "observation": observation}})
    spec.validate()
    values = {outcome: (Fraction(-1), Fraction(2)),
              treatment: spec.estimand.params["levels"],
              covariate: (Fraction(0), Fraction(1))}
    values.update({name: (Fraction(-2), Fraction(3)) for name in observation if name not in values})
    support = tuple(product(*(values[name] for name in observation)))
    weights = []
    for point in support:
        item = dict(zip(observation, point))
        winner = spec.estimand.params["levels"][int(item[covariate])]
        weights.append(5 if item[treatment] == winner and item[outcome] == 2 else 1)
    law = DiscreteLaw(tuple(observation), support,
                      tuple(Fraction(weight, sum(weights)) for weight in weights),
                      "nonuniform_alternating_selector")
    cells = []
    for cov_value in sorted({point[observation.index(covariate)] for point in support}):
        selected = [(point, probability) for point, probability in zip(law.support, law.probs)
                    if point[observation.index(covariate)] == cov_value]
        cov_mass = sum(probability for _, probability in selected)
        assert cov_mass > 0
        propensities, means = [], []
        for level in spec.estimand.params["levels"]:
            arm = [(point, probability) for point, probability in selected
                   if point[observation.index(treatment)] == level]
            arm_mass = sum(probability for _, probability in arm)
            assert arm_mass > 0
            propensities.append(arm_mass / cov_mass)
            means.append(sum(probability * point[observation.index(outcome)]
                             for point, probability in arm) / arm_mass)
        assert min(propensities) > 0 and means[0] != means[1]
        cells.append({"covariate": str(cov_value),
                      "propensities": list(map(str, propensities)),
                      "conditional_means": list(map(str, means))})
    (tmp_path / "nonvacuity.json").write_text(json.dumps(
        {"coordinates": observation, "levels": list(map(str, spec.estimand.params["levels"])),
         "support": [list(map(str, point)) for point in support],
         "probabilities": list(map(str, law.probs)), "positive_cells": cells}, indent=2))
    result = run(spec, laws=[law], artifact_dir=tmp_path / "compiler", skip_formal=True,
                 skip_continuous=True)
    assert result.candidate_node is not None and result.derivative_node is not None, result.to_dict()
    assert result.numerical.status == "PASS", result.to_dict()
    return spec, OptimalRuleValueStrict(), result, law


def _bind(spec, route, derivative, candidate):
    # Production accepts atoms actually present in the retained derivative as
    # registered, in addition to the derivation's registration record. An empty
    # extra record tests that precise retained-atom path rather than inventing
    # nuisance definitions or aliases.
    return bind_retained_derivative(spec, route, derivative, candidate=candidate,
                                    derivation_nuisances=())


def test_selector_actual_retained_derivative_is_bound(selector_request):
    spec, route, result, _ = selector_request
    bound = _bind(spec, route, result.derivative_node, result.candidate_node)
    assert bound.status in {"EQUAL", "EQUAL_MOD_CONSTANT"}, bound.to_dict()
    assert bound.bound and bound.to_dict()["trusted_symbolic_step"]
    assert not bound.lean_proved
    assert bound.derivative_sha == candidate_hash(result.derivative_node)
    assert bound.template == ("autoeif.formal.selected_maximum_codegen:"
                              "optimal_rule_representer_for")
    contract = request_contract(spec, route, result.candidate_node, result.derivative_node)
    artifact = route.generate(spec, result.candidate_node)
    assert contract is not None and contract.artifact_error(artifact) == ""
    assert "hUnique" in contract.expected_type
    assert "SelectedMaximumLaw" in contract.expected_type


@pytest.mark.parametrize("factor", [Fraction(-1), Fraction(2)])
def test_wrong_retained_derivative_is_refused(selector_request, factor):
    spec, route, result, _ = selector_request
    wrong = Mul((Const(factor), result.derivative_node))
    refused = _bind(spec, route, wrong, result.candidate_node)
    assert refused.status == "REFUSED" and not refused.bound, refused.to_dict()
    assert refused.derivative_sha != result.derivative_sha


def _map(node, fn):
    if is_dataclass(node):
        changes = {}
        for field in fields(node):
            value = getattr(node, field.name)
            if isinstance(value, IRNode):
                changes[field.name] = _map(value, fn)
            elif isinstance(value, tuple) and value and all(isinstance(v, IRNode) for v in value):
                changes[field.name] = tuple(_map(v, fn) for v in value)
        if changes:
            node = replace(node, **changes)
    return fn(node)


def test_wrong_selector_branch_is_refused(selector_request):
    spec, route, result, _ = selector_request
    wrong = _map(result.derivative_node, lambda node:
                 StrictStep(Mul((Const(Fraction(-1)), node.arg)))
                 if isinstance(node, StrictStep) else node)
    assert candidate_hash(wrong) != result.derivative_sha
    refused = _bind(spec, route, wrong, result.candidate_node)
    assert not refused.bound and refused.status == "REFUSED", refused.to_dict()


def test_candidate_is_never_a_fallback_derivative(selector_request):
    spec, route, result, _ = selector_request
    correct = _bind(spec, route, result.derivative_node, result.candidate_node)
    wrong_candidate = Add((result.candidate_node, Const(Fraction(7, 5))))
    same = _bind(spec, route, result.derivative_node, wrong_candidate)
    assert same == correct
    missing = _bind(spec, route, None, result.candidate_node)
    assert missing.status == "REFUSED" and not missing.bound


@pytest.mark.formal_resource
def test_public_selector_with_nonstandard_coordinates_is_formally_bound(selector_request, tmp_path):
    # Needs the pinned Lean environment; the valid theorem and law assumptions are kept.
    from autoeif.formal.config import DEFAULT_CONFIG

    if not DEFAULT_CONFIG.available():
        pytest.skip("pinned Lean not available")
    spec, _, _, law = selector_request
    checked = run(spec, laws=[law], artifact_dir=tmp_path / "public", skip_continuous=True)
    assert checked.verdict == "FORMALLY_VERIFIED", checked.to_dict()
    assert checked.retained_derivative_binding["bound"]
    assert checked.formal.type_checked and checked.formal.candidate_bound and checked.formal.derivative_bound
    assert checked.proof_scope.retained_derivative_binding == "BOUND"


def test_wrong_candidate_stays_numerically_refuted(selector_request, tmp_path):
    spec, _, result, law = selector_request
    wrong = Mul((Const(Fraction(-1)), result.candidate_node))
    checked = run(spec, laws=[law], artifact_dir=tmp_path / "wrong-candidate",
                  candidate_override=wrong, skip_formal=True, skip_continuous=True)
    assert checked.numerical.status == "FAIL", checked.to_dict()
    assert checked.verdict == "NUMERICAL_VERIFICATION_FAILED"


def test_missing_uniqueness_keeps_the_route_closed(selector_request, tmp_path):
    spec, route, result, law = selector_request
    params = spec.estimand.params
    bare = ProblemSpec.from_dict({
        "estimand": {"kind": "optimal_rule_value", "outcome": params["outcome"],
                     "treatment": params["treatment"], "covariate": params["covariate"],
                     "levels": [str(level) for level in params["levels"]], "hypotheses": []},
        "model": {"kind": "nonparametric", "observation": list(spec.model.observation)}})
    bare.validate()
    assert not route.applies(bare, result.candidate_node)
    assert "unique_argmax_almost_surely is not declared" in route.why_not(bare, result.candidate_node)
    tied = DiscreteLaw(law.coords, law.support,
                       tuple(Fraction(1, len(law.support)) for _ in law.support), "tied-arms")
    checked = run(bare, laws=[tied], artifact_dir=tmp_path / "tied",
                  skip_formal=True, skip_continuous=True)
    assert checked.numerical.status == "FAIL", checked.to_dict()
    assert checked.verdict == "NUMERICAL_VERIFICATION_FAILED"
