"""Original-target and complete-trajectory tests without production target oracles."""
import copy
import json
import os
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import pytest

from autoeif.numeric import DiscreteLaw
from autoeif.sampling_experiment import FiniteExperimentBudget, FiniteExperimentError
from autoeif.sampling_finite_contract import FiniteHistoryContractError, FiniteHistoryResourceLimit
from autoeif.sampling_predictable import (
    PredictableComponent,
    PredictableFunctional,
    evaluate_predictable_functional,
    predictable_score_contract,
    replay_predictable_functional,
    solve_predictable_riesz,
)
from autoeif.spec import ProblemSpec
from autoeif.target import Node

BUDGET = FiniteExperimentBudget(max_leaves=1024, max_basis=16, max_gram_work=30000)
CELLS = tuple(product((F(0), F(1)), repeat=3))


def _source(horizon, eta, *, policy="outcome"):
    behavior, nuisance = [], []
    for t in range(1, horizon + 1):
        for history in product(CELLS, repeat=t - 1):
            for x in (0, 1):
                pi = F(1, 2)
                if history and policy == "outcome":
                    pi = F(1, 4) + history[-1][2] / 2
                if history and policy == "context":
                    pi = F(1 + x + int(history[-1][1] == history[-1][2]), 4)
                behavior.append({"round": t, "history": [list(map(str, row)) for row in history],
                                 "x": x, "probabilities": [str(1 - pi), str(pi)]})
            nuisance.append({"round": t, "history": [list(map(str, row)) for row in history],
                             "values": [{"x": x, "a": a, "value": str(F(t + x - 3 * a, 7))}
                                        for x, a in product((0, 1), repeat=2)]})
    return {
        "estimand": {"kind": "trajectory_policy_value", "stages": [["X", "A", "Y"]],
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"]},
        "sampling_design": {
            "kind": "adaptive" if policy != "iid" else "iid", "observation_unit": "round",
            "history": ["past_X", "past_A", "past_Y"], "filtration": ["past", "current"],
            "reveal_order": ["X", "A", "Y"],
            "policy": {"kind": "adaptive" if policy != "iid" else "fixed", "predictable": True,
                       "definition": {
                           "kind": "finite_history_v1", "roles": {"context": "X", "action": "A", "outcome": "Y"},
                           "levels": {key: [0, 1] for key in ("context", "action", "outcome")},
                           "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                           "target_policy": {"id": "eta", "rows": [
                               {"x": x, "probabilities": [str(1 - eta[x]), str(eta[x])]} for x in (0, 1)]},
                           "behavior": behavior, "nuisance": nuisance}},
            "propensity": {"knowledge": "known", "recorded": True},
            "positivity": {"declared": True, "lower_bound": "1/4"},
            "stationarity": "stationary", "horizon": {"kind": "fixed", "value": horizon},
            "stopping": {"kind": "fixed_horizon"}},
    }


def _law(setting=0, assignment=F(2, 5)):
    px1 = (F(1, 3), F(3, 5), F(2, 7))[setting]
    qs = ((F(1, 4), F(1, 2), F(1, 2), F(3, 4)),
          (F(1, 5), F(2, 3), F(3, 7), F(4, 5)),
          (F(3, 8), F(1, 4), F(2, 5), F(7, 8)))[setting]
    p = {F(0): 1 - px1, F(1): px1}
    q = {(x, a, y): qs[int(2 * x + a)] if y else 1 - qs[int(2 * x + a)] for x, a, y in CELLS}
    law = DiscreteLaw(("X", "A", "Y"), CELLS, tuple(
        p[x] * (assignment if a else 1 - assignment) * q[x, a, y] for x, a, y in CELLS), "independent kernels")
    return law, p, q


def _functional(horizon=2, policy="outcome", expression=None):
    etas = ((F(1, 3), F(2, 3)), (F(3, 4), F(1, 4)))
    components = tuple(PredictableComponent(name, ProblemSpec.from_dict(_source(horizon, eta, policy=policy)))
                       for name, eta in zip(("left", "right"), etas))
    expression = expression or Node("div", (Node("pow", (Node("ref", name="left"),), power=2),
                                          Node("ref", name="right")))
    return PredictableFunctional(components, expression)


def _target(p, q, eta):
    return sum((p[x] * (eta[int(x)] if a else 1 - eta[int(x)]) * q[x, a, y] * y
                for x, a, y in CELLS), F(0))


@pytest.mark.parametrize("horizon", [1, 2, 3])
@pytest.mark.parametrize("setting", [0, 1, 2])
@pytest.mark.parametrize("policy", ["outcome", "context"])
def test_original_composed_target_and_full_experiment_scores(horizon, setting, policy):
    functional = _functional(horizon, policy)
    law, p, q = _law(setting)
    result = evaluate_predictable_functional(functional, law, budget=BUDGET)
    left_eta, right_eta = (F(1, 3), F(2, 3)), (F(3, 4), F(1, 4))
    left, right = _target(p, q, left_eta), _target(p, q, right_eta)
    assert result.ok and result.target == left**2 / right
    assert result.retained_derivative_mean == 0
    assert result.retained_derivative_pairing_residuals == (0,) * 5
    assert result.partials == (2 * left / right, -left**2 / right**2)
    base, representation = result.components[0], result.representation
    assert len(base.trajectories) == 8**horizon and len(base.basis) == 5
    definition = functional.components[0].source.sampling_design.policy.definition.to_dict()
    pi = {(r["round"], tuple(tuple(map(F, c)) for c in r["history"]), F(r["x"])):
          tuple(map(F, r["probabilities"])) for r in definition["behavior"]}
    if horizon > 1:
        # There are genuinely different assignments at equal rounds/contexts.
        assert len({pi[2, history, F(0)] for history in product(CELLS, repeat=1)}) > 1
    for trajectory, candidate in zip(base.trajectories, representation.candidate):
        weight = F(1)
        for t, (x, a, y) in enumerate(trajectory.history, 1):
            weight *= p[x] * pi[t, trajectory.history[:t - 1], x][int(a)] * q[x, a, y]
        assert trajectory.probability == weight
        assert candidate == sum((beta * score for beta, score in zip(representation.coefficients, trajectory.scores)), F(0))
    for i, direction in enumerate(base.basis):
        u, v = dict(zip((F(0), F(1)), direction.u)), dict(zip(CELLS, direction.v))
        dl = sum((p[x] * (left_eta[int(x)] if a else 1 - left_eta[int(x)])
                  * q[x, a, y] * y * (u[x] + v[x, a, y]) for x, a, y in CELLS), F(0))
        dr = sum((p[x] * (right_eta[int(x)] if a else 1 - right_eta[int(x)])
                  * q[x, a, y] * y * (u[x] + v[x, a, y]) for x, a, y in CELLS), F(0))
        independent_action = 2 * left / right * dl - left**2 / right**2 * dr
        assert representation.target_actions[i] == independent_action
        assert sum((t.probability * candidate * t.scores[i] for t, candidate in
                    zip(base.trajectories, representation.candidate)), F(0)) == independent_action
        for trajectory in base.trajectories:
            assert trajectory.scores[i] == sum(u[x] + v[x, a, y] for x, a, y in trajectory.history)
        # Independently evaluate the ORIGINAL composed target at legal paths.
        errors = []
        for step in (F(1, 128), F(1, 256)):
            assert step < direction.local_radius
            plusp = {x: mass * (1 + step * u[x]) for x, mass in p.items()}
            minusp = {x: mass * (1 - step * u[x]) for x, mass in p.items()}
            plusq = {c: mass * (1 + step * v[c]) for c, mass in q.items()}
            minusq = {c: mass * (1 - step * v[c]) for c, mass in q.items()}
            positive = _target(plusp, plusq, left_eta)**2 / _target(plusp, plusq, right_eta)
            negative = _target(minusp, minusq, left_eta)**2 / _target(minusp, minusq, right_eta)
            errors.append(abs((positive - negative) / (2 * step) - independent_action))
        assert errors[1] <= errors[0]
        if errors[0]:
            assert errors[1] < errors[0] / 3
    report = result.to_dict()
    assert report["verification_status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert not any(report[k] for k in ("formally_verified", "sequential_efficiency_established", "iid_eif_established",
                                       "design_validity_established", "clt_established", "ci_validity_established", "anytime_valid"))
    assert report["formal_verification"]["status"] == "FORMAL_VERIFICATION_UNSUPPORTED"


def test_assignment_carrier_probabilities_do_not_enter_actual_experiment_or_target():
    functional = _functional(3)
    a = evaluate_predictable_functional(functional, _law(1, F(1, 9))[0], budget=BUDGET)
    b = evaluate_predictable_functional(functional, _law(1, F(7, 8))[0], budget=BUDGET)
    assert a.target == b.target and a.representation == b.representation
    assert a.components[0].trajectories == b.components[0].trajectories
    assert a.to_dict()["binding_sha256"] != b.to_dict()["binding_sha256"]


def test_iid_information_scaling_and_single_component_backward_compatibility():
    one = evaluate_predictable_functional(_functional(1, "iid"), _law()[0], budget=BUDGET)
    lookup = {t.history[0]: value for t, value in zip(one.components[0].trajectories, one.representation.candidate)}
    for horizon in (2, 3):
        many = evaluate_predictable_functional(_functional(horizon, "iid"), _law()[0], budget=BUDGET)
        assert many.representation.variance == one.representation.variance / horizon
        assert all(value == sum(lookup[c] for c in t.history) / horizon
                   for t, value in zip(many.components[0].trajectories, many.representation.candidate))
    functional = _functional()
    single = PredictableFunctional(functional.components[:1], Node("ref", name="left"))
    result = evaluate_predictable_functional(single, _law()[0], budget=BUDGET)
    assert result.target == result.components[0].target
    assert result.representation.candidate == tuple(t.candidate for t in result.components[0].trajectories)


def test_candidate_missing_chain_term_wrong_action_and_corrupt_gram_have_controls():
    result = evaluate_predictable_functional(_functional(3, "context"), _law(1)[0], budget=BUDGET)
    base, representation = result.components[0], result.representation
    # Dropping the denominator's derivative is a wrong but plausible chain rule.
    wrong_actions = tuple(result.partials[0] * b.target_action for b in base.basis)
    wrong = solve_predictable_riesz(base, wrong_actions)
    assert wrong.ok and wrong.candidate != representation.candidate
    assert any(a != b for a, b in zip(wrong.target_actions, representation.target_actions))
    assert any(sum((t.probability * candidate * t.scores[i] for t, candidate in
                    zip(base.trajectories, wrong.candidate)), F(0)) != representation.target_actions[i] for i in range(5))
    wrong_candidate = tuple(value + 1 for value in representation.candidate)
    assert sum((t.probability * value for t, value in zip(base.trajectories, wrong_candidate)), F(0)) == 1
    damaged = replace(base, gram=tuple(tuple(v + (1 if i == j == 0 else 0) for j, v in enumerate(row))
                                      for i, row in enumerate(base.gram)))
    with pytest.raises(FiniteExperimentError, match="Gram"):
        solve_predictable_riesz(damaged, representation.target_actions)
    with pytest.raises(FiniteExperimentError, match="exact immutable"):
        solve_predictable_riesz(base, (True,) * 5)


@pytest.mark.parametrize("mutation", ["candidate", "derivative", "source", "partial", "status", "expression"])
def test_strict_source_derivative_candidate_replay_binding(mutation):
    result = evaluate_predictable_functional(_functional(), _law()[0], budget=BUDGET)
    report = result.to_dict()
    assert replay_predictable_functional(report, budget=BUDGET).representation == result.representation
    if mutation == "candidate":
        report["representation"]["candidate"][0] = "999"
    elif mutation == "derivative":
        report["representation"]["target_actions"][0] = "999"
    elif mutation == "source":
        report["components"][1]["experiment"]["source_spec"]["sampling_design"]["horizon"]["value"] = 3
    elif mutation == "partial":
        report["partials"][0] = "999"
    elif mutation == "expression":
        report["expression"] = {"op": "ref", "name": "right"}
    else:
        report["formally_verified"] = True
    with pytest.raises((FiniteExperimentError, FiniteHistoryContractError)):
        replay_predictable_functional(report, budget=BUDGET)


@pytest.mark.parametrize("mutation", ["unknown", "estimated", "future", "stopping", "drift", "positivity", "law_policy", "different_horizon"])
def test_assumption_failures_are_explicit_refusals(mutation):
    functional = _functional()
    sources = [_source(2, eta) for eta in ((F(1, 3), F(2, 3)), (F(3, 4), F(1, 4)))]
    design = sources[1]["sampling_design"]
    if mutation in {"unknown", "estimated"}:
        design["propensity"]["knowledge"] = mutation
    elif mutation == "future":
        design["policy"]["predictable"] = False
    elif mutation == "stopping":
        design["stopping"] = {"kind": "optional"}
    elif mutation == "drift":
        design["stationarity"] = "nonstationary"
    elif mutation == "positivity":
        design["policy"]["definition"]["behavior"][0]["probabilities"] = ["0", "1"]
    elif mutation == "law_policy":
        # A data-dependent probability plugged in as known is unsupported;
        # the closed table grammar cannot accept a current-law policy expression.
        design["policy"]["definition"]["depends_on_current_law"] = True
    else:
        sources[1] = _source(3, (F(3, 4), F(1, 4)))
    with pytest.raises(ValueError):
        changed = replace(functional, components=tuple(PredictableComponent(name, ProblemSpec.from_dict(source))
                                                       for name, source in zip(("left", "right"), sources)))
        evaluate_predictable_functional(changed, _law()[0], budget=BUDGET)


def test_changed_actual_policy_refused_but_irrelevant_past_nuisances_can_differ():
    functional = _functional()
    changed = _source(2, (F(3, 4), F(1, 4)), policy="context")
    mismatch = replace(functional, components=(functional.components[0], PredictableComponent("right", ProblemSpec.from_dict(changed))))
    with pytest.raises(FiniteExperimentError, match="same actual predictable experiment"):
        evaluate_predictable_functional(mismatch, _law()[0], budget=BUDGET)
    changed = _source(2, (F(3, 4), F(1, 4)))
    changed["sampling_design"]["policy"]["definition"]["nuisance"][0]["values"][0]["value"] = "999"
    nuisance = replace(functional, components=(functional.components[0], PredictableComponent("right", ProblemSpec.from_dict(changed))))
    a = evaluate_predictable_functional(functional, _law()[0], budget=BUDGET)
    b = evaluate_predictable_functional(nuisance, _law()[0], budget=BUDGET)
    assert a.representation == b.representation


def test_zero_denominators_cancelled_forms_and_resource_limits_refuse():
    functional = _functional()
    zero = Node("sub", (Node("ref", name="left"), Node("ref", name="left")))
    for expression in (Node("div", (zero, zero)), Node("pow", (zero,), power=-1)):
        with pytest.raises(FiniteExperimentError, match="denominator is zero"):
            evaluate_predictable_functional(replace(functional, expression=expression), _law()[0], budget=BUDGET)
    with pytest.raises(FiniteHistoryResourceLimit, match="aggregate"):
        evaluate_predictable_functional(functional, _law()[0], budget=replace(BUDGET, max_leaves=64))
    with pytest.raises(FiniteHistoryResourceLimit, match="aggregate.*Gram"):
        evaluate_predictable_functional(functional, _law()[0], budget=replace(BUDGET, max_gram_work=1600))
    with pytest.raises(FiniteExperimentError, match="composition"):
        evaluate_predictable_functional(replace(functional, components=(functional.components[0], functional.components[0])), _law()[0], budget=BUDGET)
    with pytest.raises(FiniteExperimentError, match="operator"):
        evaluate_predictable_functional(replace(functional, expression=Node("coord", name="left")), _law()[0], budget=BUDGET)
    report = evaluate_predictable_functional(functional, _law()[0], budget=BUDGET).to_dict()
    adequate = replace(BUDGET, max_leaves=2048, max_gram_work=60000)
    assert replay_predictable_functional(copy.deepcopy(report), budget=adequate).ok


def test_independent_retained_derivative_and_finite_score_binding():
    from autoeif.ir import Add, Const, Mul, Obs

    functional = _functional(2, "context")
    result = evaluate_predictable_functional(functional, _law(2)[0], budget=BUDGET)
    base = result.components[0]
    assert result.retained_derivative != result.representation.candidate
    definition = functional.components[0].source.sampling_design.policy.definition.to_dict()
    pi = {(r["round"], tuple(tuple(map(F, c)) for c in r["history"]), F(r["x"])):
          tuple(map(F, r["probabilities"])) for r in definition["behavior"]}
    etas = ((F(1, 3), F(2, 3)), (F(3, 4), F(1, 4)))
    for trajectory, retained in zip(base.trajectories, result.retained_derivative):
        independent = F(0)
        for partial, component, eta in zip(result.partials, result.components, etas):
            value = sum(((eta[int(x)] if a else 1 - eta[int(x)])
                         / pi[t, trajectory.history[:t-1], x][int(a)] * y - component.target
                         for t, (x, a, y) in enumerate(trajectory.history, 1)), F(0)) / 2
            independent += partial * value
        assert retained == independent
    contract = predictable_score_contract(result)
    assert len(contract.observation_order) == 64
    assert contract.center == tuple(row.probability for row in base.trajectories)
    assert contract.candidates != contract.retained_derivatives
    assert contract.span_weights == (result.representation.coefficients,)
    for i, row in enumerate(contract.noise_covariance):
        for j, value in enumerate(row):
            assert value == (contract.center[i] if i == j else 0) - contract.center[i] * contract.center[j]
    def evaluate(node, observations):
        if isinstance(node, Const):
            return node.value
        if isinstance(node, Obs):
            return observations[node.name]
        if isinstance(node, Add):
            return sum((evaluate(arg, observations) for arg in node.args), F(0))
        if isinstance(node, Mul):
            answer = F(1)
            for arg in node.args:
                answer *= evaluate(arg, observations)
            return answer
        raise AssertionError(type(node))
    for i in (0, 7, 31, 63):
        observation = {name: F(j == i) for j, name in enumerate(contract.observation_order)}
        assert evaluate(contract.candidates[0], observation) == result.representation.candidate[i]
        assert evaluate(contract.retained_derivatives[0], observation) == result.retained_derivative[i]
    tampered = replace(result, retained_derivative_pairing_residuals=(F(1),) * 5)
    with pytest.raises(FiniteExperimentError, match="passing source-bound"):
        predictable_score_contract(tampered)
    corrupt_representation = replace(result.representation, candidate=tuple(-v for v in result.representation.candidate))
    with pytest.raises(FiniteExperimentError, match="saved.*fresh evaluation"):
        predictable_score_contract(replace(result, representation=corrupt_representation))
    larger = evaluate_predictable_functional(_functional(3), _law()[0], budget=BUDGET)
    with pytest.raises(FiniteHistoryResourceLimit, match="certificate.*engineering"):
        predictable_score_contract(larger)


def _small_adaptive_result():
    """One context, two actions/outcomes, history-dependent horizon two: 16 leaves."""
    sources = []
    for eta in ((F(1, 3), F(2, 3)), (F(3, 4), F(1, 4))):
        source = _source(2, eta)
        definition = source["sampling_design"]["policy"]["definition"]
        definition["levels"]["context"] = [0]
        definition["target_policy"]["rows"] = definition["target_policy"]["rows"][:1]
        definition["behavior"] = [r for r in definition["behavior"]
                                  if r["x"] == 0 and all(F(c[0]) == 0 for c in r["history"])]
        definition["nuisance"] = [r for r in definition["nuisance"] if all(F(c[0]) == 0 for c in r["history"])]
        for row in definition["nuisance"]:
            row["values"] = [v for v in row["values"] if v["x"] == 0]
        sources.append(ProblemSpec.from_dict(source))
    functional = _functional()
    functional = replace(functional, components=tuple(PredictableComponent(name, source)
                                                      for name, source in zip(("left", "right"), sources)))
    law, p, _ = _law(1)
    selected = [(point, mass / p[0]) for point, mass in zip(law.support, law.probs) if point[0] == 0]
    law = DiscreteLaw(law.coords, tuple(c for c, _ in selected), tuple(w for _, w in selected), "one-context adaptive")
    return evaluate_predictable_functional(functional, law, budget=BUDGET)


@pytest.mark.formal_resource
@pytest.mark.parametrize("mutation", ["none", "candidate", "retained_derivative"])
def test_real_lean_adaptive_declared_score_span_and_independent_controls(tmp_path, mutation):
    from autoeif.formal.config import DEFAULT_CONFIG
    from autoeif.formal.finite_score_codegen import finite_score_artifact
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact
    from autoeif.ir import Const, Mul

    if not any(os.environ.get(name) == "1" for name in ("REQUIRE_LEAN", "AUTOEIF_REQUIRE_LEAN", "ENABLE_LEAN")):
        pytest.skip("real Lean run: set REQUIRE_LEAN=1 (or AUTOEIF_REQUIRE_LEAN=1) and provide the pinned Lean environment")
    assert DEFAULT_CONFIG.available(), "required pinned Lean environment is unavailable"
    contract = predictable_score_contract(_small_adaptive_result())
    assert len(contract.center) == 16 and len(contract.score_coefficients) == 2
    assert contract.candidates != contract.retained_derivatives
    if mutation == "candidate":
        contract = replace(contract, candidates=(Mul((Const(F(-1)), contract.candidates[0])),))
    elif mutation == "retained_derivative":
        contract = replace(contract, retained_derivatives=(Mul((Const(F(-1)), contract.retained_derivatives[0])),))
    artifact = finite_score_artifact(contract)
    result = check_artifact(
        artifact.source, artifact.theorem_name, tmp_path / f"adaptive_{mutation}.lean", timeout=1800,
        expected_type=artifact.expected_type, candidate_binding=artifact.candidate_binding,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
        prelude_pins=artifact.prelude_pins, statement_names=artifact.statement_names)
    (tmp_path / f"adaptive_{mutation}.json").write_text(json.dumps({**result.to_dict(), "stdout": result.stdout,
                                                                  "stderr": result.stderr}, indent=2), encoding="utf-8")
    diagnostic = f"{result.to_dict()}\n{result.stdout}\n{result.stderr}"
    if mutation == "none":
        assert result.status == "VERIFIED", diagnostic
        assert result.type_checked and result.candidate_bound and result.derivative_bound and result.contained
        assert set(result.axioms) <= STANDARD_AXIOMS
    else:
        assert result.status == "PROOF_FAILED", diagnostic
        assert result.returncode != 0 and "unsolved goals" in diagnostic
        for malformed in ("unknown identifier", "failed to synthesize", "maximum number of heartbeats", "timeout"):
            assert malformed not in diagnostic.lower(), diagnostic
