"""Independent exact trajectory oracle; development controls, not EIF proofs.

The oracle reads original JSON tables and independently enumerates COMPLETE
trajectories, then marginalizes to histories. It does not use the production
contract compiler, increment calculation, target evaluator or frontier walk.
"""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product

import pytest

from autoeif.numeric import DiscreteLaw
from autoeif.sampling_finite import evaluate_finite_history
from autoeif.sampling_finite_contract import (
    FiniteHistoryContractError,
    FiniteHistoryResourceLimit,
)
from autoeif.spec import ProblemSpec

PX = {0: F(2, 3), 1: F(1, 3)}
MEANS = {(0, 0): F(1, 4), (0, 1): F(1, 2),
         (1, 0): F(1, 2), (1, 1): F(3, 4)}


def _input(policy="iid", wrong_nuisance=False, horizon=2):
    behavior, nuisance = [], []
    for t in range(1, horizon + 1):
        for history in product(tuple(product((0, 1), repeat=3)), repeat=t - 1):
            for x in (0, 1):
                p1 = F(1, 2)
                if history and policy == "outcome":
                    p1 = F(1, 4) + F(history[-1][2], 2)
                if history and policy == "context_history":
                    p1 = F(1, 4) + F(x + int(history[-1][1] == history[-1][2]), 4)
                behavior.append({"round": t, "history": [list(z) for z in history],
                                 "x": x, "probabilities": [str(1 - p1), str(p1)]})
            values = []
            for x, a in product((0, 1), repeat=2):
                value = F(0)
                if wrong_nuisance and history:
                    value = F(3 * x - 5 * a + sum(z[2] for z in history), 7)
                values.append({"x": x, "a": a, "value": str(value)})
            nuisance.append({"round": t, "history": [list(z) for z in history],
                             "values": values})
    return {
        "estimand": {"kind": "trajectory_policy_value", "stages": [["X", "A", "Y"]],
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"]},
        "sampling_design": {
            "kind": "iid" if policy == "iid" else "adaptive",
            "observation_unit": "round", "history": ["past_X", "past_A", "past_Y"],
            "filtration": ["H_previous", "H_current"], "reveal_order": ["X", "A", "Y"],
            "policy": {"kind": "fixed" if policy == "iid" else "adaptive",
                       "predictable": True, "definition": {
                           "kind": "finite_history_v1",
                           "roles": {"context": "X", "action": "A", "outcome": "Y"},
                           "levels": {k: [0, 1] for k in ("context", "action", "outcome")},
                           "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                           "target_policy": {"id": "eta", "rows": [
                               {"x": 0, "probabilities": ["2/3", "1/3"]},
                               {"x": 1, "probabilities": ["1/3", "2/3"]}]},
                           "behavior": behavior, "nuisance": nuisance}},
            "propensity": {"knowledge": "known", "recorded": True},
            "positivity": {"declared": True, "lower_bound": "1/4"},
            "stationarity": "stationary", "horizon": {"kind": "fixed", "value": horizon},
            "stopping": {"kind": "fixed_horizon"}},
        "inference_request": {"mode": "conditional_centering"},
    }


def _definition(data):
    return data["sampling_design"]["policy"]["definition"]


def _law(px=PX, means=MEANS, observational_p1=F(1, 2)):
    # This A mechanism identifies q; it is NOT the experimental behavior map.
    atoms = tuple(product(px, sorted({a for _, a in means}), (0, 1)))
    actions = sorted({a for _, a in means})
    masses = tuple(px[x] * (observational_p1 if a == actions[1] else 1 - observational_p1)
                   * (means[x, a] if y else 1 - means[x, a]) for x, a, y in atoms)
    return DiscreteLaw(("X", "A", "Y"), atoms, masses, "independent-oracle-population")


def _oracle(data, px=PX, means=MEANS, *, mutation=None):
    """Integrate full trajectory likelihoods; mutations are negative controls."""
    d = _definition(data)
    xs, actions, ys = (tuple(map(F, d["levels"][key]))
                       for key in ("context", "action", "outcome"))
    eta = {(F(row["x"]), a): F(p) for row in d["target_policy"]["rows"]
           for a, p in zip(actions, row["probabilities"])}
    behavior = {(row["round"], tuple(tuple(map(F, z)) for z in row["history"]), F(row["x"])):
                dict(zip(actions, map(F, row["probabilities"]))) for row in d["behavior"]}
    nuisance = {(row["round"], tuple(tuple(map(F, z)) for z in row["history"])):
                {(F(v["x"]), F(v["a"])): F(v["value"]) for v in row["values"]}
                for row in d["nuisance"]}
    target = sum(px[x] * eta[x, a] * means[x, a] for x in xs for a in actions)
    horizon = data["sampling_design"]["horizon"]["value"]
    sums = {}
    for path in product(tuple(product(xs, actions, ys)), repeat=horizon):
        likelihood = F(1)
        for j, (x, a, y) in enumerate(path):
            pi = behavior[j + 1, path[:j], x][a]
            if mutation == "frozen_actions":
                pi = behavior[1, (), x][a]
            likelihood *= px[x] * pi * (means[x, a] if y else 1 - means[x, a])
        if not likelihood:
            continue
        for j, (x, a, y) in enumerate(path):
            t, history = j + 1, path[:j]
            estimates = nuisance[t, history]
            if mutation == "future_y":
                estimates = {(xx, aa): y for xx in xs for aa in actions}
            augmentation = sum(eta[x, aa] * estimates[x, aa] for aa in actions)
            denominator = behavior[t, history, x][a]
            if mutation == "wrong_propensity":
                denominator = F(1, 2)
            weight = eta[x, a] / denominator
            if mutation == "omit_weight":
                weight = F(1)
            if mutation == "omit_augmentation":
                augmentation = F(0)
            center = target
            if mutation == "omit_center":
                center = F(0)
            if mutation == "context_center":
                center = sum(eta[x, aa] * means[x, aa] for aa in actions)
            increment = weight * (y - estimates[x, a]) + augmentation - center
            row = sums.setdefault((t, history), [F(0), F(0), F(0), {}])
            row[0] += likelihood
            row[1] += likelihood * increment
            row[2] += likelihood * increment ** 2
            cx = row[3].setdefault(x, [F(0), F(0), F(0)])
            cx[0] += likelihood
            cx[1] += likelihood * increment
            cx[2] += likelihood * increment ** 2
    nodes = {}
    for key, (reach, first, second, contexts) in sums.items():
        nodes[key] = (reach, first / reach, second / reach,
                      {x: (mass / reach, mean / mass, square / mass)
                       for x, (mass, mean, square) in contexts.items()})
    return target, nodes


def _observed(result):
    return {(node.round, node.history): (
        node.reach_probability, node.increment_mean, node.second_moment,
        {cx.x: (cx.probability, cx.increment_mean, cx.second_moment)
         for cx in node.context_moments}) for node in result.nodes}


def _check(data, px=PX, means=MEANS, observational_p1=F(1, 2)):
    result = evaluate_finite_history(ProblemSpec.from_dict(data), _law(px, means, observational_p1))
    target, expected = _oracle(data, px, means)
    assert result.status == "PASS" and result.target == target
    assert _observed(result) == expected
    assert all(node.increment_mean == 0 for node in result.nodes)
    for t in range(1, data["sampling_design"]["horizon"]["value"] + 1):
        assert sum(node.reach_probability for node in result.nodes if node.round == t) == 1
    return result


@pytest.mark.parametrize("policy", ["iid", "outcome", "context_history"])
@pytest.mark.parametrize("wrong_nuisance", [False, True])
def test_complete_trajectory_oracle_matches_every_conditional_moment(policy, wrong_nuisance):
    result = _check(_input(policy, wrong_nuisance, horizon=3 if policy != "iid" else 2))
    assert result.target == F(4, 9)
    assert len(result.nodes) == (9 if policy == "iid" else 73)
    for node in result.nodes:
        assert {cx.x: cx.increment_mean for cx in node.context_moments} == {
            F(0): F(-1, 9), F(1): F(2, 9)}


@pytest.mark.parametrize("change", ["contexts", "outcomes", "both"])
def test_perturbed_population_reexecutes_the_same_history_policy(change):
    data = _input("context_history", True, horizon=3)
    frozen = deepcopy(data)
    px = {0: F(3, 5), 1: F(2, 5)} if change != "outcomes" else PX
    means = {key: (value + F(1, 2)) / 2 for key, value in MEANS.items()} if change != "contexts" else MEANS
    baseline = _check(data)
    changed = _check(data, px, means)
    assert data == frozen
    assert changed.target != baseline.target
    assert changed.law_sha256 != baseline.law_sha256
    assert changed.source_spec_sha256 == baseline.source_spec_sha256
    assert changed.sampling_design_sha256 == baseline.sampling_design_sha256
    assert any(a.reach_probability != b.reach_probability
               for a, b in zip(changed.nodes, baseline.nodes))


def test_observational_action_mechanism_is_not_the_experimental_propensity():
    data = _input("outcome", True)
    uniform = _check(data)
    unequal = _check(data, observational_p1=F(1, 3))
    assert uniform.target == unequal.target and _observed(uniform) == _observed(unequal)
    assert uniform.law_sha256 != unequal.law_sha256


@pytest.mark.parametrize("mutation", ["wrong_propensity", "omit_weight", "omit_augmentation",
                                      "omit_center", "context_center"])
def test_independent_oracle_rejects_algebraic_mutations(mutation):
    data = _input("context_history", True)
    result = _check(data)
    _, wrong = _oracle(data, mutation=mutation)
    assert wrong != _observed(result)
    if mutation == "context_center":
        # A wrong context-specific center can still pass the pre-context mean
        # gate, so check the correct NONZERO context moments and second moments.
        assert all(row[1] == 0 for row in wrong.values())
        assert all(cx[1] == 0 for row in wrong.values() for cx in row[3].values())
    else:
        assert any(row[1] != 0 for row in wrong.values())


def test_future_y_leakage_has_the_authorized_nonzero_bias():
    data = _input()
    result = _check(data)
    _, leaked = _oracle(data, mutation="future_y")
    assert all(row[1] == F(1, 72) for row in leaked.values())
    assert leaked != _observed(result)
    _definition(data)["nuisance"][0]["current_Y"] = "observed outcome"
    with pytest.raises(FiniteHistoryContractError, match="unknown keys"):
        evaluate_finite_history(ProblemSpec.from_dict(data), _law())


def test_frozen_action_likelihood_is_detected_at_adaptive_history_nodes():
    data = _input("outcome", True, horizon=3)
    result = _check(data)
    _, frozen = _oracle(data, mutation="frozen_actions")
    actual = _observed(result)
    assert any(frozen[key][0] != actual[key][0] for key in actual)
    assert any(row[1] != 0 for row in frozen.values())


def test_action_relabeling_preserves_target_history_masses_and_moments():
    data = _input("context_history", True)
    original = _check(data)
    mapping = {0: 7, 1: -2}
    d = _definition(data)
    d["levels"]["action"] = [mapping[a] for a in d["levels"]["action"]]
    for row in d["behavior"] + d["nuisance"]:
        for triple in row["history"]:
            triple[1] = mapping[triple[1]]
    for row in d["nuisance"]:
        for entry in row["values"]:
            entry["a"] = mapping[entry["a"]]
    means = {(x, mapping[a]): value for (x, a), value in MEANS.items()}
    renamed = _check(data, means=means)
    actual = _observed(renamed)
    for (t, history), expected in _observed(original).items():
        transformed = tuple((x, F(mapping[a]), y) for x, a, y in history)
        assert actual[t, transformed] == expected
    assert renamed.target == original.target
    assert renamed.source_spec_sha256 != original.source_spec_sha256


@pytest.mark.parametrize("change", ["fixed_lie", "horizon", "exploration", "drift"])
def test_design_mutations_do_not_acquire_exact_check_success(change):
    data = _input("outcome", horizon=3)
    design = data["sampling_design"]
    if change == "fixed_lie":
        design["policy"]["kind"] = "fixed"
    elif change == "horizon":
        design["stopping"]["kind"] = "optional"
    elif change == "exploration":
        _definition(data)["behavior"][0]["probabilities"] = ["7/8", "1/8"]
    else:
        _definition(data)["regime"]["outcomes"] = "time_varying"
    with pytest.raises(FiniteHistoryContractError):
        evaluate_finite_history(ProblemSpec.from_dict(data), _law())


def test_horizon_three_resource_limit_is_not_a_mathematical_failure():
    data = _input("outcome", horizon=3)
    with pytest.raises(FiniteHistoryResourceLimit):
        evaluate_finite_history(ProblemSpec.from_dict(data), _law(), max_leaves=511)
    result = _check(data)
    assert result.declared_terminal_leaves == result.terminal_leaves == 512
    assert result.conditional_centering_established
    assert not result.design_validity_established
    assert not result.sequential_efficiency_established
    assert not result.clt_established and not result.ci_validity_established
