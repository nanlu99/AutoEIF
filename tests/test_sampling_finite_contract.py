"""Finite-history parser controls only: no target, candidate or experiment run."""
import copy
import json
from dataclasses import FrozenInstanceError
from fractions import Fraction as F
from itertools import product

import pytest

from autoeif import sampling_finite_contract as finite
from autoeif.sampling_design import assess_design, parse_inference_request
from autoeif.spec import ProblemSpec


def _input(horizon=2, roles=("X", "A", "Y"), *, adaptive=False):
    x_name, a_name, y_name = roles
    levels = (0, 1)
    triples = tuple(product(levels, repeat=3))
    behavior, nuisance = [], []
    for t in range(1, horizon + 1):
        for history in product(triples, repeat=t - 1):
            past = [list(triple) for triple in history]
            p1 = F(1, 4) + F(history[-1][2], 2) if adaptive and history else F(1, 2)
            for x in levels:
                behavior.append({"round": t, "history": past, "x": x,
                                 "probabilities": [str(1 - p1), str(p1)]})
            nuisance.append({"round": t, "history": past, "values": [
                {"x": x, "a": a, "value": "0"} for x, a in product(levels, repeat=2)]})
    definition = {
        "kind": "finite_history_v1",
        "roles": dict(zip(("context", "action", "outcome"), roles)),
        "levels": {key: list(levels) for key in ("context", "action", "outcome")},
        "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
        "target_policy": {"id": "eta", "rows": [
            {"x": 0, "probabilities": ["2/3", "1/3"]},
            {"x": 1, "probabilities": ["1/3", "2/3"]}]},
        "behavior": behavior, "nuisance": nuisance,
    }
    return {
        "estimand": {"kind": "trajectory_policy_value", "stages": [list(roles)],
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": list(roles)},
        "sampling_design": {
            "kind": "adaptive" if adaptive else "iid", "observation_unit": "round",
            "history": ["past_X", "past_A", "past_Y"],
            "filtration": ["H_previous", "H_current"],
            "reveal_order": [x_name, a_name, y_name],
            "policy": {"kind": "adaptive" if adaptive else "fixed", "predictable": True,
                       "definition": definition},
            "propensity": {"knowledge": "known", "recorded": True},
            "positivity": {"declared": True, "lower_bound": "1/4"},
            "stationarity": "stationary", "horizon": {"kind": "fixed", "value": horizon},
            "stopping": {"kind": "fixed_horizon"},
        },
        "inference_request": {"mode": "conditional_centering"},
    }


def _definition(data):
    return data["sampling_design"]["policy"]["definition"]


def _compile(data, **kwargs):
    return finite.compile_finite_history_contract(ProblemSpec.from_dict(data), **kwargs)


def test_first_declared_fixture_compiles_without_evaluating_or_promoting_scope():
    data = _input()
    spec = ProblemSpec.from_dict(data)
    before = assess_design(spec.sampling_design, spec.inference_request).to_dict()
    contract = finite.compile_finite_history_contract(spec)
    assert contract.roles == finite.FiniteHistoryRoles("X", "A", "Y")
    assert contract.horizon == 2 and contract.terminal_leaves == 64
    assert len(contract.behavior) == 18 and len(contract.nuisance) == 9
    assert contract.behavior[0].round == 1 and contract.behavior[0].history == ()
    assert contract.behavior[0].probabilities == (F(1, 2), F(1, 2))
    assert contract.nuisance[0].history == ()
    assert all(item.value == 0 for row in contract.nuisance for item in row.values)
    assert contract.exploration_lower_bound == F(1, 4)
    assert contract.target_table() == {
        (F(0), F(0)): F(2, 3), (F(1), F(0)): F(1, 3),
        (F(0), F(1)): F(1, 3), (F(1), F(1)): F(2, 3)}
    assert contract.to_dict() == spec.sampling_design.to_dict()
    assert contract.to_definition() == _definition(data)
    assert assess_design(spec.sampling_design, spec.inference_request).to_dict() == before
    assert not before["conditional_centering_established"]
    assert not before["policy_semantics_validated"] and not before["design_validity_established"]


def test_declared_horizon_three_adaptive_tables_fit_budget_and_cover_every_declared_history():
    contract = _compile(_input(3, adaptive=True))
    assert contract.horizon == 3 and contract.terminal_leaves == 512
    assert len(contract.behavior) == 146 and len(contract.nuisance) == 73
    assert {len(row.history) for row in contract.nuisance} == {0, 1, 2}
    assert {row.probabilities for row in contract.behavior} == {
        (F(1, 2), F(1, 2)), (F(3, 4), F(1, 4)), (F(1, 4), F(3, 4))}
    # No population law was supplied; these are declared-table, not
    # law-reachability or empirical predictability claims.


def test_contract_and_nested_tables_are_immutable_detached_and_replayable():
    data = _input()
    contract = _compile(data)
    before = hash(contract)
    with pytest.raises(FrozenInstanceError):
        contract.horizon = 7
    with pytest.raises(FrozenInstanceError):
        contract.behavior[0].x = F(99)
    detached = contract.to_dict()
    detached["policy"]["definition"]["behavior"][0]["probabilities"][0] = "99"
    table = contract.target_table()
    table[(F(0), F(0))] = F(99)
    _definition(data)["nuisance"][0]["values"][0]["value"] = "99"
    assert contract.target_table()[(F(0), F(0))] == F(2, 3)
    assert contract.nuisance[0].values[0].value == 0 and hash(contract) == before
    replay = _input()
    replay["sampling_design"] = json.loads(json.dumps(contract.to_dict(), sort_keys=True))
    assert _compile(replay) == contract


def test_renaming_observation_permutation_and_table_row_order_are_preserved():
    data = _input(roles=("W", "B", "R"))
    data["model"]["observation"] = ["R", "W", "B"]
    definition = _definition(data)
    for key in ("behavior", "nuisance"):
        definition[key].reverse()
    definition["target_policy"]["rows"].reverse()
    contract = _compile(data)
    assert contract.roles == finite.FiniteHistoryRoles("W", "B", "R")
    assert contract.to_definition() == definition
    assert contract.behavior[0].round == 2 and contract.target_policy[0].x == 1


def test_probability_vector_action_order_is_not_sorted_or_inferred():
    data = _input()
    original = _compile(data)
    definition = _definition(data)
    definition["levels"]["action"].reverse()
    changed = _compile(data)
    assert changed.levels.action == (F(1), F(0))
    assert changed.target_table() != original.target_table()
    for row in definition["target_policy"]["rows"] + definition["behavior"]:
        row["probabilities"].reverse()
    assert _compile(data).target_table() == original.target_table()


def test_arbitrary_incorrect_past_nuisance_values_are_not_probabilities_or_truth_claims():
    data = _input()
    values = _definition(data)["nuisance"][0]["values"]
    values[0]["value"], values[1]["value"] = "-7/3", 19
    assert tuple(v.value for v in _compile(data).nuisance[0].values[:2]) == (F(-7, 3), F(19))


@pytest.mark.parametrize("section", ["target_policy", "nuisance", "behavior", "regime"])
def test_schema_sections_are_explicit_without_defaults(section):
    data = _input()
    del _definition(data)[section]
    with pytest.raises(finite.FiniteHistoryContractError, match="missing keys"):
        _compile(data)


@pytest.mark.parametrize("where", ["definition", "roles", "regime", "target", "behavior", "nuisance", "value"])
def test_unknown_keys_and_future_information_are_not_interpreted(where):
    data = _input()
    d = _definition(data)
    locations = {"definition": d, "roles": d["roles"], "regime": d["regime"],
                 "target": d["target_policy"]["rows"][0], "behavior": d["behavior"][0],
                 "nuisance": d["nuisance"][0], "value": d["nuisance"][0]["values"][0]}
    locations[where]["future_Y"] = 1
    with pytest.raises(finite.FiniteHistoryContractError, match="unknown keys"):
        _compile(data)


@pytest.mark.parametrize("change", ["kind", "role", "id", "measure", "regime", "reveal", "horizon"])
def test_source_design_and_policy_alignment_is_required(change):
    data = _input()
    d = _definition(data)
    if change == "kind":
        d["kind"] = "finite_history_v2"
    elif change == "role":
        d["roles"]["action"] = "Other"
    elif change == "id":
        d["target_policy"]["id"] = "other_policy"
    elif change == "measure":
        data["estimand"]["state_measure"] = "lebesgue"
    elif change == "regime":
        d["regime"]["contexts"] = "dependent"
    elif change == "reveal":
        data["sampling_design"]["reveal_order"] = ["Y", "A", "X"]
    else:
        data["sampling_design"]["horizon"]["value"] = 3
    with pytest.raises(finite.FiniteHistoryContractError):
        _compile(data)


@pytest.mark.parametrize("which", ["target-missing", "target-duplicate", "behavior-missing",
                                    "behavior-duplicate", "nuisance-extra", "nuisance-duplicate",
                                    "value-missing", "value-duplicate", "undeclared-level"])
def test_complete_literal_coverage_rejects_missing_duplicate_and_extra_rows(which):
    data = _input()
    d = _definition(data)
    if which == "target-missing":
        d["target_policy"]["rows"].pop()
    elif which == "target-duplicate":
        d["target_policy"]["rows"][1] = copy.deepcopy(d["target_policy"]["rows"][0])
    elif which == "behavior-missing":
        d["behavior"].pop()
    elif which == "behavior-duplicate":
        d["behavior"][-1] = copy.deepcopy(d["behavior"][0])
    elif which == "nuisance-extra":
        d["nuisance"].append(copy.deepcopy(d["nuisance"][0]))
    elif which == "nuisance-duplicate":
        d["nuisance"][-1] = copy.deepcopy(d["nuisance"][0])
    elif which == "value-missing":
        d["nuisance"][0]["values"].pop()
    elif which == "value-duplicate":
        d["nuisance"][0]["values"][-1] = copy.deepcopy(d["nuisance"][0]["values"][0])
    else:
        d["behavior"][0]["x"] = 99
    with pytest.raises(finite.FiniteHistoryContractError):
        _compile(data)


@pytest.mark.parametrize("bad", [True, 0.25, "nan", "1/0", "*", "1e-3"])
@pytest.mark.parametrize("field", ["probability", "level", "nuisance"])
def test_exact_input_grammar_rejects_float_bool_text_and_wildcards(bad, field):
    data = _input()
    d = _definition(data)
    if field == "probability":
        d["behavior"][0]["probabilities"][0] = bad
    elif field == "level":
        d["levels"]["outcome"][0] = bad
    else:
        d["nuisance"][0]["values"][0]["value"] = bad
    with pytest.raises(finite.FiniteHistoryContractError):
        _compile(data)


@pytest.mark.parametrize("vector", [["-1/4", "5/4"], ["1/3", "1/3"], ["1"], ["1/8", "7/8"]])
def test_behavior_probability_normalization_dimension_and_exploration(vector):
    data = _input()
    _definition(data)["behavior"][0]["probabilities"] = vector
    with pytest.raises(finite.FiniteHistoryContractError):
        _compile(data)


@pytest.mark.parametrize("vector", [["-1/4", "5/4"], ["1/3", "1/3"], ["1"]])
def test_target_policy_also_requires_full_normalized_nonnegative_probabilities(vector):
    data = _input()
    _definition(data)["target_policy"]["rows"][0]["probabilities"] = vector
    with pytest.raises(finite.FiniteHistoryContractError):
        _compile(data)


@pytest.mark.parametrize("field,value", [("round", True), ("round", 0), ("round", 3),
                                        ("history", "*"), ("history", [[0, 0, 0]]),
                                        ("history", [[0, 0]])])
def test_initial_history_and_round_indices_are_literal_past_only(field, value):
    data = _input()
    _definition(data)["nuisance"][0][field] = value
    with pytest.raises(finite.FiniteHistoryContractError):
        _compile(data)


@pytest.mark.parametrize("change", ["unknown", "unrecorded", "unpredictable", "stopping",
                                    "stop-definition", "nonstationary", "no-positivity", "fixed-lie"])
def test_required_s0_conditions_do_not_get_defaults_or_scope_upgrades(change):
    data = _input(2, adaptive=True)
    design = data["sampling_design"]
    if change == "unknown":
        design["propensity"]["knowledge"] = "unknown"
    elif change == "unrecorded":
        design["propensity"]["recorded"] = False
    elif change == "unpredictable":
        design["policy"]["predictable"] = False
    elif change == "stopping":
        design["stopping"]["kind"] = "optional"
    elif change == "stop-definition":
        design["stopping"]["definition"] = {"rule": "not interpreted"}
    elif change == "nonstationary":
        design["stationarity"] = "nonstationary"
    elif change == "no-positivity":
        design.pop("positivity")
    else:
        design["policy"]["kind"] = "fixed"
    with pytest.raises(finite.FiniteHistoryContractError):
        _compile(data)


@pytest.mark.parametrize("cap", [True, 0, -1, 4096.0, "4096", None])
def test_leaf_budget_is_an_explicit_positive_integer(cap):
    with pytest.raises(finite.FiniteHistoryContractError, match="max_leaves"):
        _compile(_input(), max_leaves=cap)


def test_resource_refusal_precedes_cartesian_expansion_even_for_absurd_horizon(monkeypatch):
    data = _input(1)
    data["sampling_design"]["horizon"]["value"] = 10 ** 20

    def forbidden(*args, **kwargs):
        raise AssertionError("Cartesian expansion preceded the budget guard")

    monkeypatch.setattr(finite, "product", forbidden)
    with pytest.raises(finite.FiniteHistoryResourceLimit, match="engineering resource limit"):
        _compile(data)
    data["sampling_design"]["horizon"]["value"] = 3
    with pytest.raises(finite.FiniteHistoryResourceLimit, match="terminal leaves"):
        _compile(data, max_leaves=511)


def test_missing_design_and_opaque_policy_definition_remain_unsupported_not_iid():
    data = _input()
    data.pop("sampling_design")
    with pytest.raises(finite.FiniteHistoryContractError, match="explicit"):
        _compile(data)
    data = _input()
    data["sampling_design"]["policy"]["definition"] = {"source_id": "opaque"}
    with pytest.raises(finite.FiniteHistoryContractError):
        _compile(data)
    opaque = ProblemSpec.from_dict(data)
    assert not assess_design(opaque.sampling_design, parse_inference_request(None)).to_dict()[
        "policy_semantics_validated"]
