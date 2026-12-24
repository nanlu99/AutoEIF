"""Exact finite-history evaluator controls; independent oracle is separate."""
import copy
import hashlib
import json
from dataclasses import FrozenInstanceError
from fractions import Fraction as F
from itertools import product

import pytest

from autoeif.bundle import spec_record
from autoeif.numeric import DiscreteLaw
from autoeif.sampling_design import assess_design
from autoeif.sampling_finite import FiniteHistoryEvaluationError, evaluate_finite_history
from autoeif.sampling_finite_contract import FiniteHistoryContractError, FiniteHistoryResourceLimit
from autoeif.spec import ProblemSpec


def _input(horizon=2, *, adaptive=False, wrong_nuisance=False):
    triples = tuple(product((0, 1), repeat=3))
    behavior, nuisance = [], []
    for t in range(1, horizon + 1):
        for history in product(triples, repeat=t - 1):
            past = [list(item) for item in history]
            for x in (0, 1):
                p1 = F(1, 2)
                if adaptive and history:
                    p1 = F(1, 4) if (history[-1][2] + x) % 2 else F(3, 4)
                behavior.append({"round": t, "history": past, "x": x,
                                 "probabilities": [str(1 - p1), str(p1)]})
            past_sum = sum(sum(item) for item in history)
            nuisance.append({"round": t, "history": past, "values": [
                {"x": x, "a": a, "value": str(F(past_sum + 3 * x - 7 * a, 3))
                 if wrong_nuisance else "0"} for x, a in product((0, 1), repeat=2)]})
    return {
        "estimand": {"kind": "trajectory_policy_value", "stages": [["X", "A", "Y"]],
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"]},
        "sampling_design": {
            "kind": "adaptive" if adaptive else "iid", "observation_unit": "round",
            "history": ["past_X", "past_A", "past_Y"],
            "filtration": ["H_previous", "H_current"], "reveal_order": ["X", "A", "Y"],
            "policy": {"kind": "adaptive" if adaptive else "fixed", "predictable": True,
                       "definition": {
                           "kind": "finite_history_v1",
                           "roles": {"context": "X", "action": "A", "outcome": "Y"},
                           "levels": {name: [0, 1] for name in ("context", "action", "outcome")},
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


def _law(*, px0=F(2, 3), reverse_y=False, observational_a1=F(1, 2)):
    support, probs = [], []
    for x, a, y in product((0, 1), repeat=3):
        q1 = F(1 + x + a, 4)
        if reverse_y:
            q1 = 1 - q1
        support.append((F(x), F(a), F(y)))
        probs.append((px0 if x == 0 else 1 - px0)
                     * (observational_a1 if a else 1 - observational_a1)
                     * (q1 if y else 1 - q1))
    return DiscreteLaw(("X", "A", "Y"), tuple(support), tuple(probs), "control")


def _evaluate(data=None, law=None, **kwargs):
    return evaluate_finite_history(ProblemSpec.from_dict(data or _input()), law or _law(), **kwargs)


def test_first_fixture_centers_given_past_but_not_given_current_context():
    data = _input()
    spec = ProblemSpec.from_dict(data)
    before = assess_design(spec.sampling_design, spec.inference_request).to_dict()
    result = evaluate_finite_history(spec, _law())
    assert result.status == "PASS" and result.ok and result.target == F(4, 9)
    assert result.conditional_centering and result.conditional_centering_established
    assert len(result.nodes) == 9 and result.terminal_leaves == 64
    assert result.declared_terminal_leaves == 64
    assert result.nodes[0].round == 1 and result.nodes[0].history == ()
    assert result.nodes[0].reach_probability == 1
    assert {item.x: item.increment_mean for item in result.nodes[0].context_moments} == {
        F(0): F(-1, 9), F(1): F(2, 9)}
    assert all(node.increment_mean == 0 for node in result.nodes)
    assert assess_design(spec.sampling_design, spec.inference_request).to_dict() == before
    assert not before["conditional_centering_established"]
    for flag in ("design_validity_established", "sequential_efficiency_established",
                 "clt_established", "ci_validity_established"):
        assert getattr(result, flag) is False and result.to_dict()[flag] is False


def test_exact_conditional_second_moments_and_history_likelihoods():
    result = _evaluate()
    assert all(node.second_moment == F(23, 81) for node in result.nodes)
    assert {m.x: m.second_moment for m in result.nodes[0].context_moments} == {
        F(0): F(19, 81), F(1): F(31, 81)}
    for node in result.nodes[1:]:
        x, a, y = node.history[0]
        q1 = F(1 + x + a, 4)
        expected = (F(2, 3) if x == 0 else F(1, 3)) * F(1, 2) * (q1 if y else 1 - q1)
        assert node.reach_probability == expected
    assert sum(node.reach_probability for node in result.nodes if node.round == 2) == 1


def test_horizon_three_adaptive_policies_reexecute_with_wrong_past_nuisances():
    result = _evaluate(_input(3, adaptive=True, wrong_nuisance=True))
    assert result.status == "PASS" and result.target == F(4, 9)
    assert len(result.nodes) == 73 and result.terminal_leaves == 512
    assert all(n.increment_mean == 0 for n in result.nodes)
    assert len({n.second_moment for n in result.nodes}) > 2
    for t in (1, 2, 3):
        assert sum(n.reach_probability for n in result.nodes if n.round == t) == 1
    by_history = {n.history: n for n in result.nodes}
    h0, h1 = ((F(0), F(0), F(0)),), ((F(0), F(0), F(1)),)
    # At X=0 the next P(A=1) is 3/4 after Y=0 and 1/4 after Y=1.
    for h, pi in ((h0, F(3, 4)), (h1, F(1, 4))):
        child = h + ((F(0), F(1), F(1)),)
        assert by_history[child].reach_probability == by_history[h].reach_probability * F(2, 3) * pi * F(1, 2)


@pytest.mark.parametrize("px0,reverse_y,expected", [
    (F(1, 2), False, F(1, 2)), (F(2, 3), True, F(5, 9)),
    (F(3, 5), False, F(7, 15)),
])
def test_each_population_law_recomputes_target_and_reachable_tree(px0, reverse_y, expected):
    result = _evaluate(_input(3, adaptive=True, wrong_nuisance=True),
                       _law(px0=px0, reverse_y=reverse_y))
    assert result.target == expected and result.status == "PASS"
    assert len(result.nodes) == 73


def test_population_observational_action_weights_are_not_experiment_propensities():
    data = _input(3, adaptive=True, wrong_nuisance=True)
    balanced = _evaluate(data, _law())
    imbalanced = _evaluate(data, _law(observational_a1=F(1, 7)))
    assert imbalanced.nodes == balanced.nodes and imbalanced.target == balanced.target
    assert imbalanced.law_sha256 != balanced.law_sha256


def test_action_order_and_observation_order_changes_preserve_exact_moments():
    data = _input(3, adaptive=True, wrong_nuisance=True)
    expected = _evaluate(data)
    d = data["sampling_design"]["policy"]["definition"]
    d["levels"]["action"].reverse()
    for row in d["behavior"] + d["target_policy"]["rows"]:
        row["probabilities"].reverse()
    for key in ("behavior", "nuisance"):
        d[key].reverse()
    data["model"]["observation"] = ["Y", "X", "A"]
    original = _law()
    law = DiscreteLaw(("Y", "X", "A"), tuple((y, x, a) for x, a, y in original.support), original.probs)
    actual = _evaluate(data, law)
    assert actual.target == expected.target
    def index(r):
        return {n.history: (n.reach_probability, n.increment_mean, n.second_moment) for n in r.nodes}

    assert index(actual) == index(expected)


def test_relabeling_actions_is_equivariant():
    data = _input(2, adaptive=True, wrong_nuisance=True)
    expected = _evaluate(data)
    d = data["sampling_design"]["policy"]["definition"]
    rename = {0: -3, 1: 7}
    d["levels"]["action"] = [-3, 7]
    for key in ("behavior", "nuisance"):
        for row in d[key]:
            row["history"] = [[x, rename[a], y] for x, a, y in row["history"]]
    for row in d["nuisance"]:
        for value in row["values"]:
            value["a"] = rename[value["a"]]
    law = _law()
    renamed = DiscreteLaw(law.coords, tuple((x, F(rename[a]), y) for x, a, y in law.support), law.probs)
    actual = _evaluate(data, renamed)
    assert actual.target == expected.target
    assert [(n.reach_probability, n.second_moment) for n in actual.nodes] == [
        (n.reach_probability, n.second_moment) for n in expected.nodes]


def test_zero_probability_histories_are_excluded_without_filling_unknown_conditionals():
    law = _law(px0=F(1))
    result = _evaluate(_input(3), law)
    assert result.target == F(1, 3) and result.status == "PASS"
    assert len(result.nodes) == 21 and result.terminal_leaves == 64
    assert all(len(n.context_moments) == 1 for n in result.nodes)
    assert all(x == 0 for n in result.nodes for x, _, _ in n.history)


def test_report_is_immutable_detached_and_binds_source_design_and_law():
    data, law = _input(), _law()
    result = _evaluate(data, law)
    def canonical(v):
        return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    assert result.source_spec_json == canonical(spec_record(ProblemSpec.from_dict(data), typed_stages=True))
    assert result.sampling_design_json == canonical(ProblemSpec.from_dict(data).sampling_design.to_dict())
    for text, digest in ((result.source_spec_json, result.source_spec_sha256),
                         (result.sampling_design_json, result.sampling_design_sha256),
                         (result.law_json, result.law_sha256)):
        assert hashlib.sha256(text.encode()).hexdigest() == digest
    with pytest.raises(FrozenInstanceError):
        result.target = F(99)
    with pytest.raises(FrozenInstanceError):
        result.nodes[0].increment_mean = F(99)
    detached = result.to_dict()
    detached["nodes"][0]["increment_mean"] = "99"
    assert result.nodes[0].increment_mean == 0
    changed = copy.deepcopy(data)
    changed["sampling_design"]["policy"]["definition"]["nuisance"][0]["values"][0]["value"] = "17"
    other = _evaluate(changed, law)
    assert other.source_spec_sha256 != result.source_spec_sha256
    assert other.sampling_design_sha256 != result.sampling_design_sha256
    assert other.law_sha256 == result.law_sha256 and other.target == result.target


@pytest.mark.parametrize("problem", ["negative", "float", "bool", "duplicate", "arity", "level", "coords"])
def test_malformed_populations_are_explicitly_unsupported(problem):
    law = _law()
    support, probs, coords = list(law.support), list(law.probs), law.coords
    if problem == "negative":
        probs[0], probs[1] = F(-1), probs[0] + probs[1] + 1
    elif problem == "float":
        probs = [float(p) for p in probs]
        # Preserve exact constructor total so evaluator, rather than constructor, rejects.
        probs[-1] = 1 - sum(probs[:-1])
    elif problem == "bool":
        support[0] = (False, F(0), F(0))
    elif problem == "duplicate":
        support[1] = support[0]
    elif problem == "arity":
        support[0] = support[0][:2]
    elif problem == "level":
        support[0] = (F(9), F(0), F(0))
    else:
        coords = ("X", "X", "Y")
    constructor_errors = {
        "negative": "probabilities must be nonnegative",
        "duplicate": "support points must be distinct",
        "arity": "support point dimension must match law coordinates",
        "coords": "law coordinates must be distinct",
    }
    if problem in constructor_errors:
        with pytest.raises(ValueError, match=constructor_errors[problem]):
            DiscreteLaw(coords, tuple(support), tuple(probs))
        # Explicitly untrusted test object: exercise evaluator defense in depth
        # even when ordinary construction already rejects this malformed law.
        broken = object.__new__(DiscreteLaw)
        for name, value in (("coords", coords), ("support", tuple(support)),
                            ("probs", tuple(probs)), ("label", "untrusted-test-fixture")):
            object.__setattr__(broken, name, value)
    else:
        broken = DiscreteLaw(coords, tuple(support), tuple(probs))
    evaluator_errors = {
        "negative": "negative probability",
        "float": "exact Fraction or integer required",
        "bool": "exact Fraction or integer required",
        "duplicate": "duplicate atom",
        "arity": "atom arity must match coordinates",
        "level": "undeclared level",
        "coords": "population coordinates must be the three distinct declared roles",
    }
    with pytest.raises(FiniteHistoryEvaluationError, match=evaluator_errors[problem]) as exc:
        _evaluate(law=broken)
    assert exc.value.status == "UNSUPPORTED"


def test_missing_action_support_is_not_a_zero_regression_or_a_pass():
    law = _law(observational_a1=F(0))
    with pytest.raises(FiniteHistoryEvaluationError, match="outcome conditional unsupported.*action a=1"):
        _evaluate(law=law)


def test_future_leakage_stopping_and_wrong_propensity_tables_are_rejected():
    for change in ("future", "stopping", "propensity"):
        data = _input()
        if change == "future":
            data["sampling_design"]["policy"]["definition"]["nuisance"][0]["future_Y"] = 1
        elif change == "stopping":
            data["sampling_design"]["stopping"] = {"kind": "unknown"}
        else:
            data["sampling_design"]["policy"]["definition"]["behavior"][0]["probabilities"] = ["1/2", "1/4"]
        with pytest.raises((FiniteHistoryContractError, ValueError)):
            _evaluate(data)


def test_resource_limit_is_separate_from_mathematical_failure():
    with pytest.raises(FiniteHistoryResourceLimit, match="resource limit"):
        _evaluate(_input(3), max_leaves=511)
    with pytest.raises(FiniteHistoryContractError, match="max_leaves"):
        _evaluate(max_leaves=True)
