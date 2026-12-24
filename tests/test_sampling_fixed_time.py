"""Fixed-time concentration interval, not CLT/anytime inference.

The independent oracle reads original finite tables and a small validation law;
the estimator API receives NO population law, candidate, or target value. These
tests do not authenticate that an observed experiment obeyed its declarations.
Exact oracle enumeration is a test control, not a second production engine.
"""
from __future__ import annotations

import copy
import importlib
import inspect
import json
from decimal import Decimal, localcontext
from fractions import Fraction as F
from hashlib import sha256
from itertools import product

import pytest
from test_sampling_finite_oracle import MEANS, PX, _definition, _input, _oracle

from autoeif.bundle import spec_record
from autoeif.spec import ProblemSpec

ALPHA = F(1, 5)
GRID = F(1, 10**12)
PATH = ((F(0), F(1), F(1)), (F(1), F(0), F(0)))


def _decimal_log_enclosure(argument):
    # Independent rounded Decimal ln, widened beyond conversion/ln rounding.
    with localcontext() as context:
        context.prec = 1000
        rounded = F((Decimal(argument.numerator) / Decimal(argument.denominator)).ln())
    return rounded - F(1, 10**980), rounded + F(1, 10**980)


@pytest.mark.parametrize("argument", [
    F(2000001, 1000000), F(7999, 1000), F(8), F(8001, 1000),
    F(127999, 1000), F(128), F(128001, 1000), F(2**31), F(2000000),
])
def test_log_range_reduction_boundaries_enclose_independent_decimal_oracle(argument):
    result = _api().fixed_time_interval(ProblemSpec.from_dict(_data(1)), PATH[:1],
                                       alpha=2 / argument)
    precision = result.to_dict()["precision"]
    power = 0
    while 2**(power + 1) <= argument:
        power += 1
    reduced = argument / 2**power
    assert precision["range_reduction_power"] == power
    assert F(precision["reduced_argument"]) == reduced
    assert 1 <= reduced < 2
    for value, lower_key, upper_key in (
        (argument, "log_lower", "log_upper"),
        (F(2), "log_two_lower", "log_two_upper"),
        (reduced, "reduced_log_lower", "reduced_log_upper"),
    ):
        lower, upper = F(precision[lower_key]), F(precision[upper_key])
        if value == 1:
            assert lower == upper == 0
        else:
            oracle_lower, oracle_upper = _decimal_log_enclosure(value)
            assert lower <= oracle_lower < oracle_upper <= upper
        assert 0 <= upper - lower < F(1, 10**50)


def test_leaf_budget_exact_boundary_and_exhaustion_are_resource_refusals():
    from autoeif.sampling_finite_contract import FiniteHistoryResourceLimit

    api = _api()
    spec = ProblemSpec.from_dict(_data())
    result = api.fixed_time_interval(spec, PATH, alpha=ALPHA, max_leaves=64)
    assert result.status == "PASS"
    saved = result.to_dict()
    assert api.replay_fixed_time_report(saved, max_leaves=64).to_dict() == saved
    with pytest.raises(FiniteHistoryResourceLimit, match="terminal leaves.*max_leaves"):
        api.fixed_time_interval(spec, PATH, alpha=ALPHA, max_leaves=63)
    with pytest.raises(FiniteHistoryResourceLimit, match="terminal leaves.*max_leaves"):
        api.replay_fixed_time_report(saved, max_leaves=63)


def test_valid_rational_confidence_can_exceed_arithmetic_budget_without_math_failure():
    from autoeif.sampling_finite_contract import FiniteHistoryResourceLimit

    api = _api()
    spec = ProblemSpec.from_dict(_data(1))
    saved = api.fixed_time_interval(spec, PATH[:1], alpha=F(1, 2)).to_dict()
    alpha = F(10**100 - 1, 10**100)
    assert 0 < alpha < 1
    with pytest.raises(FiniteHistoryResourceLimit, match="12000-bit.*limit"):
        api.fixed_time_interval(spec, PATH[:1], alpha=alpha)
    saved["alpha"] = str(alpha)
    saved["fixed_time_record_sha256"] = _digest({
        key: value for key, value in saved.items() if key != "fixed_time_record_sha256"})
    with pytest.raises(FiniteHistoryResourceLimit, match="12000-bit.*limit"):
        api.replay_fixed_time_report(saved)


def test_direct_and_rehashed_replay_cannot_fulfill_anytime_request():
    api = _api()
    data = _data()
    saved = api.fixed_time_interval(ProblemSpec.from_dict(data), PATH, alpha=ALPHA).to_dict()
    data["inference_request"] = {"mode": "anytime"}
    with pytest.raises((TypeError, ValueError), match="anytime"):
        api.fixed_time_interval(ProblemSpec.from_dict(data), PATH, alpha=ALPHA)
    saved["source_spec"] = spec_record(ProblemSpec.from_dict(data), typed_stages=True)
    saved["source_spec_sha256"] = _digest(saved["source_spec"])
    saved["fixed_time_record_sha256"] = _digest({
        key: value for key, value in saved.items() if key != "fixed_time_record_sha256"})
    with pytest.raises((TypeError, ValueError), match="anytime"):
        api.replay_fixed_time_report(saved)


def test_valid_recorded_policy_mismatch_breaks_oracle_centering_without_authentication():
    api = _api()
    generating = _data()
    recorded = copy.deepcopy(generating)
    for row in _definition(recorded)["behavior"]:
        row["probabilities"] = ["1/2", "1/2"]
    result = api.fixed_time_interval(ProblemSpec.from_dict(recorded), PATH, alpha=ALPHA)
    report = result.to_dict()
    assert result.status == "PASS"
    assert report["assumption_status"] == "DECLARED_NOT_AUTHENTICATED"
    assert report["design_validity_established"] is False
    assert "declared_behavior_is_the_known_recorded_generating_policy" in report["assumptions"]
    target, correct_nodes = _oracle(generating)
    assert all(node[1] == 0 for node in correct_nodes.values())
    nodes = {}
    for path, probability, _ in _trajectories(generating):
        for t, value in enumerate(_values(recorded, path)):
            key = t + 1, path[:t]
            reach, centered = nodes.get(key, (F(0), F(0)))
            nodes[key] = reach + probability, centered + probability * (value - target)
    assert all(centered == 0 for (t, _), (_, centered) in nodes.items() if t == 1)
    assert any(reach > 0 and centered / reach != 0
               for (t, _), (reach, centered) in nodes.items() if t == 2)


def test_three_outcome_original_json_oracle_checks_values_centering_bounds_and_coverage():
    api = _api()
    data = _data(1)
    definition = _definition(data)
    definition["levels"]["outcome"] = ["-2", "1/2", "3"]
    for item in definition["nuisance"][0]["values"]:
        item["value"] = str(F(3 * item["x"] - 5 * item["a"] + 1, 7))
    tables = _tables(data)
    xs, actions, ys, eta, behavior, _ = tables
    outcome_mass = {
        (F(0), F(0)): (F(1, 2), F(1, 3), F(1, 6)),
        (F(0), F(1)): (F(1, 4), F(1, 4), F(1, 2)),
        (F(1), F(0)): (F(1, 3), F(1, 3), F(1, 3)),
        (F(1), F(1)): (F(1, 6), F(1, 3), F(1, 2)),
    }
    means = {key: sum((p * y for p, y in zip(masses, ys)), F(0))
             for key, masses in outcome_mass.items()}
    target = sum((PX[x] * eta[x, a] * means[x, a] for x in xs for a in actions), F(0))
    cases = []
    for x, a, y in product(xs, actions, ys):
        probability = PX[x] * behavior[1, (), x][a] * outcome_mass[x, a][ys.index(y)]
        path = ((x, a, y),)
        result = api.fixed_time_interval(ProblemSpec.from_dict(data), path, alpha=ALPHA)
        assert result.round_values == _values(data, path)
        assert result.round_bounds == _bounds(data)
        cases.append((probability, result))
    assert sum((probability for probability, _ in cases), F(0)) == 1
    assert sum((probability * (result.estimate - target)
                for probability, result in cases), F(0)) == 0
    assert sum((probability for probability, result in cases
                if result.interval_lower <= target <= result.interval_upper), F(0)) >= 1 - ALPHA
    assert sum((probability for probability, result in cases if result.estimate != target),
               F(0)) > ALPHA


@pytest.mark.parametrize("multiple", [1, 3, 10**12 + 1])
@pytest.mark.parametrize("offset", [F(-1, 10), F(0), F(1, 10)])
def test_integer_sqrt_radius_is_minimal_outward_at_grid_boundaries(multiple, offset):
    square = (F(multiple)**2 + offset) * GRID**2
    radius = _api()._radius_upper(square)
    expected_multiple = multiple + (1 if offset > 0 else 0)
    assert radius == expected_multiple * GRID
    assert radius**2 >= square > (radius - GRID)**2


def test_zero_and_first_positive_grid_radius_are_distinct():
    assert _api()._radius_upper(F(0)) == 0
    assert _api()._radius_upper(GRID**2 / 10) == GRID


def test_constant_pseudo_outcome_has_exact_zero_width_interval_and_replay():
    api = _api()
    data = _data(1)
    constant = F(7, 3)
    definition = _definition(data)
    definition["levels"]["outcome"] = [str(constant)]
    for item in definition["nuisance"][0]["values"]:
        item["value"] = str(constant)
    path = ((F(1), F(0), constant),)
    result = api.fixed_time_interval(ProblemSpec.from_dict(data), path, alpha=ALPHA)
    assert _bounds(data) == result.round_bounds == ((constant, constant),)
    assert _values(data, path) == result.round_values == (constant,)
    assert result.estimate == result.interval_lower == result.interval_upper == constant
    assert result.radius_upper == 0
    assert result.to_dict()["radius_formula"]["sum_width_squares"] == "0"
    assert api.replay_fixed_time_report(result.to_dict()).to_dict() == result.to_dict()


def _api():
    return importlib.import_module("autoeif.sampling_fixed_time")


def _data(horizon=2):
    data = _input("context_history", True, horizon=horizon)
    data["inference_request"] = {"mode": "fixed_time"}
    return data


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _tables(data):
    """Interpret original JSON independently of contract/increment compilers."""
    definition = _definition(data)
    xs, actions, ys = (tuple(map(F, definition["levels"][key]))
                       for key in ("context", "action", "outcome"))
    eta = {(F(row["x"]), a): F(p) for row in definition["target_policy"]["rows"]
           for a, p in zip(actions, row["probabilities"])}
    behavior = {(row["round"], tuple(tuple(map(F, item)) for item in row["history"]),
                 F(row["x"])): dict(zip(actions, map(F, row["probabilities"])))
                for row in definition["behavior"]}
    nuisance = {(row["round"], tuple(tuple(map(F, item)) for item in row["history"])):
                {(F(v["x"]), F(v["a"])): F(v["value"]) for v in row["values"]}
                for row in definition["nuisance"]}
    return xs, actions, ys, eta, behavior, nuisance


def _pseudo_outcome(tables, t, history, triple):
    _, actions, _, eta, behavior, nuisance = tables
    x, a, y = triple
    fitted = nuisance[t, history]
    return (sum((eta[x, arm] * fitted[x, arm] for arm in actions), F(0))
            + eta[x, a] / behavior[t, history, x][a] * (y - fitted[x, a]))


def _values(data, path):
    tables = _tables(data)
    return tuple(_pseudo_outcome(tables, t + 1, path[:t], triple)
                 for t, triple in enumerate(path))


def _bounds(data):
    tables = _tables(data)
    xs, actions, ys, _, _, nuisance = tables
    bounds = []
    for t in range(1, data["sampling_design"]["horizon"]["value"] + 1):
        values = [_pseudo_outcome(tables, t, history, triple)
                  for round_number, history in nuisance if round_number == t
                  for triple in product(xs, actions, ys)]
        bounds.append((min(values), max(values)))
    return tuple(bounds)


def _trajectories(data, px=PX):
    """Small independent validation experiment; never passed to the estimator."""
    tables = _tables(data)
    xs, actions, ys, _, behavior, _ = tables
    horizon = data["sampling_design"]["horizon"]["value"]
    for path in product(tuple(product(xs, actions, ys)), repeat=horizon):
        probability = F(1)
        for t, (x, a, y) in enumerate(path):
            probability *= (px[x] * behavior[t + 1, path[:t], x][a]
                            * (MEANS[x, a] if y else 1 - MEANS[x, a]))
        yield path, probability, _values(data, path)


def _log_ten_enclosure():
    # Independent Decimal correctly-rounded ln oracle, NOT production's rational
    # atanh implementation. Exact argument 2/ALPHA=10; a deliberately widened
    # rational enclosure covers the 100-significant-digit rounding error.
    with localcontext() as context:
        context.prec = 100
        rounded = F(Decimal(10).ln())
    return rounded - F(1, 10**98), rounded + F(1, 10**98)


def _assert_radius(result, data):
    bounds = _bounds(data)
    horizon = len(bounds)
    width_sum = sum(((upper - lower)**2 for lower, upper in bounds), F(0))
    report = result.to_dict()
    precision = report["precision"]
    assert precision["method"] == "rational_atanh_log_integer_sqrt_upper"
    assert precision["log_terms"] == 64 and precision["radius_grid"] == str(GRID)
    assert precision["log_argument"] == "10"
    assert all(type(precision[key]) is str for key in ("log_lower", "log_upper"))
    log_lower, log_upper = F(precision["log_lower"]), F(precision["log_upper"])
    assert (str(log_lower), str(log_upper)) == (precision["log_lower"], precision["log_upper"])
    oracle_lower, oracle_upper = _log_ten_enclosure()
    assert log_lower <= oracle_lower < oracle_upper <= log_upper
    assert log_upper - log_lower < F(1, 10**50)
    squared_upper = log_upper * width_sum / (2 * horizon**2)
    radius = result.radius_upper
    assert type(radius) is F and radius >= 0 and (radius / GRID).denominator == 1
    assert radius**2 >= squared_upper
    assert radius == 0 or (radius - GRID)**2 < squared_upper
    assert report["radius_formula"] == {
        "kind": "two_sided_hoeffding_azuma", "alpha": str(ALPHA),
        "sum_width_squares": str(width_sum), "horizon": horizon}


def test_independent_oracle_centers_wrong_past_nuisances_and_detects_wrong_propensity_and_leak():
    data = _data()
    target, nodes = _oracle(data)
    assert target == F(4, 9) and all(node[1] == 0 for node in nodes.values())
    assert all(value["value"] == "0" for value in _definition(data)["nuisance"][0]["values"])
    assert any(value["value"] != "0" for row in _definition(data)["nuisance"][1:]
               for value in row["values"])  # Wrong nuisances are intentionally allowed.
    for mutation in ("wrong_propensity", "future_y"):
        _, wrong = _oracle(data, mutation=mutation)
        assert any(node[1] != 0 for node in wrong.values())
    cases = tuple(_trajectories(data))
    assert sum(probability for _, probability, _ in cases) == 1
    assert sum(probability * sum(values) / 2 for _, probability, values in cases) == target
    # A control that really fails coverage, not merely a narrower valid bound.
    missed = sum(probability for _, probability, values in cases if sum(values) / 2 != target)
    assert missed > ALPHA


def test_observed_estimator_is_population_free_and_coverage_is_scoped(monkeypatch):
    api = _api()
    data, original = _data(), _data()
    spec = ProblemSpec.from_dict(data)

    def forbidden(*args, **kwargs):
        raise AssertionError("fixed-time estimator must not evaluate a population law")

    monkeypatch.setattr("autoeif.sampling_finite._population", forbidden)
    monkeypatch.setattr("autoeif.sampling_finite.evaluate_finite_history", forbidden)
    assert "law" not in inspect.signature(api.fixed_time_interval).parameters
    result = api.fixed_time_interval(spec, PATH, alpha=ALPHA)
    values = _values(data, PATH)
    assert result.status == "PASS" and result.round_values == values
    assert result.estimate == sum(values) / 2 and result.round_bounds == _bounds(data)
    assert result.interval_lower == result.estimate - result.radius_upper
    assert result.interval_upper == result.estimate + result.radius_upper
    _assert_radius(result, data)
    target, _ = _oracle(data)
    covered = sum(probability for _, probability, us in _trajectories(data)
                  if abs(sum(us) / 2 - target) <= result.radius_upper)
    assert covered >= 1 - ALPHA
    report = result.to_dict()
    assert report["scope"] == "fixed_horizon_under_declared_finite_experiment"
    assert report["assumption_status"] == "DECLARED_NOT_AUTHENTICATED"
    assert report["coverage_lower_bound"] == str(1 - ALPHA)
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    for flag in ("anytime_valid", "clt_established", "sequential_efficiency_established",
                 "design_validity_established"):
        assert report[flag] is False
    assert "law" not in report and "target" not in report and "candidate" not in report
    assert data == original


def test_off_path_zero_population_and_unobserved_outcome_extrema_still_set_deterministic_bounds():
    api = _api()
    data = _data()
    path = ((F(0), F(0), F(0)),) * 2  # Only x=0 and y=0 are observed.
    baseline = api.fixed_time_interval(ProblemSpec.from_dict(data), path, alpha=ALPHA)
    # This past has probability ZERO under the validation population px(1)=0.
    # No law is supplied to the estimator, and it must not drop the branch.
    row = next(row for row in _definition(data)["nuisance"]
               if row["round"] == 2 and row["history"] == [[1, 1, 1]])
    row["values"][0]["value"] = "1000"
    changed = api.fixed_time_interval(ProblemSpec.from_dict(data), path, alpha=ALPHA)
    assert changed.round_values == baseline.round_values and changed.estimate == baseline.estimate
    assert changed.round_bounds == _bounds(data) != baseline.round_bounds
    assert changed.radius_upper > baseline.radius_upper
    assert baseline.round_bounds[0][1] > max(baseline.round_values)
    zero_population = _trajectories(data, {0: F(1), 1: F(0)})
    assert all(probability == 0 for trajectory, probability, _ in zero_population
               if trajectory[0][0] == 1)
    _assert_radius(changed, data)


def test_fixed_horizon_normalization_and_action_relabeling_preserve_correct_values():
    api = _api()
    for horizon in (1, 2):
        data, path = _data(horizon), PATH[:horizon]
        result = api.fixed_time_interval(ProblemSpec.from_dict(data), path, alpha=ALPHA)
        assert result.estimate == sum(_values(data, path)) / horizon
        _assert_radius(result, data)  # In particular radius divides by T, not sqrt(T).
    data = _data()
    original = api.fixed_time_interval(ProblemSpec.from_dict(data), PATH, alpha=ALPHA)
    mapping = {0: -3, 1: 7}
    definition = _definition(data)
    definition["levels"]["action"] = [mapping[a] for a in definition["levels"]["action"]]
    for row in definition["behavior"] + definition["nuisance"]:
        for triple in row["history"]:
            triple[1] = mapping[triple[1]]
    for row in definition["nuisance"]:
        for item in row["values"]:
            item["a"] = mapping[item["a"]]
    renamed = tuple((x, F(mapping[a]), y) for x, a, y in PATH)
    changed = api.fixed_time_interval(ProblemSpec.from_dict(data), renamed, alpha=ALPHA)
    assert (changed.round_values, changed.round_bounds, changed.estimate, changed.radius_upper) == (
        original.round_values, original.round_bounds, original.estimate, original.radius_upper)
    assert changed.to_dict()["source_spec_sha256"] != original.to_dict()["source_spec_sha256"]


def test_invalid_confidence_trajectory_stopping_drift_and_future_information_refuse():
    api = _api()
    for alpha in (F(0), F(1), F(-1), F(2), True, 0.2, "1/0"):
        with pytest.raises((TypeError, ValueError), match="alpha|confidence|exact|rational"):
            api.fixed_time_interval(ProblemSpec.from_dict(_data()), PATH, alpha=alpha)
    for path in (PATH[:1], PATH + PATH[:1], ((F(9), F(0), F(0)),) + PATH[1:],
                 ((0.0, F(1), F(1)),) + PATH[1:]):
        with pytest.raises((TypeError, ValueError), match="trajectory|horizon|level|exact|float"):
            api.fixed_time_interval(ProblemSpec.from_dict(_data()), path, alpha=ALPHA)
    for change in ("stopping", "drift", "future", "wrong_probability", "learned_propensity"):
        data = _data()
        if change == "stopping":
            data["sampling_design"]["stopping"]["kind"] = "optional"
        elif change == "drift":
            _definition(data)["regime"]["outcomes"] = "time_varying"
        elif change == "future":
            _definition(data)["nuisance"][0]["current_Y"] = 1
        elif change == "wrong_probability":
            _definition(data)["behavior"][0]["probabilities"] = ["7/8", "1/8"]
        else:
            data["sampling_design"]["propensity"]["knowledge"] = "estimated"
        with pytest.raises((TypeError, ValueError)):
            api.fixed_time_interval(ProblemSpec.from_dict(data), PATH, alpha=ALPHA)


def test_report_source_design_trajectory_confidence_bindings_and_strict_replay():
    api = _api()
    spec = ProblemSpec.from_dict(_data())
    result = api.fixed_time_interval(spec, PATH, alpha=ALPHA)
    saved = result.to_dict()
    assert saved["source_spec"] == spec_record(spec, typed_stages=True)
    assert saved["sampling_design"] == spec.sampling_design.to_dict()
    assert saved["trajectory"] == [[str(value) for value in triple] for triple in PATH]
    assert saved["alpha"] == str(ALPHA) and saved["horizon"] == 2
    assert saved["round_values"] == list(map(str, result.round_values))
    assert saved["round_bounds"] == [list(map(str, pair)) for pair in result.round_bounds]
    assert saved["estimate"] == str(result.estimate)
    assert saved["radius_upper"] == str(result.radius_upper)
    assert saved["interval_lower"] == str(result.interval_lower)
    assert saved["interval_upper"] == str(result.interval_upper)
    for field in ("source_spec", "sampling_design", "trajectory"):
        assert saved[field + "_sha256"] == _digest(saved[field])
    assert saved["fixed_time_record_sha256"] == _digest({
        key: value for key, value in saved.items() if key != "fixed_time_record_sha256"})
    assert api.replay_fixed_time_report(json.loads(json.dumps(saved))).to_dict() == saved
    for mutation in ("nuisance", "design_only", "trajectory", "alpha", "horizon", "estimate",
                     "bounds", "radius", "precision", "anytime", "unknown", "bool"):
        report = copy.deepcopy(saved)
        if mutation in ("nuisance", "design_only"):
            designs = [report["sampling_design"]]
            if mutation == "nuisance":
                designs.append(report["source_spec"]["sampling_design"])
            for design in designs:
                design["policy"]["definition"]["nuisance"][0]["values"][0]["value"] = "99"
            for field in ("sampling_design", "source_spec"):
                report[field + "_sha256"] = _digest(report[field])
        elif mutation == "trajectory":
            report["trajectory"][0][2] = "0"
            report["trajectory_sha256"] = _digest(report["trajectory"])
        elif mutation == "alpha":
            report["alpha"] = "1/2"
        elif mutation == "horizon":
            report["horizon"] = 1
        elif mutation == "estimate":
            report["estimate"] = "99"
        elif mutation == "bounds":
            report["round_bounds"][0][1] = "999"
        elif mutation == "radius":
            report["radius_upper"] = "0"
        elif mutation == "precision":
            report["precision"]["log_upper"] = "0"
        elif mutation == "anytime":
            report["anytime_valid"] = True
        elif mutation == "unknown":
            report["inferred_population_truth"] = True
        else:
            report["anytime_valid"] = 0  # Python False==0 must not bypass JSON type checks.
        report["fixed_time_record_sha256"] = _digest({
            key: value for key, value in report.items() if key != "fixed_time_record_sha256"})
        with pytest.raises((TypeError, ValueError),
                           match="replay|binding|record|source|design|type"):
            api.replay_fixed_time_report(report)
