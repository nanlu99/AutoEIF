"""Forty fixed-time sampling controls against independent original finite-table oracles.

No production scientific answer defines an expected value.
"""
from __future__ import annotations

import copy
import hashlib
import json
from fractions import Fraction as F
from itertools import product

import pytest
from test_sampling_finite_oracle import _definition, _oracle
from test_sampling_fixed_time import (
    _bounds,
    _decimal_log_enclosure,
    _pseudo_outcome,
    _tables,
    _values,
)

from autoeif.bundle import spec_record
from autoeif.sampling_finite_contract import FiniteHistoryResourceLimit
from autoeif.sampling_fixed_time import fixed_time_interval, replay_fixed_time_report
from autoeif.spec import ProblemSpec

CASE_IDS = (
    *(f"P{i:02d}" for i in range(1, 25)),
    *(f"U{i:02d}" for i in range(1, 9)),
    *(f"B{i:02d}" for i in range(1, 5)),
    *(f"R{i:02d}" for i in range(1, 5)),
)
HORIZONS = (1, 2, 3, 2, 1, 2)
GRID = F(1, 10**12)


def _base(k):
    horizon = HORIZONS[k - 1]
    xs, actions = (F(-k), F(k + 1)), (F(-k - 2), F(k + 3))
    ys = ((F(0), F(1)) if k <= 4 else
          (F(-1), F(2)) if k == 5 else (F(-3, 2), F(1, 3), F(5, 2)))
    levels = (xs, actions, ys)
    triples = tuple(product(*levels))
    behavior, nuisance = [], []
    for t in range(1, horizon + 1):
        for history in product(triples, repeat=t - 1):
            indexed = tuple((xs.index(x), actions.index(a), ys.index(y))
                            for x, a, y in history)
            hcode = sum((j + 1) * (1 + 2 * ix + 3 * ia + 5 * iy)
                        for j, (ix, ia, iy) in enumerate(indexed))
            past = sum((j + 1) * (iy - ia)
                       for j, (_, ia, iy) in enumerate(indexed))
            raw_history = [[str(value) for value in triple] for triple in history]
            for ix, x in enumerate(xs):
                p1 = F(2 + (k + t + ix + hcode) % 5, 8)
                behavior.append({"round": t, "history": copy.deepcopy(raw_history),
                                 "x": str(x), "probabilities": [str(1 - p1), str(p1)]})
            values = []
            for ix, x in enumerate(xs):
                for ia, a in enumerate(actions):
                    value = F(k - 2 * ix + 3 * ia + t + past, k + 3)
                    if k == 4 and history and all(z == triples[-1] for z in history):
                        if ix == ia == 0:
                            value += 17  # Prespecified off-path large nuisance.
                    values.append({"x": str(x), "a": str(a), "value": str(value)})
            nuisance.append({"round": t, "history": raw_history, "values": values})
    names = tuple(f"s3f{k:02d}_{role}" for role in ("context", "action", "outcome"))
    policy_id = f"s3f{k:02d}_eta"
    target = []
    for ix, x in enumerate(xs):
        p1 = F(k + 2 + ix, 2 * k + 7)
        target.append({"x": str(x), "probabilities": [str(1 - p1), str(p1)]})
    data = {
        "estimand": {"kind": "trajectory_policy_value", "stages": [list(names)],
                     "policy": policy_id, "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": list(names)},
        "sampling_design": {
            "kind": "adaptive", "observation_unit": "round",
            "history": [f"past_{name}" for name in names],
            "filtration": ["H_previous", "H_current"], "reveal_order": list(names),
            "policy": {"kind": "adaptive", "predictable": True, "definition": {
                "kind": "finite_history_v1",
                "roles": dict(zip(("context", "action", "outcome"), names)),
                "levels": {key: list(map(str, values)) for key, values in
                           zip(("context", "action", "outcome"), levels)},
                "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                "target_policy": {"id": policy_id, "rows": target},
                "behavior": behavior, "nuisance": nuisance}},
            "propensity": {"knowledge": "known", "recorded": True},
            "positivity": {"declared": True, "lower_bound": "1/4"},
            "stationarity": "stationary", "horizon": {"kind": "fixed", "value": horizon},
            "stopping": {"kind": "fixed_horizon"}},
        "inference_request": {"mode": "fixed_time"},
    }
    return data, levels


def _fixture(case):
    family, variant = divmod(int(case[1:]) - 1, 4)
    k = family + 1
    data, levels = _base(k)
    definition = _definition(data)
    scale, shift = (F(k + 2, 3), F(-k, 4)) if variant == 3 else (F(1), F(0))
    transported = (
        tuple(3 * x + 1 for x in levels[0]) if variant == 1 else levels[0],
        tuple(-2 * a + 3 for a in levels[1]) if variant == 1 else levels[1],
        tuple(scale * y + shift for y in levels[2]),
    )
    maps = tuple(dict(zip(old, new)) for old, new in zip(levels, transported))
    for row in definition["behavior"] + definition["nuisance"]:
        row["history"] = [[str(maps[j][F(value)]) for j, value in enumerate(triple)]
                          for triple in row["history"]]
    for row in definition["behavior"] + definition["target_policy"]["rows"]:
        row["x"] = str(maps[0][F(row["x"])])
        if variant == 2:
            row["probabilities"].reverse()
    for row in definition["nuisance"]:
        for value in row["values"]:
            value["x"], value["a"] = (str(maps[0][F(value["x"])]),
                                      str(maps[1][F(value["a"])]))
            value["value"] = str(scale * F(value["value"]) + shift)
    for j, key in enumerate(("context", "action", "outcome")):
        definition["levels"][key] = list(map(str, transported[j]))
    if variant == 2:
        definition["levels"]["action"].reverse()
    if variant == 1:
        names = tuple(f"s3f{k:02d}_renamed_{role}"
                      for role in ("context", "action", "outcome"))
        definition["roles"] = dict(zip(("context", "action", "outcome"), names))
        data["estimand"]["stages"] = [list(names)]
        data["model"]["observation"] = list(names)
        data["sampling_design"]["reveal_order"] = list(names)
        data["sampling_design"]["history"] = [f"past_{name}" for name in names]
    return data, transported, k, F(1, k + 5)


def _population(k, physical_levels, law_number):
    xs, actions, ys = physical_levels
    p1 = F(k + law_number + 2, 2 * k + law_number + 7)
    px = dict(zip(xs, (1 - p1, p1)))
    q = {}
    for ix, x in enumerate(xs):
        for ia, a in enumerate(actions):
            weights = tuple(1 + (k + 2 * ix + 3 * ia + law_number
                                 + iy * (law_number + 1)) % 5 for iy in range(len(ys)))
            for y, weight in zip(ys, weights):
                q[x, a, y] = F(weight, sum(weights))
    return px, q


def _experiment(data, px, q):
    """Original full likelihood; q is an explicit PMF, never a Bernoulli guess."""
    tables = _tables(data)
    xs, actions, ys, eta, behavior, nuisance = tables
    horizon = data["sampling_design"]["horizon"]["value"]
    triples = tuple(product(xs, actions, ys))
    target = sum((px[x] * eta[x, a] * q[x, a, y] * y
                  for x, a, y in triples), F(0))
    values = {(t, history, triple): _pseudo_outcome(tables, t, history, triple)
              for t, history in nuisance for triple in triples}
    cases, nodes = [], {}
    for path in product(triples, repeat=horizon):
        probability = F(1)
        for j, (x, a, y) in enumerate(path):
            probability *= px[x] * behavior[j + 1, path[:j], x][a] * q[x, a, y]
        outcomes = tuple(values[t + 1, path[:t], triple] for t, triple in enumerate(path))
        cases.append((path, probability, outcomes))
        for j, value in enumerate(outcomes):
            node = nodes.setdefault((j + 1, path[:j]), [F(0), F(0), F(0)])
            node[0] += probability
            node[1] += probability * (value - target)
            node[2] += probability * (value - target)**2
    assert sum((probability for _, probability, _ in cases), F(0)) == 1
    assert all(reach > 0 and first == 0 for reach, first, _ in nodes.values())
    return target, cases, nodes


def _precision(result, data, alpha):
    bounds = _bounds(data)
    horizon = len(bounds)
    width_sum = sum(((hi - lo)**2 for lo, hi in bounds), F(0))
    report = result.to_dict()
    precision = report["precision"]
    argument = 2 / alpha
    lower, upper = F(precision["log_lower"]), F(precision["log_upper"])
    oracle_lower, oracle_upper = _decimal_log_enclosure(argument)
    assert lower <= oracle_lower < oracle_upper <= upper
    assert 0 <= upper - lower < F(1, 10**50)
    power = 0
    while 2**(power + 1) <= argument:
        power += 1
    assert precision["range_reduction_power"] == power
    assert F(precision["reduced_argument"]) == argument / 2**power
    assert precision["method"] == "rational_atanh_log_integer_sqrt_upper"
    assert precision["log_terms"] == 64 and precision["radius_grid"] == str(GRID)
    square = upper * width_sum / (2 * horizon**2)
    radius = result.radius_upper
    assert type(radius) is F and radius >= 0 and (radius / GRID).denominator == 1
    assert radius**2 >= square
    assert radius == 0 or (radius - GRID)**2 < square
    assert report["radius_formula"] == {
        "kind": "two_sided_hoeffding_azuma", "alpha": str(alpha),
        "sum_width_squares": str(width_sum), "horizon": horizon}


def _paths(physical_levels, horizon):
    xs, actions, ys = physical_levels
    proposed = (
        ((xs[0], actions[0], ys[0]),) * horizon,
        ((xs[-1], actions[-1], ys[-1]),) * horizon,
        tuple((xs[t % 2], actions[(t + 1) % 2], ys[t % len(ys)])
              for t in range(horizon)),
    )
    return tuple(dict.fromkeys(proposed))


def _supported(case):
    data, levels, k, alpha = _fixture(case)
    horizon = HORIZONS[k - 1]
    laws = []
    for law_number in range(3):
        px, q = _population(k, levels, law_number)
        target, cases, nodes = _experiment(data, px, q)
        # Reuse the reviewed Bernoulli helper ONLY for literal outcomes 0/1.
        if levels[2] == (F(0), F(1)):
            means = {(x, a): q[x, a, F(1)] for x in levels[0] for a in levels[1]}
            old_target, old_nodes = _oracle(data, px, means)
            assert old_target == target
            assert {key: (row[0], row[1], row[2]) for key, row in old_nodes.items()} == {
                key: (reach, first / reach, second / reach)
                for key, (reach, first, second) in nodes.items()}
            if case == "P01" and law_number == 0:
                assert target == F(602, 1215)
                errors = [abs(sum(values, F(0)) / horizon - target)
                          for _, _, values in cases]
                assert min(errors) > 0
                narrow = min(errors) / 2
                assert sum((p for _, p, values in cases
                            if abs(sum(values, F(0)) / horizon - target) > narrow),
                           F(0)) > alpha
                for mutation in ("wrong_propensity", "future_y"):
                    _, changed = _oracle(data, px, means, mutation=mutation)
                    assert any(row[1] != 0 for row in changed.values())
            if case == "P09" and law_number == 0:
                _, changed = _oracle(data, px, means, mutation="frozen_actions")
                assert any(changed[key][0] != nodes[key][0] for key in nodes)
        laws.append((target, cases))
    spec = ProblemSpec.from_dict(data)
    first = None
    for path in _paths(levels, horizon):
        result = fixed_time_interval(spec, path, alpha=alpha)
        assert result.status == "PASS" and result.round_values == _values(data, path)
        assert result.round_bounds == _bounds(data)
        assert result.estimate == sum(_values(data, path), F(0)) / horizon
        assert result.interval_lower == result.estimate - result.radius_upper
        assert result.interval_upper == result.estimate + result.radius_upper
        if first is None:
            first = result
            _precision(result, data, alpha)
        else:
            assert result.radius_upper == first.radius_upper
    report = first.to_dict()
    assert report["source_spec"] == spec_record(spec, typed_stages=True)
    assert report["sampling_design"] == spec.sampling_design.to_dict()
    assert report["assumption_status"] == "DECLARED_NOT_AUTHENTICATED"
    assert report["scope"] == "fixed_horizon_under_declared_finite_experiment"
    assert report["coverage_lower_bound"] == str(1 - alpha)
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    for flag in ("anytime_valid", "clt_established", "sequential_efficiency_established",
                 "design_validity_established"):
        assert report[flag] is False
    assert all(key not in report for key in ("law", "target", "candidate"))
    assert replay_fixed_time_report(json.loads(json.dumps(report))).to_dict() == report
    for target, cases in laws:
        covered = sum((probability for _, probability, values in cases
                       if abs(sum(values, F(0)) / horizon - target) <= first.radius_upper), F(0))
        assert covered >= 1 - alpha
        assert all(lo <= value <= hi for _, _, values in cases
                   for value, (lo, hi) in zip(values, first.round_bounds))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _rehash(report):
    for key in ("source_spec", "sampling_design", "trajectory"):
        report[key + "_sha256"] = _digest(report[key])
    report["fixed_time_record_sha256"] = _digest({
        key: value for key, value in report.items() if key != "fixed_time_record_sha256"})


@pytest.mark.parametrize("case", CASE_IDS, ids=CASE_IDS)
def test_fixed_time_cases(case):
    if case.startswith("P"):
        _supported(case)
        return
    data, levels, _, alpha = _fixture("P01")
    path = _paths(levels, 1)[0]
    if case.startswith("U"):
        definition = _definition(data)
        reason = {
            "U01": "anytime", "U02": "stopping|fixed.horizon", "U03": "unknown keys",
            "U04": r"sampling_design\.propensity\.knowledge: expected one of",
            "U05": "exact|bool", "U06": "sum to 1",
            "U07": "stable_conditional|regime", "U08": "coverage",
        }[case]
        if case == "U01":
            data["inference_request"] = {"mode": "anytime"}
        elif case == "U02":
            data["sampling_design"]["stopping"]["kind"] = "optional"
        elif case == "U03":
            definition["nuisance"][0]["current_Y"] = "future information"
        elif case == "U04":
            data["sampling_design"]["propensity"]["knowledge"] = "estimated"
        elif case == "U05":
            alpha = True
        elif case == "U06":
            definition["behavior"][0]["probabilities"] = ["2/5", "2/5"]
        elif case == "U07":
            definition["regime"]["outcomes"] = "time_varying"
        else:
            definition["nuisance"].pop()
        with pytest.raises((TypeError, ValueError), match=reason):
            fixed_time_interval(ProblemSpec.from_dict(data), path, alpha=alpha)
        if case == "U04":
            # Separate valid-enum unsupported-design control. The original
            # estimated spelling is refused earlier by the typed enum above.
            data["sampling_design"]["propensity"]["knowledge"] = "unknown"
            with pytest.raises(ValueError, match="known.*recorded"):
                fixed_time_interval(ProblemSpec.from_dict(data), path, alpha=alpha)
        return
    if case in ("R01", "R02"):
        data, levels, _, alpha = _fixture("P09")
        path = _paths(levels, 3)[0]
        spec = ProblemSpec.from_dict(data)
        if case == "R01":
            with pytest.raises(FiniteHistoryResourceLimit, match="terminal leaves.*max_leaves"):
                fixed_time_interval(spec, path, alpha=alpha, max_leaves=511)
        else:
            report = fixed_time_interval(spec, path, alpha=alpha, max_leaves=512).to_dict()
            with pytest.raises(FiniteHistoryResourceLimit, match="terminal leaves.*max_leaves"):
                replay_fixed_time_report(report, max_leaves=511)
        return
    spec = ProblemSpec.from_dict(data)
    if case == "R03":
        with pytest.raises(FiniteHistoryResourceLimit, match="12000-bit.*limit"):
            fixed_time_interval(spec, path, alpha=F(10**99 - 3, 10**99))
        return
    report = fixed_time_interval(spec, path, alpha=alpha).to_dict()
    assert replay_fixed_time_report(report).to_dict() == report
    report = copy.deepcopy(report)
    if case == "R04":
        report["alpha"] = str(F(10**99 - 3, 10**99))
        _rehash(report)
        with pytest.raises(FiniteHistoryResourceLimit, match="12000-bit.*limit"):
            replay_fixed_time_report(report)
        return
    if case == "B01":
        for design in (report["source_spec"]["sampling_design"], report["sampling_design"]):
            design["policy"]["definition"]["target_policy"]["rows"][0][
                "probabilities"] = ["1/5", "4/5"]
    elif case == "B02":
        for design in (report["source_spec"]["sampling_design"], report["sampling_design"]):
            for row in design["policy"]["definition"]["behavior"]:
                row["probabilities"] = ["1/2", "1/2"]
    elif case == "B03":
        report["source_spec"]["sampling_design"]["reveal_order"].reverse()
    else:
        assert case == "B04"
        report["precision"]["log_upper"] = "0"
    _rehash(report)
    with pytest.raises((TypeError, ValueError), match="replay|binding|record|source|reveal_order"):
        replay_fixed_time_report(report)
