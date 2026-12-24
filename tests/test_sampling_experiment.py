"""Independent original-target/full-history controls for bounded shared-kernel experiment evidence."""
import copy
import hashlib
import json
from dataclasses import FrozenInstanceError
from fractions import Fraction as F
from itertools import product

import pytest

from autoeif.numeric import DiscreteLaw
from autoeif.sampling_experiment import (
    FiniteExperimentBudget,
    FiniteExperimentError,
    evaluate_finite_experiment,
    replay_finite_experiment,
)
from autoeif.sampling_finite import FiniteHistoryEvaluationError, evaluate_finite_history
from autoeif.sampling_finite_contract import FiniteHistoryContractError, FiniteHistoryResourceLimit
from autoeif.spec import ProblemSpec

BUDGET = FiniteExperimentBudget(max_leaves=512, max_basis=16, max_gram_work=20_000)


def _source(horizon=2, policy="adaptive", roles=("X", "A", "Y")):
    """Development tables, including two genuinely adaptive maps."""
    behavior, nuisance = [], []
    triples = tuple(product((0, 1), repeat=3))
    for t in range(1, horizon + 1):
        for h in product(triples, repeat=t - 1):
            for x in (0, 1):
                probability = F(1, 2)
                if h and policy == "adaptive":
                    probability = F(1, 4) + F(h[-1][2], 2)
                elif h and policy == "context-adaptive":
                    probability = F(1, 4) + F(x + int(h[-1][1] == h[-1][2]), 4)
                behavior.append({"round": t, "history": [list(c) for c in h], "x": x,
                                 "probabilities": [str(1 - probability), str(probability)]})
            nuisance.append({"round": t, "history": [list(c) for c in h], "values": [
                {"x": x, "a": a, "value": str(F(2 * x - a + len(h), 3))}
                for x, a in product((0, 1), repeat=2)]})
    return {
        "estimand": {"kind": "trajectory_policy_value", "stages": [list(roles)],
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": list(roles)},
        "sampling_design": {
            "kind": "iid" if policy == "iid" else "adaptive", "observation_unit": "round",
            "history": ["past_X", "past_A", "past_Y"], "filtration": ["H_previous", "H_current"],
            "reveal_order": list(roles),
            "policy": {"kind": "fixed" if policy == "iid" else "adaptive", "predictable": True,
                       "definition": {
                           "kind": "finite_history_v1",
                           "roles": dict(zip(("context", "action", "outcome"), roles)),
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


def _law(assignment=F(2, 5), roles=("X", "A", "Y"), permutation=(0, 1, 2)):
    cells, masses = [], []
    for x, a, y in product((0, 1), repeat=3):
        p = F(2, 3) if x == 0 else F(1, 3)
        q1 = F(1 + x + a, 4)
        mass = p * (assignment if a else 1 - assignment) * (q1 if y else 1 - q1)
        c = (F(x), F(a), F(y))
        cells.append(tuple(c[i] for i in permutation))
        masses.append(mass)
    return DiscreteLaw(tuple(roles[i] for i in permutation), tuple(cells), tuple(masses), "S2 development")


def _run(data=None, law=None, budget=BUDGET):
    return evaluate_finite_experiment(ProblemSpec.from_dict(data or _source()), law or _law(), budget=budget)


def _original(data, law):
    """Extract p/q from original atom masses, without production utilities."""
    definition = data["sampling_design"]["policy"]["definition"]
    names = definition["roles"]
    indices = [law.coords.index(names[k]) for k in ("context", "action", "outcome")]
    joint = {tuple(c[i] for i in indices): mass for c, mass in zip(law.support, law.probs)}
    xs, actions, ys = (tuple(map(F, definition["levels"][key])) for key in ("context", "action", "outcome"))
    px = {x: sum((mass for (cx, _, _), mass in joint.items() if cx == x), F(0)) for x in xs}
    q = {(x, a, y): joint[x, a, y] / sum(joint[x, a, cy] for cy in ys)
         for x, a, y in product(xs, actions, ys)}
    eta = {(F(row["x"]), a): F(p) for row in definition["target_policy"]["rows"]
           for a, p in zip(actions, row["probabilities"])}
    pi = {(row["round"], tuple(tuple(map(F, c)) for c in row["history"]), F(row["x"])):
          dict(zip(actions, map(F, row["probabilities"]))) for row in definition["behavior"]}
    return xs, actions, ys, px, q, eta, pi


def _target(px, q, eta):
    # Original one-stage trajectory-policy target, independent of its numeric
    # production evaluator and of all candidate/Gram/derivative code.
    return sum((px[x] * eta[x, a] * q[x, a, y] * y for x, a, y in q), F(0))


def _enumerate(data, px, q, pi, cells, *, frozen=False):
    horizon = data["sampling_design"]["horizon"]["value"]
    weights = {}
    for history in product(cells, repeat=horizon):
        probability = F(1)
        for t, (x, a, y) in enumerate(history, 1):
            past = history[:t - 1]
            if frozen and past:
                past = ((F(0), F(0), F(0)),) * len(past)
            probability *= px[x] * pi[t, past, x][a] * q[x, a, y]
        weights[history] = probability
    return weights


@pytest.mark.parametrize("horizon", [1, 2, 3])
@pytest.mark.parametrize("policy", ["iid", "adaptive", "context-adaptive"])
def test_original_target_likelihood_score_and_all_pairings(horizon, policy):
    data, law = _source(horizon, policy), _law()
    result = _run(data, law)
    xs, actions, ys, px, q, eta, pi = _original(data, law)
    cells = tuple(product(xs, actions, ys))
    weights = _enumerate(data, px, q, pi, cells)
    assert result.ok and result.rank == 5 and len(result.basis) == 5
    assert len(result.trajectories) == 8 ** horizon
    assert result.target == _target(px, q, eta) == F(4, 9)
    assert {r.history: r.probability for r in result.trajectories} == weights
    assert sum(weights.values()) == 1
    for i, direction in enumerate(result.basis):
        u, v = dict(zip(xs, direction.u)), dict(zip(cells, direction.v))
        assert sum(px[x] * u[x] for x in xs) == 0
        assert all(sum(q[x, a, y] * v[x, a, y] for y in ys) == 0 for x in xs for a in actions)
        direct_action = sum(px[x] * eta[x, a] * q[x, a, y] * y * (u[x] + v[x, a, y]) for x, a, y in cells)
        assert direction.target_action == direct_action
        for row in result.trajectories:
            assert row.scores[i] == sum(u[x] + v[x, a, y] for x, a, y in row.history)
        assert sum(row.probability * row.scores[i] * row.candidate for row in result.trajectories) == direct_action
        # Independently recompute original likelihood under the SAME mapping.
        errors = []
        for step in (F(1, 64), F(1, 128)):
            assert step < direction.local_radius
            plusp = {x: p * (1 + step * u[x]) for x, p in px.items()}
            minusp = {x: p * (1 - step * u[x]) for x, p in px.items()}
            plusq = {c: p * (1 + step * v[c]) for c, p in q.items()}
            minusq = {c: p * (1 - step * v[c]) for c, p in q.items()}
            plus = _enumerate(data, plusp, plusq, pi, cells)
            minus = _enumerate(data, minusp, minusq, pi, cells)
            assert sum(plus.values()) == sum(minus.values()) == 1
            assert (_target(plusp, plusq, eta) - _target(minusp, minusq, eta)) / (2 * step) == direct_action
            errors.append(max(abs((plus[r.history] - minus[r.history]) / (2 * step)
                                  - r.probability * r.scores[i]) for r in result.trajectories))
        assert errors[0] == 4 * errors[1]  # degree <=3; centered difference error is quadratic
    assert result.candidate_mean == 0 and result.pairing_residuals == (0,) * 5
    assert result.variance == sum(row.probability * row.candidate ** 2 for row in result.trajectories)
    for i in range(5):
        for j in range(5):
            assert result.gram[i][j] == sum(r.probability * r.scores[i] * r.scores[j] for r in result.trajectories)


def test_iid_reduction_is_experiment_representer_average_with_information_scaling():
    one = _run(_source(1, "iid"))
    values = {row.history[0]: row.candidate for row in one.trajectories}
    for horizon in (2, 3):
        many = _run(_source(horizon, "iid"))
        assert many.variance == one.variance / horizon
        assert many.gram == tuple(tuple(horizon * v for v in row) for row in one.gram)
        assert all(row.candidate == sum(values[c] for c in row.history) / horizon for row in many.trajectories)


def test_observational_assignment_masses_never_weight_the_experiment():
    a, b = _run(law=_law(F(1, 7))), _run(law=_law(F(5, 6)))
    assert a.target == b.target and a.basis == b.basis
    assert a.trajectories == b.trajectories and a.gram == b.gram
    assert a.coefficients == b.coefficients and a.variance == b.variance
    assert a.kernels_json == b.kernels_json and a.law_json != b.law_json
    assert a.to_dict()["law_sha256"] != b.to_dict()["law_sha256"]


def test_action_and_coordinate_relabeling_and_order_preserve_target_bridge():
    data, law = _source(3, "context-adaptive"), _law()
    expected = _run(data, law)
    renamed = _source(3, "context-adaptive", ("W", "B", "R"))
    renamed["model"]["observation"] = ["R", "W", "B"]
    d = renamed["sampling_design"]["policy"]["definition"]
    mapping = {0: -3, 1: 7}
    d["levels"]["action"] = [-3, 7]
    for key in ("behavior", "nuisance"):
        for row in d[key]:
            row["history"] = [[x, mapping[a], y] for x, a, y in row["history"]]
    for row in d["nuisance"]:
        for value in row["values"]:
            value["a"] = mapping[value["a"]]
    other = DiscreteLaw(("R", "W", "B"), tuple((y, x, F(mapping[a])) for x, a, y in law.support), law.probs)
    actual = _run(renamed, other)
    assert actual.target == expected.target and actual.gram == expected.gram
    assert actual.coefficients == expected.coefficients and actual.variance == expected.variance
    assert [(r.probability, r.scores, r.candidate) for r in actual.trajectories] == [
        (r.probability, r.scores, r.candidate) for r in expected.trajectories]
    # Reordering action levels with corresponding probability vectors is a
    # different basis order but must leave the represented function unchanged.
    d["levels"]["action"].reverse()
    for row in d["behavior"] + d["target_policy"]["rows"]:
        row["probabilities"].reverse()
    reordered = _run(renamed, other)
    assert reordered.target == actual.target and reordered.variance == actual.variance
    assert {r.history: r.candidate for r in reordered.trajectories} == {r.history: r.candidate for r in actual.trajectories}


def test_independent_bad_frozen_histories_missing_scores_and_round_splitting_are_detectable():
    data, law = _source(3, "context-adaptive"), _law()
    result = _run(data, law)
    xs, actions, ys, px, q, _, pi = _original(data, law)
    cells = tuple(product(xs, actions, ys))
    wrong = _enumerate(data, px, q, pi, cells, frozen=True)
    assert any(row.probability != wrong[row.history] for row in result.trajectories)
    # Shared-kernel scores add EVERY round; dropping later rounds or using
    # independent round coordinates gives different information geometry.
    for i, b in enumerate(result.basis):
        u, v = dict(zip(xs, b.u)), dict(zip(cells, b.v))
        first = [u[r.history[0][0]] + v[r.history[0]] for r in result.trajectories]
        assert sum(r.probability * s * s for r, s in zip(result.trajectories, first)) < result.gram[i][i]
    assert len(result.basis) == len(xs) - 1 + len(xs) * len(actions) * (len(ys) - 1)
    # The valid nuisance-dependent average (one-stage design) need not be efficient for shared
    # kernels; it cannot be installed as the shared-kernel canonical representer by fiat.
    s1 = evaluate_finite_history(ProblemSpec.from_dict(data), law)
    assert s1.ok and not s1.sequential_efficiency_established


def test_report_detachment_scope_and_fresh_replay():
    result = _run()
    saved = json.loads(json.dumps(result.to_dict()))
    assert replay_finite_experiment(saved, budget=BUDGET) == result
    assert saved["finite_experiment_representation_established"]
    for field in ("finite_experiment_canonical_gradient_established", "sequential_efficiency_established",
                  "universal_geometry_established", "formally_verified", "qmd_established", "clt_established",
                  "ci_validity_established", "design_validity_established", "compiled_dependencies_authenticated"):
        assert saved[field] is False
    with pytest.raises(FrozenInstanceError):
        result.variance = F(9)
    saved["trajectories"][0]["candidate"] = "9"
    assert result.trajectories[0].candidate != 9


@pytest.mark.parametrize("field", ["score", "likelihood", "path", "model", "target_binding", "basis_order",
                                    "target", "rank", "coefficients", "candidate_mean", "variance", "pairing_residuals",
                                    "finite_experiment_representation_established", "finite_experiment_canonical_gradient_established",
                                    "sequential_efficiency_established", "extra"])
def test_strict_replay_rejects_semantic_claim_and_derived_record_mutations(field):
    saved = _run().to_dict()
    saved[field] = True if type(saved.get(field)) is not bool else not saved[field]
    with pytest.raises(FiniteHistoryEvaluationError, match="fresh evaluation"):
        replay_finite_experiment(saved, budget=BUDGET)


@pytest.mark.parametrize("change", ["u", "v", "radius", "target_action", "gram", "weight", "score", "candidate", "round-split", "kernels"])
def test_strict_replay_rejects_deep_mutations_even_with_updated_hashes(change):
    saved = _run().to_dict()
    if change in ("u", "v"):
        saved["basis"][0][change][0] = "99"
    elif change in ("radius", "target_action"):
        saved["basis"][0]["local_radius" if change == "radius" else change] = "99"
    elif change == "gram":
        saved["gram"][0][0] = "99"
    elif change in ("weight", "score", "candidate"):
        row = saved["trajectories"][0]
        if change == "score":
            row["scores"][0] = "99"
        else:
            row["probability" if change == "weight" else change] = "99"
    elif change == "round-split":
        saved["basis"] = saved["basis"] * 2
    else:
        saved["shared_kernels"]["sharing"] = "independent kernels by round"
        canonical = json.dumps(saved["shared_kernels"], sort_keys=True, separators=(",", ":"))
        saved["shared_kernels_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    with pytest.raises(FiniteHistoryEvaluationError, match="fresh evaluation"):
        replay_finite_experiment(saved, budget=BUDGET)


def test_replay_source_design_and_law_binding_cannot_be_relabelled_by_hash_alone():
    saved = _run().to_dict()
    saved["source_spec"]["estimand"]["policy"] = "another_policy"
    canonical = json.dumps(saved["source_spec"], sort_keys=True, separators=(",", ":"))
    saved["source_spec_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    with pytest.raises(FiniteHistoryContractError):
        replay_finite_experiment(saved, budget=BUDGET)


def test_zero_support_and_unsupported_sampling_conditions_remain_precise():
    law = _law()
    probabilities = list(law.probs)
    probabilities[1] += probabilities[0]
    probabilities[0] = F(0)
    with pytest.raises(FiniteExperimentError, match="full-support"):
        _run(law=DiscreteLaw(law.coords, law.support, tuple(probabilities)))
    for change in ("stopping", "drift", "unknown-policy", "future"):
        data = _source()
        design = data["sampling_design"]
        if change == "stopping":
            design["stopping"] = {"kind": "optional"}
        elif change == "drift":
            design["stationarity"] = "nonstationary"
        elif change == "unknown-policy":
            design["propensity"]["knowledge"] = "unknown"
        else:
            design["policy"]["definition"]["behavior"][0]["future_Y"] = 1
        with pytest.raises(FiniteHistoryContractError):
            _run(data)


@pytest.mark.parametrize("budget,reason", [
    (FiniteExperimentBudget(63), "terminal leaves"),
    (FiniteExperimentBudget(512, max_basis=4), "max_basis"),
    (FiniteExperimentBudget(512, max_gram_work=1599), "max_gram_work"),
])
def test_resource_limits_are_explicit_and_distinct_from_mathematical_failure(budget, reason):
    with pytest.raises(FiniteHistoryResourceLimit, match=reason):
        _run(budget=budget)


@pytest.mark.parametrize("budget", [None, True, FiniteExperimentBudget(True), FiniteExperimentBudget(64, max_basis=0),
                                   FiniteExperimentBudget(64, max_gram_work=0)])
def test_budget_is_required_and_strict(budget):
    with pytest.raises(FiniteExperimentError, match="budget|Budget"):
        _run(budget=budget)


def test_s1_nuisance_mutation_changes_binding_without_changing_experiment_geometry():
    data = _source()
    first = _run(data)
    changed = copy.deepcopy(data)
    changed["sampling_design"]["policy"]["definition"]["nuisance"][0]["values"][0]["value"] = "999"
    second = _run(changed)
    assert first.trajectories == second.trajectories and first.basis == second.basis
    assert first.gram == second.gram and first.target == second.target
    assert first.source_spec_json != second.source_spec_json


def test_solver_corruption_is_a_failed_check_and_singular_information_is_not_inverted(monkeypatch):
    import autoeif.sampling_experiment as experiment

    original = experiment._solve_exact
    monkeypatch.setattr(experiment, "_solve_exact", lambda matrix, rhs: [F(0)] * len(rhs))
    failed = _run()
    assert failed.status == "FAIL" and not failed.finite_experiment_representation_established
    assert any(failed.pairing_residuals)
    monkeypatch.setattr(experiment, "_solve_exact", original)
    monkeypatch.setattr(experiment, "inner", lambda law, left, right: F(0))
    with pytest.raises(FiniteExperimentError, match="rank-deficient"):
        _run()


def test_additional_assumptions_cannot_silently_keep_the_full_simplex_tangent():
    data = _source()
    data["model"]["assumptions"] = ["the context mean is fixed"]
    with pytest.raises(FiniteExperimentError, match="additional population assumptions"):
        _run(data)


def test_zero_dimensional_full_support_model_has_zero_representer():
    data = _source(1)
    d = data["sampling_design"]["policy"]["definition"]
    d["levels"] = {key: [0] for key in ("context", "action", "outcome")}
    d["target_policy"]["rows"] = [{"x": 0, "probabilities": ["1"]}]
    d["behavior"] = [{"round": 1, "history": [], "x": 0, "probabilities": ["1"]}]
    d["nuisance"] = [{"round": 1, "history": [], "values": [{"x": 0, "a": 0, "value": "19"}]}]
    law = DiscreteLaw(("X", "A", "Y"), ((F(0), F(0), F(0)),), (F(1),))
    result = _run(data, law)
    assert result.ok and result.rank == 0 and result.basis == () and result.gram == ()
    assert result.target == result.variance == result.candidate_mean == 0
    assert result.trajectories[0].candidate == 0
    assert replay_finite_experiment(result.to_dict(), budget=BUDGET) == result


def test_replay_budget_provenance_and_caller_caps_are_independent():
    saved = _run().to_dict()
    larger = FiniteExperimentBudget(1024, max_basis=32, max_gram_work=100_000)
    replay = replay_finite_experiment(saved, budget=larger)
    assert replay.execution_budget == larger
    fresh = replay.to_dict()
    assert fresh["execution_budget"] != saved["execution_budget"]
    fresh["execution_budget"] = saved["execution_budget"]
    assert fresh == saved
    with pytest.raises(FiniteHistoryResourceLimit, match="terminal leaves"):
        replay_finite_experiment(saved, budget=FiniteExperimentBudget(63))
    saved["execution_budget"]["max_basis"] = 4
    with pytest.raises(FiniteExperimentError, match="cannot cover"):
        replay_finite_experiment(saved, budget=larger)


def test_shared_kernel_local_path_is_not_an_ambient_affine_likelihood_tilt():
    data, law = _source(2, "context-adaptive"), _law()
    result = _run(data, law)
    xs, actions, ys, px, q, eta, pi = _original(data, law)
    cells = tuple(product(xs, actions, ys))
    # A mixed context/outcome direction includes the cross term in each
    # one-round joint density and all cross-round products in the experiment.
    u = dict(zip(xs, result.basis[0].u))
    v = dict(zip(cells, result.basis[1].v))
    step = F(1, 64)
    plusp = {x: p * (1 + step * u[x]) for x, p in px.items()}
    plusq = {c: p * (1 + step * v[c]) for c, p in q.items()}
    changed = _enumerate(data, plusp, plusq, pi, cells)
    base = {r.history: r.probability for r in result.trajectories}
    affine = {r.history: r.probability * (1 + step * (r.scores[0] + r.scores[1])) for r in result.trajectories}
    assert sum(changed.values()) == sum(affine.values()) == 1
    assert changed != affine
    assert any(plusp[x] * plusq[x, a, y] != px[x] * q[x, a, y] * (1 + step * (u[x] + v[x, a, y]))
               for x, a, y in cells)
    # The full trajectory score is still the first derivative at zero, not
    # a claim that the finite-epsilon likelihood is affine.
    errors = []
    for h in (F(1, 64), F(1, 128)):
        plus = _enumerate(data, {x: p * (1 + h * u[x]) for x, p in px.items()},
                          {c: p * (1 + h * v[c]) for c, p in q.items()}, pi, cells)
        minus = _enumerate(data, {x: p * (1 - h * u[x]) for x, p in px.items()},
                           {c: p * (1 - h * v[c]) for c, p in q.items()}, pi, cells)
        errors.append(max(abs((plus[r.history] - minus[r.history]) / (2 * h)
                              - base[r.history] * (r.scores[0] + r.scores[1])) for r in result.trajectories))
    assert errors[0] == 4 * errors[1]
    assert _target(plusp, plusq, eta) != result.target
    # Substituting observational assignment probabilities (2/5 here) into
    # the adaptive experiment gives a different complete trajectory law.
    observational_pi = {key: {a: F(2, 5) if a else F(3, 5) for a in actions} for key in pi}
    assert _enumerate(data, px, q, observational_pi, cells) != base
