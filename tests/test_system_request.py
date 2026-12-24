"""Public JSON entrypoints: independent shapes, horizons, gates and replay controls."""
import copy
from fractions import Fraction as F
from itertools import product

import pytest

from autoeif import system_request as public
from autoeif.formal.runner import LeanResult
from autoeif.lowrank_gaussian import LowRankGaussianModel, LowRankGaussianPoint
from autoeif.target import Node, TargetProgram


def _gaussian(shape=(2, 3), rank=1):
    m, n = shape
    names = tuple(f"Y{i}{j}" for i in range(m) for j in range(n))
    # U and V each contain a leading identity, so rank(UV) is exactly rank.
    u = [[F(int(i == k)) if i < rank else F((i + k) % 3 + 1) for k in range(rank)] for i in range(m)]
    v = [[F(int(k == j)) if j < rank else F((k + j) % 3 + 1) for j in range(n)] for k in range(rank)]
    mean = tuple(tuple(sum((u[i][k] * v[k][j] for k in range(rank)), F(0)) for j in range(n)) for i in range(m))
    model = LowRankGaussianModel(shape, rank, tuple((name, divmod(i, n)) for i, name in enumerate(names)),
                                tuple(tuple(F(i == j) for j in range(m*n)) for i in range(m*n)))
    matrix = Node("expectation", (Node("stack", tuple(Node("coord", name=name) for name in names), shape=shape),), over=names)
    body = Node("trace", (Node("matmul", (Node("ref", name="M"), Node("transpose", (Node("ref", name="M"),)))),))
    program = TargetProgram(2, (("M", matrix),), body)
    return {"version": 1, "family": "lowrank_gaussian", "program": program.to_dict(), "model": model.to_dict(),
            "point": LowRankGaussianPoint(mean).to_dict()}, mean


def _predictable(horizon=2, setting=0):
    cells = tuple(product((0,), (2, 5), (-1, 2)))
    behavior, nuisance = [], []
    for t in range(1, horizon+1):
        for past in product(cells, repeat=t-1):
            pi = F(1, 2) if not past else (F(3, 4) if past[-1][2] == 2 else F(1, 4))
            history = [list(row) for row in past]
            behavior.append({"round": t, "history": history, "x": 0, "probabilities": [str(1-pi), str(pi)]})
            nuisance.append({"round": t, "history": history, "values": [{"x": 0, "a": a, "value": "0"} for a in (2, 5)]})
    components = []
    for name, eta in (("left", F(1, 3)), ("right", F(3, 4))):
        problem = {
            "estimand": {"kind": "trajectory_policy_value", "stages": [["X", "A", "Y"]], "policy": "eta", "state_measure": "counting"},
            "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"]},
            "sampling_design": {
                "kind": "adaptive", "observation_unit": "round", "history": ["past_X", "past_A", "past_Y"],
                "filtration": ["past", "current"], "reveal_order": ["X", "A", "Y"],
                "policy": {"kind": "adaptive", "predictable": True, "definition": {
                    "kind": "finite_history_v1", "roles": {"context": "X", "action": "A", "outcome": "Y"},
                    "levels": {"context": [0], "action": [2, 5], "outcome": [-1, 2]},
                    "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                    "target_policy": {"id": "eta", "rows": [{"x": 0, "probabilities": [str(1-eta), str(eta)]}]},
                    "behavior": copy.deepcopy(behavior), "nuisance": copy.deepcopy(nuisance)}},
                "propensity": {"knowledge": "known", "recorded": True}, "positivity": {"declared": True, "lower_bound": "1/4"},
                "stationarity": "stationary", "horizon": {"kind": "fixed", "value": horizon}, "stopping": {"kind": "fixed_horizon"}}}
        components.append({"name": name, "problem": problem})
    probabilities = ((F(1, 3), F(2, 3)), (F(1, 5), F(4, 5)))[setting]
    masses = []
    for _, a, y in cells:
        qhigh = probabilities[int(a == 5)]
        masses.append(F(1, 2) * (qhigh if y == 2 else 1-qhigh))
    expression = Node("div", (Node("pow", (Node("ref", name="left"),), power=2), Node("ref", name="right")))
    return {"version": 1, "family": "predictable_functional", "components": components, "expression": expression.to_dict(),
            "law": {"coords": ["X", "A", "Y"], "support": [list(row) for row in cells], "probs": list(map(str, masses)), "label": "public finite example"},
            "budget": {"max_leaves": 128, "max_basis": 8, "max_gram_work": 4096}}


@pytest.mark.parametrize("shape,rank", [((1, 2), 1), ((2, 2), 1), ((2, 3), 2), ((3, 3), 2)])
def test_public_gaussian_multiple_shapes_ranks_original_target_and_replay(tmp_path, shape, rank):
    request, mean = _gaussian(shape, rank)
    report = public.solve_request(request, tmp_path, skip_formal=True)
    assert report["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert report["request"] == request and report["request_sha256"] == public._hash(request)
    expected = sum((value**2 for row in mean for value in row), F(0))
    assert report["evidence"]["target_value"] == [str(expected)]
    assert report["scope"]["tangent_connection"] == "DECLARED"
    assert not report["scope"]["statistical_model_tangent_kernel_proved"]
    replay = public.replay_request(report, tmp_path, skip_formal=True)
    assert replay["evidence"] == report["evidence"]
    assert replay["artifact_dir"] != report["artifact_dir"]
    assert replay["replay"]["saved_formal_receipt_authenticated"] is False


def test_public_matrix_output_and_linear_contrast_use_one_shared_experiment(tmp_path):
    request, mean = _gaussian((2, 3), 1)
    request["program"]["body"] = {"op": "ref", "name": "M"}
    vector = public.solve_request(request, tmp_path, skip_formal=True)
    assert vector["evidence"]["target_shape"] == [2, 3]
    assert vector["evidence"]["target_value"] == [str(v) for row in mean for v in row]
    names = [entry[0] for entry in request["model"]["entry_layout"]]
    contrast = copy.deepcopy(request)
    contrast["program"] = TargetProgram(1, (), Node("sub", tuple(
        Node("expectation", (Node("coord", name=name),), over=tuple(names)) for name in names[:2]))).to_dict()
    scalar = public.solve_request(contrast, tmp_path, skip_formal=True)
    coefficients = vector["evidence"]["coefficient_contract"]["candidate_coefficients"]
    expected = [str(F(a)-F(b)) for a, b in zip(coefficients[0], coefficients[1])]
    assert scalar["evidence"]["coefficient_contract"]["candidate_coefficients"] == [expected]
    covariance = vector["evidence"]["coefficient_contract"]["candidate_covariance"]
    variance = F(covariance[0][0]) + F(covariance[1][1]) - 2*F(covariance[0][1])
    assert scalar["evidence"]["coefficient_contract"]["candidate_covariance"] == [[str(variance)]]


@pytest.mark.parametrize("horizon", [1, 2, 3])
@pytest.mark.parametrize("setting", [0, 1])
def test_public_predictable_original_target_multiple_horizons_distributions(tmp_path, horizon, setting):
    request = _predictable(horizon, setting)
    report = public.solve_request(request, tmp_path, skip_formal=True)
    assert report["status"] == "NUMERICALLY_VERIFIED_ONLY"
    high = ((F(1, 3), F(2, 3)), (F(1, 5), F(4, 5)))[setting]
    means = tuple(-1 + 3*q for q in high)
    left = F(2, 3)*means[0] + F(1, 3)*means[1]
    right = F(1, 4)*means[0] + F(3, 4)*means[1]
    assert report["evidence"]["target"] == str(left**2/right)
    assert len(report["evidence"]["representation"]["candidate"]) == 4**horizon
    assert report["scope"]["finite_horizon_experiment"]
    assert not report["scope"]["ci_validity_established"]
    assert public.replay_request(report, tmp_path, skip_formal=True)["evidence"] == report["evidence"]


def test_scalar_delegates_existing_pipeline_with_exact_problem_and_options(tmp_path, monkeypatch):
    from autoeif import pipeline
    captured = {}
    class Result:
        verdict = "NUMERICALLY_VERIFIED_ONLY"
        def to_dict(self):
            return {"candidate": {"canonical_ir": "retained", "sha256": "a"*64}, "formal_verification": None,
                    "proof_scope": None, "sampling_design_scope": {}, "numerical_verification": {"status": "PASS"}}
    def run(spec, **kwargs):
        captured["spec"], captured["options"] = spec, kwargs
        return Result()
    monkeypatch.setattr(pipeline, "run", run)
    problem = {"estimand": {"kind": "mean", "of": "Y"}, "model": {"kind": "nonparametric", "observation": ["Y"]}}
    report = public.solve_request({"version": 1, "family": "scalar", "problem": problem}, tmp_path, skip_formal=True)
    assert captured["spec"].estimand.kind == "mean" and captured["options"]["skip_formal"] is True
    assert captured["options"]["lean_config"] is public.DEFAULT_CONFIG
    assert report["evidence"]["candidate"]["canonical_ir"] == "retained" and not report["formal"]["accepted"]


@pytest.mark.parametrize("change", ["version", "extra", "family", "nonjson"])
def test_strict_json_envelope_refuses_ambiguity_before_any_output(tmp_path, change):
    request, _ = _gaussian()
    if change == "version":
        request["version"] = True
    elif change == "extra":
        request["gold_candidate"] = "forbidden"
    elif change == "family":
        request["family"] = "automatic_guessed_model"
    else:
        request["point"]["mean"] = ((1, 2),)
    with pytest.raises(public.SystemRequestError):
        public.solve_request(request, tmp_path / "untouched", skip_formal=True)
    assert not (tmp_path / "untouched").exists()


@pytest.mark.parametrize("change", ["completion", "wrong_rank", "covariance"])
def test_gaussian_assumption_failures_are_explicit_and_never_change_model(tmp_path, change):
    request, _ = _gaussian((2, 2), 1)
    if change == "completion":
        request["model"]["observation_scheme"] = "matrix_completion"
    elif change == "wrong_rank":
        request["point"]["mean"] = [["1", "0"], ["0", "1"]]
    else:
        request["model"]["known_covariance"][0][0] = "0"
    report = public.solve_request(request, tmp_path, skip_formal=True)
    assert report["status"] == "UNSUPPORTED" and report["evidence"] is None
    assert report["request"] == request and not report["formal"]["accepted"]


@pytest.mark.parametrize("change", ["estimated", "stopping", "positivity", "mismatched_policy"])
def test_predictable_assumption_refusals_keep_original_experiment(tmp_path, change):
    request = _predictable()
    design = request["components"][1]["problem"]["sampling_design"]
    if change == "estimated":
        design["propensity"]["knowledge"] = "estimated"
    elif change == "stopping":
        design["stopping"]["definition"] = {"stop_if": "Y=2"}
    else:
        design["policy"]["definition"]["behavior"][0]["probabilities"] = ["0", "1"] if change == "positivity" else ["1/4", "3/4"]
    report = public.solve_request(request, tmp_path, skip_formal=True)
    assert report["status"] == "UNSUPPORTED" and report["request"] == request
    assert not report["formal"]["accepted"] and report["reason"]


@pytest.mark.parametrize("gate", ["none", "statement", "candidate", "derivative", "containment", "axioms"])
def test_conditional_formal_path_passes_full_runner_contract_and_requires_all_gates(tmp_path, monkeypatch, gate):
    request, _ = _gaussian((1, 2), 1)
    captured = {}
    def check(source, theorem, path, **kwargs):
        captured.update(kwargs)
        captured["source"] = source
        return LeanResult(status="VERIFIED", theorem=theorem, artifact_path=str(path), returncode=0,
                          type_checked=gate != "statement", candidate_bound=gate != "candidate",
                          derivative_bound=gate != "derivative", contained=gate != "containment",
                          axioms=["sorryAx"] if gate == "axioms" else ["propext", "Classical.choice", "Quot.sound"])
    monkeypatch.setattr(public, "check_artifact", check)
    report = public.solve_request(request, tmp_path, skip_formal=False)
    assert captured["expected_type"] and captured["candidate_binding"] and captured["prelude_pins"]
    assert "statement_names" in captured
    assert captured["required_modules"] == ("StatLean.AsymptoticStatistics.Core.EIF",)
    assert "concrete_normal_equations" in captured["source"]
    assert report["formal"]["accepted"] is (gate == "none")
    if gate != "none":
        assert report["formal"]["status"] == "REJECTED_AUDIT_GATES"
        assert report["formal"]["scope"]["candidate_representation"] == "UNVERIFIED"
        assert report["formal"]["scope"]["candidate_membership"] == "UNVERIFIED"
        assert report["formal"]["scope"]["tangent_connection"] == "UNVERIFIED"
        assert not report["formal"]["scope"]["certified_eif_relative_to_compiled_derivative"]
    else:
        assert report["formal"]["scope"]["candidate_representation"] == "PROVED"
        assert report["formal"]["scope"]["candidate_membership"] == "PROVED"
        assert report["formal"]["scope"]["retained_derivative_binding"] == "BOUND"
        assert report["formal"]["scope"]["certified_eif_relative_to_compiled_derivative"]
        assert report["formal"]["scope"]["tangent_connection"] == "DECLARED"
        assert not any("No retained-derivative binding was recorded" in text
                       for text in report["formal"]["scope"]["undischarged"])
    assert report["status"] == ("CONDITIONAL_CERTIFICATE" if gate == "none" else "NUMERICALLY_VERIFIED_ONLY")
    assert report["scope"]["tangent_connection"] == "DECLARED" and not report["scope"]["statistical_model_tangent_kernel_proved"]


def test_replay_rejects_forged_candidate_even_with_rehashed_record(tmp_path):
    request, _ = _gaussian()
    report = public.solve_request(request, tmp_path, skip_formal=True)
    report["evidence"]["coefficient_contract"]["candidate_coefficients"][0][0] = "999"
    report.pop("record_sha256")
    report["record_sha256"] = public._hash(report)
    with pytest.raises(public.SystemRequestError, match="fresh replay"):
        public.replay_request(report, tmp_path, skip_formal=True)


def test_replay_cannot_promote_saved_formal_claim_when_formal_is_skipped(tmp_path):
    request, _ = _gaussian()
    report = public.solve_request(request, tmp_path, skip_formal=True)
    report["status"], report["formal"] = "CONDITIONAL_CERTIFICATE", {"status": "CONDITIONAL_CERTIFICATE", "accepted": True}
    report.pop("record_sha256")
    report["record_sha256"] = public._hash(report)
    fresh = public.replay_request(report, tmp_path, skip_formal=True)
    assert fresh["status"] == "NUMERICALLY_VERIFIED_ONLY" and fresh["formal"]["accepted"] is False
    assert fresh["replay"]["saved_formal_receipt_authenticated"] is False


def test_scalar_structural_numeric_refusal_is_reported_unsupported(tmp_path, monkeypatch):
    # The public envelope maps the numeric layer's structural refusal to the
    # UNSUPPORTED status like every other reasoned refusal; it is not an
    # infrastructure failure and must not escape the solver.
    from autoeif import pipeline
    from autoeif.numeric import DiscreteLayerInapplicable

    def run(spec, **kwargs):
        raise DiscreteLayerInapplicable(
            "raw density has a continuous/Lebesgue source coordinate; "
            "no exact finite-law evaluator")

    monkeypatch.setattr(pipeline, "run", run)
    problem = {"estimand": {"kind": "mean", "of": "Y"}, "model": {"kind": "nonparametric", "observation": ["Y"]}}
    report = public.solve_request({"version": 1, "family": "scalar", "problem": problem}, tmp_path, skip_formal=True)
    assert report["status"] == "UNSUPPORTED"
    assert "Lebesgue" in report["reason"]
    assert not (report.get("formal") or {}).get("accepted")
