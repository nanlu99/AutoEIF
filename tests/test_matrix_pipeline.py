"""Bounded public matrix wrapper, joint original-source checks, and raw replay.

Authorized arithmetic primitives only. All expected means/covariances below are
direct finite sums on the declared original integrand; no compiler derivative
or component target evaluator supplies them.
"""
from __future__ import annotations

import copy
import hashlib
import json
from fractions import Fraction as F

import pytest

from autoeif import matrix_pipeline, pipeline
from autoeif.bundle import spec_record
from autoeif.ir import Add, Const, Indicator, Mul, Obs, candidate_hash
from autoeif.matrix_pipeline import replay_matrix_report, run_matrix
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec
from autoeif.target import Node, TargetProgram
from autoeif.target_eval import evaluate_matrix_target_result


def _coord(name):
    return Node("coord", name=name)


def _const(value):
    return Node("const", value=F(value))


def _body():
    return Node("expectation", args=(Node("stack", shape=(2, 2), args=(
        _coord("X"), _coord("Y"), Node("mul", args=(_coord("X"), _coord("Y"))),
        Node("pow", args=(_coord("X"),), power=2))),), over=("X", "Y"))


def _spec(body=None, *, design=None):
    data = {"estimand": {"kind": "expression", "program":
                         TargetProgram(2, (), body or _body()).to_dict()},
            "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                      "structured_assumptions": [{"kind": "discrete", "of": name}
                                                 for name in ("X", "Y")]}}
    if design is not None:
        data["sampling_design"] = design
    return ProblemSpec.from_dict(data)


def _laws():
    support = tuple(tuple(F(v) for v in row) for row in
                    ((-1, 2), (1, 5), (2, -1), (0, 3), (3, 4), (-2, 1)))
    return tuple(DiscreteLaw(("X", "Y"), support, tuple(F(i, 21) for i in weights), label)
                 for weights, label in ((range(1, 7), "nonuniform"),
                                         (range(6, 0, -1), "reversed-weights")))


def _features(point):
    x, y = point
    return x, y, x * y, x * x


def _moments(law):
    return tuple(sum((p * _features(point)[i] for point, p in zip(law.support, law.probs)), F(0))
                 for i in range(4))


def _rehash(report):
    body = {key: value for key, value in report.items() if key != "matrix_record_sha256"}
    report["matrix_record_sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


def test_actual_matrix_components_joint_covariance_separate_centering_and_replay(tmp_path):
    spec = _spec(design={"kind": "iid", "observation_unit": "row"})
    laws = _laws()
    coefficients = (F(1), F(0), F(-2), F(3))
    result = run_matrix(spec, laws=laws, artifact_dir=tmp_path, fixed_contrast=coefficients)
    report = result.to_dict()
    assert result.status == result.numerical.status == "PASS", report
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.shape == (2, 2) and len(result.components) == 4
    assert report["source_spec"] == spec_record(spec)
    assert report["ordered_indices"] == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert report["joint_numerical_verification"]["n_directions"] == 10
    assert report["joint_numerical_verification"]["n_component_comparisons"] == 40
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert not report["matrix_efficiency_established"]
    assert not report["sampling_design_scope"]["design_validity_established"]
    assert "No joint Lean proof" in result.to_markdown()
    replay_spec, nodes = replay_matrix_report(json.loads(json.dumps(report)))
    assert replay_spec == spec
    assert tuple(candidate_hash(node) for node in nodes) == tuple(
        child.candidate_sha for child in result.components)
    for law, row in zip(laws, report["joint_numerical_verification"]["laws"]):
        means = _moments(law)
        expected = tuple(tuple(value - means[i] for i, value in enumerate(_features(point)))
                         for point in law.support)
        covariance = tuple(tuple(sum((p * values[i] * values[j] for p, values
                                     in zip(law.probs, expected)), F(0)) for j in range(4))
                           for i in range(4))
        assert tuple(map(F, row["target_values"])) == means
        assert row["candidate_means"] == ["0"] * 4
        assert tuple(tuple(map(F, line)) for line in row["covariance"]) == covariance
        assert covariance[0][1] != 0
        assert len(row["directions"]) == len(law.support) - 1
        assert [F(params["psi_plug"]) for params in row["candidate_parameters"]] == list(means)
        for i, (child, node) in enumerate(zip(result.components, nodes)):
            assert child.spec.model == spec.model
            assert child.spec.sampling_design == spec.sampling_design
            params = {"psi_plug": means[i]}
            assert tuple(eval_ir(node, dict(zip(law.coords, point)), law, params, cache={})
                         for point in law.support) == tuple(values[i] for values in expected)
        contrast_values = tuple(sum((c * v for c, v in zip(coefficients, values)), F(0))
                                for values in expected)
        assert F(row["contrast"]["candidate_mean"]) == 0
        assert F(row["contrast"]["target_value"]) == sum(
            (c * v for c, v in zip(coefficients, means)), F(0))
        assert F(row["contrast"]["variance"]) == sum(
            (p * value**2 for p, value in zip(law.probs, contrast_values)), F(0))
    # The scalar trace is an actual existing scalar compiler route, not a
    # separately supplied influence-function formula.
    scalar_spec = _spec(Node("trace", args=(_body(),)))
    trace = pipeline.run(scalar_spec, laws=laws, refold=False, skip_formal=True,
                         skip_continuous=True, artifact_dir=tmp_path / "trace")
    assert trace.numerical is not None and trace.numerical.status == "PASS"
    for law in laws:
        means = _moments(law)
        for point in law.support:
            obs = dict(zip(law.coords, point))
            actual = eval_ir(trace.candidate_node, obs, law, {"psi_plug": means[0] + means[3]})
            assert actual == (eval_ir(nodes[0], obs, law, {"psi_plug": means[0]})
                              + eval_ir(nodes[3], obs, law, {"psi_plug": means[3]}))


def test_sign_centering_and_component_mutations_fail_joint_checks(tmp_path, monkeypatch):
    spec, law = _spec(), _laws()[0]
    baseline = run_matrix(spec, laws=(law,), artifact_dir=tmp_path / "good")
    assert baseline.status == "PASS", baseline.to_dict()
    original = baseline.components[0].candidate_node
    mutations = (Mul((Const(-1), original)), Add((original, Const(1))),
                 baseline.components[1].candidate_node)
    # The refuted child is withheld, so the PUBLISHED joint rows carry no values
    # (output gate). The joint check's own record is observed just before that
    # redaction (test-only), to keep checking what the check computed.
    computed = {}
    redact = matrix_pipeline._redact_withheld_joint

    def observe(joint):
        computed["joint"] = copy.deepcopy(joint)
        redact(joint)
    monkeypatch.setattr(matrix_pipeline, "_redact_withheld_joint", observe)
    for i, mutation in enumerate(mutations):
        result = run_matrix(spec, laws=(law,), artifact_dir=tmp_path / f"bad_{i}",
                            candidate_overrides=(mutation, None, None, None))
        assert result.status == "FAIL", result.to_dict()
        assert result.joint_numerical_verification["status"] == "FAIL"
        published = result.joint_numerical_verification["laws"][0]
        assert published["candidate_means"] == published["covariance"] == "[withheld]"
        if i == 1:
            assert any("component 0 mean is 1" in f
                       for f in result.joint_numerical_verification["failures"])
            row = computed["joint"]["laws"][0]
            assert row["candidate_means"][0] == "1"
            # Covariance is centered, so adding a constant does not change it.
            assert row["covariance"] == baseline.joint_numerical_verification["laws"][0]["covariance"]


def test_joint_basis_catches_last_positive_cell_even_if_child_claims_pass(monkeypatch, tmp_path):
    spec, law = _spec(), _laws()[0]
    baseline = run_matrix(spec, laws=(law,), artifact_dir=tmp_path / "good")
    assert baseline.status == "PASS", baseline.to_dict()
    # Zero-mean error constant on the first five cells: its score action is
    # zero on directions 1..4 but nonzero on required direction 5.
    error = Add((Indicator(Obs("X"), F(-2)), Const(-law.probs[-1])))
    bad = Add((baseline.components[0].candidate_node, error))
    real_run = pipeline.run

    def conceal_child_failure(*args, **kwargs):
        child = real_run(*args, **kwargs)
        child.numerical.status = "PASS"
        child.numerical.failures = []
        child.verdict = pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
        return child

    monkeypatch.setattr(pipeline, "run", conceal_child_failure)
    result = run_matrix(spec, laws=(law,), artifact_dir=tmp_path / "concealed",
                        candidate_overrides=(bad, None, None, None))
    assert all(child.numerical.status == "PASS" for child in result.components)
    assert result.status == "FAIL", result.to_dict()
    failures = result.joint_numerical_verification["failures"]
    assert any("positive_cell_5_minus_anchor_0 component 0" in failure for failure in failures)
    assert not any("mean is" in failure for failure in failures)


def test_replay_refuses_rehashed_source_order_candidate_and_covariance_tampering(tmp_path):
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path)
    original = result.to_dict()
    assert result.status == "PASS", original
    for mutation in ("design", "order", "child_source", "candidate", "covariance", "formal"):
        report = copy.deepcopy(original)
        if mutation == "design":
            report["source_spec"]["sampling_design"] = {"kind": "adaptive"}
            report["source_spec_sha256"] = hashlib.sha256(json.dumps(
                report["source_spec"], sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        elif mutation == "order":
            report["components"].reverse()
        elif mutation == "child_source":
            report["components"][0]["source_spec"]["model"]["observation"].reverse()
        elif mutation == "candidate":
            report["components"][0]["candidate_sha256"] = "0" * 64
        elif mutation == "covariance":
            report["joint_numerical_verification"]["laws"][0]["covariance"][0][1] = "0"
        else:
            report["matrix_efficiency_established"] = True
        _rehash(report)
        with pytest.raises(ValueError):
            replay_matrix_report(report)


def test_undefined_original_trace_operand_prevents_any_child_derivation(monkeypatch, tmp_path):
    hidden = Node("trace", args=(Node("stack", shape=(2, 2), args=(
        _const(1), Node("div", args=(_const(1), _const(0))), _const(0), _const(2))),))
    spec = _spec(Node("stack", shape=(2, 1), args=(hidden, _const(3))))

    def forbidden(*args, **kwargs):
        raise AssertionError("a child ran before original target domain validation")

    monkeypatch.setattr(pipeline, "run", forbidden)
    result = run_matrix(spec, laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "ERROR", result.to_dict()
    assert "denominator" in result.error
    assert result.components == ()


@pytest.mark.parametrize("coefficients", [(1, 2), (1, 0, 0, .5), (True, 0, 0, 1), "1,0,0,1"])
def test_invalid_contrast_is_refused_before_child_derivation(coefficients, tmp_path):
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path,
                        fixed_contrast=coefficients)
    assert result.status == "ERROR"
    assert result.components == ()


def test_missing_evidence_scalar_and_resource_bound_are_not_passes(monkeypatch, tmp_path):
    assert run_matrix(_spec(), laws=(), artifact_dir=tmp_path).status == "UNSUPPORTED"
    scalar = _spec(Node("expectation", args=(_coord("X"),), over=("X", "Y")))
    assert run_matrix(scalar, laws=(_laws()[0],), artifact_dir=tmp_path).status == "UNSUPPORTED"
    many = DiscreteLaw(("X", "Y"), tuple((F(i), F(0)) for i in range(129)),
                       (F(1, 129),) * 129, "over-bound")

    def forbidden(*args, **kwargs):
        raise AssertionError("resource refusal must precede target evaluation")

    monkeypatch.setattr(matrix_pipeline, "evaluate_matrix_target_result", forbidden)
    result = run_matrix(_spec(), laws=(many,), artifact_dir=tmp_path)
    assert result.status == "UNSUPPORTED"
    assert "RESOURCE/UNSUPPORTED" in result.error


def test_original_oracle_checks_every_signed_tilt(monkeypatch, tmp_path):
    seen = set()
    real_evaluate = evaluate_matrix_target_result

    def capture(program, law, **kwargs):
        seen.add(law.probs)
        return real_evaluate(program, law, **kwargs)

    monkeypatch.setattr(matrix_pipeline, "evaluate_matrix_target_result", capture)
    law = _laws()[0]
    result = run_matrix(_spec(), laws=(law,), artifact_dir=tmp_path)
    assert result.status == "PASS", result.to_dict()
    assert len(seen) == 1 + (len(law.support) - 1) * 2 * 4


def test_child_numerical_pass_does_not_override_nonpassing_overall_verdict(monkeypatch, tmp_path):
    real_run = pipeline.run

    def inconsistent_child(*args, **kwargs):
        child = real_run(*args, **kwargs)
        assert child.numerical.status == "PASS"
        child.verdict = pipeline.Verdict.INCONSISTENT_VERIFICATION_RESULTS
        return child

    monkeypatch.setattr(pipeline, "run", inconsistent_child)
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "FAIL", result.to_dict()
    assert result.joint_numerical_verification["status"] == "PASS"


@pytest.mark.parametrize("later_unavailable", ["candidate", "joint"])
def test_known_child_failure_survives_later_unavailable_work(monkeypatch, tmp_path, later_unavailable):
    real_run = pipeline.run
    calls = 0

    def mixed_children(*args, **kwargs):
        nonlocal calls
        child = real_run(*args, **kwargs)
        calls += 1
        if calls == 1:
            child.numerical.status = "FAIL"
            child.verdict = pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
        elif calls == 2 and later_unavailable == "candidate":
            child.raw_candidate_replay = ""
        return child

    monkeypatch.setattr(pipeline, "run", mixed_children)
    if later_unavailable == "joint":
        def unavailable(*args, **kwargs):
            raise ValueError("required joint candidate evaluation unavailable")
        monkeypatch.setattr(matrix_pipeline, "_joint_check", unavailable)
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "FAIL", result.to_dict()
    assert result.joint_numerical_verification["status"] in {"ERROR", "UNSUPPORTED"}
    assert result.error


def test_structural_numeric_refusal_in_joint_check_is_unsupported_not_a_crash(tmp_path, monkeypatch):
    # DiscreteLayerInapplicable is the numeric layer's structural refusal. The
    # scalar layer reports it as UNSUPPORTED; the joint original-target check
    # re-evaluates the same nodes and must not let it escape as an exception.
    from autoeif.numeric import DiscreteLayerInapplicable

    def refuse(*args, **kwargs):
        raise DiscreteLayerInapplicable(
            "the candidate contains the marginal density f_Y at a point; "
            "a finitely supported law has no Lebesgue density")

    monkeypatch.setattr(matrix_pipeline, "_joint_check", refuse)
    result = run_matrix(_spec(), laws=_laws(), artifact_dir=tmp_path)
    assert result.joint_numerical_verification["status"] == "UNSUPPORTED"
    assert "DiscreteLayerInapplicable" in result.error
    assert "marginal density" in result.error
    assert result.status != "PASS"
    assert result.to_dict()["joint_numerical_verification"]["status"] == "UNSUPPORTED"
