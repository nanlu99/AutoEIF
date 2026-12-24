"""Public opt-in path selection for a fixed-law conditional-square target.

The target and exact four-point law reuse the helper-level fixtures. The
numeric check still evaluates the original TargetProgram independently.
"""
from fractions import Fraction as F

import pytest
from test_compositional_dominated_path import _law, _program

from autoeif import pipeline, target_eval
from autoeif.ir import Const, candidate_hash, raw_from_json
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec, SpecError


def _spec(q_zero=F(2, 3), *, moving_outer=False, model_kind="nonparametric"):
    model = {
        "kind": model_kind,
        "observation": ["X", "Y"],
        "structured_assumptions": [
            {"kind": "iid"},
            {"kind": "discrete", "of": "X"},
            {"kind": "discrete", "of": "Y"},
        ],
    }
    if model_kind == "score_span":
        model["generator"] = {"of": "X"}
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": _program(
            q_zero, moving_outer=moving_outer).to_dict()},
        "model": model,
    })


@pytest.mark.parametrize("q_zero", [F(2, 3), F(1, 2)],
                         ids=["fixed-distinct", "fixed-equal-at-baseline"])
def test_public_auto_fixed_conditional_square_uses_dominated_path_and_independent_target(
        q_zero, tmp_path, monkeypatch):
    spec, law = _spec(q_zero), _law()
    spec.validate()
    calls = []
    actual_evaluate = target_eval.evaluate_target

    def traced_target(program, current_law, *args, **kwargs):
        calls.append(tuple(current_law.probs))
        return actual_evaluate(program, current_law, *args, **kwargs)

    monkeypatch.setattr(target_eval, "evaluate_target", traced_target)
    result = pipeline.run(
        spec, derivation_path="auto", refold=(q_zero == F(2, 3)), laws=[law],
        artifact_dir=tmp_path, skip_formal=False, skip_continuous=True,
    )
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.numerical.n_directions > 0
    assert tuple(law.probs) in calls
    assert any(probs != tuple(law.probs) for probs in calls), "the target was not tested on a path"
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, result.to_dict()
    assert result.contract_binding["candidate_is_derived"]
    assert result.derivative_node is not None
    stages = result.dependency_contract["compiled_derivative_stages"]
    assert stages["raw_representer"]["sha256"] != result.candidate_sha
    assert candidate_hash(raw_from_json(stages["raw_representer"]["raw_replay"])) == (
        stages["raw_representer"]["sha256"])
    assert stages["centered_derivative"]["sha256"] == result.derivative_sha
    assert not stages["centering"]["constructed_from_candidate"]
    assert not stages["score_action"]["constructed_from_candidate"]
    assert result.dependency_contract["available"]
    assert result.dependency_contract["raw_semantics"]
    path = result.dependency_contract["path_semantics"]
    assert path["selected_path"] == "compositional_dominated"
    assert path["extension"] == "EXTENSION_REQUIRES_ADDITIONAL_CONDITIONS"
    assert path["transfer"] == "TRANSFER_UNSUPPORTED"
    assert path["transfer_path"] == "point_mass"
    assert path["functional_derivative_lean"] == "NONE"
    assert path["obligations"]
    assert result.dependency_contract["unresolved_obligations"]
    assert any(condition["origin"] == "compositional_dominated_path"
               and not condition["discharged"]
               for condition in result.dependency_contract["conditions"])
    checked = result.to_dict()["candidate"]
    assert checked["representation"] == "raw"
    assert candidate_hash(raw_from_json(checked["raw_replay"])) == result.candidate_sha
    assert result.formal is None and "raw" in result.route_unsupported_reason.lower()


def test_public_auto_zero_candidate_is_refuted_without_changing_source_path(tmp_path):
    spec, law = _spec(), _law()
    good = pipeline.run(spec, derivation_path="auto", refold=False, laws=[law],
                        artifact_dir=tmp_path / "good", skip_formal=True,
                        skip_continuous=True)
    assert good.numerical is not None and good.numerical.status == "PASS", good.to_dict()
    bad = pipeline.run(spec, derivation_path="auto", refold=False, laws=[law],
                       candidate_override=Const(F(0)), artifact_dir=tmp_path / "bad",
                       skip_formal=True, skip_continuous=True)
    assert bad.numerical is not None and bad.numerical.status == "FAIL", bad.to_dict()
    assert bad.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
    assert not bad.contract_binding["candidate_is_derived"]
    assert bad.derivative_sha == good.derivative_sha
    assert bad.dependency_contract["path_semantics"] == good.dependency_contract["path_semantics"]


def test_public_fixed_q_and_moving_p_agree_at_baseline_but_not_as_functionals(tmp_path):
    law = _law()
    fixed_spec = _spec(F(1, 2))
    moving_spec = _spec(moving_outer=True)
    assert target_eval.evaluate_target(fixed_spec.estimand.params["program"], law) == (
        target_eval.evaluate_target(moving_spec.estimand.params["program"], law))

    options = {"refold": False, "laws": [law], "skip_formal": True,
               "skip_continuous": True}
    fixed = pipeline.run(fixed_spec, derivation_path="auto",
                         artifact_dir=tmp_path / "fixed", **options)
    # The moving-P target is a valid different functional. Its existing
    # point-mass adapter is an independent control, not an auto refusal.
    moving = pipeline.run(moving_spec, derivation_path="point_mass",
                          artifact_dir=tmp_path / "moving", **options)
    assert fixed.numerical is not None and fixed.numerical.status == "PASS", fixed.to_dict()
    assert moving.numerical is not None and moving.numerical.status == "PASS", moving.to_dict()
    assert fixed.candidate_sha != moving.candidate_sha

    fixed_with_moving = pipeline.run(
        fixed_spec, derivation_path="auto", candidate_override=moving.candidate_node,
        artifact_dir=tmp_path / "fixed-with-moving", **options)
    moving_with_fixed = pipeline.run(
        moving_spec, derivation_path="point_mass", candidate_override=fixed.candidate_node,
        artifact_dir=tmp_path / "moving-with-fixed", **options)
    assert fixed_with_moving.numerical is not None
    assert fixed_with_moving.numerical.status == "FAIL", fixed_with_moving.to_dict()
    assert moving_with_fixed.numerical is not None
    assert moving_with_fixed.numerical.status == "FAIL", moving_with_fixed.to_dict()
    assert fixed_with_moving.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
    assert moving_with_fixed.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED


def test_mean_default_and_explicit_point_mass_keep_hash_and_contract(tmp_path):
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    })
    law = DiscreteLaw(("Y",), ((F(0),), (F(3),)), (F(1, 2), F(1, 2)))
    options = {"laws": [law], "skip_formal": True, "skip_continuous": True}
    default = pipeline.run(spec, artifact_dir=tmp_path / "default", **options)
    explicit = pipeline.run(spec, derivation_path="point_mass",
                            artifact_dir=tmp_path / "explicit", **options)
    automatic = pipeline.run(spec, derivation_path="auto",
                             artifact_dir=tmp_path / "automatic", **options)
    assert default.numerical is not None and default.numerical.status == "PASS"
    assert explicit.numerical is not None and explicit.numerical.status == "PASS"
    assert automatic.numerical is not None and automatic.numerical.status == "PASS"
    assert default.candidate_sha == explicit.candidate_sha == automatic.candidate_sha
    assert default.derivative_sha == explicit.derivative_sha == automatic.derivative_sha
    assert default.dependency_contract == explicit.dependency_contract
    assert "path_semantics" not in default.dependency_contract
    assert automatic.dependency_contract["path_semantics"]["selected_path"] == "point_mass"


def test_public_auto_refuses_unsupported_source_and_restricted_model(tmp_path):
    # A selected scalar root is legal TargetProgram syntax, but the first
    # source-bound compositional adapter has no implicit-function stage.
    root_spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {},
            "body": {"op": "root", "parameter": "theta", "law": "P",
                     "bracket": ["-10", "10"],
                     "equation": {"op": "sub", "args": [
                         {"op": "expectation", "law": "P", "over": ["Y"],
                          "body": {"op": "coord", "name": "Y"}},
                         {"op": "parameter", "name": "theta"}]}}}},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "discrete", "of": "Y"}]},
    })
    unsupported = pipeline.run(
        root_spec, derivation_path="auto", refold=False,
        artifact_dir=tmp_path / "root", skip_formal=True, skip_continuous=True,
    )
    assert unsupported.verdict == pipeline.Verdict.DERIVATION_FAILED
    assert unsupported.candidate_node is None
    assert "unsupported" in unsupported.error.lower()

    restricted_mean = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "score_span", "observation": ["Y"],
                  "generator": {"of": "Y"}},
    })
    restricted = pipeline.run(
        restricted_mean, derivation_path="auto", artifact_dir=tmp_path / "restricted",
        skip_formal=True, skip_continuous=True,
    )
    assert restricted.verdict == pipeline.Verdict.DERIVATION_FAILED
    assert restricted.candidate_node is None
    assert "model" in restricted.error.lower() and "unsupported" in restricted.error.lower()

    with pytest.raises(SpecError, match="nonparametric"):
        pipeline.run(_spec(model_kind="score_span"), derivation_path="auto",
                     artifact_dir=tmp_path / "invalid")
