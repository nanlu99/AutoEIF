"""Public outputs must not expose unchecked candidates as usable answers.

A closed-form projection restores an established answer when membership could not be
checked; incomplete checks carry the one non-pass verdict REQUIRED_CHECKS_INCOMPLETE with
a specific reason code (asserted by ``assert_withheld``); a computed projection is
released only once its own membership is established. The diagnosis test checks the
compiled derivative by HASH, because its canonical IR is withheld too (on a nonparametric
model it is the candidate's formula).
"""
import json
from dataclasses import replace
from fractions import Fraction

import pytest

from autoeif import cli, pipeline, target_eval
from autoeif.ir import Const
from autoeif.numeric import DiscreteLaw
from autoeif.numeric_continuous import ContinuousResult
from autoeif.report import to_markdown
from autoeif.spec import ProblemSpec
from autoeif.system_request import solve_request


def mean_input():
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": {
                "op": "expectation", "over": ["Y"], "law": "P",
                "body": {"op": "coord", "name": "Y"}}}},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    }


def check(tmp_path, source=None, **kwargs):
    return pipeline.run(ProblemSpec.from_dict(source or mean_input()),
                        artifact_dir=tmp_path, skip_formal=True,
                        skip_continuous=True, **kwargs)


def limit_target_work(monkeypatch):
    evaluate = target_eval.evaluate_target_result

    def limited(program, law, **kwargs):
        return evaluate(program, law, **{**kwargs, "max_steps": 1})

    monkeypatch.setattr(target_eval, "evaluate_target_result", limited)


def assert_withheld(result, verdict, reason):
    # The SPECIFIC status and reason code, not merely
    # "some non-positive verdict".
    assert result.verdict == verdict, (result.verdict, result.candidate_withheld)
    assert reason in result.candidate_withheld["reason_codes"], result.candidate_withheld
    assert result.candidate_node is None
    assert result.candidate_sympy is None
    assert result.candidate_ir == result.candidate_latex == result.raw_candidate_replay == ""
    report = result.to_dict()
    assert report["candidate_withheld"]["status"] == "WITHHELD"
    assert report["candidate_withheld"]["candidate_sha256"]
    assert report["candidate"]["sympy"] is None
    assert report["candidate"]["canonical_ir"] == report["candidate"]["latex"] == ""
    assert "raw_replay" not in report["candidate"]
    assert "replay" not in report["candidate"]
    assert not report.get("statistical_presentation")
    assert "Candidate withheld" in to_markdown(result)


def test_checked_answer_is_still_available_without_lean(tmp_path):
    result = check(tmp_path)
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.candidate_node is not None and result.candidate_ir
    assert not result.candidate_withheld
    assert "candidate_withheld" not in result.to_dict()


def test_actual_target_work_limit_withholds_formula_and_replay(monkeypatch, tmp_path):
    assert check(tmp_path / "control").numerical.status == "PASS"
    limit_target_work(monkeypatch)
    result = check(tmp_path / "limited", refold=False)
    assert result.numerical.status == "UNSUPPORTED"
    assert result.numerical.incomplete_check == "TargetBudgetExceeded"
    assert "work limit" in result.numerical.reason
    assert_withheld(result, pipeline.Verdict.REQUIRED_CHECKS_INCOMPLETE, "TARGET_CHECK_INCOMPLETE")
    # The cause and source remain available for diagnosis and an honest rerun.
    assert result.source_spec and result.derivative_sha
    assert result.verdict == pipeline.Verdict.REQUIRED_CHECKS_INCOMPLETE
    assert "TARGET_CHECK_INCOMPLETE" in result.candidate_withheld["reason_codes"]
    report = result.to_dict()
    assert report["numerical_verification"]["incomplete_check"] == "TargetBudgetExceeded"
    assert report["compiled_derivative"] == {"sha256": result.derivative_sha, "withheld": True}


def test_target_limit_cannot_be_overridden_by_another_layer_pass(monkeypatch, tmp_path):
    limit_target_work(monkeypatch)
    monkeypatch.setattr(pipeline, "verify_candidate_continuous",
                        lambda *a, **k: ContinuousResult(status="PASS"))
    result = pipeline.run(ProblemSpec.from_dict(mean_input()), artifact_dir=tmp_path,
                          skip_formal=True)
    assert result.numerical_continuous.status == "PASS"
    assert_withheld(result, pipeline.Verdict.REQUIRED_CHECKS_INCOMPLETE, "TARGET_CHECK_INCOMPLETE")


def test_insufficient_root_precision_withholds_candidate(monkeypatch, tmp_path):
    from test_target_root_numeric import law, root, specification

    spec = specification(root(square=True))
    control = pipeline.run(spec, artifact_dir=tmp_path / "control", laws=[law()],
                           skip_formal=True, skip_continuous=True)
    assert control.numerical.status == "PASS", control.to_dict()
    evaluate = target_eval.evaluate_target_result

    def coarse(program, point_law, **kwargs):
        return evaluate(program, point_law, **{**kwargs, "root_width": Fraction(1)})

    monkeypatch.setattr(target_eval, "evaluate_target_result", coarse)
    result = pipeline.run(spec, artifact_dir=tmp_path / "coarse", laws=[law()],
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.incomplete_check == "TargetPrecisionInsufficient"
    assert_withheld(result, pipeline.Verdict.REQUIRED_CHECKS_INCOMPLETE, "TARGET_CHECK_INCOMPLETE")


@pytest.mark.parametrize("membership", ["ERROR", "NOT_CHECKED"])
def test_incomplete_membership_blocks_a_numerical_pass(monkeypatch, tmp_path, membership):
    # Mean(Y) is already in the product-model tangent, so the derivative check
    # passes even when the independent membership check is unavailable.
    source = mean_input()
    source["model"] = {
        "kind": "factorized", "observation": ["Y", "Z"],
        "conditional_independence": "declared",
        "factors": [{"of": c, "given": [], "status": "unrestricted"} for c in ("Y", "Z")],
    }
    source["estimand"]["program"]["body"]["over"] = ["Y", "Z"]
    law = DiscreteLaw(("Y", "Z"), ((0, 0), (0, 1), (1, 0), (1, 1)),
                      (Fraction(1, 4),) * 4)
    assert check(tmp_path / "control", source, laws=[law]).numerical.status == "PASS"
    verify = pipeline.verify_tangent

    def unavailable(*args, **kwargs):
        return replace(verify(*args, **kwargs), membership=membership,
                       warnings=["membership checker interrupted"])

    monkeypatch.setattr(pipeline, "verify_tangent", unavailable)
    result = check(tmp_path / "unavailable", source, laws=[law], project_onto_tangent=False)
    assert result.numerical.status == "PASS"
    assert "TANGENT_" + membership in result.candidate_withheld["reason_codes"]
    assert_withheld(result, pipeline.Verdict.REQUIRED_CHECKS_INCOMPLETE, "TANGENT_" + membership)
    # With the closed-form projection available (the default) the projection is
    # computed -- here Mean(Y) is already in T, so it is the same function -- but
    # its own membership is still unestablished, so it is NOT released either.
    projected = check(tmp_path / "projected", source, laws=[law])
    assert projected.projection is not None and projected.projection.ok
    assert_withheld(projected, pipeline.Verdict.REQUIRED_CHECKS_INCOMPLETE, "TANGENT_" + membership)
    assert projected.candidate_withheld["projection_applied"] is True
    from autoeif.numeric import eval_ir
    ey = sum((p * pt[0] for pt, p in zip(law.support, law.probs)), Fraction(0))
    node = projected._withheld_check_payload[0]
    values = [eval_ir(node, dict(zip(law.coords, pt)), law, params={"psi_plug": ey})
              for pt in law.support]
    assert values == [pt[0] - ey for pt in law.support]


def test_refuted_candidate_keeps_refutation_but_not_answer(tmp_path):
    result = check(tmp_path, candidate_override=Const(Fraction(0)))
    assert result.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
    assert result.numerical.failures
    assert_withheld(result, pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED, "NUMERICAL_FAIL")


def test_public_request_and_cli_do_not_republish_withheld_candidate(monkeypatch, tmp_path, capsys):
    limit_target_work(monkeypatch)
    request = {"version": 1, "family": "scalar", "problem": mean_input()}
    report = solve_request(request, tmp_path / "request", skip_formal=True)
    assert report["formal"]["accepted"] is False
    assert report["evidence"]["candidate"]["sympy"] is None
    assert report["evidence"]["candidate_withheld"]["status"] == "WITHHELD"
    code = cli.main(["derive-report", "--spec-json", json.dumps(mean_input()),
                     "--out-dir", str(tmp_path / "cli"), "--no-formal", "--format", "json"])
    assert code != 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["candidate"]["sympy"] is None
    assert saved["candidate"]["canonical_ir"] == ""
    assert saved["candidate_withheld"]["status"] == "WITHHELD"
