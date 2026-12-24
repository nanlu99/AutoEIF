"""Held averaging weights must survive the public compiler and numeric checks."""
from fractions import Fraction

from autoeif import pipeline
from autoeif.ir import Const
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.spec import ProblemSpec


def coord(name):
    return {"op": "coord", "name": name}


def average(body, over, law="P"):
    return {"op": "expectation", "body": body, "over": [over], "law": law}


def source_law():
    return DiscreteLaw(("X", "Y"), tuple(
        (Fraction(x), Fraction(y)) for x, y in ((0, 0), (0, 3), (1, 0), (1, 3))),
        (Fraction(1, 5), Fraction(3, 10), Fraction(2, 5), Fraction(1, 10)))


def specification(body, *, fixed_coordinate="X", values=(0, 1), discrete=False):
    assumptions = [{"kind": "iid"}]
    if discrete:
        assumptions.append({"kind": "discrete", "of": "X"})
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": body,
            "laws": {"Q": {"kind": "fixed_finite", "coordinates": [fixed_coordinate],
                            "support": [[value] for value in values],
                            "weights": ["1/4", "3/4"]}}}},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "structured_assumptions": assumptions}})


def checked(spec, tmp_path):
    law = source_law()
    result = pipeline.run(spec, laws=[law], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical is not None, result.error
    assert result.numerical.status == "PASS", result.numerical.reason
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    return result, law


def test_fixed_coefficient_multiplies_current_mean_derivative(tmp_path):
    body = average({"op": "mul", "args": [coord("X"), average(coord("Y"), "Y")]},
                   "X", "Q")
    spec = specification(body)
    result, law = checked(spec, tmp_path)
    assert psi_evaluator(spec)(law) == Fraction(9, 10)
    for x, y in law.support:
        assert eval_ir(result.candidate_node, {"X": x, "Y": y}, law) == (
            Fraction(3, 4) * (y - Fraction(6, 5)))


def test_same_coordinate_inner_p_mean_is_not_substituted_by_q_atom(tmp_path):
    body = average({"op": "add", "args": [coord("X"), average(coord("X"), "X"),
                                            coord("X")]}, "X", "Q")
    spec = specification(body)
    result, law = checked(spec, tmp_path)
    assert psi_evaluator(spec)(law) == 2
    for x, y in law.support:
        assert eval_ir(result.candidate_node, {"X": x, "Y": y}, law) == x - Fraction(1, 2)


def test_q_redraw_does_not_capture_inner_p_binder_inside_conditional(tmp_path):
    # E_QX[E_P[E_P[X] | X]] = E_P[X]: the innermost P expectation
    # binds X afresh, so neither the conditional nor Q atom can replace it.
    conditional = {"op": "conditional_expectation", "law": "P", "given": ["X"],
                   "body": average(coord("X"), "X")}
    spec = specification(average(conditional, "X", "Q"), discrete=True)
    law = source_law()
    target = sum((prob * point[0] for point, prob in zip(law.support, law.probs)), Fraction(0))
    assert target == Fraction(1, 2)
    assert psi_evaluator(spec)(law) == target

    result, law = checked(spec, tmp_path)
    for x, y in law.support:
        assert eval_ir(result.candidate_node, {"X": x, "Y": y}, law) == x - target


def test_fixed_loss_about_moving_mean_needs_no_overlap_assumption(tmp_path):
    body = average({"op": "pow", "base": {"op": "sub", "args": [
        coord("Y"), average(coord("Y"), "Y")]}, "power": 2}, "Y", "Q")
    spec = specification(body, fixed_coordinate="Y", values=(0, 4))
    result, law = checked(spec, tmp_path)
    assert psi_evaluator(spec)(law) == Fraction(156, 25)
    for x, y in law.support:
        assert eval_ir(result.candidate_node, {"X": x, "Y": y}, law) == (
            -Fraction(18, 5) * (y - Fraction(6, 5)))


def conditional_body():
    return average({"op": "conditional_expectation", "body": coord("Y"),
                    "given": ["X"], "law": "P"}, "X", "Q")


def test_fixed_discrete_conditional_average_uses_q_over_p_residual(tmp_path):
    spec = specification(conditional_body(), discrete=True)
    result, law = checked(spec, tmp_path)
    assert psi_evaluator(spec)(law) == Fraction(9, 10)
    for x, y in law.support:
        mean = Fraction(9, 5) if x == 0 else Fraction(3, 5)
        ratio = Fraction(1, 2) if x == 0 else Fraction(3, 2)
        assert eval_ir(result.candidate_node, {"X": x, "Y": y}, law) == ratio * (y - mean)


def test_fixed_discrete_density_keeps_its_compiler_record(monkeypatch, tmp_path):
    calls = []
    real_convert = pipeline.from_sympy

    def capture(expression, **kwargs):
        calls.append(kwargs.get("density_bindings") or {})
        return real_convert(expression, **kwargs)

    monkeypatch.setattr(pipeline, "from_sympy", capture)
    pipeline.run(specification(conditional_body(), discrete=True), laws=[source_law()],
                 artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert calls, "the real public call never reached candidate conversion"
    assert all("f_X" in table for table in calls), repr(calls)
    for table in calls:
        assert table["f_X"].coordinates == ("X",)
        assert table["f_X"].modality == ("discrete",)
        assert table["f_X"].perturbed is True


def test_frozen_conditional_plugin_is_rejected_by_independent_check(tmp_path):
    spec = specification(conditional_body(), discrete=True)
    result = pipeline.run(spec, laws=[source_law()], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True,
                          candidate_override=Const(Fraction(0)))
    assert result.numerical is not None, result.error
    assert result.numerical.status == "FAIL"
    assert result.verdict != pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY


def test_finite_numeric_law_does_not_authorize_continuous_conditional_point_values(tmp_path):
    result = pipeline.run(specification(conditional_body()), laws=[source_law()],
                          artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert result.verdict not in {pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY,
                                  pipeline.Verdict.FORMALLY_VERIFIED}
    assert "discrete" in str(result.error).lower(), result.to_dict()
