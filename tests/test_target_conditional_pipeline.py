"""Conditional definitions must differentiate with P, not become fixed plug-ins."""
from fractions import Fraction

from autoeif import pipeline
from autoeif.ir import Const
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.spec import ProblemSpec


def conditional_square_spec():
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {"m": {
                "op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
                "given": ["X"], "law": "P"}},
            "body": {"op": "expectation", "body": {
                "op": "pow", "base": {"op": "ref", "name": "m"}, "power": 2},
                "over": ["X"], "law": "P"}}},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "structured_assumptions": [{"kind": "iid"}]},
    })


def law():
    return DiscreteLaw(("X", "Y"), tuple(
        (Fraction(x), Fraction(y)) for x, y in ((0, 0), (0, 3), (1, 0), (1, 3))),
        (Fraction(1, 5), Fraction(3, 10), Fraction(2, 5), Fraction(1, 10)))


def test_conditional_square_uses_real_compiler_and_independent_target(tmp_path):
    spec, point_law = conditional_square_spec(), law()
    result = pipeline.run(spec, laws=[point_law], artifact_dir=tmp_path / "conditional",
                          skip_formal=True, skip_continuous=True)
    assert result.numerical is not None, result.error
    assert result.numerical.status == "PASS", result.numerical.to_dict()
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert psi_evaluator(spec)(point_law) == Fraction(9, 5)
    for x, y in point_law.support:
        m = Fraction(9, 5) if x == 0 else Fraction(3, 5)
        expected = 2 * m * (y - m) + m**2 - Fraction(9, 5)
        assert eval_ir(result.candidate_node, {"X": x, "Y": y}, point_law) == expected


def test_missing_conditional_derivative_cannot_pass(tmp_path):
    result = pipeline.run(conditional_square_spec(), laws=[law()],
                          artifact_dir=tmp_path / "wrong", candidate_override=Const(Fraction(0)),
                          skip_formal=True, skip_continuous=True)
    assert result.numerical is not None, result.error
    assert result.numerical.status == "FAIL"
    assert result.verdict != pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
