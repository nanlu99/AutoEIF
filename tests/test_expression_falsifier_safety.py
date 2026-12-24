"""A falsifier may pass only after its required numerical checks completed."""

from fractions import Fraction

import pytest

from autoeif import pipeline
from autoeif.ir import Add, Const, Obs
from autoeif.numeric import DiscreteLaw, psi_evaluator, verify_candidate
from autoeif.spec import ProblemSpec
from autoeif.target import Node, TargetProgram
from autoeif.target_eval import TargetBudgetExceeded, TargetLawError, TargetUndefined

DEFAULT_STEPS = tuple(Fraction(1, denominator) for denominator in (1000, 2000, 4000, 8000))
SMALLER_STEPS = (Fraction(1, 16000), Fraction(1, 32000))


def constant(value):
    return Node("const", value=Fraction(value))


def mean_y():
    return Node("expectation", args=(Node("coord", name="Y"),), over=("Y",))


def expression_spec(body, definitions=()):
    program = TargetProgram(version=1, definitions=tuple(definitions), body=body)
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program.to_dict()},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "assumptions": ["Observations are i.i.d. draws from P."]},
    })


def binary_law():
    return DiscreteLaw(("Y",), ((Fraction(0),), (Fraction(1),)),
                       (Fraction(1, 2), Fraction(1, 2)), label="binary_safety_control")


def pole_spec(*, centre=Fraction(1, 2), offsets=None):
    """Ψ=m+0/q: equal to m near the base, undefined at stated path offsets."""
    if offsets is None:
        offsets = tuple(h / 2 for h in DEFAULT_STEPS)
    mean = Node("sub", args=(mean_y(), constant(centre)))
    factors = tuple(Node("sub", args=(
        Node("pow", args=(Node("ref", name="m"),), power=2), constant(offset**2),
    )) for offset in offsets)
    denominator = Node("mul", args=factors)
    body = Node("add", args=(
        Node("ref", name="m"),
        Node("div", args=(constant(0), Node("ref", name="q"))),
    ))
    return expression_spec(body, (("m", mean), ("q", denominator)))


def centred_y():
    return Add((Obs("Y"), Const(Fraction(-1, 2))))


def test_real_expression_control_completes_checks():
    spec = expression_spec(Node("sub", args=(mean_y(), constant(Fraction(1, 2)))))
    result = verify_candidate(spec, centred_y(), laws=[binary_law()])
    assert result.status == "PASS", result.to_dict()
    assert result.n_directions == 3


@pytest.mark.parametrize("exception_type", [TargetBudgetExceeded, TargetLawError])
@pytest.mark.parametrize("failure_at", ["base", "perturbed"])
@pytest.mark.parametrize("entry_point", ["verifier", "pipeline"])
def test_target_failures_are_structured_and_never_pass(
    monkeypatch, tmp_path, exception_type, failure_at, entry_point,
):
    import autoeif.target_eval as target_eval

    actual = target_eval.evaluate_target
    law = binary_law()
    spec = expression_spec(Node("sub", args=(mean_y(), constant(Fraction(1, 2)))))
    seen = []

    def injected(program, point_law, **kwargs):
        seen.append(point_law)
        failing = len(seen) == 1 if failure_at == "base" else point_law.probs != law.probs
        if failing:
            raise exception_type("injected finite-law target diagnostic")
        return actual(program, point_law, **kwargs)

    monkeypatch.setattr(target_eval, "evaluate_target", injected)
    if entry_point == "verifier":
        result = verify_candidate(spec, centred_y(), laws=[law])
    else:
        outcome = pipeline.run(
            spec, artifact_dir=tmp_path / "target-error", candidate_override=centred_y(),
            laws=[law], skip_formal=True, skip_continuous=True,
        )
        assert outcome.verdict != pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
        assert outcome.numerical is not None, outcome.error
        result = outcome.numerical
    assert seen, "fault injection must reach the independent target evaluator"
    assert result.status in {"ERROR", "UNSUPPORTED"}, result.to_dict()
    assert "injected finite-law target diagnostic" in result.reason


def test_default_steps_at_target_poles_do_not_count_as_completed_directions():
    spec, law = pole_spec(), binary_law()
    psi = psi_evaluator(spec)
    assert psi(law) == 0
    # Establish the real undefined integrands, independent of verifier bookkeeping.
    for h in DEFAULT_STEPS:
        for sign in (-1, 1):
            with pytest.raises(TargetUndefined):
                psi(law.contaminated(0, sign * h))
    result = verify_candidate(spec, Const(Fraction(0)), laws=[law])
    assert result.status != "PASS", result.to_dict()
    assert result.n_directions == 0, result.to_dict()
    assert result.reason


def test_smaller_steps_refute_wrong_zero_and_accept_real_derivative():
    spec, law = pole_spec(), binary_law()
    wrong = verify_candidate(spec, Const(Fraction(0)), laws=[law], steps=SMALLER_STEPS)
    correct = verify_candidate(spec, centred_y(), laws=[law], steps=SMALLER_STEPS)
    assert wrong.status == "FAIL", wrong.to_dict()
    assert wrong.n_directions == 3
    assert correct.status == "PASS", correct.to_dict()
    assert correct.n_directions == 3


def test_real_pipeline_cannot_promote_wrong_zero_when_every_direction_is_missing(tmp_path):
    outcome = pipeline.run(
        pole_spec(), artifact_dir=tmp_path / "missing-directions", laws=[binary_law()],
        candidate_override=Const(Fraction(0)), skip_formal=True, skip_continuous=True,
    )
    assert outcome.numerical is not None, outcome.error
    assert outcome.numerical.status != "PASS", outcome.numerical.to_dict()
    assert outcome.verdict != pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY


def test_completed_zero_derivative_does_not_mask_other_missing_directions():
    # At the middle atom contamination preserves m=0, so its derivative really
    # completes and agrees with phi=0. Every other required direction hits a pole.
    law = DiscreteLaw(("Y",), ((Fraction(-1),), (Fraction(0),), (Fraction(1),)),
                      (Fraction(1, 3),) * 3, label="mixed_direction_coverage")
    offsets = tuple(h * scale for h in DEFAULT_STEPS
                    for scale in (Fraction(1), Fraction(1, 3), Fraction(2, 3)))
    spec = pole_spec(centre=Fraction(0), offsets=offsets)
    result = verify_candidate(spec, Const(Fraction(0)), laws=[law])
    assert result.status != "PASS", result.to_dict()
    assert result.n_directions == 1, result.to_dict()
    assert any("no admissible step" in warning for warning in result.warnings)
    assert result.reason


def test_actual_mean_zero_failure_is_retained_when_derivatives_are_unavailable():
    result = verify_candidate(pole_spec(), Const(Fraction(1)), laws=[binary_law()])
    assert result.status == "FAIL", result.to_dict()
    assert result.n_directions == 0, result.to_dict()
    assert result.max_mean_zero_error == 1
    assert any("E_P[phi]" in failure for failure in result.failures)


def test_undefined_base_law_is_still_a_domain_skip(monkeypatch):
    import autoeif.target_eval as target_eval

    actual = target_eval.evaluate_target
    law = binary_law()
    excluded = DiscreteLaw(law.coords, law.support, (Fraction(1, 3), Fraction(2, 3)),
                           label="excluded_base_domain")
    spec = expression_spec(mean_y())
    candidate = Add((Obs("Y"), Const(Fraction(-1, 2))))

    def domain_guard(program, point_law, **kwargs):
        if point_law.label == excluded.label:
            raise TargetUndefined("outside target domain control")
        return actual(program, point_law, **kwargs)

    monkeypatch.setattr(target_eval, "evaluate_target", domain_guard)
    result = verify_candidate(spec, candidate, laws=[excluded, law])
    assert result.status == "PASS", result.to_dict()
    assert result.n_directions == 3
    assert any("outside target domain control" in warning for warning in result.warnings)
