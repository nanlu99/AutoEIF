"""Independent finite-law controls for root values and numerical uncertainty.

Every candidate is handwritten in IR. These tests never derive the reference
target or solve it by consulting the candidate/compiler.
"""
from dataclasses import replace
from fractions import Fraction

from autoeif import numeric, target_eval
from autoeif.ir import Add, Const, Expectation, Mul, Obs, Pow, ScalarParam
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec


def constant(value):
    return {"op": "const", "value": str(value)}


def power(body, exponent):
    return {"op": "pow", "base": body, "power": exponent}


def operation(op, *args):
    return {"op": op, "args": list(args)}


def mean(exponent=1):
    body = {"op": "coord", "name": "Y"}
    return {"op": "expectation", "body": power(body, exponent), "over": ["Y"], "law": "P"}


def root(name="theta", *, square=False, moment=1):
    parameter = {"op": "parameter", "name": name}
    return {"op": "root", "parameter": name, "law": "P", "bracket": [0, 20],
            "equation": operation("sub", power(parameter, 2) if square else parameter,
                                  mean(moment))}


def specification(body):
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": ["Y"]}})


def law(reverse=False):
    probs = (Fraction(3, 4), Fraction(1, 4)) if reverse else (Fraction(1, 2), Fraction(1, 2))
    return DiscreteLaw(("Y",), ((Fraction(1),), (Fraction(3),)), probs)


def centered(exponent=1):
    body = Obs("Y") if exponent == 1 else Pow(Obs("Y"), exponent)
    return Add((body, Mul((Const(Fraction(-1)), Expectation(body)))))


def sqrt_candidate():
    return Mul((Const(Fraction(1, 2)), Pow(ScalarParam("theta"), -1), centered()))


def check(spec, candidate, **kwargs):
    return numeric.verify_candidate(spec, candidate, laws=kwargs.pop("laws", [law()]), **kwargs)


def assert_precision_refusal(result):
    assert result.status in {"ERROR", "UNSUPPORTED"}, result.to_dict()
    assert "precision" in result.reason.lower() or "uncertainty" in result.reason.lower(), (
        result.to_dict())
    assert result.exact_arithmetic is False


def test_root_scalars_are_distinct_from_outer_target_and_fresh_per_law():
    spec = specification(operation("mul", root(), root("eta", moment=2)))
    first, changed = law(), law(reverse=True)
    values = numeric.law_scalars(spec, first)
    assert values["theta"] == 2 and values["eta"] == 5
    assert values[spec.estimand.parameter_name] == 10
    values["theta"] = Fraction(999)
    assert numeric.law_scalars(spec, first, Fraction(10))["theta"] == 2
    next_values = numeric.law_scalars(spec, changed)
    assert next_values["theta"] == Fraction(3, 2)
    assert next_values["eta"] == 3
    assert next_values[spec.estimand.parameter_name] == Fraction(9, 2)


def test_rational_root_numeric_support_remains_exact_across_laws():
    spec = specification(power(root(), 2))
    candidate = Mul((Const(Fraction(2)), ScalarParam("theta"), centered()))
    result = check(spec, candidate, laws=[law(), law(reverse=True)])
    assert result.status == "PASS", result.to_dict()
    assert result.exact_arithmetic and result.n_directions > 0
    assert result.max_mean_zero_error == 0


def test_square_root_mean_has_numeric_support_with_explicit_inexactness():
    spec = specification(root(square=True))
    psi = numeric.psi_evaluator(spec)
    value = psi(law())
    assert Fraction(1) < value < Fraction(2)
    assert getattr(psi, "exact_arithmetic", True) is False
    result = check(spec, sqrt_candidate())
    assert result.status == "PASS", result.to_dict()
    assert result.exact_arithmetic is False
    assert result.n_directions > 0
    assert any("interval" in note.lower() or "inexact" in note.lower() for note in result.warnings)


def test_smooth_outer_root_composition_retains_both_derivative_terms():
    spec = specification(operation("add", power(root(square=True), 3), mean(2)))
    candidate = Add((Mul((Const(Fraction(3, 2)), ScalarParam("theta"), centered())),
                     centered(2)))
    result = check(spec, candidate)
    assert result.status == "PASS", result.to_dict()
    assert not result.exact_arithmetic


def test_wrong_sign_root_candidate_is_refuted_not_hidden_by_uncertainty():
    result = check(specification(root(square=True)),
                   Mul((Const(Fraction(-1)), sqrt_candidate())))
    assert result.status == "FAIL", result.to_dict()
    assert result.n_directions > 0 and result.failures
    assert not result.exact_arithmetic


def test_supplied_root_parameter_cannot_override_the_independent_value():
    spec = specification(power(root(), 2))
    candidate = Mul((Const(Fraction(2)), ScalarParam("theta"), centered()))
    good = check(spec, candidate, params={"theta": Fraction(2)})
    assert good.status == "PASS", good.to_dict()
    bad = check(spec, candidate, params={"theta": Fraction(999)})
    assert bad.status == "ERROR", bad.to_dict()
    assert "theta" in bad.reason and ("override" in bad.reason or "independent" in bad.reason)


def test_outer_target_interval_amplification_cannot_produce_a_pass():
    scale = Fraction(10**80)
    spec = specification(operation("mul", constant(scale), root(square=True)))
    candidate = Mul((Const(scale), sqrt_candidate()))
    result = check(spec, candidate)
    assert_precision_refusal(result)


def test_finite_difference_interval_is_scaled_by_inverse_step(monkeypatch):
    evaluate = target_eval.evaluate_target_result

    def coarser(program, point_law, **kwargs):
        return evaluate(program, point_law, **dict(kwargs, root_width=Fraction(1, 10**9)))

    monkeypatch.setattr(target_eval, "evaluate_target_result", coarser)
    result = check(specification(root(square=True)), sqrt_candidate(),
                   steps=(Fraction(1, 10**12), Fraction(1, 2 * 10**12)))
    assert_precision_refusal(result)


def test_midpoint_invisible_candidate_amplification_is_not_accepted():
    spec = specification(root(square=True))
    selected = target_eval.evaluate_target_result(spec.estimand.params["program"], law())
    midpoint = selected.roots[0].value
    difference = Add((ScalarParam("theta"), Const(-midpoint)))
    # Exactly zero at the chosen midpoint, but not at the irrational root.
    hidden = Mul((Const(Fraction(10**100)), Pow(difference, 2), centered()))
    result = check(spec, Add((sqrt_candidate(), hidden)))
    assert_precision_refusal(result)


def test_candidate_denominator_interval_containing_zero_is_not_a_domain_skip():
    spec = specification(root(square=True))
    selected = target_eval.evaluate_target_result(spec.estimand.params["program"], law())
    lower = selected.roots[0].interval[0]
    denominator = Add((ScalarParam("theta"), Const(-lower)))
    candidate = Mul((centered(), Pow(denominator, -1)))
    result = check(spec, candidate)
    assert_precision_refusal(result)
    assert not any("skipped" in note for note in result.warnings)


def test_target_precision_exception_during_a_path_is_not_skipped(monkeypatch):
    spec = specification(root())
    base = law()
    evaluate = target_eval.evaluate_target_result

    def insufficient_on_perturbation(program, point_law, **kwargs):
        if point_law.probs != base.probs:
            raise target_eval.TargetPrecisionInsufficient("certified target precision unavailable")
        return evaluate(program, point_law, **kwargs)

    monkeypatch.setattr(target_eval, "evaluate_target_result", insufficient_on_perturbation)
    result = check(spec, centered(), laws=[base])
    assert result.status == "ERROR", result.to_dict()
    assert "TargetPrecisionInsufficient" in result.reason
    assert not any("skipped" in note for note in result.warnings)


def test_wide_target_interval_cannot_hide_behind_an_exact_midpoint(monkeypatch):
    evaluate = target_eval.evaluate_target_result

    def widened(program, point_law, **kwargs):
        result = evaluate(program, point_law, **kwargs)
        return replace(result, interval=(result.value - 1, result.value + 1), exact_arithmetic=False)

    monkeypatch.setattr(target_eval, "evaluate_target_result", widened)
    result = check(specification(root()), centered())
    assert_precision_refusal(result)


def test_nonroot_expression_and_named_mean_keep_exact_numeric_results():
    expression = check(specification(mean()), centered())
    named = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                   "model": {"kind": "nonparametric", "observation": ["Y"]}})
    named_result = check(named, centered())
    assert expression.to_dict() == named_result.to_dict()
    assert expression.status == "PASS" and expression.exact_arithmetic
