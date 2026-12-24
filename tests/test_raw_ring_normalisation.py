"""Raw sign-preprocessing bypass preserves algebra, scopes and open domains."""
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction as F

import pytest
import sympy as sp
from sympy.core.function import AppliedUndef
from test_compositional_dominated_path import _law, _lower, _program

from autoeif.dsl import RV
from autoeif.score_calculus import _algebra
from autoeif.score_calculus._algebra import (
    PURE_ALGEBRA,
    RAW_STRUCTURAL_ENCODING,
    Trace,
    normalise_integrands,
    raw_ring_normalise,
    raw_sha,
    raw_srepr,
)
from autoeif.score_calculus.score_action import NotReducible, ScoreAction, reduce_dominated_jet
from autoeif.symbols import JOINT_DENSITY, get_star, is_continuous
from autoeif.target import FixedLaw, Node, TargetProgram
from autoeif.target_eval import TargetUndefined, evaluate_target


def _case(name):
    x = sp.Symbol("x", real=True)
    return {
        "factor": ((x**2-1)/(x-1), x+1),
        "negative": (-(x**2-1)/(x-1), -x-1),
        "reverse_denominator": ((x**2-1)/(1-x), -x-1),
        "odd": ((x**3+1)/(x+1), x**2-x+1),
        "even": ((x**4-1)/(x**2-1), x**2+1),
        "rational": ((sp.Rational(3, 2)*x-sp.Rational(3, 2))/(x-1), sp.Rational(3, 2)),
    }[name]


@pytest.mark.parametrize("name", ["factor", "negative", "reverse_denominator", "odd", "even", "rational"])
def test_raw_and_default_normalisation_match_exact_polynomial_identities(name):
    expression, expected = _case(name)
    assert normalise_integrands(expression, Trace()) == expected
    assert normalise_integrands(expression, Trace(), sign_preprocessing=False) == expected


@pytest.mark.parametrize("sign_preprocessing", [True, False], ids=["default", "raw"])
def test_nested_integral_limits_and_lexical_scope_are_preserved(sign_preprocessing):
    x, y = sp.symbols("x y", real=True)
    inner = sp.Integral((y**2-1)/(y-1), (y, 0, x))
    source = sp.Integral((x**2-1)/(x-1)*inner, (x, 0, 1))
    expected_inner = sp.Integral(y+1, (y, 0, x))
    actual = normalise_integrands(source, Trace(), sign_preprocessing=sign_preprocessing)
    if sign_preprocessing:
        # With sign preprocessing, expand enters Integral bodies and
        # splits/combines these limits.
        expected = (
            sp.Integral(1, (y, 0, x), (x, 0, 1))
            + sp.Integral(y, (y, 0, x), (x, 0, 1))
            + sp.Integral(x*sp.Integral(y, (y, 0, x)), (x, 0, 1))
            + sp.Integral(x*sp.Integral(1, (y, 0, x)), (x, 0, 1)))
        assert actual == expected
    else:
        assert isinstance(actual, sp.Integral)
        assert actual.limits == source.limits
        assert expected_inner in actual.atoms(sp.Integral)
        coefficient = sp.Symbol("coefficient")
        assert actual.function.xreplace({expected_inner: coefficient}) == x*coefficient + coefficient
    assert expected_inner.free_symbols == {x}
    assert actual.free_symbols == source.free_symbols == set()


@pytest.mark.parametrize("expand_only", [False, True], ids=["rational", "expand"])
def test_raw_algebra_never_passes_integrals_or_function_heads_to_normalizers(
        expand_only, monkeypatch):
    x, y = sp.symbols("x y")
    f = sp.Function("f")
    inner = sp.Integral(f(y), (y, 0, x))
    outer = sp.Integral(f(x)*inner, (x, 0, 1))
    source = (x+1)*(outer+f(inner))
    calls = []

    def guard(name, original):
        def checked(expression, *args, **kwargs):
            assert not expression.has(sp.Integral, AppliedUndef)
            for atom in expression.atoms(sp.Dummy):
                assert atom.is_commutative is True
                assert atom.is_real is None and atom.is_positive is None and atom.is_nonzero is None
            calls.append(name)
            return original(expression, *args, **kwargs)
        return checked

    for name in ("together", "expand", "cancel"):
        monkeypatch.setattr(_algebra.sp, name, guard(name, getattr(_algebra.sp, name)))
    monkeypatch.setattr(_algebra, "_raw_cancel", guard("_raw_cancel", _algebra._raw_cancel))

    def forbidden(*args, **kwargs):
        raise AssertionError("opaque normalization attempted to evaluate an integral")

    monkeypatch.setattr(sp.Integral, "doit", forbidden)
    monkeypatch.setattr(sp.Integral, "evalf", forbidden)
    actual = raw_ring_normalise(source, expand_only=expand_only)
    assert actual == x*outer + outer + x*f(inner) + f(inner)
    assert "expand" in calls
    # Exact ring reuse need not re-enter the top-level SymPy converter. Both
    # cancellation entry points remain guarded against unshielded objects.
    assert expand_only or {"together", "expand", "_raw_cancel"}.issubset(calls)


def test_raw_atoms_restore_exact_objects_and_do_not_capture_existing_dummies():
    x, y = sp.symbols("x y")
    original_dummy = sp.Dummy("raw_atom", commutative=True)
    atom = sp.Integral(sp.Function("f")(x, y), (x, 0, original_dummy))
    assert raw_ring_normalise(atom) is atom
    call = sp.Function("q")(atom)
    assert raw_ring_normalise(call) is call
    actual = raw_ring_normalise((original_dummy+1)*atom)
    assert actual == original_dummy*atom + atom
    assert actual.atoms(sp.Dummy) == {original_dummy}


def test_raw_atoms_distinguish_held_coordinates_binders_and_fixed_law_heads():
    x, y, held = sp.symbols("x y held")
    p, q = sp.Function("p"), sp.Function("q")
    atoms = (
        sp.Integral(p(x)*(x-held)**2, (x, 0, 1)),
        sp.Integral(p(x)*(x-y)**2, (x, 0, 1)),
        sp.Integral(q(x)*(x-held)**2, (x, 0, 1)),
        sp.Integral(p(x)*(x-held)**2, (x, 0, 2)),
        sp.Integral(p(x)*(x-held)**2, (held, 0, 1)),
        sp.Integral(p(y)*sp.Integral(q(x), (x, 0, y)), (y, 0, 1)),
    )
    source = sp.Add(*(index*atom for index, atom in enumerate(atoms, start=1)))
    actual = raw_ring_normalise(source)
    assert actual == source
    assert actual.free_symbols == source.free_symbols
    assert not actual.atoms(sp.Dummy)
    # Distinct application arguments remain distinct too, even for one head.
    assert raw_ring_normalise(p(x)/p(y)) == p(x)/p(y)


def test_raw_restoration_precedes_nonlinear_score_rejection():
    x = RV("X", continuous=True).symbol()
    score = sp.Function("s")
    jet = sp.Integral(x*JOINT_DENSITY(x)*score(x)**2, (x, -sp.oo, sp.oo))
    with pytest.raises(NotReducible, match="nonlinear|depends on the score"):
        reduce_dominated_jet(jet, rvs=(x,), stars={"X": get_star(x)},
                             is_continuous=is_continuous, score=score)


def test_default_route_retains_result_and_trace_hashes():
    x = sp.Symbol("x", real=True)
    source = sp.Mul(x**2-1, sp.Pow(x-1, -1), evaluate=False)
    expected = x+1
    trace = Trace()
    assert normalise_integrands(source, trace) == sp.cancel(sp.expand(sp.together(source))) == expected
    assert len(trace.steps) == 1
    def digest(expression):
        return hashlib.sha256(sp.srepr(expression).encode("utf-8")).hexdigest()
    assert trace.steps[0].to_json() == {
        "rule": "normalise_integrands", "kind": PURE_ALGEBRA,
        "justification": "commutative-ring normalisation (together/expand/cancel); Integral "
                         "nodes are not shielded",
        "obligation": None, "before_sha256": digest(source), "after_sha256": digest(expected),
    }
    assert trace.obligations == ()


def test_trace_justification_matches_the_mode_that_ran():
    """The default reducer distributes Integral sums (SymPy's expand does), so its
    recorded justification may not claim Integral nodes are opaque; raw mode
    shields them and says so."""
    x, a = sp.Symbol("x", real=True), sp.Symbol("a", real=True)
    f = sp.Function("f")
    source = sp.Integral(a * (f(x) + 1), (x, 0, 1))
    default, raw = Trace(), Trace()
    split = normalise_integrands(source, default)
    assert isinstance(split, sp.Add)          # the default mode split the integral
    assert "not shielded" in default.steps[0].to_json()["justification"]
    shielded = normalise_integrands(source, raw, sign_preprocessing=False)
    assert isinstance(shielded, sp.Integral)  # raw mode kept it one atom
    assert "opaque" in raw.steps[0].to_json()["justification"]


def _observe_cancel(monkeypatch):
    flags = []
    original = _algebra.sp.cancel

    def observed(*args, **kwargs):
        flags.append(kwargs.get("_signsimp", True))
        return original(*args, **kwargs)

    monkeypatch.setattr(_algebra.sp, "cancel", observed)
    original_raw = _algebra._raw_cancel

    def observed_raw(*args, **kwargs):
        flags.append(False)  # The raw ring operation has no sign preprocessor.
        return original_raw(*args, **kwargs)

    monkeypatch.setattr(_algebra, "_raw_cancel", observed_raw)
    return flags


def test_only_opt_in_normalisation_disables_cancel_sign_preprocessing(monkeypatch):
    source, expected = _case("reverse_denominator")
    flags = _observe_cancel(monkeypatch)
    assert normalise_integrands(source, Trace()) == expected
    assert flags and all(flag is True for flag in flags)
    flags.clear()
    assert normalise_integrands(source, Trace(), sign_preprocessing=False) == expected
    assert flags and all(flag is False for flag in flags)


@pytest.mark.parametrize("constant", [-1, 1], ids=["minus", "plus"])
def test_raw_score_collection_disables_preprocessing_and_retains_open_obligations(
        constant, monkeypatch):
    x = RV("X", continuous=True).symbol()
    star, score = get_star(x), sp.Function("s")
    measure = JOINT_DENSITY(x)*score(x)
    limits = (x, -sp.oo, sp.oo)
    jet = sp.Integral(x*measure, limits) + constant*sp.Integral(measure, limits)
    flags = _observe_cancel(monkeypatch)
    action = reduce_dominated_jet(jet, rvs=(x,), stars={"X": star},
                                  is_continuous=is_continuous, score=score)
    assert flags and all(flag is False for flag in flags)
    assert action.compiled_derivative == jet and action.substituted == jet
    assert action.representer == x+constant
    assert action.representer_at_stars == star+constant
    assert action.canonical == sp.Integral((x+constant)*measure, limits)
    assert any(step.rule == "collect_raw_pairing" and step.obligation
               for step in action.trace)
    assert any("absolute integrability" in obligation for obligation in action.obligations)


def test_fixed_q_outside_current_conditioning_support_is_still_undefined():
    fixed = FixedLaw("Q", ("X",), ((F(2),),), (F(1),))
    program = replace(_program(), laws=(fixed,))
    with pytest.raises(TargetUndefined, match="zero probability mass"):
        evaluate_target(program, _law())


@pytest.mark.parametrize("numerator", [0, 1], ids=["cancelled-zero", "reciprocal-zero"])
def test_original_target_zero_denominator_is_still_undefined(numerator):
    program = TargetProgram(1, (), Node("div", args=(
        Node("const", value=F(numerator)), Node("const", value=F(0)))))
    with pytest.raises(TargetUndefined, match="zero denominator"):
        evaluate_target(program, _law())


def _closed_diagnostic_coefficient():
    x, y = sp.symbols("u v", real=True)
    inner = sp.Integral(sp.exp(y)/(1+y**2), (y, 0, 1))
    body = sp.Mul(sp.exp(x), inner, sp.Pow(1+x**2, -1), evaluate=False)
    return sp.Integral(body, (x, 0, 1))


def _diagnostic_expression():
    x, y, held = sp.symbols("x y held")
    p, q = sp.Function("p"), sp.Function("q")
    inner = sp.Integral(p(x, y), (y, 0, x))
    outer = sp.Integral(q(x)*inner**2, (x, 0, held))
    return sp.Add(inner, sp.Mul(sp.Rational(-3, 2), sp.Pow(outer, -1), evaluate=False),
                  _closed_diagnostic_coefficient(),
                  evaluate=False)


def _diagnostic_action(expression, structural_order=None, trace=()):
    return ScoreAction(compiled_derivative=expression, kernels=(), substituted=expression,
                       reduced=expression, canonical=expression, representer=expression,
                       representer_at_stars=expression, trace=trace, obligations=("keep open",),
                       coordinates=("x", "y"), modality=("continuous", "continuous"),
                       structural_order=structural_order)


def _forbid_diagnostic_ordering_or_evaluation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("raw diagnostic formatting ordered or evaluated an expression")

    for name in ("as_ordered_terms", "as_ordered_factors"):
        monkeypatch.setattr(sp.Expr, name, forbidden)

    def literal_only(original):
        def checked(expression, *args, **kwargs):
            # Sign queries on Rational(3,2)/(2,3) go through evalf(2).
            # Permit only exact rational literal receivers, never a
            # number-valued Integral, Float, symbol or composite expression.
            if isinstance(expression, sp.Rational):
                return original(expression, *args, **kwargs)
            return forbidden(expression, *args, **kwargs)
        return checked

    for name in ("evalf", "_eval_evalf"):
        monkeypatch.setattr(sp.Expr, name, literal_only(getattr(sp.Expr, name)))
    # Mul overrides Expr.as_ordered_factors; patch the actual printer dispatch.
    monkeypatch.setattr(sp.Mul, "as_ordered_factors", forbidden)
    for name in ("doit", "evalf", "_eval_evalf"):
        monkeypatch.setattr(sp.Integral, name, forbidden, raising=False)
    monkeypatch.setattr(sp.core.sorting, "default_sort_key", forbidden)


@pytest.mark.parametrize("literal", [sp.Rational(3, 2), sp.Rational(2, 3),
                                    sp.Rational(-3, 2), sp.Integer(2)])
def test_diagnostic_guard_allows_only_exact_rational_literal_evalf(literal, monkeypatch):
    expected = literal.evalf(2)
    _forbid_diagnostic_ordering_or_evaluation(monkeypatch)
    assert literal.evalf(2) == expected


@pytest.mark.parametrize("operation", ["integral_evalf", "integral_doit", "composite_evalf",
                                       "undefined_function_evalf", "float_evalf",
                                       "mul_order", "add_order"])
def test_literal_allowance_keeps_nonliteral_evaluation_and_ordering_guards_red(
        operation, monkeypatch):
    x, y = sp.symbols("guard_x guard_y")
    coefficient = _closed_diagnostic_coefficient()
    assert coefficient.free_symbols == set() and coefficient.is_number is True
    operations = {
        "integral_evalf": lambda: coefficient.evalf(2),
        "integral_doit": lambda: coefficient.doit(),
        "composite_evalf": lambda: sp.Expr.evalf(sp.Add(x, 1, evaluate=False), 2),
        "undefined_function_evalf": lambda: sp.Function("guard_unknown")(x).evalf(2),
        "float_evalf": lambda: sp.Expr.evalf(sp.Float("1.25"), 2),
        "mul_order": lambda: sp.Mul(x, y, evaluate=False).as_ordered_factors(),
        "add_order": lambda: sp.Add(x, y, evaluate=False).as_ordered_terms(),
    }
    _forbid_diagnostic_ordering_or_evaluation(monkeypatch)
    with pytest.raises(AssertionError, match="ordered or evaluated"):
        operations[operation]()


def test_raw_trace_and_score_diagnostics_do_not_order_or_evaluate_nested_coefficients(monkeypatch):
    expression = _diagnostic_expression()
    after = sp.Add(expression, sp.Integer(1), evaluate=False)
    trace = Trace(structural_order="none")
    _forbid_diagnostic_ordering_or_evaluation(monkeypatch)
    assert trace.record("diagnostic_control", PURE_ALGEBRA, "fixture rewrite",
                        expression, after, obligation="keep open") is after
    action = _diagnostic_action(expression, "none", trace.steps)
    record = action.to_json()
    assert record["structural_encoding"] == RAW_STRUCTURAL_ENCODING
    step = record["rewrite_trace"][0]
    assert step["structural_encoding"] == RAW_STRUCTURAL_ENCODING
    assert step["before_sha256"] == raw_sha(expression)
    assert step["after_sha256"] == raw_sha(after)
    assert trace.obligations == ("keep open",) and record["obligations"] == ["keep open"]
    assert record["derivative_representer"]["latex"]
    assert action.digest() == hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def test_ordering_guards_can_reject_default_printing_of_closed_nested_number(monkeypatch):
    coefficient = _closed_diagnostic_coefficient()
    assert coefficient.free_symbols == set() and coefficient.is_number is True
    _forbid_diagnostic_ordering_or_evaluation(monkeypatch)
    for printer in (sp.srepr, sp.sstr):
        with pytest.raises(AssertionError, match="ordered or evaluated"):
            printer(coefficient)
    assert raw_srepr(coefficient)
    assert _diagnostic_action(coefficient, "none").to_json()["derivative_representer"]["latex"]


def test_raw_digest_uses_explicit_versioned_encoding_and_existing_argument_order():
    expression = _diagnostic_expression()
    text = raw_srepr(expression)
    expected = hashlib.sha256(RAW_STRUCTURAL_ENCODING.encode() + b"\0" + text.encode()).hexdigest()
    assert raw_sha(expression) == expected
    assert raw_sha(expression) != hashlib.sha256(text.encode()).hexdigest()
    reverse = sp.Add(*reversed(expression.args), evaluate=False)
    assert reverse.args != expression.args
    # These are syntax diagnostics, not equality-invariant mathematical hashes.
    assert raw_sha(reverse) != raw_sha(expression)


def test_raw_diagnostics_distinguish_binders_held_values_measures_and_density_arguments():
    x, y, held = sp.symbols("x y held")
    p, q = sp.Function("p"), sp.Function("q")
    expressions = (
        sp.Integral(p(x)*(x-held)**2, (x, 0, 1)),
        sp.Integral(p(x)*(x-y)**2, (x, 0, 1)),
        sp.Integral(q(x)*(x-held)**2, (x, 0, 1)),
        sp.Integral(p(x)*(x-held)**2, (x, 0, 2)),
        sp.Integral(p(x)*(x-held)**2, (held, 0, 1)),
        p(x, y), p(y, x),
        sp.Symbol("same", real=True), sp.Symbol("same", positive=True),
    )
    assert len({raw_srepr(expression) for expression in expressions}) == len(expressions)
    assert len({raw_sha(expression) for expression in expressions}) == len(expressions)


def test_score_action_json_and_digests_are_byte_identical_to_the_contract():
    x = sp.Symbol("x")
    expression = x+1
    digest = _algebra.sha(expression)
    action = _diagnostic_action(expression)
    expected = {
        "schema": "autoeif.score_calculus.score_action.v1",
        "compiled_derivative": {"text": str(expression), "sha256": digest},
        "kernels": [], "score_substituted": {"text": str(expression), "sha256": digest},
        "reduced": {"text": str(expression), "sha256": digest},
        "canonical_pairing": {"text": str(expression), "sha256": digest},
        "derivative_representer": {"text": str(expression), "latex": sp.latex(expression),
                                  "sha256": digest},
        "coordinates": ["x", "y"], "modality": ["continuous", "continuous"],
        "rewrite_trace": [], "obligations": ["keep open"],
        "constructed_from_candidate": False, "certified": False,
    }
    assert action.to_json() == expected
    payload = json.dumps(expected, sort_keys=True).encode()
    assert json.dumps(action.to_json(), sort_keys=True).encode() == payload
    assert action.digest() == hashlib.sha256(payload).hexdigest()
    assert digest == hashlib.sha256(sp.srepr(expression).encode("utf-8")).hexdigest()


@pytest.mark.parametrize("mode", ["lex", "grevlex", "raw", 0, False])
def test_unsupported_diagnostic_order_refuses_precisely(mode):
    with pytest.raises(ValueError, match="structural_order must be None.*'none'"):
        Trace(structural_order=mode)
    with pytest.raises(ValueError, match="structural_order must be None.*'none'"):
        _diagnostic_action(sp.Integer(1), mode)


def test_raw_serialisation_is_deterministic_in_fresh_processes():
    script = """
import json
import sympy as sp
from autoeif.score_calculus._algebra import raw_sha, raw_srepr
x, y = sp.symbols('x y')
f = sp.Function('f')
inner = sp.Integral(f(x, y), (y, 0, x))
expression = sp.Add(inner, sp.Pow(inner, -2), evaluate=False)
print(json.dumps({'text': raw_srepr(expression), 'sha256': raw_sha(expression)}, sort_keys=True))
"""
    outputs = [subprocess.run([sys.executable, "-c", script], check=True,
                              capture_output=True, text=True,
                              env={**os.environ, "PYTHONHASHSEED": seed}).stdout
               for seed in ("17", "73")]
    assert outputs[0] == outputs[1]


def test_source_centering_and_baseline_mean_diagnostics_keep_raw_encoding(monkeypatch):
    from autoeif.compositional_path import derive_compositional_dominated
    from autoeif.ir import candidate_hash

    source, context = _lower(_program())
    calculation = derive_compositional_dominated(source, context=context)
    assert calculation.score_action.structural_order == "none"
    assert calculation.trace and all(step.structural_encoding == RAW_STRUCTURAL_ENCODING
                                     for step in calculation.trace)
    before = candidate_hash(calculation.candidate_node)
    expected_mean = raw_srepr(calculation.representer_mean)
    _forbid_diagnostic_ordering_or_evaluation(monkeypatch)
    stages = calculation.derivative_stages()
    assert stages["centering"]["baseline_mean_srepr"] == expected_mean
    assert stages["centering"]["baseline_mean_encoding"] == RAW_STRUCTURAL_ENCODING
    assert stages["score_action"]["structural_encoding"] == RAW_STRUCTURAL_ENCODING
    assert candidate_hash(calculation.candidate_node) == before
