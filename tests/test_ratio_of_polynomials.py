"""Named estimands from the literature, reached as ratios of moment polynomials.

`ratio_of_polynomials` is Ψ = A(P)/B(P) with A and B polynomials in moments.
Several estimands cited in the literature have that shape, and reaching them
needs no further IR primitive: only the quotient rule on two representers.

What this file pins:

1. each named estimand's derived influence function matches the published one,
   checked by symbolic subtraction rather than by reading;
2. the independent numerical layer — which evaluates Ψ directly from the spec
   and shares no code with the derivation — fails to refute it;
3. the certificate checks in Lean with no `sorry`;
4. mutations are refused;
5. the two conditions this family genuinely needs are surfaced, not buried:
   B(P) ≠ 0, and (for LATE) that the *causal* reading is an assumption AutoEIF
   does not establish.

References for the estimands are in `docs/estimand-corpus.md` §1.2.
"""
from __future__ import annotations

from fractions import Fraction

import pytest
import sympy as sp
from _adversarial import (
    DERIVATIVE,
    MEAN_ZERO,
    assert_numerically_refuted,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.numeric import DiscreteLaw, psi_evaluator
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

COORDS = ("Y", "X", "W")


def poly(*terms):
    return {"terms": [{"coeff": c, "moments": m} for c, m in terms]}


#: name -> (numerator, denominator). Each is a published estimand; see the
#: corpus document for the reference.
CASES = {
    # Least-squares projection slope of Y on X, Cov(X,Y)/Var(X).
    # Buja et al. (2019), "Models as approximations I".
    "ols_slope": (
        poly((1, [{"X": 1, "Y": 1}]), (-1, [{"X": 1}, {"Y": 1}])),
        poly((1, [{"X": 2}]), (-1, [{"X": 1}, {"X": 1}])),
    ),
    # Wald / LATE ratio with a binary instrument W, Cov(Y,W)/Cov(X,W).
    # Imbens & Angrist (1994).
    "wald_late": (
        poly((1, [{"Y": 1, "W": 1}]), (-1, [{"Y": 1}, {"W": 1}])),
        poly((1, [{"X": 1, "W": 1}]), (-1, [{"X": 1}, {"W": 1}])),
    ),
    # Squared coefficient of variation, Var(Y)/E[Y]^2.
    "squared_cv": (
        poly((1, [{"Y": 2}]), (-1, [{"Y": 1}, {"Y": 1}])),
        poly((1, [{"Y": 1}, {"Y": 1}])),
    ),
    # A plain ratio of means, which `ratio_of_means` also reaches. Kept as a
    # cross-check: two independent input routes to the same functional must
    # produce the same influence function.
    "ratio_of_means_equiv": (
        poly((1, [{"Y": 1}])),
        poly((1, [{"X": 1}])),
    ),
}


def _spec(name, assumptions=()):
    num, den = CASES[name]
    s = ProblemSpec.from_dict({
        "estimand": {"kind": "ratio_of_polynomials",
                     "numerator": num, "denominator": den},
        "model": {"kind": "nonparametric", "observation": list(COORDS),
                  "assumptions": list(assumptions)},
    })
    s.validate()
    return s


def _law():
    """A law with X, Y, W dependent, so every covariance below is non-zero."""
    raw = {
        (0, 0, 0): 5, (1, 0, 0): 1, (0, 1, 0): 2, (1, 1, 0): 3,
        (0, 0, 1): 1, (1, 0, 1): 4, (0, 1, 1): 2, (1, 1, 1): 7,
        (2, 1, 1): 3, (2, 0, 0): 2,
    }
    total = sum(raw.values())
    return DiscreteLaw(
        coords=COORDS,
        support=tuple(tuple(Fraction(v) for v in pt) for pt in raw),
        probs=tuple(Fraction(w, total) for w in raw.values()),
        label="dependent",
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def test_each_side_must_be_a_polynomial_block():
    with pytest.raises(SpecError, match="must be a mapping with a 'terms' list"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "ratio_of_polynomials",
                         "numerator": "Y", "denominator": poly((1, [{"X": 1}]))},
            "model": {"kind": "nonparametric", "observation": list(COORDS)},
        })


def test_an_empty_denominator_is_refused():
    with pytest.raises(SpecError, match="must be a non-empty list"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "ratio_of_polynomials",
                         "numerator": poly((1, [{"Y": 1}])),
                         "denominator": {"terms": []}},
            "model": {"kind": "nonparametric", "observation": list(COORDS)},
        })


def test_coordinates_on_either_side_must_be_declared():
    with pytest.raises(SpecError, match="absent from"):
        s = ProblemSpec.from_dict({
            "estimand": {"kind": "ratio_of_polynomials",
                         "numerator": poly((1, [{"Q": 1}])),
                         "denominator": poly((1, [{"X": 1}]))},
            "model": {"kind": "nonparametric", "observation": list(COORDS)},
        })
        s.validate()


@pytest.mark.parametrize("name", sorted(CASES))
def test_describe_shows_both_sides(name):
    text = _spec(name).estimand.describe()
    assert text.startswith("Ψ(P) = [") and "] / [" in text


# ---------------------------------------------------------------------------
# The derived influence function is the published one
# ---------------------------------------------------------------------------
def _sym(name):
    return sp.Symbol(f"{name}_star", real=True)


def _E(expr):
    # `autoeif.symbols.Expectation` is the SymPy atom the derived candidate
    # uses; `autoeif.dsl.Expectation` is the front-end operator and does not
    # multiply; using the wrong one raises a TypeError rather than reporting a
    # mismatch.
    from autoeif.symbols import Expectation

    return Expectation(expr)


def test_the_ols_slope_eif_is_the_published_one(tmp_path):
    """β = Cov(X,Y)/Var(X). Its influence function is

        φ = [ (X − E X)(Y − E Y) − β·(X − E X)² ] / Var(X).

    This is the sandwich form for the least-squares projection, and it is NOT
    the influence function of the correctly-specified linear model — Buja et
    al.'s point. A derivation that quietly assumed linearity would produce the
    other one, so this test is load-bearing.
    """
    derived = run(_spec("ols_slope"), artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True).candidate_sympy
    X, Y = _sym("X"), _sym("Y")
    mx, my = _E(sp.Symbol("X", real=True)), _E(sp.Symbol("Y", real=True))
    cov = _E(sp.Symbol("X", real=True) * sp.Symbol("Y", real=True)) - mx * my
    var = _E(sp.Symbol("X", real=True) ** 2) - mx ** 2
    beta = cov / var
    published = ((X - mx) * (Y - my) - beta * (X - mx) ** 2) / var
    assert sp.simplify(sp.expand(sp.together(derived - published))) == 0


def test_the_wald_eif_is_the_published_one(tmp_path):
    """λ = Cov(Y,W)/Cov(X,W), with influence function

        φ = [ (W − E W)(Y − E Y) − λ·(W − E W)(X − E X) ] / Cov(X,W).
    """
    derived = run(_spec("wald_late"), artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True).candidate_sympy
    X, Y, W = _sym("X"), _sym("Y"), _sym("W")
    Xb, Yb, Wb = (sp.Symbol(n, real=True) for n in ("X", "Y", "W"))
    mx, my, mw = _E(Xb), _E(Yb), _E(Wb)
    cyw = _E(Yb * Wb) - my * mw
    cxw = _E(Xb * Wb) - mx * mw
    lam = cyw / cxw
    published = ((W - mw) * (Y - my) - lam * (W - mw) * (X - mx)) / cxw
    assert sp.simplify(sp.expand(sp.together(derived - published))) == 0


def test_the_two_input_routes_to_a_ratio_of_means_agree(tmp_path):
    """`ratio_of_means` and `ratio_of_polynomials` are different front ends to
    the same functional; they must not produce different influence functions."""
    a = run(_spec("ratio_of_means_equiv"), artifact_dir=tmp_path,
            skip_formal=True, skip_continuous=True).candidate_sympy
    direct = ProblemSpec.from_dict({
        "estimand": {"kind": "ratio_of_means", "numerator": "Y",
                     "denominator": "X"},
        "model": {"kind": "nonparametric", "observation": list(COORDS)},
    })
    direct.validate()
    b = run(direct, artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True).candidate_sympy
    assert sp.simplify(sp.expand(sp.together(a - b))) == 0


# ---------------------------------------------------------------------------
# The independent numerical layer
# ---------------------------------------------------------------------------
def test_psi_is_evaluated_as_written():
    law = _law()
    psi = psi_evaluator(_spec("ols_slope"))

    def moment(f):
        return sum((pr * f(dict(zip(COORDS, pt)))
                    for pt, pr in zip(law.support, law.probs)), Fraction(0))

    mx = moment(lambda o: o["X"])
    my = moment(lambda o: o["Y"])
    cov = moment(lambda o: o["X"] * o["Y"]) - mx * my
    var = moment(lambda o: o["X"] ** 2) - mx * mx
    assert psi(law) == cov / var


@pytest.mark.parametrize("name", sorted(CASES))
def test_numerical_falsification_fails_to_refute(name, tmp_path):
    r = run(_spec(name), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, laws=[_law()])
    assert r.numerical.status == "PASS", r.numerical.failures


def test_a_law_outside_the_estimands_domain_is_skipped_not_crashed(tmp_path):
    """The uniform product law makes every covariance exactly zero, so Ψ is
    undefined there. That is not a counterexample; it is a law outside the
    functional's domain, and the verifier must say so rather than raise.

    No ZeroDivisionError propagates out of `run`.
    """
    r = run(_spec("wald_late"), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    assert any("skipped" in w for w in r.numerical.warnings), r.numerical.warnings


def test_a_candidate_tested_against_no_usable_law_is_not_a_pass(tmp_path):
    """If EVERY law is outside the domain, "nothing refuted it" is worthless."""
    product = DiscreteLaw(
        coords=COORDS,
        support=tuple((Fraction(y), Fraction(x), Fraction(w))
                      for y in (0, 1) for x in (0, 1) for w in (0, 1)),
        probs=tuple(Fraction(1, 8) for _ in range(8)),
        label="independent-product",
    )
    r = run(_spec("wald_late"), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, laws=[product])
    assert r.numerical.status == "ERROR"
    assert "undefined at every law" in r.numerical.reason


@pytest.mark.parametrize("mutation,violates", [("offset", MEAN_ZERO),
                                               ("scale", DERIVATIVE),
                                               ("sign", DERIVATIVE)])
def test_wrong_candidates_are_refuted(mutation, violates, tmp_path):
    """`violates` names the obligation each mutation must break, so a
    mean-zero-preserving corruption cannot come to pass this test by
    tripping the centring check instead."""
    from autoeif.ir import Add, Const, Mul

    spec = _spec("ols_slope")
    control = run(spec, artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True, laws=[_law()])
    good = control.candidate_node
    mutant = {
        "offset": Add((good, Const(Fraction(1, 7)))),
        "scale": Mul((Const(Fraction(5, 4)), good)),
        "sign": Mul((Const(Fraction(-1)), good)),
    }[mutation]
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True,
            laws=[_law()], candidate_override=mutant)
    assert_numerically_refuted(r, control, mutation, violates)


# ---------------------------------------------------------------------------
# Formal certification
# ---------------------------------------------------------------------------
@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(CASES))
def test_each_named_estimand_is_formally_certified(name, tmp_path):
    r = run(_spec(name), artifact_dir=tmp_path, skip_continuous=True,
            laws=[_law()])
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.route == "representer_full_tangent"
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]


@lean_available
@pytest.mark.slow
def test_the_certificate_carries_the_non_vanishing_denominator(tmp_path):
    """B(P) ≠ 0 is a Lean hypothesis, not prose. It has to be: `ring` cannot
    cancel a denominator, because `B·B⁻¹ = 1` is false at B = 0."""
    from pathlib import Path

    r = run(_spec("ols_slope"), artifact_dir=tmp_path, skip_continuous=True,
            laws=[_law()])
    src = Path(r.formal.artifact_path).read_text(encoding="utf-8")
    assert "hden :" in src and "≠ 0" in src
    joined = " ".join(str(a) for a in r.assumptions).lower()
    assert "denominator is non-zero" in joined


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["offset", "sign"])
def test_the_lean_proof_refuses_wrong_candidates(mutation, tmp_path):
    from autoeif.ir import Add, Const, Mul

    spec = _spec("ols_slope")
    good = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True, laws=[_law()]).candidate_node
    mutant = {
        "offset": Add((good, Const(Fraction(1, 7)))),
        "sign": Mul((Const(Fraction(-1)), good)),
    }[mutation]
    r = run(spec, artifact_dir=tmp_path, skip_continuous=True, laws=[_law()],
            candidate_override=mutant)
    assert r.verdict is not Verdict.FORMALLY_VERIFIED
    assert r.formal is None or r.formal.status != "VERIFIED"


# ---------------------------------------------------------------------------
# Honesty
# ---------------------------------------------------------------------------
def test_the_causal_reading_of_late_is_an_assumption_not_a_result(tmp_path):
    """AutoEIF derives the influence function of Cov(Y,W)/Cov(X,W). That this
    equals a local average treatment effect needs instrument validity,
    exclusion and monotonicity — none of which AutoEIF establishes."""
    assumptions = [
        "Instrument validity: W is independent of the potential outcomes.",
        "Exclusion: W affects Y only through X.",
        "Monotonicity: no defiers.",
    ]
    r = run(_spec("wald_late", assumptions), artifact_dir=tmp_path,
            skip_formal=True, skip_continuous=True, laws=[_law()])
    joined = " ".join(str(a) for a in r.assumptions).lower()
    assert "monotonicity" in joined
    assert "exclusion" in joined
