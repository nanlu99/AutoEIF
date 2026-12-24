"""The harness's typed-atom interpreter (layer 4 for typed-surface candidates).

Synthetic atoms in AutoEIF's typed printed alphabet are evaluated under a finite
law and compared with INDEPENDENT finite sums written here (plain loops over the
law, no interpreter code). Unknown or undefined shapes must come back
``NOT_ATTEMPTED`` with a reason and be left out of the ``atom_values`` mapping, so
the runner can never substitute anything for them.

The last tests drive the runner's own layer 4: a synthetic plan, and the H16
candidate exactly as AutoEIF prints it (a recorded derivation of the item), against
the item's paper reference. No AutoEIF derivation runs here.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product

import pytest
import sympy as sp

from benchmarks.literature_eif.harness.case import NumericPlan
from benchmarks.literature_eif.harness.compare import atoms_of, parse_printed_form
from benchmarks.literature_eif.harness.dgp import FiniteLaw
from benchmarks.literature_eif.harness.runner import _numeric_layer
from benchmarks.literature_eif.harness.status import NumericalStatus
from benchmarks.literature_eif.harness.typed_atoms import (
    EVALUATED,
    NOT_ATTEMPTED,
    AtomValues,
    TypedAtomInterpreter,
    typed_atom_values,
    typed_atom_values_with,
)

A, M, Y = (sp.Symbol(c, real=True) for c in "AMY")
A_s, M_s, Y_s = (sp.Symbol(f"{c}_star", real=True) for c in "AMY")
E = sp.Function("Expectation")
f = sp.Function("f")
f_A_M = sp.Function("f_A_M")
OO = sp.oo


def _law():
    """A dependent law on (A, M, Y) in {0,1} x {0,1} x {0,1,2}, one zero-mass atom."""
    points = list(product((0, 1), (0, 1), (0, 1, 2)))
    weights = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 0, 7]
    total = sum(weights)
    return FiniteLaw.from_mapping(
        ("A", "M", "Y"),
        {tuple(F(v) for v in pt): F(w, total) for pt, w in zip(points, weights)},
        "synthetic")


LAW = _law()
POINTS = [o for o, m in LAW.support() if m > 0]


# ---------------------------------------------------------------------------
# Independent finite sums
# ---------------------------------------------------------------------------
def _mean(fn, keep=lambda o: True):
    num = den = F(0)
    for o, m in LAW.support():
        if m and keep(o):
            num += m * F(fn(o))
            den += m
    return num / den


def _pmf(**cell):
    return sum((m for o, m in LAW.support() if all(o[k] == F(v) for k, v in cell.items())),
               F(0))


def _value(atom, obs):
    outcome = TypedAtomInterpreter(LAW, obs).outcome(atom)
    assert outcome.status == EVALUATED, outcome.reason
    return outcome.value


# ---------------------------------------------------------------------------
# Exact values
# ---------------------------------------------------------------------------
def test_expectations_conditional_and_event_atoms_equal_direct_sums():
    e_y_a1 = _mean(lambda o: o["Y"], lambda o: o["A"] == 1)
    p_a1 = _pmf(A=1)
    for obs in POINTS:
        assert _value(E(Y), obs) == _mean(lambda o: o["Y"])
        assert _value(E(Y * sp.KroneckerDelta(1, A), M_s), obs) == _mean(
            lambda o: o["Y"] * (o["A"] == 1), lambda o: o["M"] == obs["M"])
        assert _value(E(Y, A_s, M_s), obs) == _mean(
            lambda o: o["Y"], lambda o: (o["A"], o["M"]) == (obs["A"], obs["M"]))
        assert _value(E(Y, sp.Eq(A, 1)), obs) == e_y_a1
        assert _value(E(Y, sp.Eq(A, 1), M_s), obs) == _mean(
            lambda o: o["Y"], lambda o: o["A"] == 1 and o["M"] == obs["M"])
        # The H16 projected-candidate shape: nested event and unconditional atoms.
        h16 = E(sp.KroneckerDelta(1, A) * (Y - E(Y, sp.Eq(A, 1))) / E(sp.KroneckerDelta(1, A)),
                M_s)
        assert _value(h16, obs) == _mean(
            lambda o: (o["A"] == 1) * (o["Y"] - e_y_a1) / p_a1, lambda o: o["M"] == obs["M"])
        # A bare coordinate inside an average conditions at the integrated value.
        nested = E(Y * E(Y, M), A_s)
        assert _value(nested, obs) == _mean(
            lambda o: o["Y"] * _mean(lambda p, o=o: p["Y"], lambda p, o=o: p["M"] == o["M"]),
            lambda o: o["A"] == obs["A"])
        assert _value(Y_s, obs) == obs["Y"]
        assert _value(sp.KroneckerDelta(2, Y_s), obs) == (obs["Y"] == 2)


def test_pmf_heads_and_raw_counting_integrals_equal_direct_sums():
    y1, y2, y3 = (sp.Dummy("Y", real=True) for _ in range(3))
    for obs in POINTS:
        assert _value(f(A_s, M_s, Y_s), obs) == _pmf(**obs)
        assert _value(f_A_M(1, M_s), obs) == _pmf(A=1, M=obs["M"])
        numerator = sp.Integral(y1 * f(A_s, M_s, y1), (y1, -OO, OO))
        denominator = sp.Integral(f(A_s, M_s, y2), (y2, -OO, OO))
        cell = dict(A=obs["A"], M=obs["M"])
        assert _value(numerator, obs) == sum((y * _pmf(**cell, Y=y) for y in (0, 1, 2)), F(0))
        assert _value(denominator, obs) == _pmf(**cell)
        assert _value(numerator / denominator, obs) == _mean(
            lambda o: o["Y"], lambda o: (o["A"], o["M"]) == (obs["A"], obs["M"]))
        # A conditional expectation of a CLOSED raw body (the projected-raw shape):
        # plain A, M inside are the integrated observation's; the dummies are inner.
        mu = (sp.Integral(y3 * f(A, M, y3), (y3, -OO, OO))
              / sp.Integral(f(A, M, y2), (y2, -OO, OO)))
        expected = _mean(
            lambda o: _mean(lambda p, o=o: p["Y"],
                            lambda p, o=o: (p["A"], p["M"]) == (o["A"], o["M"])),
            lambda o: o["Y"] == obs["Y"])
        assert _value(E(mu, Y_s), obs) == expected


def test_selectors_and_threshold_conventions_are_exact():
    obs = {"A": F(1), "M": F(0), "Y": F(1)}
    assert _value(sp.Heaviside(Y_s - 1, 1), obs) == 1
    assert _value(sp.Heaviside(Y_s - 1, 0), obs) == 0
    assert _value(sp.Heaviside(Y_s - 2, 0), obs) == 0
    assert _value(sp.Max(A_s, Y_s + 1), obs) == 2
    assert _value(sp.Min(A_s, M_s), obs) == 0


def test_declared_scalars_and_functions_are_read_only_when_declared():
    obs = {"A": F(1), "M": F(0), "Y": F(2)}
    psi = sp.Symbol("psi_plug", real=True)
    pi = sp.Function("pi")
    bare = TypedAtomInterpreter(LAW, obs)
    assert bare.outcome(psi).status == NOT_ATTEMPTED
    assert bare.outcome(pi(M_s)).status == NOT_ATTEMPTED
    hook = typed_atom_values_with(scalars=lambda law: {"psi_plug": F(1, 3)},
                                  functions={"pi": lambda law, args: _pmf(A=1, M=args[0])})
    values = hook(LAW, obs, [psi, pi(M_s)])
    assert values == {"psi_plug": F(1, 3), "pi(M_star)": _pmf(A=1, M=0)}


# ---------------------------------------------------------------------------
# Unknown or undefined shapes: NOT_ATTEMPTED with a reason, never a value
# ---------------------------------------------------------------------------
_y = sp.Dummy("Y", real=True)
_m = sp.Dummy("M", real=True)

DECLINED = {
    "undeclared nuisance": (sp.Function("pi")(A_s), "no declared exact meaning"),
    "dirac delta": (sp.DiracDelta(Y_s - 1), "no declared exact meaning"),
    "held parameter": (E(Y, sp.Function("Held")(M)), "neither a coordinate"),
    "unbounded counting sum": (sp.Integral(_y, (_y, -OO, OO)), "no pmf factor"),
    "joint pmf order": (sp.Integral(f(_m, M_s, Y_s), (_m, -OO, OO)), "disagrees"),
    "joint pmf unpinned": (f(1, 0, Y_s), "cannot be read off"),
    "ambiguous marginal": (sp.Function("f_A_Q")(1, 0), "unambiguously"),
    "unbound coordinate": (Y, "outside every expectation"),
    "float": (sp.Float(0.5), "no exact rational value"),
    "irrational": (sp.exp(A_s), "no declared exact meaning"),
    "probability-zero event": (E(Y, sp.Eq(A, 2)), "probability-zero"),
    "heaviside tie": (sp.Heaviside(Y_s - 1, sp.Rational(1, 2)), "tie"),
}


@pytest.mark.parametrize("label", sorted(DECLINED))
def test_unknown_or_undefined_shapes_are_not_attempted_with_a_reason(label):
    atom, phrase = DECLINED[label]
    obs = {"A": F(1), "M": F(0), "Y": F(1)}
    outcome = TypedAtomInterpreter(LAW, obs).outcome(atom)
    assert outcome.status == NOT_ATTEMPTED and outcome.value is None
    assert phrase in outcome.reason, outcome.reason
    mapped = typed_atom_values(LAW, obs, [atom, Y_s])
    assert isinstance(mapped, AtomValues)
    assert str(atom) not in mapped and mapped == {"Y_star": F(1)}
    assert phrase in mapped.refusals[str(atom)]


# ---------------------------------------------------------------------------
# The runner's layer 4
# ---------------------------------------------------------------------------
def _plan(phi_ref):
    return NumericPlan(laws=[LAW], psi=lambda law: F(0), phi_ref=phi_ref,
                       atom_values=typed_atom_values, point_mass_path_legal=False)


def _centred_conditional(law, o):
    def cell_mean(keys):
        num = den = F(0)
        for p, m in law.support():
            if m and all(p[k] == o[k] for k in keys):
                num, den = num + m * p["Y"], den + m
        return num / den
    return cell_mean(("A", "M")) - cell_mean(("M",))


def test_runner_layer_four_compares_typed_atoms_exactly():
    expr = E(Y, A_s, M_s) - E(Y, M_s)
    report = _numeric_layer(_plan(_centred_conditional), expr)
    assert report["status"] == NumericalStatus.PASS.value, report
    assert report["max_abs_difference"] == 0.0
    assert report["laws"][0]["auto_E_phi"] == "0"
    wrong = _numeric_layer(_plan(_centred_conditional), E(Y, A_s, M_s) - E(Y))
    assert wrong["status"] == NumericalStatus.FAIL.value


def test_runner_never_passes_a_declined_atom_and_records_why():
    expr = E(Y, A_s, M_s) - E(Y, M_s) + sp.Function("pi")(A_s)
    assert {str(a) for a in atoms_of(expr)} >= {"pi(A_star)"}
    report = _numeric_layer(_plan(_centred_conditional), expr)
    assert report["status"] == NumericalStatus.ATOM_UNMAPPED.value, report
    assert report["unmapped_atoms"] == ["pi(A_star)"]
    assert "no declared exact meaning" in report["unmapped_atom_reasons"]["pi(A_star)"]


#: The H16 candidate exactly as AutoEIF prints it: the DAG projection of the
#: nonparametric influence function.
H16_E3_CANDIDATE = (
    "-Expectation(KroneckerDelta(1, A)*(Y - Expectation(Y, Eq(A, 1)))"
    "/Expectation(KroneckerDelta(1, A))) - Expectation(KroneckerDelta(1, A)*(Y - "
    "Expectation(Y, Eq(A, 1)))/Expectation(KroneckerDelta(1, A)), M_star) + "
    "Expectation(KroneckerDelta(1, A)*(Y - Expectation(Y, Eq(A, 1)))/Expectation("
    "KroneckerDelta(1, A)), A_star, M_star) + Expectation(KroneckerDelta(1, A)*(Y - "
    "Expectation(Y, Eq(A, 1)))/Expectation(KroneckerDelta(1, A)), M_star, Y_star)")


def test_h16_printed_candidate_matches_the_paper_reference_pointwise():
    from benchmarks.generalisation.dev import H16_markov_chain_mean as h16

    plan = h16.CASE.resolved_numeric()
    assert plan.atom_values is typed_atom_values
    report = _numeric_layer(plan, parse_printed_form(H16_E3_CANDIDATE))
    assert report["reference_selfcheck"] == "PASS", report
    assert report["status"] == NumericalStatus.PASS.value, report
    assert report["max_abs_difference"] == 0.0
    assert len(report["laws"]) == 3
    # Not vacuous: dropping one block of the projection is caught pointwise.
    dropped = parse_printed_form(H16_E3_CANDIDATE.rsplit(" + ", 1)[0])
    assert _numeric_layer(plan, dropped)["status"] == NumericalStatus.FAIL.value
