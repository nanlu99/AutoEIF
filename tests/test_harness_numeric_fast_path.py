"""The numeric layer's fast paths return exactly what the original layer returned.

``runner._numeric_layer`` has two fast paths, both semantics-preserving:

* exact-node ``xreplace`` instead of ``subs(simultaneous=True)``, taken only
  when no substitution key occurs inside another
  (``runner._safe_xreplace_keys``) and kept only when it yields an exact
  ``Rational`` -- otherwise the original ``subs`` runs;
* ``phi_auto(o)`` memoised per (law, support point) and shared between layer 4,
  ``mean_zero_residual`` and the five von Mises steps, whose value at ``o`` does
  not depend on the step (``dgp.von_mises_point_mass`` evaluates ``phi`` at the
  BASE law's support points).

Each test computes the reference behaviour with the switches off and compares.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp

from benchmarks.literature_eif.harness import compare as cmp_mod
from benchmarks.literature_eif.harness import runner
from benchmarks.literature_eif.harness.case import NumericPlan
from benchmarks.literature_eif.harness.dgp import random_laws

REPO = Path(__file__).resolve().parents[1]

F = Fraction
Y_STAR, R_STAR, X_STAR, PSI = sp.symbols("Y_star R_star X_star Psi")
MU, PI, G = sp.Function("mu"), sp.Function("pi"), sp.Function("g")
DELTA = sp.KroneckerDelta(1, R_STAR)

#: The AIPW influence function of E_X[E(Y | R=1, X)], in printed atoms.
AIPW = DELTA * (Y_STAR - MU(X_STAR)) / PI(X_STAR) + MU(X_STAR) - PSI
#: An influence function whose keys NEST: ``g(Y_star)`` contains ``Y_star``.
NESTED = Y_STAR + G(Y_STAR) - PSI


def _mar_laws():
    return random_laws(["X", "R", "Y"], {"X": [0, 1], "R": [0, 1], "Y": [0, 1, 2]},
                       n_laws=3, seed=20261029)


def _mu(law, x):
    return law.cond_expect(lambda s: s["Y"], lambda s: s["X"] == x and s["R"] == 1)


def _pi(law, x):
    return law.marginal_prob({"X": x, "R": 1}) / law.marginal_prob({"X": x})


def _psi_mar(law):
    return sum((law.marginal_prob({"X": x}) * _mu(law, x) for x in law.values("X")), F(0))


def _aipw_plan(counter=None) -> NumericPlan:
    def atom_values(law, o):
        if counter is not None:
            counter.append(1)
        return {"Y_star": o["Y"], "mu(X_star)": _mu(law, o["X"]),
                "pi(X_star)": _pi(law, o["X"]),
                "KroneckerDelta(1, R_star)": F(1 if o["R"] == 1 else 0),
                "Psi": _psi_mar(law)}

    def phi_ref(law, o):
        r = F(1 if o["R"] == 1 else 0)
        mu = _mu(law, o["X"])
        return r * (F(o["Y"]) - mu) / _pi(law, o["X"]) + mu - _psi_mar(law)

    return NumericPlan(laws=_mar_laws(), psi=_psi_mar, phi_ref=phi_ref,
                       atom_values=atom_values)


def _nested_plan() -> NumericPlan:
    laws = random_laws(["Y"], {"Y": [0, 1, 2, 3]}, n_laws=2, seed=20261029)

    def psi(law):
        return law.expect(lambda o: F(o["Y"]) + F(o["Y"]) ** 2)

    def atom_values(law, o):
        y = F(o["Y"])
        return {"Y_star": y, "g(Y_star)": y ** 2, "Psi": psi(law)}

    return NumericPlan(laws=laws, psi=psi,
                       phi_ref=lambda law, o: F(o["Y"]) + F(o["Y"]) ** 2 - psi(law),
                       atom_values=atom_values)


def _reference_layer(plan, expr, monkeypatch):
    """The reference layer: plain ``subs`` everywhere, no memo."""
    with monkeypatch.context() as m:
        m.setattr(runner, "_XREPLACE_FAST_PATH", False)
        m.setattr(runner, "_PHI_AUTO_MEMO", False)
        return runner._numeric_layer(plan, expr)


# ------------------------------------------------------------------ keys


def test_safe_keys_accept_disjoint_atoms_and_refuse_nesting():
    assert runner._safe_xreplace_keys(cmp_mod.atoms_of(AIPW))
    assert not runner._safe_xreplace_keys(cmp_mod.atoms_of(NESTED))
    y = sp.Symbol("y")
    # An integral key and its own bound variable, standing free elsewhere.
    assert not runner._safe_xreplace_keys([sp.Integral(MU(y), (y, 0, 1)), y])
    # Key types whose ``subs`` matching is not exact-node.
    assert not runner._safe_xreplace_keys([sp.Derivative(MU(y), y), Y_STAR])
    assert not runner._safe_xreplace_keys([sp.exp(Y_STAR), sp.exp(2 * X_STAR)])


@pytest.mark.parametrize("values", [
    {"Y_star": 2, "mu(X_star)": F(3, 7), "pi(X_star)": F(5, 11),
     "KroneckerDelta(1, R_star)": 1, "Psi": F(1, 3)},
    {"Y_star": 0, "mu(X_star)": F(-9, 4), "pi(X_star)": F(1, 720),
     "KroneckerDelta(1, R_star)": 0, "Psi": F(17, 5)},
    # A zero denominator: not a Rational, so the reference ``subs`` decides.
    {"Y_star": 1, "mu(X_star)": F(1, 2), "pi(X_star)": 0,
     "KroneckerDelta(1, R_star)": 1, "Psi": 0},
])
def test_xreplace_and_subs_give_identical_values(values):
    mapping = {a: sp.Rational(values[str(a)]) for a in cmp_mod.atoms_of(AIPW)}
    fast = runner._point_value(AIPW, mapping, True)
    slow = runner._point_value(AIPW, mapping, False)
    assert fast == slow
    assert slow == sp.simplify(AIPW.subs(mapping, simultaneous=True))
    if slow.is_Rational:
        assert Fraction(sp.Rational(fast)) == Fraction(sp.Rational(slow))


def test_numeric_layer_report_is_identical_with_and_without_the_fast_paths(monkeypatch):
    plan = _aipw_plan()
    assert runner._numeric_layer(plan, AIPW) == _reference_layer(plan, AIPW, monkeypatch)
    report = runner._numeric_layer(plan, AIPW)
    assert report["status"] == "PASS", report   # the control is a real comparison
    assert all("auto_von_mises" in law for law in report["laws"])


def test_nested_keys_take_the_subs_fallback(monkeypatch):
    seen = []
    real = runner._point_value

    def spy(expr, mapping, fast):
        seen.append(fast)
        return real(expr, mapping, fast)

    monkeypatch.setattr(runner, "_point_value", spy)
    plan = _nested_plan()
    nested_report = runner._numeric_layer(plan, NESTED)
    assert seen and not any(seen), "nested keys must never take the xreplace path"
    assert nested_report["status"] == "PASS", nested_report

    seen.clear()
    runner._numeric_layer(_aipw_plan(), AIPW)
    assert seen and all(seen), "disjoint keys should take the xreplace path"

    monkeypatch.setattr(runner, "_point_value", real)
    assert nested_report == _reference_layer(plan, NESTED, monkeypatch)


def test_phi_auto_memo_returns_identical_values_with_fewer_evaluations(monkeypatch):
    calls = []
    real = runner._point_value

    def counting(expr, mapping, fast):
        calls.append(1)
        return real(expr, mapping, fast)

    monkeypatch.setattr(runner, "_point_value", counting)
    hook_calls: list = []
    plan = _aipw_plan(hook_calls)
    support = sum(1 for law in plan.laws for _ in law.positive_support())

    memo_on = runner._numeric_layer(plan, AIPW)
    on_evaluations, on_hooks = len(calls), len(hook_calls)
    calls.clear()
    hook_calls.clear()
    monkeypatch.setattr(runner, "_PHI_AUTO_MEMO", False)
    memo_off = runner._numeric_layer(plan, AIPW)
    off_evaluations, off_hooks = len(calls), len(hook_calls)

    assert memo_on == memo_off
    # Layer 4 evaluates each support point once; with the memo nothing else does.
    assert on_evaluations == support
    # Without it: layer 4, mean_zero_residual and five von Mises steps.
    assert off_evaluations == 7 * support
    assert on_hooks < off_hooks


def test_a_real_autoeif_candidate_scores_identically(monkeypatch):
    """B02's actual DSL output, through the actual case plan."""
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.harness.schema import Manifest

    reset_registry()
    manifest = Manifest.load(REPO / "benchmarks/literature_eif/manifest.yaml")
    row = next(r for r in manifest.rows if r.benchmark_id == "B02_frangakis_mar_mean")
    case_def = runner.load_case(row)
    derived = runner._derive_dsl(case_def)
    plan = case_def.resolved_numeric()
    expr = derived["expr"]
    fast = runner._numeric_layer(plan, expr)
    assert fast == _reference_layer(plan, expr, monkeypatch)
    assert fast["status"] == "PASS", fast
