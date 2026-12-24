"""Positional joint density atoms ``f(a_1, ..., a_n)`` in the harness numeric layer.

A fully discrete DSL estimand whose derivation does not collapse into
``Expectation`` atoms is printed as a sum of ``f(y, d, w, a)`` at literal values
(a benchmark item is one). ``FiniteEvaluator`` reads ``f`` as the
counting-measure pmf of the case's DECLARED coordinate order, so the numeric
layer does not return ATOM_UNMAPPED for such atoms. These tests use synthetic laws and formulas of
that shape, plus one benchmark plan (the last test), and include a negative: a wrong
formula of that shape must FAIL the numeric check, an undeclared or wrong
declaration must not turn into a pass.
"""
from __future__ import annotations

from fractions import Fraction

import pytest
import sympy as sp

from benchmarks.literature_eif.harness import compare as cmp_mod
from benchmarks.literature_eif.harness import runner
from benchmarks.literature_eif.harness.case import NumericPlan
from benchmarks.literature_eif.harness.dgp import random_laws
from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator

F = Fraction
f = sp.Function("f")
X_STAR, Y_STAR = sp.symbols("X_star Y_star")
ORDER = ("X", "Y")
VALUES = {"X": [0, 1], "Y": [0, 1, 2]}

#: psi = P(Y = 1 | X = 1), written only through positional joint-density atoms.
P1 = f(1, 0) + f(1, 1) + f(1, 2)
PSI = f(1, 1) / P1
#: its efficient influence function (nonparametric model), same alphabet.
EIF = sp.KroneckerDelta(1, X_STAR) * (sp.KroneckerDelta(1, Y_STAR) - PSI) / P1


def _laws(coords=ORDER):
    return random_laws(list(coords), {c: VALUES[c] for c in coords},
                       n_laws=3, seed=20261031)


def _pmf(law, x, y):
    return law.marginal_prob({"X": x, "Y": y})


def _psi(law):
    return _pmf(law, 1, 1) / sum((_pmf(law, 1, y) for y in (0, 1, 2)), F(0))


def _phi_ref(law, o):
    p1 = law.marginal_prob({"X": 1})
    ind = F(1) if o["X"] == 1 else F(0)
    return ind * ((F(1) if o["Y"] == 1 else F(0)) - _psi(law)) / p1


def _plan(laws, order=ORDER, declare=True) -> NumericPlan:
    def atom_values(law, o, atoms):
        return FiniteEvaluator(law, o, joint_order=order if declare else None).mapping(atoms)

    return NumericPlan(laws=laws, psi=_psi, phi_ref=_phi_ref, atom_values=atom_values)


# --------------------------------------------------------------- the atoms

def test_positional_joint_density_is_the_counting_measure_pmf_of_the_declared_order():
    law = _laws()[0]
    ev = FiniteEvaluator(law, {"X": 1, "Y": 2}, joint_order=ORDER)
    for x in (0, 1):
        for y in (0, 1, 2):
            assert ev.value(f(x, y)) == _pmf(law, x, y)
    assert ev.value(f(1, 7)) == 0                     # off the support: mass zero
    assert ev.value(f(X_STAR, Y_STAR)) == _pmf(law, 1, 2)   # observation symbols
    assert sum(ev.value(f(x, y)) for x in (0, 1) for y in (0, 1, 2)) == 1


def test_the_declared_order_may_differ_from_the_laws_storage_order():
    law = _laws(("Y", "X"))[0]
    ev = FiniteEvaluator(law, {"X": 0, "Y": 0}, joint_order=("X", "Y"))
    assert ev.value(f(1, 2)) == law.marginal_prob({"X": 1, "Y": 2})
    swapped = FiniteEvaluator(law, {"X": 0, "Y": 0}, joint_order=("Y", "X"))
    assert swapped.value(f(1, 2)) == law.marginal_prob({"Y": 1, "X": 2}) == 0


def test_an_undeclared_order_or_wrong_arity_is_unmapped_never_guessed():
    law = _laws()[0]
    obs = {"X": 0, "Y": 0}
    assert FiniteEvaluator(law, obs).mapping([f(1, 1)]) == {}
    assert FiniteEvaluator(law, obs, joint_order=ORDER).mapping([f(1, 1, 0)]) == {}
    assert FiniteEvaluator(law, obs, joint_order=ORDER).mapping([f(1)]) == {}
    assert FiniteEvaluator(law, obs, joint_order=ORDER).mapping([f(1, 1)]) == {"f(1, 1)": _pmf(law, 1, 1)}


@pytest.mark.parametrize("bad", [("X",), ("X", "X"), ("X", "Z"), ("X", "Y", "Z")])
def test_a_joint_order_that_is_not_a_permutation_of_the_coordinates_is_rejected(bad):
    with pytest.raises(ValueError):
        FiniteEvaluator(_laws()[0], {"X": 0, "Y": 0}, joint_order=bad)


def test_the_value_cache_does_not_cross_declared_orders():
    law = _laws()[0]
    obs = {"X": 0, "Y": 0}
    a = FiniteEvaluator(law, obs, joint_order=("X", "Y")).mapping([f(1, 2)])
    b = FiniteEvaluator(law, obs, joint_order=("Y", "X")).mapping([f(1, 2)])
    assert a["f(1, 2)"] == law.marginal_prob({"X": 1, "Y": 2})
    assert b["f(1, 2)"] == law.marginal_prob({"Y": 1, "X": 2})
    assert a["f(1, 2)"] != b["f(1, 2)"]


# ----------------------------------------------------- the numeric layer

def test_a_correct_formula_over_positional_joint_atoms_is_numerically_mapped_and_agrees():
    report = runner._numeric_layer(_plan(_laws()), EIF)
    assert report["status"] == "PASS", report
    assert report["unmapped_atoms"] == []
    assert report["max_abs_difference"] == 0
    assert report["reference_selfcheck"] == "PASS"


def test_the_same_shape_without_a_declared_order_is_atom_unmapped():
    report = runner._numeric_layer(_plan(_laws(), declare=False), EIF)
    assert report["status"] == "ATOM_UNMAPPED", report
    assert any(a.startswith("f(") for a in report["unmapped_atoms"])


@pytest.mark.parametrize("name,wrong", [
    # a wrong formula of exactly this shape: the 1/P(X=1) weight is missing
    ("missing_weight", sp.KroneckerDelta(1, X_STAR) * (sp.KroneckerDelta(1, Y_STAR) - PSI)),
    # the conditional mean is taken over the wrong slot
    ("slots_swapped", sp.KroneckerDelta(1, X_STAR)
        * (sp.KroneckerDelta(1, Y_STAR) - (f(1, 1) + f(0, 1)) / P1) / P1),
    # an off-by-one level in the target cell
    ("wrong_cell", sp.KroneckerDelta(1, X_STAR) * (sp.KroneckerDelta(1, Y_STAR) - f(1, 2) / P1) / P1),
])
def test_a_wrong_formula_of_this_shape_fails_the_numeric_check(name, wrong):
    report = runner._numeric_layer(_plan(_laws()), wrong)
    assert report["status"] == "FAIL", (name, report)
    assert report["max_abs_difference"] > 0


def test_a_wrong_order_declaration_cannot_make_the_correct_formula_pass_silently():
    report = runner._numeric_layer(_plan(_laws(), order=("Y", "X")), EIF)
    assert report["status"] == "FAIL", report


def test_atoms_of_the_positional_alphabet_are_function_applications_not_symbols():
    atoms = cmp_mod.atoms_of(EIF)
    assert f(1, 1) in atoms and sp.KroneckerDelta(1, X_STAR) in atoms


# ---------------------------------------------- the benchmark item's numeric plan

def test_the_h21_plan_maps_its_joint_density_atoms_to_the_laws_pmf():
    from benchmarks.generalisation.dev import H21_treatment_specific_survival_discrete as h21

    numeric = h21.CASE.resolved_numeric()
    law = numeric.laws[0]
    obs = {"Y": 1, "D": 1, "W": 0, "A": 1}
    atoms = [f4 for f4 in (sp.Function("f")(2, 1, 0, 1), sp.Function("f")(3, 0, 1, 1))]
    values = numeric.atom_values(law, obs, atoms)
    assert dict(values) == {
        "f(2, 1, 0, 1)": law.marginal_prob({"Y": 2, "D": 1, "W": 0, "A": 1}),
        "f(3, 0, 1, 1)": law.marginal_prob({"Y": 3, "D": 0, "W": 1, "A": 1}),
    }
