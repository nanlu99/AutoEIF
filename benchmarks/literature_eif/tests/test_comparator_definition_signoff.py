"""Pinned names of the case modules' comparator ``definitions``.

A ``SymbolicPlan.definitions`` entry rewrites a reference symbol into AutoEIF's
printed atom alphabet before the support case split
(``compare.support_case_split``). The comparator refuses what it can check
mechanically (``compare._check_definition_alphabet``: an atom outside AutoEIF's
output, a definition as large as the output, the observation outside a
declared coordinate's ``KroneckerDelta`` selector), and
``tests/test_comparator_support_split.py`` evaluates every definition against the
case's own AutoEIF-free ``phi_ref``. Neither shows that a definition is a
quantity the SOURCE names rather than a piece of a derivation's output. So the
names each module defines are pinned here.

CHANGING A MODULE'S DEFINITIONS -- adding, removing or renaming an entry, or
adding a module that declares ``discrete_support`` (the prerequisite of any
definition) -- REQUIRES updating ``PINNED_DEFINITION_NAMES`` below AND checking that every entry
is a quantity the cited source names (its display or notation, with the
location), not a piece of an influence function. This record pins names only:
changing a definition's body under an unchanged name needs the same check.
"""
from __future__ import annotations

import importlib
import pathlib
import re
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[3]
for _p in (str(_ROOT), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.literature_eif.harness import compare as cmp_mod  # noqa: E402

pytestmark = [pytest.mark.literature_eif, pytest.mark.literature_eif_fast]

_PACKAGE = "benchmarks.generalisation.dev"
#: Where case modules live: the generalisation-benchmark items and the literature corpus.
_CASE_DIRS = (_ROOT / "benchmarks" / "generalisation" / "dev",
              _ROOT / "benchmarks" / "literature_eif" / "specs")

#: ``benchmarks.generalisation.dev.<module>`` -> sorted names of its
#: ``SymbolicPlan.definitions``; each module's ``_definitions`` docstring names the
#: source display. H01's entries and H17's m1, m2, beta are the source's named
#: quantities; H17's W2/W3 are borderline: the display's
#: indicator-over-probability factors, written as one function of the
#: observation. H03 and H11 declare a support and no definitions.
#: For the H19/H20 encodings (Diaz et al., arXiv:2006.01366v4,
#: Thm 1 eq. (2) p. 12, g_t p. 6, g^d_t p. 14, r_t / eq. (4) / Thm 2 p. 15): H19's
#: g1, g2, m1, m1s, m2, m2s, theta and H20's g1, g2, m1, m1d, m2, m2d, theta are
#: the source's named quantities (g_t(A_t|H_t), m_t(A_t,H_t), m_t(a_t^d,H_t),
#: theta = E[m_1(A_1^d,L_1)]), each a function of the observation only through
#: declared selectors and not a weight-times-residual piece of eq. (4).
#: Borderline: H20's Id1 and Id2, the indicator
#: 1{d(s_t,h_t)=a_t} inside the discrete g^d_t (p. 14), which the source never
#: displays alone (it prints r_t = g^d_t/g_t); the transcriber's split of r_t
#: into indicator over g_t is a borderline (level B) entry. Id2 evaluates d_2
#: at l1 = 0 because d_2 = (a1 + l2) mod 2 does not depend on l1: a regime whose d_2 does depends
#: on l1 needs this body checked again.
#: Changing an entry requires the check in the module docstring.
PINNED_DEFINITION_NAMES = {
    "H01_overlap_weighted_ate": ("ED", "e", "gamma", "mu0", "mu1"),
    "H02_att": ("g0", "m", "p", "theta"),
    "H03_variance_cate": (),
    "H05_value_fixed_rule": ("I_A_eq_d", "Psi", "QA", "Qd", "g"),
    "H07_variable_importance": ("Theta", "mu", "mu_s"),
    "H09_trial_to_target_mean": ("I_R0", "I_R1A1", "gA", "mu", "pR0X", "pR1X",
                                 "pi0", "psi"),
    "H10_natural_direct_effect": ("delta0", "eta00", "eta10", "mu1", "pE0", "pE1",
                                  "theta0", "w"),
    "H11_front_door_generalized": (),
    "H14a_ols_coefficient_nonparametric": ("EX", "Var", "b0", "b1"),
    "H17_monotone_mar_dropout_mean": ("W2", "W3", "beta", "m1", "m2"),
    "H19_static_two_stage_gformula": ("g1", "g2", "m1", "m1s", "m2", "m2s", "theta"),
    "H20_dynamic_two_stage_regime": ("Id1", "Id2", "g1", "g2", "m1", "m1d", "m2", "m2d",
                                     "theta"),
}


def _plan(module: str):
    return importlib.import_module(f"{_PACKAGE}.{module}").CASE.resolved_symbolic()


@pytest.mark.parametrize("module", sorted(PINNED_DEFINITION_NAMES))
def test_definition_names_match_the_pinned_names(module):
    assert tuple(sorted(_plan(module).definitions)) == PINNED_DEFINITION_NAMES[module], (
        f"{module}'s comparator definitions changed: update PINNED_DEFINITION_NAMES after "
        f"checking that each is a quantity the source names (see this file's docstring)")


def test_every_module_declaring_a_support_is_in_the_record():
    """No case module can declare definitions outside the record.

    Definitions are consumed only by the support case split, which needs
    ``discrete_support`` (``SymbolicPlan`` refuses definitions without it), so a
    module that declares a support is the set to cover. A text scan, so a module
    is found without importing it.
    """
    declaring = {path.stem for directory in _CASE_DIRS for path in directory.rglob("*.py")
                 if re.search(r"\bdiscrete_support\s*=", path.read_text(encoding="utf-8"))}
    assert declaring == set(PINNED_DEFINITION_NAMES), (
        f"not in the record: {sorted(declaring - set(PINNED_DEFINITION_NAMES))}; "
        f"no longer declaring: {sorted(set(PINNED_DEFINITION_NAMES) - declaring)}")


@pytest.mark.parametrize("module", sorted(PINNED_DEFINITION_NAMES))
def test_definitions_see_the_observation_only_through_declared_selectors(module):
    """The comparator's selector rule, checked without an AutoEIF output.

    (Its other rule -- no definition as large as the output -- needs the
    output, and runs in every comparison.)
    """
    plan = _plan(module)
    support = cmp_mod.normalise_discrete_support(plan.discrete_support)
    for name, expr in cmp_mod.parse_definitions(plan.definitions).items():
        assert cmp_mod._observations_outside_selectors(expr, support) == [], (module, name)
