"""Layer 3d of the literature comparator: the declared discrete support.

``compare.support_case_split`` decides ``phi_auto = phi_ref`` for a candidate
whose discrete observation coordinates appear as indicators, by splitting on
the support the case DECLARES. These tests hold the stage to its contract:

* synthetic positives (none taken from the corpus) close at the level the rule
  assigns -- B whenever the closure rests on an assumption (a split
  coordinate's declared support, a definition, a pmf normalisation), since
  status.py defines A as notation alignment only; A only with no assumption at
  all -- and record the support as an assumption;
* a genuine difference, or one that vanishes only OUTSIDE the declared support,
  stays INCORRECT;
* a malformed declaration is UNSUPPORTED with a stated reason, never a pass;
  so is a definition that is AutoEIF's whole output or that uses the
  observation outside a declared coordinate's selector;
* the runner promotes the stage only together with a numerical PASS.

The last block checks the generalisation-benchmark items' declarations against their own
AutoEIF-free numerical references, without running AutoEIF.
"""
from __future__ import annotations

import importlib
from fractions import Fraction

import pytest
import sympy as sp

from benchmarks.literature_eif.harness import compare as cmp_mod
from benchmarks.literature_eif.harness.case import SymbolicPlan
from benchmarks.literature_eif.harness.runner import _score_positive
from benchmarks.literature_eif.harness.status import (
    PASS_SEVERITIES,
    ComparisonStatus,
    EquivalenceLevel,
    NumericalStatus,
    Severity,
)
from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator

KD = sp.KroneckerDelta
Expectation = sp.Function("Expectation")
f_A = sp.Function("f_A")


def _autoeif_symbol(name: str) -> sp.Symbol:
    """AutoEIF's own symbols carry ``real=True``; a reference's never do."""
    return sp.Symbol(name, real=True)


Y, A, X = (_autoeif_symbol(n) for n in ("Y", "A", "X"))
Y_STAR, A_STAR, X_STAR = (_autoeif_symbol(n) for n in ("Y_star", "A_star", "X_star"))

SPLIT = cmp_mod.SUPPORT_CASE_SPLIT
NOT_REFUSED = {"refused": False}


def _numeric(status: NumericalStatus, diff: float = 0.0) -> dict:
    return {"status": status.value, "max_abs_difference": diff}


# --------------------------------------------------------------- positives


def test_partition_of_unity_over_three_levels_closes_at_level_B():
    """sum_x 1[X* = x] = 1 on {0, 1, 2}: invisible to algebra, decided by the split.

    Level B, not A: the closure rests on the declared support of X (it is in
    ``assumptions_used``), and status.py defines A as notation alignment only.
    """
    auto = Y_STAR * (KD(0, X_STAR) + KD(1, X_STAR) + KD(2, X_STAR)) - Expectation(Y)
    Yr, E_Y = sp.symbols("Yr E_Y")
    common = dict(notation_map={"Y_star": Yr, "Expectation(Y)": E_Y}, alphabet=[Yr, E_Y])

    undeclared = cmp_mod.compare_symbolic(auto, Yr - E_Y, **common)
    assert undeclared.status is ComparisonStatus.INCORRECT
    assert undeclared.stage == ""

    res = cmp_mod.compare_symbolic(auto, Yr - E_Y, discrete_support={"X": (0, 1, 2)},
                                   **common)
    assert res.level is EquivalenceLevel.B
    assert res.status is ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD
    assert res.stage == SPLIT
    assert res.identities_used == [SPLIT]
    assert res.assumptions_used == ["X takes values in {0, 1, 2}"]
    assert res.to_dict()["stage"] == SPLIT


def test_value_recovery_from_indicators_closes_at_level_B():
    """X* = sum_x x 1[X* = x]; the reference's ``X`` is AutoEIF's ``X_star``."""
    auto = KD(1, X_STAR) + 2 * KD(2, X_STAR) - Expectation(X)
    Xr, E_X = sp.symbols("Xr E_X")
    res = cmp_mod.compare_symbolic(
        auto, Xr - E_X, notation_map={"X_star": Xr, "Expectation(X)": E_X},
        # Levels are exact rationals in any spelling.
        discrete_support={"X": ("0", Fraction(1), 2)})
    assert res.level is EquivalenceLevel.B
    assert res.status is ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD
    assert res.assumptions_used == ["X takes values in {0, 1, 2}"]


def test_a_closure_resting_on_no_assumption_is_level_A():
    """Level A is kept for the one closure that is notation alignment only.

    No declared coordinate's observation symbol occurs, so the stage runs its
    single case, substitutes nothing and records no assumption; the two sides
    match by printed form alone (AutoEIF's ``Y_star`` carries ``real=True``, the
    reference's does not, which is why layers 1-3c did not see it).
    """
    auto = Y_STAR - Expectation(Y)
    E_Y = sp.Symbol("E_Y")
    res = cmp_mod.compare_symbolic(auto, sp.Symbol("Y_star") - E_Y,
                                   notation_map={"Expectation(Y)": E_Y},
                                   discrete_support={"X": (0, 1)})
    assert res.stage == SPLIT
    assert res.assumptions_used == []
    assert res.level is EquivalenceLevel.A
    assert res.status is ComparisonStatus.EXACT_REFERENCE_FORM


def test_definitions_are_substituted_and_cost_level_B():
    """A paper's named nuisances, defined in the printed alphabet, then split."""
    auto = KD(1, A_STAR) * (Y_STAR - Expectation(Y, sp.Eq(A, 1))) / f_A(1)
    Yr, Ar, mu, p = sp.symbols("Yr Ar mu p")
    ref = Ar * (Yr - mu) / p
    common = dict(notation_map={"Y_star": Yr, "A_star": Ar},
                  discrete_support={"A": (0, 1)})

    undefined = cmp_mod.compare_symbolic(auto, ref, **common)
    assert undefined.status is ComparisonStatus.INCORRECT

    res = cmp_mod.compare_symbolic(
        auto, ref, definitions={"mu": "Expectation(Y, Eq(A, 1))", "p": "f_A(1)"},
        **common)
    assert res.level is EquivalenceLevel.B
    assert res.status is ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD
    assert res.identities_used == [SPLIT, "case_definitions"]
    assert res.assumptions_used == ["A takes values in {0, 1}",
                                    "definitions substituted: mu, p"]


def test_pmf_normalisation_over_the_declared_level_set_costs_level_B():
    auto = Y_STAR * (f_A(0) + f_A(1)) - Expectation(Y)
    Yr, E_Y = sp.symbols("Yr E_Y")
    common = dict(notation_map={"Y_star": Yr, "Expectation(Y)": E_Y})

    res = cmp_mod.compare_symbolic(auto, Yr - E_Y, discrete_support={"A": (0, 1)},
                                   **common)
    assert res.level is EquivalenceLevel.B
    assert res.identities_used == [SPLIT, "pmf_normalisation"]
    assert res.assumptions_used == [
        "A takes values in {0, 1}",
        "pmf normalisation: f_A summed over (A) in {0, 1} equals 1"]

    # The level set is the DECLARED one: over {0, 1, 2} the two cells present
    # need not sum to one, and nothing is proven.
    wider = cmp_mod.compare_symbolic(auto, Yr - E_Y, discrete_support={"A": (0, 1, 2)},
                                     **common)
    assert wider.status is ComparisonStatus.INCORRECT
    assert wider.level is EquivalenceLevel.E


def test_an_ambiguous_pmf_head_is_not_normalised():
    """``f_A_B_C(i, j)`` reads as (A, B_C) or as (A_B, C): no normalisation."""
    f_abc = sp.Function("f_A_B_C")
    auto = Y_STAR * sp.Add(*(f_abc(i, j) for i in (0, 1) for j in (0, 1))) - Expectation(Y)
    Yr, E_Y = sp.symbols("Yr E_Y")
    common = dict(notation_map={"Y_star": Yr, "Expectation(Y)": E_Y})
    unique = {"A": (0, 1), "B_C": (0, 1)}

    assert cmp_mod.compare_symbolic(auto, Yr - E_Y, discrete_support=unique,
                                    **common).level is EquivalenceLevel.B
    ambiguous = cmp_mod.compare_symbolic(
        auto, Yr - E_Y, discrete_support={**unique, "A_B": (0, 1), "C": (0, 1)}, **common)
    assert ambiguous.status is ComparisonStatus.INCORRECT


# ---------------------------------------------------------- negative controls


def test_formulas_differing_at_one_support_point_stay_incorrect():
    auto = (KD(0, X_STAR) * Expectation(Y, sp.Eq(X, 0))
            + KD(1, X_STAR) * Expectation(Y, sp.Eq(X, 1)))
    Xr, M0, M1 = sp.symbols("Xr M0 M1")
    common = dict(notation_map={"X_star": Xr, "Expectation(Y, Eq(X, 0))": M0,
                                "Expectation(Y, Eq(X, 1))": M1},
                  discrete_support={"X": (0, 1)})

    right = cmp_mod.compare_symbolic(auto, (1 - Xr) * M0 + Xr * M1, **common)
    assert right.level is EquivalenceLevel.B     # rests on the declared support

    wrong = cmp_mod.compare_symbolic(auto, Xr * M1, **common)   # drops the X = 0 branch
    assert wrong.status is ComparisonStatus.INCORRECT
    assert wrong.level is EquivalenceLevel.E
    assert wrong.stage == ""
    assert "X_star = 0" in wrong.detail


def test_a_formula_equal_only_outside_the_declared_support_is_incorrect():
    auto = KD(2, X_STAR) * Y_STAR           # Y* when X* = 2, else 0
    Yr = sp.Symbol("Yr")
    common = dict(notation_map={"Y_star": Yr})

    res = cmp_mod.compare_symbolic(auto, Yr, discrete_support={"X": (0, 1)}, **common)
    assert res.status is ComparisonStatus.INCORRECT
    # The same pair on the support {2}: equal there, and only there.
    assert cmp_mod.compare_symbolic(auto, Yr, discrete_support={"X": (2,)},
                                    **common).level is EquivalenceLevel.B


# ------------------------------------------------------- malformed declarations

_AUTO = (KD(0, X_STAR) * Expectation(Y, sp.Eq(X, 0))
         + KD(1, X_STAR) * Expectation(Y, sp.Eq(X, 1)))
_XR, _M0 = sp.symbols("Xr M0")
#: The paper's side of ``_AUTO``, ``(1 - X) m0 + X mu``, with ``mu`` a named
#: quantity that ``_MU`` defines in AutoEIF's printed alphabet.
_REF = (1 - _XR) * _M0 + _XR * sp.Symbol("mu")
_NOTATION = {"X_star": _XR, "Expectation(Y, Eq(X, 0))": _M0}
_MU = "Expectation(Y, Eq(X, 1))"
#: ``_AUTO`` itself in the printed alphabet: a "definition" that is the answer.
_WHOLE = ("KroneckerDelta(0, X_star)*Expectation(Y, Eq(X, 0)) "
          "+ KroneckerDelta(1, X_star)*Expectation(Y, Eq(X, 1))")


def _declared(**declaration):
    return cmp_mod.compare_symbolic(_AUTO, _REF, notation_map=_NOTATION, **declaration)


def test_the_malformed_cases_below_would_pass_if_well_formed():
    res = _declared(discrete_support={"X": (0, 1)}, definitions={"mu": _MU})
    assert res.level is EquivalenceLevel.B
    assert res.status is ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD
    assert res.assumptions_used == ["X takes values in {0, 1}",
                                    "definitions substituted: mu"]


def test_a_definition_that_is_the_whole_output_is_refused():
    """``mu := AutoEIF's output`` would close ``phi_auto = mu`` by construction.

    The definition alphabet alone is no guard here, because the output is
    trivially in its own alphabet. A definition with
    as many distinct atoms as the output carries the answer into the reference,
    so it is refused -- UNSUPPORTED at level E, reason DEFINITION_IS_WHOLE_OUTPUT
    -- and a numerical PASS can make the row numerical-only evidence (D), never
    a pass.
    """
    res = cmp_mod.compare_symbolic(_AUTO, sp.Symbol("mu"), discrete_support={"X": (0, 1)},
                                   definitions={"mu": _WHOLE})
    assert res.status is ComparisonStatus.UNSUPPORTED
    assert res.level is EquivalenceLevel.E
    assert res.stage == SPLIT
    assert cmp_mod.DEFINITION_IS_WHOLE_OUTPUT in res.detail
    sev, lvl, _ = _score_positive(res, _numeric(NumericalStatus.PASS), NOT_REFUSED)
    assert sev not in PASS_SEVERITIES
    assert lvl is EquivalenceLevel.D


@pytest.mark.parametrize("support, definitions, fragment", [
    ({"X": (0, 1, 1)}, {"mu": _MU}, "duplicate"),
    ({"X": ()}, {"mu": _MU}, "empty"),
    ({"X": (0, 0.5)}, {"mu": _MU}, "exact rational"),
    ({"X": (0, 1)}, {"mu": _MU + " + Z_star"}, "Z_star"),
    ({"X": (0, 1)}, {"mu": _MU.replace("Expectation", "g", 1)}, "'g'"),
    ({"X": (0, 1)}, {"mu": _MU[:-1]}, "cannot parse"),
    ({"X": (0, 1)}, {"mu": "__import__('os').getcwd()"}, "cannot parse"),
    ({"X": (0, 1)}, {"mu": "0.5*" + _MU}, "cannot parse"),
    ({}, {"mu": _MU}, "discrete_support"),
], ids=["duplicate-level", "empty-support", "float-level", "unknown-symbol",
        "unknown-head", "unbalanced", "code", "float-literal", "no-support"])
def test_malformed_declarations_are_unsupported_never_a_pass(support, definitions,
                                                              fragment):
    res = _declared(discrete_support=support, definitions=definitions)
    assert res.status is ComparisonStatus.UNSUPPORTED
    assert res.level is EquivalenceLevel.E
    assert fragment in res.detail
    sev, _, _ = _score_positive(res, _numeric(NumericalStatus.PASS), NOT_REFUSED)
    assert sev not in PASS_SEVERITIES


# ------------------------------------- the observation only through selectors

#: Two arms of a binary A, seven distinct atoms: (Y* - mu_a) / P(A = a) at A* = a.
_AUTO_ARMS = (KD(1, A_STAR) * (Y_STAR - Expectation(Y, sp.Eq(A, 1))) / f_A(1)
              + KD(0, A_STAR) * (Y_STAR - Expectation(Y, sp.Eq(A, 0))) / f_A(0))
#: m(A*) and g(A*) = P(A = A*): functions of the observation written, like the
#: generalisation-benchmark items' definitions, as sum_a KroneckerDelta(a, A_star) * h(a).
_M_AT_OBS = ("KroneckerDelta(0, A_star)*Expectation(Y, Eq(A, 0)) "
             "+ KroneckerDelta(1, A_star)*Expectation(Y, Eq(A, 1))")
_G_AT_OBS = "KroneckerDelta(0, A_star)*f_A(0) + KroneckerDelta(1, A_star)*f_A(1)"


def _arms(m: str):
    Yr, m_sym, g_sym = sp.symbols("Yr m g")
    return cmp_mod.compare_symbolic(
        _AUTO_ARMS, (Yr - m_sym) / g_sym, notation_map={"Y_star": Yr},
        discrete_support={"A": (0, 1)}, definitions={"m": m, "g": _G_AT_OBS})


def test_a_function_of_the_observation_through_declared_selectors_is_accepted():
    """Positive control: KroneckerDelta(a, A_star) with A in discrete_support."""
    res = _arms(_M_AT_OBS)
    assert res.status is ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD
    assert res.level is EquivalenceLevel.B
    assert res.stage == SPLIT
    assert res.assumptions_used == ["A takes values in {0, 1}",
                                    "definitions substituted: g, m"]


@pytest.mark.parametrize("m, fragment", [
    ("Y_star - Expectation(Y, Eq(A, 1))", "['Y_star']"),
    ("A_star*Expectation(Y, Eq(A, 1))", "['A_star']"),
    ("Expectation(Y, Eq(A, A_star))", "Expectation(Y, Eq(A, A_star))"),
    ("KroneckerDelta(1, Y_star)*Expectation(Y, Eq(A, 1))", "KroneckerDelta(1, Y_star)"),
    ("KroneckerDelta(A, A_star)*Expectation(Y, Eq(A, 1))", "KroneckerDelta(A, A_star)"),
], ids=["bare-observation", "bare-declared-coordinate", "inside-a-nuisance",
        "selector-of-undeclared-coordinate", "selector-without-a-level"])
def test_a_definition_using_the_observation_outside_a_selector_is_refused(m, fragment):
    """A named quantity sees the observation only through a declared selector.

    Each ``m`` passes the alphabet check (every atom is AutoEIF's) and is far
    smaller than the output, so only the selector rule refuses it.
    """
    res = _arms(m)
    assert res.status is ComparisonStatus.UNSUPPORTED
    assert res.level is EquivalenceLevel.E
    assert res.stage == SPLIT
    assert cmp_mod.DEFINITION_USES_OBSERVATION_OUTSIDE_SELECTOR in res.detail
    assert fragment in res.detail
    sev, _, _ = _score_positive(res, _numeric(NumericalStatus.PASS), NOT_REFUSED)
    assert sev not in PASS_SEVERITIES


@pytest.mark.parametrize("fields", [
    {"discrete_support": {"X": (0, 1, 1)}},
    {"discrete_support": {"X": []}},
    {"discrete_support": {"X": (0, 1)}, "definitions": {"mu": "f_X(0"}},
    {"definitions": {"mu": "f_X(0)"}},
], ids=["duplicate-level", "empty-support", "unparsable-definition", "no-support"])
def test_symbolic_plan_refuses_a_malformed_declaration(fields):
    with pytest.raises(ValueError):
        SymbolicPlan(reference=sp.Symbol("mu"), **fields)


def test_symbolic_plan_carries_a_well_formed_declaration():
    plan = SymbolicPlan(reference=sp.Symbol("mu"), discrete_support={"X": (0, 1)},
                        definitions={"mu": "f_X(0)"})
    assert plan.discrete_support == {"X": (0, 1)}
    assert plan.definitions == {"mu": "f_X(0)"}
    assert SymbolicPlan(reference=None).discrete_support == {}


@pytest.mark.parametrize("text", [
    "Expectation(Y, Eq(D, 0), Eq(X, 1))", "f_R_X_A(1, 0, 1)",
    "KroneckerDelta(1, D_star)", "Y_star", "Expectation(Y**2)"])
def test_a_printed_atom_reads_back_to_itself(text):
    assert str(cmp_mod.parse_printed_form(text)) == text


# ------------------------------------------------------------ numerical guard


@pytest.mark.parametrize("status, level", [
    (ComparisonStatus.EXACT_REFERENCE_FORM, EquivalenceLevel.A),
    (ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD, EquivalenceLevel.B)])
@pytest.mark.parametrize("num", [NumericalStatus.FAIL, NumericalStatus.NOT_ATTEMPTED,
                                 NumericalStatus.ERROR, NumericalStatus.ATOM_UNMAPPED])
def test_the_stage_is_never_promoted_without_a_numerical_pass(status, level, num):
    comparison = cmp_mod.ComparisonResult(status, level, stage=SPLIT)
    sev, lvl, _ = _score_positive(comparison, _numeric(num, 0.5), NOT_REFUSED)
    assert sev not in PASS_SEVERITIES
    assert lvl is EquivalenceLevel.E
    if num is NumericalStatus.FAIL:
        # Symbolic equality and numerical disagreement are inconsistent
        # harness evidence; neither can justify accepting this result.
        assert sev is Severity.HARNESS_ERROR


@pytest.mark.parametrize("status, level, expected", [
    (ComparisonStatus.EXACT_REFERENCE_FORM, EquivalenceLevel.A,
     Severity.PASS_REFERENCE_MATCH),
    (ComparisonStatus.SYMBOLICALLY_EQUIVALENT_AFTER_REFOLD, EquivalenceLevel.B,
     Severity.PASS_EQUIVALENT_FORM)])
def test_the_stage_is_promoted_with_a_numerical_pass(status, level, expected):
    comparison = cmp_mod.ComparisonResult(status, level, stage=SPLIT)
    sev, lvl, _ = _score_positive(comparison, _numeric(NumericalStatus.PASS), NOT_REFUSED)
    assert sev is expected
    assert lvl is level


def test_a_real_split_result_with_a_numerical_fail_is_a_harness_error():
    res = _declared(discrete_support={"X": (0, 1)}, definitions={"mu": _MU})
    assert res.stage == SPLIT
    sev, lvl, note = _score_positive(res, _numeric(NumericalStatus.FAIL, 0.25), NOT_REFUSED)
    assert sev is Severity.HARNESS_ERROR
    assert lvl is EquivalenceLevel.E
    assert "contradicts the independent numerical comparison" in note


def test_the_guard_is_specific_to_the_stage():
    """Results from layers 1-3c are scored exactly as before."""
    comparison = cmp_mod.ComparisonResult(ComparisonStatus.EXACT_REFERENCE_FORM,
                                          EquivalenceLevel.A)
    sev, _, _ = _score_positive(comparison, _numeric(NumericalStatus.NOT_ATTEMPTED),
                                NOT_REFUSED)
    assert sev is Severity.PASS_REFERENCE_MATCH


def test_to_dict_is_unchanged_for_results_from_earlier_layers():
    record = cmp_mod.ComparisonResult(ComparisonStatus.INCORRECT,
                                      EquivalenceLevel.E).to_dict()
    assert set(record) == {"status", "level", "difference", "identities_used",
                           "assumptions_used", "unmapped_atoms", "centering_note",
                           "detail"}


# --------------------------------------------- the development declarations

_DEVELOPMENT = ("H01_overlap_weighted_ate", "H02_att", "H03_variance_cate",
                "H05_value_fixed_rule", "H07_variable_importance",
                "H09_trial_to_target_mean", "H10_natural_direct_effect",
                "H11_front_door_generalized",
                "H14a_ols_coefficient_nonparametric",
                "H17_monotone_mar_dropout_mean",
                "H19_static_two_stage_gformula",
                "H20_dynamic_two_stage_regime")


@pytest.mark.parametrize("module", _DEVELOPMENT)
def test_development_declarations_reproduce_the_papers_reference(module):
    """AutoEIF-free check of the declared data.

    The declared support is the support of the case's numerical laws, every
    declared definition names a reference symbol, and the reference rewritten
    through the notation map and the definitions evaluates -- by the numerical
    layer's own evaluator -- to the case's independently coded ``phi_ref`` at
    every support point of a law. A definition that is not the paper's quantity
    fails here, whatever AutoEIF does.
    """
    case = importlib.import_module(f"benchmarks.generalisation.dev.{module}").CASE
    plan = case.resolved_symbolic()
    numeric = case.resolved_numeric()
    law = numeric.laws[0]

    assert plan.discrete_support
    for coord, levels in plan.discrete_support.items():
        assert [Fraction(v) for v in levels] == law.values(coord)

    ref, used, forward = cmp_mod.reference_in_printed_alphabet(
        plan.reference, notation_map=plan.notation_map, definitions=plan.definitions)
    assert used == sorted(plan.definitions)
    # A symbol that several printed atoms name (H11 lists all six orderings of one
    # conditional mean) stays a forward rename in the comparator. Here, with no
    # AutoEIF output, read its atoms back: they must all denote one value.
    atoms_of_symbol = {}
    for atom, symbol in forward.items():
        if isinstance(symbol, sp.Symbol):
            atoms_of_symbol.setdefault(symbol, []).append(cmp_mod.parse_printed_form(atom))
    ref = ref.xreplace({sym: atoms[0] for sym, atoms in atoms_of_symbol.items()})
    for obs, _ in law.positive_support():
        evaluator = FiniteEvaluator(law, obs)
        assert evaluator.value(ref) == numeric.phi_ref(law, obs), obs
        for atoms in atoms_of_symbol.values():
            assert len({evaluator.value(a) for a in atoms}) == 1, (atoms, obs)
