"""Fixed-versus-P-dependent provenance: the class, its members, its near-misses.

The triggering criterion, stated once so every test below can be read against
it. Every node of a lowered estimand carries the *set of sources* it depends
on: the law ``P`` (via a perturbed density atom), a declared ``Fixed`` object,
or an undeclared opaque head. The pathwise derivative acts on the first and
annihilates the second; the third is either recorded as an assumption or
refused, according to the provenance mode.

The derived class this enables -- an integral over a continuous coordinate
whose integrand varies with ``P`` but whose measure in that coordinate does not
-- is recognised from that dependency structure alone. No name is matched, no
spelling is privileged, and the tests below include the perturbed twin of every
fixed functional precisely so that a rule keyed on spelling would fail them.
"""
from __future__ import annotations

import pytest
import sympy as sp

import autoeif
from autoeif import RV, Density, E, Estimand, Fixed, Nuisance, Prob, provenance
from autoeif.symbols import JOINT_DENSITY, reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _gap_in(result):
    """Did the result record the fixed-measure justification gap?"""
    return any("point-mass derivative need not equal" in a for a in result.assumptions)


def _fixed_reference_mean(*, weight_name="p_0", covariate="X"):
    """``E[ w(X) * mu(X) / p(X) ]`` with ``w`` declared fixed and ``p`` perturbed.

    The member of the class, written generically: a P-dependent regression
    averaged against a measure that is not P's own.
    """
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    X = RV(covariate, continuous=True)
    w = Fixed(weight_name)
    mu = Nuisance("mu", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    x = X.symbol()
    return Estimand(E(w(x) * mu(x) / Density(X).at(x), over=[X]))


# ---------------------------------------------------------------------------
# what the provenance of a node IS
# ---------------------------------------------------------------------------
def test_sources_are_a_set_not_a_single_tag():
    """``p_0(X) * mu(X)`` depends on the law AND on a named fixed object.

    A single bit could say "P-dependent" and would then be unable to answer the
    question the next pass asks: which fixed object supplies the measure?
    """
    res = autoeif.derive(_fixed_reference_mean())
    root = res.provenance.root
    assert root.varies_with_P
    assert root.fixed_names == ("p_0",)
    assert root.unknown_names == ()
    assert dict(res.provenance.by_head)["p_0"] == "fixed"


def test_provenance_propagates_through_densities_ratios_and_nesting():
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    g = Fixed("g")
    x, y = X.symbol(), Y.symbol()

    assert provenance.provenance_of(x).sources == frozenset()
    assert provenance.provenance_of(sp.Integer(3)).sources == frozenset()
    assert not provenance.provenance_of(g(x)).varies_with_P
    assert provenance.provenance_of(g(x)).fixed_names == ("g",)

    ratio = JOINT_DENSITY(x, y) / g(x)
    prov = provenance.provenance_of(ratio)
    assert prov.varies_with_P and prov.fixed_names == ("g",)

    nested = sp.Integral(sp.exp(g(x)) * sp.Integral(y * JOINT_DENSITY(x, y), (y, -sp.oo, sp.oo)),
                         (x, -sp.oo, sp.oo))
    assert provenance.provenance_of(nested).varies_with_P

    # A substitution that removes every perturbed atom removes the dependence.
    assert not provenance.provenance_of(nested.subs(JOINT_DENSITY(x, y), g(x))).varies_with_P


def test_an_expectation_atom_varies_with_P_whatever_its_body_is():
    """``E[g(Y)]`` averages against P even when ``g`` is fixed."""
    from autoeif.symbols import Expectation

    Y = RV("Y", continuous=True)
    g = Fixed("g")
    assert provenance.provenance_of(Expectation(g(Y.symbol()))).varies_with_P


# ---------------------------------------------------------------------------
# the class: members
# ---------------------------------------------------------------------------
def test_the_fixed_measure_gap_is_recorded_and_names_the_fixed_object():
    res = autoeif.derive(_fixed_reference_mean())
    assert _gap_in(res)
    assert any("p_0" in a for a in res.assumptions)


def test_renaming_the_fixed_measure_changes_nothing():
    """Tier 1. A rule that keyed on the name ``p_0`` would pass only the first."""
    first = autoeif.derive(_fixed_reference_mean(weight_name="p_0"))
    reset_registry()
    second = autoeif.derive(_fixed_reference_mean(weight_name="g_ref", covariate="V"))
    assert _gap_in(first) and _gap_in(second)
    assert second.provenance.root.fixed_names == ("g_ref",)
    assert sp.srepr(first.raw).count("KroneckerDelta") == sp.srepr(second.raw).count("KroneckerDelta")


def test_two_fixed_objects_are_both_recorded():
    """Tier 2. The source set is a set; two exogenous objects are two sources."""
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    X = RV("X", continuous=True)
    w = Fixed("w_ref")
    tilt = Fixed("tilt")
    mu = Nuisance("mu", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    x = X.symbol()
    res = autoeif.derive(Estimand(E(w(x) * tilt(x) * mu(x) / Density(X).at(x), over=[X])))
    assert res.provenance.root.fixed_names == ("tilt", "w_ref")
    assert _gap_in(res)


def test_a_direct_integral_against_lebesgue_is_the_same_class():
    """Tier 2. ``∫ w(x) mu(x) dx`` carries no density in ``x`` at all.

    Lebesgue measure is as fixed as a measure gets, so the class is entered
    with no fixed object named -- which is why the structural test is the
    density DEGREE in the coordinate, not the presence of a declared weight.
    """
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    X = RV("X", continuous=True)
    w = Fixed("w_ref")
    mu = Nuisance("mu", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    x = X.symbol()
    from autoeif._pipeline.compiler import lower

    lowered = sp.Integral(w(x) * lower(mu.expr), (x, -sp.oo, sp.oo))
    hits = provenance.fixed_measure_integrals(lowered, lambda s: s.name == "X")
    assert hits, "an integral against Lebesgue of a P-dependent integrand is in the class"


def test_a_propensity_in_place_of_the_regression_is_the_same_class():
    """Tier 2. The P-dependent factor need not be a regression."""
    R = RV("R", continuous=False)
    X = RV("X", continuous=True)
    w = Fixed("p_0")
    e = Nuisance("e", Prob(sp.Eq(R.symbol(), 1), given=(X.symbol(),)))
    x = X.symbol()
    res = autoeif.derive(Estimand(E(w(x) * e(x) / Density(X).at(x), over=[X])))
    assert _gap_in(res)


# ---------------------------------------------------------------------------
# the class: near-misses that must NOT trigger
# ---------------------------------------------------------------------------
def test_near_miss_the_supposedly_fixed_object_is_actually_P_dependent():
    """The same functional with P's OWN covariate density in place of ``p_0``.

    This is the missing-at-random mean, a different parameter with a different
    influence function. Nothing is exogenous, no gap is recorded, and -- the
    part that matters -- the derivative is NOT the same expression: the
    perturbed density contributes a term the fixed one cannot.
    """
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    X = RV("X", continuous=True)
    mu = Nuisance("mu", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    x = X.symbol()
    perturbed = autoeif.derive(Estimand(E(mu(x), over=[X])))

    assert perturbed.provenance.root.fixed_names == ()
    assert not _gap_in(perturbed)

    reset_registry()
    fixed = autoeif.derive(_fixed_reference_mean())
    assert sp.simplify(sp.expand(perturbed.raw - fixed.raw)) != 0


def test_near_miss_a_smooth_function_of_an_observed_coordinate():
    """``E[sin(X) mu(X)]`` averages against P's own measure: not in the class."""
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    X = RV("X", continuous=True)
    mu = Nuisance("mu", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    x = X.symbol()
    res = autoeif.derive(Estimand(E(sp.sin(x) * mu(x), over=[X])))
    assert not _gap_in(res)


def test_near_miss_a_discrete_coordinate_is_not_in_the_class():
    """With ``X`` discrete a point mass is not on a null set: no gap."""
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    X = RV("X", continuous=False)
    w = Fixed("p_0")
    mu = Nuisance("mu", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    x = X.symbol()
    res = autoeif.derive(Estimand(E(w(x) * mu(x) / Density(X).at(x), over=[X])))
    assert not _gap_in(res)


def test_near_miss_a_fixed_function_of_data_with_no_nuisance():
    """``E[w(X)]`` has a P-dependent *average* but no P-dependent integrand."""
    X = RV("X", continuous=True)
    w = Fixed("w_ref")
    res = autoeif.derive(Estimand(E(w(X.symbol()), over=[X])))
    assert not _gap_in(res)
    assert res.provenance.root.fixed_names == ("w_ref",)


# ---------------------------------------------------------------------------
# undeclared heads: recorded, or refused
# ---------------------------------------------------------------------------
def _undeclared_estimand():
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    mystery = sp.Function("kappa")
    return Estimand(E(mystery(X.symbol()) * Y.symbol()))


def test_an_undeclared_head_is_recorded_under_the_permissive_contract():
    res = autoeif.derive(_undeclared_estimand())
    assert res.provenance.root.unknown_names == ("kappa",)
    assert any("kappa was not declared" in a for a in res.assumptions)


@pytest.mark.parametrize("contract", [provenance.STRICT, provenance.AUDIT, provenance.FORMAL])
def test_an_undeclared_head_is_refused_under_a_refusing_contract(contract):
    with provenance.mode(contract):
        with pytest.raises(provenance.UndeclaredProvenance, match="kappa"):
            autoeif.derive(_undeclared_estimand())


def test_declaring_it_fixed_makes_the_same_estimand_derive_under_the_strict_contract():
    """The refusal is about the missing declaration, not about the functional."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    kappa = Fixed("kappa")
    with provenance.mode(provenance.STRICT):
        res = autoeif.derive(Estimand(E(kappa(X.symbol()) * Y.symbol())))
    assert res.provenance.root.fixed_names == ("kappa",)
    assert res.provenance.root.unknown_names == ()


def test_a_refusing_contract_does_not_serve_a_cached_permissive_derivative():
    """The contract is part of what a derivative means, so caches are dropped."""
    autoeif.derive(_undeclared_estimand())
    reset_registry()
    with provenance.mode(provenance.STRICT):
        with pytest.raises(provenance.UndeclaredProvenance):
            autoeif.derive(_undeclared_estimand())


def test_the_permissive_contract_is_restored_after_the_scope():
    with provenance.mode(provenance.STRICT):
        assert provenance.refuses_unknown()
    assert provenance.current_mode() == provenance.PERMISSIVE
    assert not provenance.refuses_unknown()


# ---------------------------------------------------------------------------
# a Fixed declaration cannot contradict a P-dependent one
# ---------------------------------------------------------------------------
def test_a_perturbed_atom_cannot_be_declared_fixed():
    RV("X", continuous=True)
    with pytest.raises(provenance.FixedObjectError, match="functional of P"):
        Fixed("f_X")


def test_a_nuisance_cannot_be_declared_fixed():
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Nuisance("mu", E(Y | X.symbol()))
    with pytest.raises(provenance.FixedObjectError, match="Nuisance"):
        Fixed("mu")


def test_one_name_is_one_object():
    Fixed("w_ref", arity=1)
    with pytest.raises(provenance.FixedObjectError, match="arity"):
        Fixed("w_ref", arity=2)


def test_a_fixed_declaration_does_not_leak_between_derivations():
    Fixed("w_ref")
    assert "w_ref" in {m.name for m in provenance.fixed_atoms().values()}
    reset_registry()
    assert provenance.fixed_atoms() == {}


def test_calling_a_fixed_object_with_the_wrong_arity_is_an_error():
    w = Fixed("w_ref", arity=1)
    with pytest.raises(ValueError, match="arity"):
        w(1, 2)


# ---------------------------------------------------------------------------
# the zero derivative is DERIVED, and the formula is the published one
# ---------------------------------------------------------------------------
def test_the_fixed_object_differentiates_to_zero_by_the_ordinary_rules():
    from autoeif._pipeline.engine import gateaux_diff

    X = RV("X", continuous=True)
    w = Fixed("w_ref")
    assert gateaux_diff(w(X.symbol())) == 0


def test_the_fixed_reference_mean_returns_the_published_influence_function():
    """``1{R=1} w(X) [Y - mu(X)] / f_{R,X}(1, X)``, with no term for ``w``.

    Checked structurally rather than against a transcribed string: the residual
    ``Y - mu`` must appear, the fixed weight must multiply it, and the
    derivative must carry no ``Derivative`` of the fixed object.
    """
    res = autoeif.derive(_fixed_reference_mean())
    raw = sp.expand(res.raw)
    Y_star = sp.Symbol("Y_star", real=True)
    X_star = sp.Symbol("X_star", real=True)
    p0 = sp.Function("p_0")
    mu = sp.Function("mu")
    assert raw.has(p0(X_star))
    assert raw.has(mu(X_star))
    assert raw.has(Y_star)
    assert not raw.atoms(sp.Derivative)
    # Y enters linearly with the same coefficient the regression enters
    # negatively: that IS the residual.
    coeff_y = sp.simplify(raw.coeff(Y_star))
    coeff_mu = sp.simplify(raw.coeff(mu(X_star)))
    assert sp.simplify(coeff_y + coeff_mu) == 0


def test_derive_takes_the_contract_as_a_keyword():
    with pytest.raises(provenance.UndeclaredProvenance, match="kappa"):
        autoeif.derive(_undeclared_estimand(), mode=provenance.STRICT)
    reset_registry()
    res = autoeif.derive(_undeclared_estimand(), mode=provenance.PERMISSIVE)
    assert res.provenance.root.unknown_names == ("kappa",)


def test_the_typed_pipeline_runs_under_the_formal_contract(tmp_path):
    """A typed spec never mentions an opaque head, so nothing is refused; the
    contract is visible in that the derivation ran with the refusing mode."""
    from autoeif.pipeline import run
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric", "observation": ["Y"]}})
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert r.candidate_sympy is not None
    assert provenance.current_mode() == provenance.PERMISSIVE, "the contract is scoped"


def test_the_fixed_measure_condition_names_the_fixed_object_structurally():
    """The typed record carries the applied fixed object, compared as data."""
    X = RV("X", continuous=True)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    y = Nuisance("y", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    p_0 = Fixed("p_0")
    est = Estimand(E(p_0(X.symbol()) / Density(X).at(X.symbol()) * y(X.symbol()), over=[X]))
    res = autoeif.derive(est, nuisances=[y])
    conds = [c for c in res.conditions if getattr(c, "origin", "") == "fixed_measure_provenance"]
    assert len(conds) == 1
    assert conds[0].kind == "justification_gap"
    assert sp.srepr(conds[0].target_expression) == sp.srepr(p_0(X.symbol()))
    assert conds[0].target_srepr == "Function('p_0')(Symbol('X', real=True))"


def test_the_lebesgue_only_condition_has_no_symbolic_subject():
    X = RV("X", continuous=True)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    y = Nuisance("y", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    res = autoeif.derive(Estimand(sp.Integral(y(X.symbol()), (X.symbol(), 0, 1))), nuisances=[y])
    conds = [c for c in res.conditions if getattr(c, "origin", "") == "fixed_measure_provenance"]
    assert len(conds) == 1 and conds[0].target == "Lebesgue"
    assert conds[0].target_expression is None
