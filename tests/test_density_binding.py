"""A generated density head is admitted by its binding, never by its name.

The pipeline synthesises density atoms for itself (``f_X_R``, ``f_R``, ``f_A_L``);
the IR must not refuse them as "not a declared nuisance and has no IR form".
Adding those names to ``nuisance_names`` would clear the refusal and establish
nothing. ``f_X_R`` is not "a nuisance called f_X_R": it is the joint density of ``(X, R)`` in that
coordinate order, obtained by integrating the joint over ``Y``, moving with the
law, against Lebesgue measure in ``X`` and counting measure in ``R``. A proof
that quantifies over the reference measure, the coordinate order or the
selection level needs every one of those, and the name carries none of them.

These tests pin that distinction, the scope that keeps one derivation's aliases
out of another's, and the fixed/perturbed boundary that ``p_0`` depends on.
"""
from __future__ import annotations

import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand, Nuisance, density_binding
from autoeif.ir import UnsupportedConstruct, from_sympy
from autoeif.symbols import all_nuisance_atoms, reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _case(name):
    mod = __import__("benchmarks.literature_eif.specs." + name, fromlist=["CASE"])
    return mod.CASE


def _derive(name):
    return autoeif.derive(_case(name).build().estimand)


def _two_arm_functional():
    """``E[Y | R = 0] + E[Y | R = 1]``: one regression evaluated at both arms.

    Written inline rather than loaded from the corpus so the property under
    test -- that ``f_R`` is one function evaluated at two points -- is stated
    by a member of the class and not by a benchmark id.
    """
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    mu = Nuisance("mu", E(Y | R.symbol()))
    return autoeif.derive(Estimand(mu(0) + mu(1)))
# --------------------------------------------------------------------------
# what a binding records
# --------------------------------------------------------------------------

def test_b01_binds_the_selected_joint_density_with_its_coordinate_order():
    result = _derive("B01_reference_population_mean")
    binding = result.density_bindings["f_X_R"]

    assert binding.coordinates == ("X", "R")          # order is part of meaning
    assert binding.modality == ("continuous", "discrete")
    assert binding.reference_measure() == ("Lebesgue", "counting")
    assert binding.integrated_out == ("Y",)
    assert binding.role == density_binding.PARTIAL_MARGINAL
    assert binding.base == "f"
    assert binding.perturbed is True
    # The defining integral is recorded so the claim can be checked, not believed.
    assert "Integral(f(X, R, Y), (Y, -oo, oo))" == binding.definition_str


def test_the_modality_comes_from_the_registry_not_from_the_caller():
    """B07 is B01 with X discrete. Same head, same candidate, different measure."""
    b01 = _derive("B01_reference_population_mean").density_bindings["f_X_R"]
    reset_registry()
    b07 = _derive("B07_reference_population_mean_discrete").density_bindings["f_X_R"]

    assert b01.coordinates == b07.coordinates
    assert b01.modality == ("continuous", "discrete")
    assert b07.modality == ("discrete", "discrete")
    assert b01.reference_measure() != b07.reference_measure()
    assert b01.digest() != b07.digest()


def test_a_head_used_at_two_arms_is_bound_once_at_its_generic_coordinates():
    """A two-arm functional evaluates f_R at R=0 and R=1. Those are two values
    of one function, not two functions, so the binding is written at the
    generic coordinate."""
    result = _two_arm_functional()
    binding = result.density_bindings["f_R"]

    assert binding.coordinates == ("R",)
    assert binding.integrated_out == ("Y",)
    assert binding.definition_str == "Integral(f(R, Y), (Y, -oo, oo))"
    assert "0" not in binding.definition_str and "1" not in binding.definition_str


def test_a_multi_coordinate_head_in_the_e_cases_is_bound_too():
    result = _derive("E07_dose_response_point_negative")
    binding = result.density_bindings["f_A_L"]
    assert binding.coordinates == ("A", "L")
    assert binding.modality == ("continuous", "discrete")
    assert binding.integrated_out == ("Y",)


# --------------------------------------------------------------------------
# scope and contradiction
# --------------------------------------------------------------------------

def test_bindings_do_not_leak_between_derivations():
    """An accumulating table would let one derivation's aliases authorise
    another's atoms -- the same failure the obligation scope exists to stop."""
    first = _derive("B01_reference_population_mean")
    assert "f_X_R" in first.density_bindings
    reset_registry()
    second = _two_arm_functional()
    assert "f_X_R" not in second.density_bindings
    assert set(second.density_bindings) == {"f_R"}


def test_nothing_is_recorded_outside_a_scope():
    assert density_binding.active_bindings() == {}


def test_one_head_with_two_meanings_is_refused():
    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    with density_binding.binding_scope():
        density_binding.record(
            "f_X", coordinates=(X.symbol(),), integrated_out=(Y.symbol(),),
            role=density_binding.RV_MARGINAL, base="f", perturbed=True,
            definition=sp.Integral(sp.Function("f")(X.symbol(), Y.symbol()),
                                   (Y.symbol(), -sp.oo, sp.oo)))
        with pytest.raises(ValueError, match="bound twice with different"):
            density_binding.record(
                "f_X", coordinates=(X.symbol(),), integrated_out=(),
                role=density_binding.RV_MARGINAL, base="f", perturbed=True,
                definition=sp.Function("f")(X.symbol()))


def test_the_sealed_table_changes_when_any_binding_changes():
    result = _derive("B01_reference_population_mean")
    sealed = density_binding.seal(result.density_bindings)
    assert set(sealed["bindings"]) == set(result.density_bindings)

    tampered = dict(result.density_bindings)
    original = tampered["f_X_R"]
    tampered["f_X_R"] = density_binding.DensityBinding(
        **{**original.__dict__, "coordinates": ("R", "X")})   # order swapped
    assert density_binding.seal(tampered)["table_sha256"] != sealed["table_sha256"]


# --------------------------------------------------------------------------
# the IR boundary: bound admits, named does not
# --------------------------------------------------------------------------

def test_an_unbound_density_head_is_still_refused_and_says_why():
    result = _derive("B01_reference_population_mean")
    names = tuple(cls.__name__ for cls in all_nuisance_atoms())
    with pytest.raises(UnsupportedConstruct) as exc:
        from_sympy(result.raw, nuisance_names=names + ("p_0",))
    message = str(exc.value)
    assert "f_X_R" in message
    assert "has no recorded binding" in message
    assert "dominating measure" in message
    assert "do not add the name to nuisance_names" in message


def test_the_same_head_is_admitted_once_it_is_bound():
    result = _derive("B01_reference_population_mean")
    names = tuple(cls.__name__ for cls in all_nuisance_atoms())
    ir = from_sympy(result.raw, nuisance_names=names + ("p_0",),
                    density_bindings=result.density_bindings)
    text = ir.serialize()
    assert "(nuisance f_X_R (obs X) (const 1/1))" in text
    assert "(nuisance p_0 (obs X))" in text
    assert "(obs Y)" in text


def test_binding_a_different_head_does_not_admit_this_one():
    """The table is checked by name-to-binding, not by "some table exists"."""
    result = _derive("B01_reference_population_mean")
    names = tuple(cls.__name__ for cls in all_nuisance_atoms())
    only_other = {k: v for k, v in result.density_bindings.items() if k != "f_X_R"}
    assert only_other, "the fixture must retain a second binding"
    with pytest.raises(UnsupportedConstruct, match="f_X_R"):
        from_sympy(result.raw, nuisance_names=names + ("p_0",),
                   density_bindings=only_other)


def test_a_non_density_unknown_function_keeps_the_general_message():
    """The targeted message must not swallow every unsupported function."""
    g = sp.Function("g")
    x = sp.Symbol("Z_star", real=True)
    with pytest.raises(UnsupportedConstruct) as exc:
        from_sympy(g(x))
    assert "has no recorded binding" not in str(exc.value)
    assert "is not a declared nuisance" in str(exc.value)


# --------------------------------------------------------------------------
# what a binding deliberately does NOT say
# --------------------------------------------------------------------------

def test_a_binding_states_meaning_not_existence_or_positivity():
    result = _derive("B01_reference_population_mean")
    text = " ".join(b.definition_str + b.role
                    for b in result.density_bindings.values()).lower()
    for overclaim in ("bounded", "positive", "dominat", "integrable", "finite"):
        assert overclaim not in text, (
            f"a binding claimed {overclaim!r}; those are obligations, not "
            f"definitions")
