"""Level substitution must respect redraws, local aliases and integral scopes."""
from fractions import Fraction
from itertools import product

import pytest
import sympy as sp

from autoeif import RV, density_binding
from autoeif.identities.expectation_recognition import (
    _apply_linearity,
    _rewrite_one,
    _substitute_levels,
    recognise_expectations,
)
from autoeif.ir import UnsupportedConstruct, from_sympy
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.symbols import (
    JOINT_DENSITY,
    MARGINAL_DENSITY,
    Expectation,
    Held,
    get_star,
    reset_registry,
)


@pytest.fixture(autouse=True)
def isolated_registry():
    reset_registry()
    yield
    reset_registry()


@pytest.mark.parametrize("names", [("A", "L", "B", "Y"), ("Q", "R", "S", "T")])
def test_fold_preserves_inner_scalar_under_coordinate_renaming(names):
    a, l, b, y = (RV(n, continuous=False).symbol() for n in names)
    atoms = tuple(product((Fraction(0), Fraction(1)), repeat=4))
    masses = tuple(Fraction(i + 1, 136) for i in range(16))
    law = DiscreteLaw(names, atoms, masses)
    source = sp.Integral(
        Expectation(a) * JOINT_DENSITY(get_star(a), get_star(l), b, y),
        (b, -sp.oo, sp.oo), (y, -sp.oo, sp.oo),
    )
    with density_binding.binding_scope(), density_binding.raw_binding_scope():
        folded = recognise_expectations(_rewrite_one(source))
        bindings = density_binding.active_bindings()
        node = from_sympy(folded, density_names={f"f_{n}": n for n in names},
                          density_bindings=bindings)
        joint = [binding for _, binding in density_binding.raw_context().densities
                 if binding.role == density_binding.JOINT]
        assert len(joint) == 1
        actual = eval_ir(node, dict.fromkeys(names, Fraction(0)), law,
                         density_bindings=bindings, density_source=joint[0])
    # Independent source sum; this law separates a redrawn A from held a*=0.
    expected = (sum(p for point, p in zip(atoms, masses) if point[0] == 1)
                * sum(p for point, p in zip(atoms, masses) if point[:2] == (0, 0)))
    assert expected == Fraction(125, 2312)
    assert actual == expected


@pytest.mark.parametrize("conditional", [False, True])
def test_redrawn_coordinate_is_protected(conditional):
    a, b = (RV(n).symbol() for n in ("A", "B"))
    atom = Expectation(a, b) if conditional else Expectation(a)
    assert _substitute_levels(atom, {a: get_star(a)}) == atom


def test_nested_sigma_condition_is_fixed_but_redrawn_body_is_protected():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    source = Expectation(Expectation(b, a), b)
    expected = Expectation(Expectation(b, a), sp.Eq(b, get_star(b), evaluate=False))
    assert _substitute_levels(source, {b: get_star(b)}) == expected


def test_sigma_condition_and_genuinely_free_occurrences_are_substituted():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    source = a + Expectation(a * b, a)
    expected = get_star(a) + Expectation(get_star(a) * b, sp.Eq(a, get_star(a)))
    assert _substitute_levels(source, {a: get_star(a)}) == expected


def test_explicit_equality_binds_body_but_its_level_is_external():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    source = Expectation(a + b, sp.Eq(a, b, evaluate=False))
    expected = Expectation(a + b, sp.Eq(a, get_star(b), evaluate=False))
    assert _substitute_levels(source, {a: sp.S.Zero, b: get_star(b)}) == expected


def test_equality_level_can_reference_outer_copy_of_its_own_coordinate():
    a = RV("A").symbol()
    source = Expectation(a, sp.Eq(a, a + 1, evaluate=False))
    expected = Expectation(a, sp.Eq(a, get_star(a) + 1, evaluate=False))
    assert _substitute_levels(source, {a: get_star(a)}) == expected


def test_held_parameter_is_free_without_becoming_a_condition():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    source = Expectation(a + b, Held(a))
    assert _substitute_levels(source, {a: get_star(a), b: get_star(b)}) == Expectation(
        get_star(a) + b)


def test_held_alias_is_local_and_its_coordinate_is_external():
    a = RV("A").symbol()
    t = sp.Symbol("t", real=True)
    source = Expectation(a + t, Held(t, a))
    assert _substitute_levels(source, {a: get_star(a), t: sp.Integer(7)}) == Expectation(
        a + get_star(a))


def test_held_alias_coordinate_expression_is_substituted():
    a = RV("A").symbol()
    t, x = sp.symbols("t x", real=True)
    source = Expectation(a + t, Held(t, a + x))
    expected = Expectation(a + t, Held(t, get_star(a) + 2))
    assert _substitute_levels(source, {a: get_star(a), x: sp.Integer(2)}) == expected


def test_integral_binder_blocks_body_substitution_but_not_external_endpoint():
    a = RV("A").symbol()
    source = sp.Integral(a, (a, 0, a + 1))
    assert _substitute_levels(source, {a: get_star(a)}) == sp.Integral(
        a, (a, 0, get_star(a) + 1))


def test_nested_integral_endpoints_use_outer_scope():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    source = sp.Integral(a + b, (a, 0, b), (b, 0, a))
    expected = sp.Integral(a + b, (a, 0, b), (b, 0, get_star(a)))
    assert _substitute_levels(source, {a: get_star(a), b: get_star(b)}) == expected


def test_integral_alpha_renaming_avoids_capture_of_inserted_free_symbol():
    x, t = sp.symbols("x t", real=True)
    source = sp.Integral(x + t, (t, 0, 1))
    out = _substitute_levels(source, {x: t})
    assert out.variables[0] != t
    assert out.free_symbols == {t}
    assert sp.simplify(out.doit() - (t + sp.Rational(1, 2))) == 0


def test_free_scalar_parameter_substitution_crosses_expectation():
    a = RV("A").symbol()
    x, z = sp.symbols("x z", real=True)
    assert _substitute_levels(Expectation(a * x), {x: z}) == Expectation(a * z)


def test_simultaneous_substitution_does_not_rewrite_replacements():
    x, z = sp.symbols("x z", real=True)
    assert _substitute_levels(x + 2 * z, {x: z, z: sp.Integer(3)}) == z + 6


def test_inserted_coordinate_stays_external_to_an_expectation_redraw():
    a = RV("A").symbol()
    x = sp.Symbol("x", real=True)
    out = _substitute_levels(Expectation(a + x), {x: a})
    held = [c for c in out.args[1:] if isinstance(c, Held)]
    assert len(held) == 1 and held[0].coordinate == a
    assert held[0].alias != a
    assert out.args[0] == a + held[0].alias


def test_existing_held_alias_is_alpha_renamed_to_keep_inserted_symbol_free():
    a = RV("A").symbol()
    t, x = sp.symbols("t x", real=True)
    out = _substitute_levels(Expectation(t + x, Held(t, a)), {x: t})
    held = out.args[1]
    assert isinstance(held, Held) and held.coordinate == a and held.alias != t
    assert out.args[0] == held.alias + t


def test_realising_held_parameter_preserves_external_self_reference():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    out = _substitute_levels(Expectation(a + b, Held(a)), {a: a + 1})
    held = [c for c in out.args[1:] if isinstance(c, Held)]
    assert len(held) == 1 and held[0].coordinate == a and held[0].alias != a
    assert out.args[0] == held[0].alias + 1 + b


def test_identity_substitution_keeps_held_scope():
    a = RV("A").symbol()
    source = Expectation(a, Held(a))
    assert _substitute_levels(source, {a: a}) == source


def test_realising_one_held_parameter_cannot_capture_another_alias():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    t, u = sp.symbols("t u", real=True)
    out = _substitute_levels(Expectation(t + u, Held(t, a), Held(u, b)), {a: u})
    assert len(out.args) == 2
    held = out.args[1]
    assert isinstance(held, Held) and held.coordinate == b and held.alias != u
    assert out.args[0] == u + held.alias


def test_dummy_density_fold_preserves_inner_event_coordinate():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    p = sp.Dummy("p", real=True)
    inner = Expectation(b, sp.Eq(a, 0, evaluate=False))
    source = sp.Integral(inner * MARGINAL_DENSITY[a](p), (p, -sp.oo, sp.oo))
    out = _rewrite_one(source)
    assert out.has(inner)
    assert not out.has(Held)


@pytest.mark.parametrize("extra_free_occurrence", [False, True])
def test_dummy_density_fold_keeps_external_integral_endpoint(extra_free_occurrence):
    a = RV("A").symbol()
    p = sp.Dummy("p", real=True)
    body = sp.Integral(1, (a, 0, a + 1))
    if extra_free_occurrence:
        body += a
    out = _rewrite_one(sp.Integral(body * MARGINAL_DENSITY[a](p), (p, -sp.oo, sp.oo)))
    held = [c for c in out.args[1:] if isinstance(c, Held)]
    assert len(held) == 1 and held[0].coordinate == a
    integral = next(iter(out.args[0].atoms(sp.Integral)))
    assert integral.limits == ((a, 0, held[0].alias + 1),)
    if extra_free_occurrence:
        assert out.args[0] == held[0].alias + integral


def test_surviving_capture_avoidance_alias_is_explicitly_refused_by_compact_ir():
    a = RV("A").symbol()
    x = sp.Symbol("x", real=True)
    out = _substitute_levels(Expectation(a + x), {x: a})
    # Scope-preserving symbolic output must never be silently reinterpreted as
    # conditioning when the downstream compact representation cannot encode it.
    with pytest.raises(UnsupportedConstruct, match="held parameter"):
        from_sympy(out)


def test_density_coordinate_permutation_does_not_hold_integrated_coordinates():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    source = sp.Integral((a + 2 * b) * JOINT_DENSITY(b, a),
                         (a, -sp.oo, sp.oo), (b, -sp.oo, sp.oo))
    assert _rewrite_one(source) == Expectation(b + 2 * a)


def test_density_coordinate_chain_preserves_only_genuinely_outer_coordinate():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    p = sp.Dummy("p", real=True)
    source = sp.Integral((p + 2 * a + b) * JOINT_DENSITY(p, a),
                         (p, -sp.oo, sp.oo), (a, -sp.oo, sp.oo))
    out = _rewrite_one(source)
    held = [c for c in out.args[1:] if isinstance(c, Held)]
    assert len(held) == 1 and held[0].coordinate == b
    assert out.args[0] == a + 2 * b + held[0].alias


def test_linearity_keeps_local_held_alias_inside_its_owning_expectation():
    a = RV("A").symbol()
    h = sp.Dummy("h", real=True)
    source = Expectation(h * a, Held(h, a))
    assert _apply_linearity(source) == source


def test_linearity_keeps_explicit_event_coordinate_local():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    source = Expectation(a * b, sp.Eq(a, 7, evaluate=False))
    assert _apply_linearity(source) == source


def test_linearity_still_pulls_out_sigma_conditioning_coordinate():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    assert _apply_linearity(Expectation(a * b, a)) == a * Expectation(b, a)


@pytest.mark.parametrize("level", [sp.Integer(0), sp.Integer(7)])
def test_scalar_collapse_preserves_event_local_coordinate(level):
    a = RV("A").symbol()
    source = Expectation(a, sp.Eq(a, level, evaluate=False))
    assert recognise_expectations(source) == source


def test_scalar_collapse_preserves_event_level_used_by_nested_condition():
    a, b = (RV(n).symbol() for n in ("A", "B"))
    source = Expectation(Expectation(b, a), sp.Eq(a, 7, evaluate=False))
    assert recognise_expectations(source) == source
