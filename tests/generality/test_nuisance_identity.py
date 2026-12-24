"""Exact local nuisance identity: source, definitions, heads and retained output."""
from types import SimpleNamespace

import pytest
import sympy as sp

from autoeif import RV, E, Fixed, Nuisance, Prob, pipeline, provenance
from autoeif._pipeline.refolder import restore_declared_nuisance_heads as restore
from autoeif.ir import UnsupportedConstruct, from_sympy
from autoeif.symbols import get_star, reset_registry, same_head


def local(name="pi3_2", level=sp.Rational(3, 2)):
    treatment, covariate = RV("Action"), RV("Cell")
    return Nuisance(name, Prob(sp.Eq(treatment.symbol(), level), given=(covariate.symbol(),))), get_star(covariate.symbol())


def test_exact_local_identity_definition_and_current_law_are_preserved():
    nuisance, coordinate = local()
    expression = sp.Function("pi32")(coordinate)
    definition = nuisance.expr
    recovered = restore(expression, [nuisance], [nuisance.name])
    assert recovered == nuisance(coordinate)
    assert recovered.func is nuisance._atom_func
    assert nuisance.expr is definition
    assert sp.Eq(RV("Action").symbol(), sp.Rational(3, 2)) == definition.event
    assert provenance.provenance_of(recovered) == provenance.provenance_of(nuisance(coordinate))
    assert provenance.provenance_of(recovered).varies_with_P
    assert from_sympy(recovered, nuisance_names=[nuisance.name]) is not None


def test_both_fractional_and_integer_registered_heads_refuse_even_if_alias_admitted():
    fractional, coordinate = local()
    integer, _ = local("pi32", sp.Integer(32))
    expression = sp.Function("pi32")(coordinate)
    with pytest.raises(ValueError, match="ambiguous"):
        restore(expression, [fractional, integer], ["pi3_2", "pi32"])


@pytest.mark.parametrize("protected", [("pi32",), ("unused", "pi32")])
def test_other_declared_fixed_or_density_identity_is_not_rebound(protected):
    nuisance, coordinate = local()
    with pytest.raises(ValueError, match="collides"):
        restore(sp.Function("pi32")(coordinate), [nuisance], ["pi3_2"],
                protected_names=protected)


def test_other_admitted_identity_is_not_rebound_without_its_local_object():
    nuisance, coordinate = local()
    with pytest.raises(ValueError, match="collides"):
        restore(sp.Function("pi32")(coordinate), [nuisance], ["pi3_2", "pi32"])


def test_wrong_arity_refuses():
    nuisance, coordinate = local()
    with pytest.raises(ValueError, match="arity"):
        restore(sp.Function("pi32")(coordinate, coordinate), [nuisance], ["pi3_2"])


def test_unrelated_or_stale_global_registry_cannot_authorize_a_name():
    nuisance, coordinate = local()
    stale, _ = local("other_5_3", sp.Rational(5, 3))
    unknown = sp.Function("other53")(coordinate)
    assert restore(unknown, [nuisance], ["pi3_2"]) is unknown
    with pytest.raises(UnsupportedConstruct, match="not a declared nuisance"):
        from_sympy(unknown, nuisance_names=["pi3_2"])
    # A stale declaration which is not in the actual local closure has no say.
    assert restore(sp.Function("pi32")(coordinate), [nuisance], ["pi3_2"]) == nuisance(coordinate)
    assert stale.name == "other_5_3"


def test_same_name_stale_conflicting_local_definitions_refuse():
    first, coordinate = local()
    reset_registry()
    second, _ = local(level=sp.Rational(7, 4))
    with pytest.raises(ValueError, match="conflicting local"):
        restore(sp.Function("pi32")(coordinate), [first, second], ["pi3_2"])


def test_unknown_head_is_not_admitted_and_integer_spelling_is_unchanged():
    nuisance, coordinate = local("pi32", sp.Integer(32))
    original = nuisance(coordinate)
    assert restore(original, [nuisance], ["pi32"]) is original
    unknown = sp.Function("unregistered")(coordinate)
    assert restore(unknown, [nuisance], ["pi32"]) is unknown
    with pytest.raises(UnsupportedConstruct):
        from_sympy(unknown, nuisance_names=["pi32"])


def test_fixed_dependency_and_unrelated_definition_are_unchanged():
    nuisance, coordinate = local()
    reference = Fixed("reference_density")
    fixed_call = reference(coordinate)
    original = sp.Function("pi32")(coordinate) + fixed_call
    actual = restore(original, [nuisance], ["pi3_2"], protected_names=["reference_density"])
    assert actual == nuisance(coordinate) + fixed_call
    assert actual.has(fixed_call)
    assert provenance.provenance_of(actual).varies_with_P
    assert provenance.provenance_of(actual).fixed_names == ("reference_density",)
    assert not provenance.provenance_of(fixed_call).varies_with_P
    assert provenance.provenance_of(fixed_call).fixed_names == ("reference_density",)
    assert provenance.provenance_of(fixed_call) == provenance.provenance_of(reference(coordinate))


def test_parameterized_nuisance_preserves_exact_existing_head():
    outcome, coordinate = RV("Reward"), RV("Cell")
    parameter = sp.Symbol("theta")
    nuisance = Nuisance("risk_3_2", E(outcome | coordinate.symbol()), params=(parameter,))
    original = nuisance(parameter)
    assert restore(original, [nuisance], [nuisance.name]) is original


@pytest.mark.parametrize("source_kind", ["unknown", "fixed", "unrelated"])
def test_actual_lowered_source_heads_protect_origin_before_typed_creation(monkeypatch, source_kind):
    from types import SimpleNamespace

    from autoeif import pipeline

    nuisance, coordinate = local()
    source = (Fixed("pi32")(coordinate) if source_kind == "fixed" else
              sp.Function("pi32" if source_kind == "unknown" else "unrelated")(coordinate))
    raw = sp.Function("pi32")(coordinate)
    result = SimpleNamespace(raw=raw, lowered=source, nuisances=[nuisance],
        density_bindings={}, compiled_derivative=None, derivative=sp.Integer(1),
        tangent_projection=None, estimand=None)
    monkeypatch.setattr(pipeline, "_build_and_derive_impl",
                        lambda spec, **kwargs: (raw, ("pi3_2",), (), result))
    if source_kind == "unrelated":
        actual, _, _, actual_result = pipeline._build_and_derive(None)
        assert actual == nuisance(coordinate)
        assert actual_result.lowered is source
        assert actual_result.compiled_derivative == nuisance(coordinate)
    else:
        with pytest.raises(ValueError, match="collides"):
            pipeline._build_and_derive(None)
@pytest.mark.parametrize("stale_kind", ["nuisance", "fixed"])
def test_stale_alias_registry_entry_absent_from_actual_source_is_not_authority(stale_kind):
    action, cell = RV("Action"), RV("Cell")
    actual = Nuisance("pi3_2", Prob(sp.Eq(action.symbol(), sp.Rational(3, 2)), given=(cell.symbol(),)))
    if stale_kind == "nuisance":
        stale = Nuisance("pi32", Prob(sp.Eq(action.symbol(), 32), given=(cell.symbol(),)))
    else:
        stale = Fixed("pi32")
    argument = get_star(cell.symbol())
    restored = restore(sp.Function("pi32")(argument), [actual], [actual.name])
    assert restored == actual(argument) and restored.func is actual._atom_func
    assert provenance.provenance_of(restored).varies_with_P
    assert provenance.provenance_of(restored).fixed_names == ()
    assert actual.expr.event.rhs == sp.Rational(3, 2)
    assert stale.name == "pi32"


def test_actual_definition_and_two_coordinate_call_order_are_retained():
    reward, cell, stratum = RV("Reward"), RV("Cell"), RV("Stratum")
    declared = Nuisance("mean_5_3", E(reward | (cell.symbol(), stratum.symbol())))
    args = (get_star(stratum.symbol()), get_star(cell.symbol()))
    original_definition = declared.expr
    actual = restore(sp.Function("mean53")(*args), [declared], [declared.name])
    assert actual == declared(*args) and actual.args == args
    assert declared.expr is original_definition


def test_same_lossy_head_from_unadmitted_local_origin_does_not_gain_admission():
    action, cell = RV("Action"), RV("Cell")
    local = Nuisance("pi3_2", Prob(sp.Eq(action.symbol(), sp.Rational(3, 2)), given=(cell.symbol(),)))
    unknown = sp.Function("pi32")(get_star(cell.symbol()))
    assert restore(unknown, [local], []) is unknown
def local_nuisance(name="m_23"):
    reset_registry()
    y, z = RV("Y"), RV("Z")
    return Nuisance(name, E(y | z.symbol())), get_star(z.symbol())


def test_actual_cosmetic_head_is_restored_even_across_cache_eviction():
    from sympy.core.cache import clear_cache
    n, x = local_nuisance()
    before = sp.Function("m23")
    clear_cache()
    after = sp.Function("m23")
    assert same_head(before, after)
    assert restore(before(x), [n], [n.name]) == n(x)


def test_same_printed_name_with_different_assumptions_is_not_rebound():
    n, x = local_nuisance()
    genuine = sp.Function("m23")
    distinct = sp.Function("m23", real=True)
    assert not same_head(genuine, distinct)
    expr = genuine(x) + distinct(x)
    # The genuine cosmetic call is restored; the unrelated function stays itself.
    assert restore(expr, [n], [n.name]) == n(x) + distinct(x)


def test_builtin_function_is_not_a_cosmetic_undefined_function():
    n, x = local_nuisance("c_os")
    undefined = sp.Function("cos")
    assert not same_head(undefined, sp.cos)
    expr = undefined(x) + sp.cos(x)
    assert restore(expr, [n], [n.name]) == n(x) + sp.cos(x)


def test_derivative_created_builtin_is_not_rebound_at_creation_boundary(monkeypatch):
    n, x = local_nuisance("c_os")
    original = sp.sin(x)
    derivative = sp.diff(original, x)
    assert derivative == sp.cos(x)
    result = SimpleNamespace(raw=derivative, lowered=original, nuisances=[n], density_bindings={},
        compiled_derivative=derivative, derivative=sp.Integer(1), tangent_projection=None, estimand=None)
    monkeypatch.setattr(pipeline, "_build_and_derive_impl", lambda *args, **kw:
        (derivative, (n.name,), (), result))
    actual, _, _, record = pipeline._build_and_derive(None)
    assert actual == sp.cos(x) and record.raw == sp.cos(x)
    assert record.compiled_derivative == sp.cos(x)
    assert record.lowered == original
def test_raw_and_derivative_are_restored_independently(monkeypatch):
    reset_registry()
    a, z = RV("A"), RV("Z")
    first = Nuisance("pi3_2", Prob(sp.Eq(a.symbol(), sp.Rational(3, 2)), given=(z.symbol(),)))
    second = Nuisance("pi5_3", Prob(sp.Eq(a.symbol(), sp.Rational(5, 3)), given=(z.symbol(),)))
    x = get_star(z.symbol())
    raw, derivative = sp.Function("pi32")(x), 7 * sp.Function("pi53")(x)
    result = SimpleNamespace(raw=raw, lowered=sp.Integer(0), nuisances=[first, second],
        density_bindings={}, compiled_derivative=derivative, derivative=sp.Integer(1),
        tangent_projection=None, estimand=None)
    monkeypatch.setattr(pipeline, "_build_and_derive_impl", lambda *a, **kw:
        (raw, (first.name, second.name), (), result))
    actual, _, _, record = pipeline._build_and_derive(None)
    assert actual == first(x) and record.raw == first(x)
    assert record.compiled_derivative == 7 * second(x)
    assert record.compiled_derivative != actual


def test_active_alias_with_two_distinct_origins_and_arity_refuses():
    reset_registry()
    y, z = RV("Y"), RV("Z")
    a = Nuisance("m_12", E(y | z.symbol()))
    b = Nuisance("m1_2", E(y | z.symbol()))
    x = get_star(z.symbol())
    with pytest.raises(ValueError, match="ambiguous"):
        restore(sp.Function("m12")(x), [a, b], [a.name, b.name])
    with pytest.raises(ValueError, match="arity"):
        restore(sp.Function("m12")(x, x), [a], [a.name])


def test_parameter_head_and_unknown_global_are_not_restored():
    reset_registry()
    y, z = RV("Y"), RV("Z")
    t = sp.Symbol("t")
    p = Nuisance("family_2_3", E(y | z.symbol()), params=(t,))
    x = get_star(z.symbol())
    exact = p(x)
    assert restore(exact, [p], [p.name]) is exact
    unknown = sp.Function("family23")(x)
    assert restore(unknown, [p], [p.name]) is unknown
    q = Nuisance("mean_2_3", E(y | z.symbol()))
    assert restore(sp.Function("mean23")(x), [], [q.name]) == sp.Function("mean23")(x)


def test_colliding_density_is_protected_at_actual_boundary(monkeypatch):
    reset_registry()
    y, z = RV("Y"), RV("Z")
    n = Nuisance("m_2_3", E(y | z.symbol()))
    raw = sp.Function("m23")(get_star(z.symbol()))
    result = SimpleNamespace(raw=raw, lowered=sp.Integer(0), nuisances=[n],
        density_bindings={"m23": object()}, compiled_derivative=raw,
        derivative=sp.Integer(1), tangent_projection=None, estimand=None)
    monkeypatch.setattr(pipeline, "_build_and_derive_impl", lambda *a, **kw: (raw, [n.name], (), result))
    with pytest.raises(ValueError, match="collid"):
        pipeline._build_and_derive(None)
