"""Definition-backed partial candidates, using authorized finite primitives."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import pytest
import sympy as sp

from autoeif import RV, E, Nuisance, Prob, density_binding
from autoeif.density_binding import (
    PARTIAL_MARGINAL,
    raw_binding_scope,
    raw_context,
)
from autoeif.ir import (
    Const,
    Mul,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    raw_from_json,
    raw_to_json,
)
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.symbols import JOINT_DENSITY, get_star, reset_registry


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    yield
    reset_registry()


def _capture(context, **kwargs):
    helper = getattr(density_binding, "capture_raw_definitions", None)
    assert callable(helper), "creation-time raw definition adapter is absent"
    return helper(context, **kwargs)


def _case():
    z, a, y = (RV(name, continuous=False) for name in ("Z", "A", "Y"))
    zs, aa, ys = (rv.symbol() for rv in (z, a, y))
    marginal = Nuisance("fZ", ("marginal", (z,)))
    mean = Nuisance("m1", E(y | (sp.Eq(aa, 1), zs)))
    with raw_binding_scope():
        context = raw_context()
        context = _capture(context, nuisances=(marginal, mean))
    support = tuple(tuple(map(F, row)) for row in product((0, 1), (0, 1), (0, 2)))
    laws = tuple(
        DiscreteLaw(("Z", "A", "Y"), support, tuple(F(w, sum(weights)) for w in weights))
        for weights in ((1, 2, 3, 4, 5, 6, 7, 8), (8, 4, 1, 3, 2, 7, 5, 6),
                        (3, 7, 2, 5, 8, 1, 6, 4))
    )
    return zs, aa, ys, context, laws


def _manual_arm_mean(law):
    total = F(0)
    for z in (F(0), F(1)):
        marginal = sum(p for (zz, _, _), p in zip(law.support, law.probs) if zz == z)
        arm = sum(p for (zz, a, _), p in zip(law.support, law.probs)
                  if zz == z and a == 1)
        numerator = sum(y * p for (zz, a, y), p in zip(law.support, law.probs)
                        if zz == z and a == 1)
        total += marginal * numerator / arm
    return total


def test_partial_marginal_times_conditional_mean_uses_full_definitions():
    z, _, _, context, laws = _case()
    partial = sp.Integral(sp.Function("fZ")(z) * sp.Function("m1")(z),
                          (z, -sp.oo, sp.oo))
    node = from_sympy(partial, raw_context=context)
    payload = raw_to_json(node)
    assert candidate_hash(raw_from_json(payload)) == candidate_hash(node)
    for law in laws:
        expected = _manual_arm_mean(law)
        assert eval_ir(node, {"Z": F(1), "A": F(0), "Y": F(2)}, law) == expected
        assert eval_ir(raw_from_json(payload), {}, law) == expected
    assert candidate_hash(Mul((Const(F(-1)), node))) != candidate_hash(node)


def test_partial_rejects_missing_definition_and_wrong_call_arity():
    z, _, _, context, _ = _case()
    partial = sp.Integral(sp.Function("fZ")(z) * sp.Function("m1")(z),
                          (z, -sp.oo, sp.oo))
    with pytest.raises(UnsupportedConstruct, match="definition|binding|raw"):
        from_sympy(partial, raw_context=replace(context, definitions=()))
    with pytest.raises(UnsupportedConstruct, match="arity|argument"):
        from_sympy(sp.Function("m1")(z, z), raw_context=context)
    with pytest.raises(UnsupportedConstruct):
        from_sympy(partial)


def test_partial_held_observation_is_not_captured_by_outer_integral():
    z, _, _, context, laws = _case()
    held = sp.Integral(sp.Function("fZ")(z) * sp.Function("m1")(get_star(z)),
                       (z, -sp.oo, sp.oo))
    redrawn = sp.Integral(sp.Function("fZ")(z) * sp.Function("m1")(z),
                          (z, -sp.oo, sp.oo))
    held_node = from_sympy(held, raw_context=context)
    redraw_node = from_sympy(redrawn, raw_context=context)
    assert candidate_hash(held_node) != candidate_hash(redraw_node)
    law = laws[0]
    assert eval_ir(held_node, {"Z": F(0)}, law) != eval_ir(redraw_node, {"Z": F(0)}, law)


def test_generated_marginal_binding_is_executable_and_mutations_refuse():
    z, a, y, context, laws = _case()
    source = next(binding for _, binding in context.densities if binding.role == "joint_density")
    definition = sp.Integral(JOINT_DENSITY(z, a, y), (y, -sp.oo, sp.oo))
    alias = replace(source, name="f_Z_A", coordinates=("Z", "A"),
                    modality=("discrete", "discrete"), integrated_out=("Y",),
                    role=PARTIAL_MARGINAL, definition_srepr=sp.srepr(definition),
                    definition_str=str(definition))
    with raw_binding_scope():
        context = _capture(context, density_bindings={"f_Z_A": alias})
    atom = sp.Function("f_Z_A")(get_star(z), F(1))
    node = from_sympy(atom, raw_context=context)
    law = laws[0]
    expected = sum(p for (zz, aa, _), p in zip(law.support, law.probs)
                   if zz == 0 and aa == 1)
    assert eval_ir(node, {"Z": F(0)}, law) == expected
    assert eval_ir(raw_from_json(raw_to_json(node)), {"Z": F(0)}, law) == expected
    with pytest.raises((UnsupportedConstruct, ValueError), match="binding|coordinate|source"):
        with raw_binding_scope():
            _capture(context, density_bindings={
                "f_Z_A": replace(alias, coordinates=("A", "Z"))})
    with pytest.raises(UnsupportedConstruct, match="binding|definition|raw"):
        from_sympy(atom, raw_context=replace(context, densities=tuple(
            item for item in context.densities if item[1].name != "f_Z_A")))


def test_partial_argument_is_not_captured_by_the_definition_integral():
    _, _, y, context, laws = _case()
    original = laws[0]
    law = DiscreteLaw(original.coords, tuple((z, a, yy / 2) for z, a, yy in original.support),
                      original.probs)
    # m1's defining expression integrates Y. Here its argument is an outer
    # bound Y, whose identity must survive that inner binder of the same name.
    expr = sp.Integral(sp.Function("f_Y")(y) * sp.Function("m1")(y), (y, -sp.oo, sp.oo))
    node = from_sympy(expr, raw_context=context)
    expected = F(0)
    for value in (F(0), F(1)):
        py = sum(p for (_, _, yy), p in zip(law.support, law.probs) if yy == value)
        selected = [(yy, p) for (z, a, yy), p in zip(law.support, law.probs)
                    if z == value and a == 1]
        expected += py * sum(yy * p for yy, p in selected) / sum(p for _, p in selected)
    assert eval_ir(node, {}, law) == expected
    reset_registry()
    assert eval_ir(from_sympy(expr, raw_context=context), {}, law) == expected
    assert eval_ir(raw_from_json(raw_to_json(node)), {}, law) == expected


def test_probability_definition_preserves_event_and_free_coordinate():
    a, y, z = (RV(name, continuous=False).symbol() for name in ("A", "Y", "Z"))
    probability = Nuisance("selected", Prob(sp.Eq(y, 1), given=(sp.Eq(a, 1), z)))
    with raw_binding_scope():
        context = _capture(raw_context(), nuisances=(probability,))
    support = tuple(tuple(map(F, row)) for row in product((0, 1), repeat=3))
    weights = (1, 7, 5, 2, 6, 3, 4, 8)
    law = DiscreteLaw(("A", "Y", "Z"), support, tuple(F(w, sum(weights)) for w in weights))
    node = from_sympy(sp.Function("selected")(get_star(z)), raw_context=context)
    for zz in (F(0), F(1)):
        selected = [(pt, p) for pt, p in zip(support, law.probs) if pt[0] == 1 and pt[2] == zz]
        expected = sum(p for pt, p in selected if pt[1] == 1) / sum(p for _, p in selected)
        wrong_selected = [(pt, p) for pt, p in zip(support, law.probs) if pt[2] == zz]
        wrong = sum(p for pt, p in wrong_selected if pt[1] == 1) / sum(p for _, p in wrong_selected)
        assert expected != wrong
        assert eval_ir(node, {"Z": zz}, law) == expected
        assert eval_ir(raw_from_json(raw_to_json(node)), {"Z": zz}, law) == expected


@pytest.mark.parametrize("condition", ["inequality", "event_coordinate"])
def test_probability_definition_never_drops_unsupported_condition(condition):
    a, y = (RV(name, continuous=False).symbol() for name in ("A", "Y"))
    given = (sp.Gt(a, 0),) if condition == "inequality" else (y,)
    probability = Nuisance("selected", Prob(sp.Eq(y, 1), given=given))
    with raw_binding_scope(), pytest.raises(NotImplementedError, match="conditioning"):
        _capture(raw_context(), nuisances=(probability,))


def test_structured_expectation_capture_preserves_held_observation():
    from autoeif.symbols import Expectation

    z, _, y, context, laws = _case()
    atom = Expectation(y * get_star(z))
    with raw_binding_scope():
        context = _capture(context, expressions=(atom,))
    reset_registry()
    node = from_sympy(atom, raw_context=context)
    law = laws[0]
    mean_y = sum(p * pt[2] for pt, p in zip(law.support, law.probs))
    wrong = sum(p * pt[2] * pt[0] for pt, p in zip(law.support, law.probs))
    assert mean_y != wrong
    assert eval_ir(node, {"Z": F(1)}, law) == mean_y
    with pytest.raises(UnsupportedConstruct, match="definition|raw"):
        from_sympy(atom, raw_context=replace(context, expectation_definitions=()))


@pytest.mark.parametrize("conditioned", [False, True])
def test_probability_definition_preserves_conditioning_events(conditioned):
    """An event condition is part of the definition, not cosmetic notation."""
    a, y = (RV(name, continuous=False).symbol() for name in ("A", "Y"))
    given = (sp.Eq(a, 1),) if conditioned else ()
    probability = Nuisance("selection_prob", Prob(sp.Eq(y, 1), given=given))
    with raw_binding_scope():
        context = _capture(raw_context(), nuisances=(probability,))
    law = DiscreteLaw(
        ("A", "Y"), tuple(tuple(map(F, row)) for row in product((0, 1), repeat=2)),
        (F(1, 8), F(3, 8), F(3, 8), F(1, 8)),
    )
    selected = [(pt, p) for pt, p in zip(law.support, law.probs)
                if not conditioned or pt[0] == 1]
    expected = sum(p for pt, p in selected if pt[1] == 1) / sum(p for _, p in selected)
    assert expected == (F(1, 4) if conditioned else F(1, 2))
    node = from_sympy(sp.Function("selectionprob")(), raw_context=context)
    assert eval_ir(node, {}, law) == expected
    assert eval_ir(raw_from_json(raw_to_json(node)), {}, law) == expected
