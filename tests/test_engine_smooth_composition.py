"""Bounded smooth point-mass chain rules; downstream real powers remain unsupported."""

from fractions import Fraction

import pytest
import sympy as sp

from autoeif import RV, provenance
from autoeif._pipeline.engine import UnsupportedNode, gateaux_diff, obligation_scope
from autoeif.ir import UnsupportedConstruct, from_sympy
from autoeif.symbols import MARGINAL_DENSITY, perturbed_atoms
from autoeif.target import Node, TargetError


@pytest.fixture
def moving(monkeypatch):
    """Two isolated primitive scalar perturbations with independent directions."""
    x = sp.Symbol("x", real=True)
    positive = sp.Function("G1ASmoothPositive", positive=True)
    ordinary = sp.Function("G1ASmoothExponent", real=True)
    du, dv = sp.symbols("du dv", real=True, nonzero=True)
    monkeypatch.setitem(perturbed_atoms(), positive, lambda *args: du)
    monkeypatch.setitem(perturbed_atoms(), ordinary, lambda *args: dv)
    gateaux_diff.cache_clear()
    yield positive(x), ordinary(x), du, dv
    gateaux_diff.cache_clear()


def test_dependent_exponent_has_both_nonzero_chain_terms(moving):
    base, exponent, du, dv = moving
    expr = base ** exponent
    got = gateaux_diff(expr)
    base_term = exponent * base ** (exponent - 1) * du
    exponent_term = expr * sp.log(base) * dv

    assert base.is_positive is True
    assert sp.simplify(got - base_term - exponent_term) == 0
    assert sp.simplify(got - base_term) != 0  # mutant omits exponent motion
    assert sp.simplify(got - exponent_term) != 0  # mutant omits base motion
    assert got.has(sp.log(base))
    # An exact nondegenerate substitution makes both omitted-term controls
    # concrete without claiming an independent numerical target evaluator.
    point = {base: sp.Integer(2), exponent: sp.Integer(3),
             du: sp.Integer(5), dv: sp.Integer(7)}
    assert sp.simplify((got - base_term).subs(point) - 56 * sp.log(2)) == 0
    assert sp.simplify((got - exponent_term).subs(point) - 60) == 0


def test_nested_smooth_function_and_repeated_argument_slots(moving, monkeypatch):
    base, exponent, du, dv = moving
    # atan2 has known ordinary partials but is not a structural head;
    # this local Fixed declaration permits a slot-isolation control.
    from autoeif.provenance import FixedMeta, fixed_atoms

    monkeypatch.setitem(fixed_atoms(), sp.atan2,
                        FixedMeta("atan2", 2, "fixed smooth function"))
    repeated = sp.atan2(base, base, evaluate=False)
    nested = sp.log(base + sp.exp(exponent))
    expected_nested = (du + sp.exp(exponent) * dv) / (base + sp.exp(exponent))

    assert sp.simplify(gateaux_diff(repeated)) == 0
    assert sp.simplify(gateaux_diff(nested) - expected_nested) == 0


def test_only_moving_function_slots_require_known_partials(moving, monkeypatch):
    from sympy.core.function import ArgumentIndexError

    from autoeif.provenance import FixedMeta, fixed_atoms

    class FirstSlotOnly(sp.Function):
        nargs = 2

        def fdiff(self, argindex=1):
            if argindex == 1:
                return 2 * self.args[0]
            raise ArgumentIndexError(self, argindex)

    monkeypatch.setitem(fixed_atoms(), FirstSlotOnly,
                        FixedMeta("FirstSlotOnly", 2, "fixed partial contract"))
    base, _, du, _ = moving
    assert gateaux_diff(FirstSlotOnly(base, sp.Integer(3))) == 2 * base * du
    with pytest.raises(UnsupportedNode, match="unresolved.*partial"):
        gateaux_diff(FirstSlotOnly(sp.Integer(3), base))


def test_lowered_integral_arguments_are_not_sympy_diff_targets(monkeypatch):
    import autoeif._pipeline.engine as engine

    y = RV("Y", continuous=True)
    yy = y.symbol()
    density = MARGINAL_DENSITY[yy](yy)
    moment = sp.Integral(yy * density, (yy, -sp.oo, sp.oo))
    second = sp.Integral(yy ** 2 * density, (yy, -sp.oo, sp.oo))
    # SymPy cannot infer that an arbitrary Integral is real, so exp(moment)
    # is not accepted as a positive base for a moving exponent. A fixed base
    # makes the power's domain explicit while exp tests the integral argument.
    expr = sp.exp(moment) + sp.Integer(2) ** second
    original_diff = sp.diff

    def guarded_diff(expression, *args, **kwargs):
        assert not isinstance(expression, sp.Integral)
        assert not any(isinstance(arg, sp.Integral) for arg in args)
        return original_diff(expression, *args, **kwargs)

    monkeypatch.setattr(engine.sp, "diff", guarded_diff)
    engine.gateaux_diff.cache_clear()
    got = engine.gateaux_diff(expr)
    dm = engine.gateaux_diff(moment)
    ds = engine.gateaux_diff(second)
    expected = sp.exp(moment) * dm + sp.Integer(2) ** second * sp.log(2) * ds

    assert sp.simplify(got - expected) == 0


def test_dirac_and_step_configuration_slots_remain_fixed(moving):
    _, argument, _, derivative = moving
    delta = sp.DiracDelta(argument)
    step = sp.Heaviside(argument, 0)

    assert gateaux_diff(delta) == sp.DiracDelta(argument, 1) * derivative
    assert gateaux_diff(step) == sp.DiracDelta(argument) * derivative


@pytest.mark.parametrize("base", [sp.Integer(0), sp.Integer(-2)])
def test_nonpositive_base_refuses_even_when_exponent_moves(moving, base):
    _, exponent, _, _ = moving
    with pytest.raises(UnsupportedNode, match="positive base"):
        gateaux_diff(sp.Pow(base, exponent, evaluate=False))


def test_unknown_sign_base_refuses(moving):
    _, exponent, _, _ = moving
    unknown = sp.Symbol("base_with_unknown_sign", real=True)
    with pytest.raises(UnsupportedNode, match="positive base"):
        gateaux_diff(unknown ** exponent)


def test_undeclared_head_and_unresolved_ordinary_partial_refuse(moving):
    base, _, _, _ = moving
    unknown = sp.Function("G1AUndeclaredHead")
    with provenance.mode(provenance.FORMAL):
        with pytest.raises(provenance.UndeclaredProvenance):
            gateaux_diff(unknown(base))

    fixed = provenance.register_fixed_atom("G1AOpaqueFixedHead", 1)
    with pytest.raises(UnsupportedNode, match="unresolved.*partial"):
        gateaux_diff(fixed(base))


def test_memoized_child_obligations_survive_smooth_composition(moving):
    base, exponent, _, _ = moving
    expr = sp.Pow(sp.exp(sp.Max(base, exponent)), exponent, evaluate=False)
    wrapped = sp.Mul(sp.Integer(2), expr, evaluate=False)
    # This must be the same cached Pow subexpression, not a SymPy rewrite to
    # exp(exponent * Max(...)) that never visits the power's own obligation.
    assert isinstance(expr, sp.Pow)
    assert any(child is expr for child in wrapped.args)
    with obligation_scope() as first:
        gateaux_diff(expr)
    with obligation_scope() as second:
        gateaux_diff(wrapped)
    assert first and second == first
    assert any(item.origin == "max_min_rule" for item in first)
    assert any(item.origin == "smooth_power_domain"
               and item.target_expression == expr.base for item in first)


def test_real_power_and_log_stay_outside_typed_target_and_ir():
    with pytest.raises(TargetError, match="power"):
        Node("pow", args=(Node("const", value=Fraction(2)),), power=Fraction(1, 2))
    with pytest.raises(UnsupportedConstruct, match="only integer exponents"):
        from_sympy(sp.sqrt(sp.Symbol("x")))
    with pytest.raises(UnsupportedConstruct, match="no IR form"):
        from_sympy(sp.log(sp.Symbol("x")))
