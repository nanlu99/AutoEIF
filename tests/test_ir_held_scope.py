"""A current-observation value inside an average over it is REFUSED, never collapsed.

``from_sympy`` must not translate a starred symbol inside an ``Expectation`` body
to the same ``Obs`` as the integrated coordinate: ``E[Y·X*]`` would read as
``E[Y·X]`` and the risk set ``1{T >= T*}`` as ``1{T >= T}`` -- the constant 1 --
with no refusal, and the numerical layer and Lean would check the collapsed
object, not the derived one. Raw outputs of several corpus estimands (risk-set and
nested-regression shapes) carry that shape; none is certified.

The IR has no node for a value held at the current observation inside an
average over that coordinate, so the result is a refusal -- exactly as
the modified-measure binder already refused a redrawn coordinate written
starred. A coordinate the enclosing conditioning PINS to the current
observation (``Eq(X, X*)``, inherited through ``σ(X)`` conditioning) may still
appear starred: on that fibre the integrated value IS the current one.
"""
import pytest
import sympy as sp

from autoeif.density_binding import DensityBinding
from autoeif.ir import UnsupportedConstruct, from_sympy, serialize
from autoeif.symbols import Expectation as SymE

Y, X, T, A, L = (sp.Symbol(n, real=True) for n in ("Y", "X", "T", "A", "L"))
X_STAR, T_STAR, L_STAR = (sp.Symbol(f"{n}_star", real=True) for n in ("X", "T", "L"))


def test_a_held_value_inside_an_unconditional_average_is_refused():
    with pytest.raises(UnsupportedConstruct, match="current observation's X"):
        from_sympy(SymE(Y * X_STAR))


def test_the_unstarred_average_still_converts():
    assert serialize(from_sympy(SymE(Y * X))) == "(E (* (obs X) (obs Y)))"


def test_a_risk_set_at_the_current_time_is_refused_not_collapsed_to_one():
    with pytest.raises(UnsupportedConstruct, match="current observation's T"):
        from_sympy(SymE(Y * sp.Heaviside(T - T_STAR, 1)))


def test_a_coordinate_pinned_by_the_conditioning_may_appear_starred():
    """``E[Y·X* | X = X*]``: on the fibre the integrated X is the current one."""
    node = from_sympy(SymE(Y * X_STAR, sp.Eq(X, X_STAR)))
    assert serialize(node) == serialize(from_sympy(SymE(Y * X, sp.Eq(X, X_STAR))))


def test_an_event_at_another_level_does_not_pin():
    with pytest.raises(UnsupportedConstruct, match="current observation's X"):
        from_sympy(SymE(Y * X_STAR, sp.Eq(X, 1)))


def test_e08s_nested_shape_is_refused():
    """``E[E[Y | A, L = L*]]``: the outer average integrates L, so the inner
    conditioning's L* is not the integrated L."""
    with pytest.raises(UnsupportedConstruct, match="ENCLOSING observation"):
        from_sympy(SymE(SymE(Y, A, sp.Eq(L, L_STAR))))
    with pytest.raises(UnsupportedConstruct, match="current observation's L"):
        from_sympy(SymE(SymE(Y * L_STAR, A)))


def test_pinning_is_inherited_through_sigma_conditioning_only():
    """``E[E[Y·L* | σ(A, L)] | L = L*]`` converts: the outer pins L, and the
    inner's σ(L) conditions on that pinned coordinate."""
    from_sympy(SymE(SymE(Y * L_STAR, A, L), sp.Eq(L, L_STAR)))
    with pytest.raises(UnsupportedConstruct, match="current observation's L"):
        from_sympy(SymE(SymE(Y * L_STAR, A), sp.Eq(L, L_STAR)))


def test_a_pinned_coordinate_conditioned_starred_inside_a_pinning_body_is_sigma():
    """inside ``E[· | L = L*]`` the inner spelling ``E[Y | A, L = L*]`` IS
    ``E[Y | σ(A, L)]`` -- on the enclosing fibre the integrated L is L* -- so the two
    convert to one node (the two-stage policy value's inner regression has this
    shape). A coordinate the enclosing scope does not pin is still refused
    (``test_e08s_nested_shape_is_refused``), and so is the spelling at the top of an
    unconditional average."""
    starred = from_sympy(SymE(SymE(Y, A, sp.Eq(L, L_STAR)), sp.Eq(L, L_STAR)))
    bare = from_sympy(SymE(SymE(Y, A, L), sp.Eq(L, L_STAR)))
    assert serialize(starred) == serialize(bare)
    A_STAR = sp.Symbol("A_star", real=True)
    with pytest.raises(UnsupportedConstruct, match="ENCLOSING observation"):
        from_sympy(SymE(SymE(Y, A, sp.Eq(L, L_STAR)), sp.Eq(A, A_STAR)))


_TABLE = {
    "f_A": DensityBinding(name="f_A", coordinates=("A",), modality=("continuous",),
                          integrated_out=("Y", "L"), role="rv_marginal_of_joint",
                          base="f", perturbed=True, definition_srepr="",
                          definition_str=""),
}


def test_a_modified_measure_holding_a_coordinate_inside_an_average_is_refused():
    f_A = sp.Function("f_A")
    redraw = sp.Integral(f_A(A) * SymE(Y, A, sp.Eq(L, L_STAR)), (A, -sp.oo, sp.oo))
    # at the top level the held L* is the current observation's: admitted
    top = from_sympy(redraw, density_bindings=_TABLE)
    assert "(held L)" in serialize(top)
    # inside an average over the observation it is not: every modified measure
    # nested in an expectation body is refused, with that reason
    with pytest.raises(UnsupportedConstruct, match="sits inside an expectation body"):
        from_sympy(SymE(redraw * Y), density_bindings=_TABLE)


# ---------------------------------------------------------------------------
# Refusal shapes for the nested star pair: the inner star pair is
# read as σ(L) ONLY where the enclosing conditioning pins L to the current
# observation; every other shape below is refused, and the accepted twins hash equal.
# ---------------------------------------------------------------------------
A_STAR = sp.Symbol("A_star", real=True)
W = sp.Symbol("W", real=True)
Z = sp.Symbol("Z", real=True)


def test_the_starred_and_bare_twins_are_one_node_with_one_hash():
    from autoeif.ir import candidate_hash

    starred = from_sympy(SymE(SymE(Y, A, sp.Eq(L, L_STAR)), sp.Eq(L, L_STAR)))
    reversed_eq = from_sympy(SymE(SymE(Y, A, sp.Eq(L_STAR, L)), sp.Eq(L, L_STAR)))
    bare = from_sympy(SymE(SymE(Y, A, L), sp.Eq(L, L_STAR)))
    assert candidate_hash(starred) == candidate_hash(bare) == candidate_hash(reversed_eq)
    # dropping the coordinate is a different object, with a different hash
    dropped = from_sympy(SymE(SymE(Y, A), sp.Eq(L, L_STAR)))
    assert candidate_hash(dropped) != candidate_hash(bare)
    # two pinned coordinates and a free one
    two = from_sympy(SymE(Z * SymE(Y, W, sp.Eq(L, L_STAR), sp.Eq(A, A_STAR)),
                          sp.Eq(L, L_STAR), sp.Eq(A, A_STAR)))
    two_bare = from_sympy(SymE(Z * SymE(Y, W, L, A), sp.Eq(L, L_STAR), sp.Eq(A, A_STAR)))
    assert candidate_hash(two) == candidate_hash(two_bare)
    # pinning inherited through a middle σ(L) is the same object as the bare spelling
    inherited = from_sympy(SymE(SymE(SymE(Y, A, sp.Eq(L, L_STAR)), L), sp.Eq(L, L_STAR)))
    inherited_bare = from_sympy(SymE(SymE(SymE(Y, A, L), L), sp.Eq(L, L_STAR)))
    assert candidate_hash(inherited) == candidate_hash(inherited_bare)


@pytest.mark.parametrize("outer_level", [1, W], ids=["literal", "another_coordinate"])
def test_an_outer_event_at_another_level_does_not_pin(outer_level):
    """``E[E[Y | L = L*] | L = 1]``: the enclosing scope fixes L at another level, so
    the inner L* is an enclosing observation's value, not the integrated one."""
    with pytest.raises(UnsupportedConstruct, match="ENCLOSING observation"):
        from_sympy(SymE(SymE(Y, sp.Eq(L, L_STAR)), sp.Eq(L, outer_level)))


def test_a_middle_scope_that_rebinds_the_coordinate_breaks_the_pin():
    """A middle average conditioning on σ(A) only, or on nothing, integrates L again:
    the outer pin does not reach the inner star pair."""
    with pytest.raises(UnsupportedConstruct, match="ENCLOSING observation"):
        from_sympy(SymE(SymE(SymE(Y, sp.Eq(L, L_STAR)), A), sp.Eq(L, L_STAR)))
    with pytest.raises(UnsupportedConstruct, match="ENCLOSING observation"):
        from_sympy(SymE(SymE(SymE(Y, sp.Eq(L, L_STAR))) * Z, sp.Eq(L, L_STAR)))


def test_a_middle_scope_cannot_pin_what_its_own_enclosing_scope_does_not():
    """The middle conditions on ``A = A*`` inside a body that pins only L: refused at
    the middle, so nothing below it inherits a pin on A."""
    with pytest.raises(UnsupportedConstruct, match="ENCLOSING observation"):
        from_sympy(SymE(SymE(SymE(Y, sp.Eq(L, L_STAR), sp.Eq(A, A_STAR)),
                             sp.Eq(L, L_STAR), sp.Eq(A, A_STAR)), sp.Eq(L, L_STAR)))


_TABLE_L = {
    "f_L": DensityBinding(name="f_L", coordinates=("L",), modality=("continuous",),
                          integrated_out=("Y", "A"), role="rv_marginal_of_joint",
                          base="f", perturbed=True, definition_srepr="",
                          definition_str=""),
}


def test_a_modified_measure_redrawing_the_coordinate_is_not_a_pin():
    """Inside an integral that REDRAWS L, an inner ``L = L*`` is not the integrated L:
    refused whether the middle conditions on σ(L) or spells ``L = L*`` itself."""
    f_L = sp.Function("f_L")
    with pytest.raises(UnsupportedConstruct, match="ENCLOSING observation"):
        from_sympy(sp.Integral(f_L(L) * SymE(SymE(Y, sp.Eq(L, L_STAR)) * Z, L),
                               (L, -sp.oo, sp.oo)), density_bindings=_TABLE_L)
    with pytest.raises(UnsupportedConstruct, match="redrawn"):
        from_sympy(sp.Integral(f_L(L) * SymE(SymE(Y, sp.Eq(L, L_STAR)) * Z,
                                             sp.Eq(L, L_STAR)), (L, -sp.oo, sp.oo)),
                   density_bindings=_TABLE_L)


def test_a_starred_bare_conditioning_symbol_inside_a_body_is_refused():
    """``E[Y | A, L*]`` inside a body: a bare starred conditioner is not a star pair,
    so the exception does not apply, even where the enclosing scope pins L."""
    with pytest.raises(UnsupportedConstruct, match="conditioning symbol 'L_star'"):
        from_sympy(SymE(SymE(Y, A, L_STAR), sp.Eq(L, L_STAR)))
