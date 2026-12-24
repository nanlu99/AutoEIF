import sympy as sp

from autoeif import RV, Conditioning, E, Estimand, Nuisance, Prob


def test_rv_has_symbol_and_star():
    Y = RV("Y", continuous=True)
    assert Y.symbol().name == "Y"
    assert Y.star().name == "Y_star"


def test_conditioning_via_or():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    cond = Y | (sp.Eq(R.symbol(), 1), Z.symbol())
    assert isinstance(cond, Conditioning)
    assert cond.target is Y
    assert len(cond.conditions) == 2


def test_E_with_conditioning_sugar():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    cond = Y | (sp.Eq(R.symbol(), 1), Z.symbol())
    e = E(cond)
    assert e.target is Y
    assert len(e.given) == 2


def test_E_with_explicit_given_and_over():
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    inner = E(Y.symbol(), given=(Z.symbol(),))
    outer = E(inner, over=(Z,))
    assert outer.over == (Z,)
    assert outer.target is inner


def test_prob_over_conditioning():
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    p = Prob(sp.Eq(R.symbol(), 1), given=(Z.symbol(),))
    assert isinstance(p, Prob)
    assert p.event == sp.Eq(R.symbol(), 1)
    assert p.given == (Z.symbol(),)


def test_nuisance_holds_name_and_expr():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    mu = Nuisance(name=r"\mu_1(Z)", expr=E(Y | (sp.Eq(R.symbol(), 1), Z.symbol())))
    assert mu.name == r"\mu_1(Z)"


def test_estimand_wraps_expression():
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    psi = Estimand(E(E(Y.symbol(), given=(Z.symbol(),)), over=(Z,)))
    assert psi.expr is not None
