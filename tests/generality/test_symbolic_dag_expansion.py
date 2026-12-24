"""Exact default expansion, including scopes and noncommuting factors."""
import pytest
import sympy as sp

from autoeif.expand_dag import expand_default_dag
from autoeif.symbols import Expectation, Held

x, y, z = sp.symbols('x y z')
a, b = sp.symbols('a b', commutative=False)
f = sp.Function('f')


@pytest.mark.parametrize('expr', [
    (x+y)**5*(x-y)**3, (x+y)**3/(x-y)**2,
    sp.log(x*(y+z)), sp.exp(x+y)*(x+y),
    (x*y)**z, (x+y)**sp.Rational(1, 2),
    (a+b)**4*(a-b), a*b-b*a,
    f((x+y)**4) + f((x+y)**4)/(x-y),
    sp.Integral((x+y)**3, (x, 0, y)),
    sp.Sum((x+y)**3, (x, 0, 3)),
    sp.Piecewise(((x+y)**3, x>0), ((x-y)**2, True)),
    Expectation((x+y)**2, sp.Eq(z, 1)),
    Expectation((x+y)**2, Held(z)),
    sp.sin((x+y)**2)*(x-y), sp.S.Zero,
])
def test_exact_default_normal_form(expr):
    assert sp.srepr(expand_default_dag(expr)) == sp.srepr(sp.expand(expr))


def test_shared_visits_are_reused():
    class Counted(sp.Function):
        calls = 0
        def _eval_expand_basic(self, **hints):
            type(self).calls += 1
            return self
    shared = Counted(x)
    expr = sp.Add(*(sp.Function('g'+str(i))(shared) for i in range(12)), evaluate=False)
    sp.core.cache.clear_cache()
    Counted.calls = 0
    expected = sp.expand(expr)
    ordinary = Counted.calls
    sp.core.cache.clear_cache()
    Counted.calls = 0
    assert expand_default_dag(expr) == expected
    assert Counted.calls == 1
    assert ordinary == 12


def test_baseexception_propagates():
    class Stop(BaseException):
        pass
    class Stops(sp.Function):
        def _eval_expand_basic(self, **hints):
            raise Stop()
    with pytest.raises(Stop):
        expand_default_dag(Stops(x))


@pytest.mark.parametrize('left,right', [
    ((x+y)**4, x**4+4*x**3*y+6*x*x*y*y+4*x*y**3+y**4),
    ((a+b)**2, a*a+a*b+b*a+b*b),
    ((x+1)/(x+1), sp.Integer(2)),
    (f((x+y)**2), f(x*x+2*x*y+y*y)),
])
def test_complete_comparator_result_matches_ordinary_expand(left, right, monkeypatch):
    from benchmarks.literature_eif.harness import compare
    actual = compare.compare_symbolic(left, right).to_dict()
    monkeypatch.setattr(compare, 'expand_default_dag', sp.expand)
    assert actual == compare.compare_symbolic(left, right).to_dict()


@pytest.mark.parametrize('expr', [
    (x*x-1)/(x-1), (x*x-1)*a/(x-1)-(x+1)*a,
    (x+1)*(a+b) - (x*x-1)*a/(x-1) - (x+1)*b,
    ((x+1)*(a+b) - (x*x-1)*a/(x-1) - (x+1)*b)/(x+2),
    (sp.sqrt(3)+sp.sqrt(15)*a)/(sp.sqrt(2)+sp.sqrt(10)*a),
    (a+b)*(a-b), a*b-b*a,
    Expectation((x+y)**2, sp.Eq(z, 1))/(x+y),
    sp.Piecewise(((x*x-1)/(x-1), x>0), (a*b-b*a, True)),
    sp.Integer(2), sp.S.Zero,
])
def test_exact_cancellation_normal_form(expr):
    from autoeif.expand_dag import cancel_default_dag
    assert sp.srepr(cancel_default_dag(expr)) == sp.srepr(sp.cancel(expr))


def test_one_call_owned_memo_can_share_numerators_and_denominators():
    shared = (x+y)**5
    memo = {}
    for expr in (f(shared)/(shared+1), (shared+z)**2, (a+b)*shared):
        assert sp.srepr(expand_default_dag(expr, memo=memo)) == sp.srepr(sp.expand(expr))
