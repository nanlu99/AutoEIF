"""B06: run the actual scalar conditional-mean target through public derive.

The compiler must preserve Max/Min's lowered integrals until differentiation,
not ask the CAS to numerically compare them. Conditional output is checked at
continuous Gaussian laws, consistent with the fixture's continuous Y. These
are algebraic/output regressions and explicit score-path checks, not a general
regularity proof or a Lean certificate.
"""
from __future__ import annotations

import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand, Nuisance
from autoeif._pipeline.compiler import lower
from autoeif.symbols import reset_registry


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    yield
    reset_registry()


def derive_b06():
    from benchmarks.literature_eif.specs.B06_max_of_two_means_exceptional import CASE
    return autoeif.derive(CASE.build().estimand)


def resolve(expr, *, r, mu0=0, mu1=1, p=sp.Rational(1, 3)):
    """Resolve only declared nuisance/density atoms; unknown atoms fail."""
    replacements = {}
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Function):
            continue
        head = type(node).__name__
        if head == "mu0":
            replacements[node] = sp.sympify(mu0)
        elif head == "mu1":
            replacements[node] = sp.sympify(mu1)
        elif head == "f_R":
            assert node.args in ((sp.S.Zero,), (sp.S.One,))
            replacements[node] = p if node.args[0] == 1 else 1 - p
        elif head in {"Heaviside", "KroneckerDelta"}:
            pass
        else:
            raise AssertionError(f"unexpected output atom: {node}")
    out = expr.xreplace(replacements)
    by_name = {s.name: s for s in out.free_symbols}
    y = sp.Symbol("y", real=True)
    points = {by_name[name]: val for name, val in
              (("Y_star", y), ("R_star", sp.Integer(r))) if name in by_name}
    out = sp.simplify(out.xreplace(points))
    assert out.free_symbols <= {y}
    return out, y


def test_original_b06_public_input_derives_residual_and_scopes_it():
    result = derive_b06()
    assert "Y_star" in str(result.raw)
    assert not result.raw.has(sp.Integral)
    conditions = {c.origin: c for c in result.conditions}
    assert conditions["max_min_rule"].kind == "open_condition"
    assert not conditions["max_min_rule"].discharged
    assert "unique" in conditions["max_min_rule"].statement
    assert conditions["extremum_domain"].kind == "open_condition"
    assert not conditions["extremum_domain"].discharged
    assert "finite and real" in conditions["extremum_domain"].statement
    assert "Integral" in conditions["extremum_domain"].target
    assert result.assumptions  # public output must not lose qualifications


@pytest.mark.parametrize("mu0,mu1,winner", [(0, 1, 1), (2, 1, 0)])
def test_actual_candidate_is_the_unique_winners_residual(mu0, mu1, winner):
    raw = derive_b06().raw
    p = sp.Rational(1, 3)
    for r in (0, 1):
        got, y = resolve(raw, r=r, mu0=mu0, mu1=mu1, p=p)
        mean = mu1 if winner else mu0
        prob = p if winner else 1 - p
        want = (y - mean) / prob if r == winner else 0
        assert sp.simplify(got - want) == 0


def normal_moment(expr, y, mean, variance=1):
    """Exact integration against the declared N(mean, variance) law."""
    z = sp.Symbol("z", real=True)
    transformed = sp.expand(expr.subs(y, mean + sp.sqrt(variance) * z))
    poly = sp.Poly(transformed, z)
    out = sp.S.Zero
    for (power,), coefficient in poly.terms():
        moment = 0 if power % 2 else (sp.factorial2(power - 1) if power else 1)
        out += coefficient * moment
    return sp.simplify(out)


def pairing(raw, score):
    p = sp.Rational(1, 3)
    return sp.simplify(sum(
        prob * normal_moment(phi * score(y, r, p), y, r)
        for r, prob in ((0, 1 - p), (1, p))
        for phi, y in [resolve(raw, r=r, p=p)]
    ))


def test_actual_candidate_continuous_law_centering_l2_and_scores():
    # R~Bernoulli(1/3); Y|R=r ~ N(r,1). Parameter=max(1,0)=1.
    raw = derive_b06().raw
    assert pairing(raw, lambda y, r, p: 1) == 0
    # QMD path Y|R=1 ~ N(1+t,1): target derivative is 1.
    assert pairing(raw, lambda y, r, p: r * (y - 1)) == 1
    # Changing the losing mean and changing propensity do not move this target.
    assert pairing(raw, lambda y, r, p: (1 - r) * y) == 0
    assert pairing(raw, lambda y, r, p: r - p) == 0
    assert pairing(raw**2, lambda y, r, p: 1) == 3


@pytest.mark.parametrize("factor", [0, -1, 2])
def test_actual_candidate_mutations_fail_same_score_check(factor):
    raw = derive_b06().raw
    assert pairing(factor * raw, lambda y, r, p: r * (y - 1)) != 1


def test_tied_non_degenerate_continuous_law_has_no_two_sided_derivative():
    # R~Bernoulli(1/3), Y|R=0~N(1,4), Y|R=1~N(1+t,1).
    # This is a positive, normalised QMD path for every t near zero. Its score
    # is R(Y-1); both conditional variances are positive. The target is exactly
    # 1+max(t,0), so unequal one-sided derivatives preclude ANY L2 gradient.
    t = sp.Symbol("t", real=True)
    value = sp.Max(1, 1 + t)
    right = sp.limit((value - 1) / t, t, 0, dir="+")
    left = sp.limit((value - 1) / t, t, 0, dir="-")
    assert (right, left) == (1, 0)
    result = derive_b06()
    assert any(c.origin == "max_min_rule" and not c.discharged
               for c in result.conditions)
    # The strict-selector expression is zero at the tie; it is NOT an EIF
    # there (its pairing cannot equal the right derivative). Its condition is
    # essential, not an instruction to interpret the zero as a valid answer.
    for r in (0, 1):
        got, _ = resolve(result.raw, r=r, mu0=1, mu1=1)
        assert got == 0
    assert right != 0


@pytest.mark.parametrize("head", [sp.Max, sp.Min])
def test_lowering_preserves_exact_operands_without_real_casts(head):
    r = RV("R", continuous=False)
    y = RV("Y", continuous=True)
    definitions = [E(y | sp.Eq(r.symbol(), arm)) for arm in (0, 1)]
    nuisances = [Nuisance(f"mu{arm}", expr) for arm, expr in enumerate(definitions)]
    lowered = lower(head(*(n() for n in nuisances)))
    assert isinstance(lowered, head)
    assert set(lowered.args) == {lower(expr) for expr in definitions}
    result = autoeif.derive(Estimand(head(*(n() for n in nuisances))))
    if head is sp.Min:
        got, obs = resolve(result.raw, r=0)
        assert sp.simplify(got - sp.Rational(3, 2) * obs) == 0


@pytest.mark.parametrize("bad", [sp.I, sp.oo, -sp.oo, sp.zoo])
def test_known_nonreal_or_nonfinite_lowered_branch_is_rejected(bad):
    bad_nuisance = Nuisance("bad", bad)
    expr = sp.Max(bad_nuisance(), sp.S.Zero)
    with pytest.raises(ValueError, match="finite and real-valued"):
        lower(expr)


def test_domain_and_unique_conditions_survive_cached_child_and_public_export():
    from benchmarks.literature_eif.specs.B06_max_of_two_means_exceptional import CASE
    target = CASE.build().estimand
    first = autoeif.derive(target)
    cached = autoeif.derive(target)
    scaled = autoeif.derive(Estimand(2 * target.expr))
    for result in (first, cached, scaled):
        assert {"extremum_domain", "max_min_rule"} <= {c.origin for c in result.conditions}
        assert all(not c.discharged for c in result.conditions)
        assert any("finite and real" in a for a in result.assumptions)
        assert any("unique" in a for a in result.assumptions)
        for rendered in (result.to_latex(), result.to_python()):
            assert "finite and real" in rendered
            assert "unique" in rendered
        assert result.is_efficient_influence_function is None
