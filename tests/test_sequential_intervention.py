"""The sequential-intervention class: its constructor, members, and near-misses.

Triggering criterion
--------------------
Stages ``t = 1..T`` of covariates ``L_t`` and actions ``A_t``, a terminal
outcome ``Y``, and intervention maps ``d_t(a_t, h_t)`` that may look only at
the natural value and the history observed before ``A_t``. The target is the
mean outcome under the sequential regression ``m_t(a_t, h_t) = E[m_{t+1}(
d_{t+1}(A_{t+1}, H_{t+1}), H_{t+1}) | A_t = a_t, H_t = h_t]``, ``m_{T+1} = Y``.

Recognition is structural: the constructor checks the ordering of every
intervention against the coordinates observed at its stage and refuses a map
that looks into the future, and refuses the Markov flag with a pointer to the
class that flag names. Nothing here is specific to ``T = 2``.

The numerical members -- ``T = 2`` against the transcribed reference and an
unseen ``T = 3`` checked reference-free by the von Mises identity -- are not
exercised here because the two-stage derivation takes minutes.
"""
from __future__ import annotations

import pytest
import sympy as sp

from autoeif import RV
from autoeif._pipeline.compiler import lower
from autoeif.sequential import (
    SequentialOrderError,
    Stage,
    sequential_intervention_model,
)
from autoeif.symbols import reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _design(T: int, *, names=("L", "A", "Y")):
    Lname, Aname, Yname = names
    stages = []
    for t in range(1, T + 1):
        L = RV(f"{Lname}{t}", continuous=False)
        A = RV(f"{Aname}{t}", continuous=False)
        stages.append(Stage(covariates=(L,), action=A,
                            intervention=lambda a, h, t=t, Lname=Lname: h[f"{Lname}{t}"] + (1 - h[f"{Lname}{t}"]) * a))
    Y = RV(Yname, continuous=True)
    return sequential_intervention_model(stages=stages, outcome=Y)


# ---------------------------------------------------------------------------
# the constructor states the recursion, for any T
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("T", [1, 2, 3])
def test_the_constructor_builds_one_regression_and_one_mechanism_per_stage(T):
    m = _design(T)
    assert m.horizon == T
    assert set(m.regressions) == {f"m_{t}" for t in range(1, T + 1)}
    assert set(m.mechanisms) == {f"g_{t}" for t in range(1, T + 1)}
    for t in range(1, T + 1):
        assert len(m.regressions[f"m_{t}"].params) == 1


def test_each_regression_conditions_on_the_full_history():
    m = _design(3)
    for t in range(1, 4):
        given = m.regressions[f"m_{t}"].expr.given
        names = {str(c.lhs) if isinstance(c, sp.Eq) else str(c) for c in given}
        expected = {f"L{s}" for s in range(1, t + 1)} | {f"A{s}" for s in range(1, t)} | {f"A{t}"}
        assert names == expected, (t, names)


def test_the_next_stage_regression_is_called_inside_at_the_intervened_action():
    """``m_t`` averages ``sum_a m_{t+1}(a) 1{d_{t+1} = a}`` over the next stage."""
    m = _design(2)
    body = m.regressions["m_1"].expr.target
    calls = [n for n in sp.preorder_traversal(body)
             if isinstance(n, sp.Function) and n.func.__name__ == "m_2"]
    assert {c.args[0] for c in calls} == {sp.Integer(0), sp.Integer(1)}
    L2, A2 = sp.Symbol("L2", real=True), sp.Symbol("A2", real=True)
    assert body.free_symbols >= {L2, A2}, "the natural value of the next action is averaged"


def test_the_terminal_regression_is_the_outcome():
    m = _design(2)
    assert m.regressions["m_2"].expr.target == sp.Symbol("Y", real=True)


def test_the_target_averages_the_first_regression_at_the_intervened_action():
    m = _design(2)
    target = m.estimand.expr.target
    calls = {n.args[0] for n in sp.preorder_traversal(target)
             if isinstance(n, sp.Function) and n.func.__name__ == "m_1"}
    assert calls == {sp.Integer(0), sp.Integer(1)}


def test_the_recursion_lowers_to_a_closed_integral_with_no_free_parameter():
    """The whole recursion becomes one expression over densities."""
    m = _design(2)
    lowered = lower(m.estimand.expr)
    rv_names = {"L1", "A1", "L2", "A2", "Y"}
    free = {s.name for s in lowered.free_symbols}
    assert not (free - rv_names), f"unexpected free symbols {free - rv_names}"
    assert lowered.atoms(sp.Integral)


# ---------------------------------------------------------------------------
# tier 1: renaming and reordering change nothing structural
# ---------------------------------------------------------------------------
def test_renamed_coordinates_give_the_same_influence_function():
    """Tier 1. The lowered ASTs are Fubini-equivalent but nest their integrals
    in name order, so the comparison is of VALUES, at every support point of a
    finite law, after deriving both.
    """
    from fractions import Fraction

    import autoeif
    from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator

    def _law(names):
        coords = (f"{names[0]}1", f"{names[1]}1", names[2])
        masses = {(0, 0, 0): 3, (0, 0, 1): 5, (0, 1, 0): 2, (0, 1, 1): 6,
                  (1, 0, 0): 4, (1, 0, 1): 1, (1, 1, 0): 5, (1, 1, 1): 3}
        tot = sum(masses.values())
        table = {k: Fraction(v, tot) for k, v in masses.items()}

        class _L:
            def __init__(self):
                self.coords = coords

            def support(self):
                return [({n: Fraction(k[i]) for i, n in enumerate(coords)}, m)
                        for k, m in table.items()]

            def values(self, name):
                return [Fraction(0), Fraction(1)]

            def prob(self, pred):
                return sum((m for k, m in table.items()
                            if pred({n: Fraction(k[i]) for i, n in enumerate(coords)})),
                           Fraction(0))

            def marginal_prob(self, values):
                return sum((m for k, m in table.items()
                            if all(Fraction(k[coords.index(n)]) == v for n, v in values.items())),
                           Fraction(0))

        return _L(), table

    def _functions(law, table):
        # the named stage objects, by coordinate POSITION so renaming is moot:
        # m_1(a, l) = E[Y | A1 = a, L1 = l], g_1(a, l) = P(A1 = a | L1 = l)
        L, A = law.coords[0], law.coords[1]

        def m1(args, scope):
            a, lv = int(args[0]), (int(args[1]) if len(args) > 1 else int(scope[L]))
            num = sum((Fraction(k[2]) * m for k, m in table.items() if k[0] == lv and k[1] == a),
                      Fraction(0))
            return num / law.marginal_prob({L: Fraction(lv), A: Fraction(a)})

        def g1(args, scope):
            a, lv = int(args[0]), (int(args[1]) if len(args) > 1 else int(scope[L]))
            return law.marginal_prob({L: Fraction(lv), A: Fraction(a)}) / law.marginal_prob({L: Fraction(lv)})

        return {"m_1": m1, "g_1": g1}

    first = autoeif.derive(_design(1).estimand).raw
    law_a, table = _law(("L", "A", "Y"))
    fa = _functions(law_a, table)
    got_a = [FiniteEvaluator(law_a, {n: Fraction(k[i]) for i, n in enumerate(law_a.coords)},
                             functions=fa).value(first) for k in table]
    reset_registry()
    second = autoeif.derive(_design(1, names=("W", "D", "Out")).estimand).raw
    law_b, _ = _law(("W", "D", "Out"))
    fb = _functions(law_b, table)
    got_b = [FiniteEvaluator(law_b, {n: Fraction(k[i]) for i, n in enumerate(law_b.coords)},
                             functions=fb).value(second) for k in table]
    assert got_a == got_b
    assert any(v != 0 for v in got_a)


def test_a_static_regime_is_a_member_whose_indicator_ignores_the_natural_value():
    L1 = RV("L1", continuous=False)
    A1 = RV("A1", continuous=False)
    Y = RV("Y", continuous=True)
    m = sequential_intervention_model(
        stages=[Stage(covariates=(L1,), action=A1, intervention=lambda a, h: sp.Integer(1))],
        outcome=Y)
    assert m.indicators["A1"] == {0: sp.S.Zero, 1: sp.S.One}


def test_a_dynamic_regime_is_a_member_whose_indicator_reads_the_history():
    L1 = RV("L1", continuous=False)
    A1 = RV("A1", continuous=False)
    Y = RV("Y", continuous=True)
    m = sequential_intervention_model(
        stages=[Stage(covariates=(L1,), action=A1, intervention=lambda a, h: h["L1"])],
        outcome=Y)
    l1 = L1.symbol()
    assert m.indicators["A1"][1] == l1 and m.indicators["A1"][0] == 1 - l1


# ---------------------------------------------------------------------------
# near-misses: refused, with the reason
# ---------------------------------------------------------------------------
def test_an_intervention_that_looks_at_a_later_covariate_is_refused():
    L1 = RV("L1", continuous=False)
    A1 = RV("A1", continuous=False)
    L2 = RV("L2", continuous=False)
    A2 = RV("A2", continuous=False)
    Y = RV("Y", continuous=True)
    with pytest.raises(SequentialOrderError, match="not observed"):
        sequential_intervention_model(
            stages=[
                Stage(covariates=(L1,), action=A1, intervention=lambda a, h: L2.symbol()),
                Stage(covariates=(L2,), action=A2, intervention=lambda a, h: a),
            ],
            outcome=Y)


def test_an_intervention_that_looks_at_the_outcome_is_refused():
    L1 = RV("L1", continuous=False)
    A1 = RV("A1", continuous=False)
    Y = RV("Y", continuous=True)
    with pytest.raises(SequentialOrderError, match="not observed"):
        sequential_intervention_model(
            stages=[Stage(covariates=(L1,), action=A1, intervention=lambda a, h: Y.symbol())],
            outcome=Y)


def test_a_markov_decision_process_is_sent_to_its_own_constructor():
    L1 = RV("L1", continuous=False)
    A1 = RV("A1", continuous=False)
    Y = RV("Y", continuous=True)
    with pytest.raises(SequentialOrderError, match="mdp_dr_ope_model"):
        sequential_intervention_model(
            stages=[Stage(covariates=(L1,), action=A1, intervention=lambda a, h: a)],
            outcome=Y, markov=True)


# ---------------------------------------------------------------------------
# stochastic regimes: a kernel in place of a map
# ---------------------------------------------------------------------------
def _ipsi_kernel(delta):
    """Kennedy's incremental propensity score intervention, as a kernel.

    ``q(1 | h) = delta g(1) / (delta g(1) + 1 - g(1))``: a functional of the
    observed mechanism ``g``, which is why the kernel receives it.
    """
    def kernel(level, h, g):
        p = g(1)
        q1 = delta * p / (delta * p + 1 - p)
        return q1 if level == 1 else 1 - q1
    return kernel


def test_a_kernel_regime_builds_and_is_differentiated_through_the_mechanism():
    import autoeif

    X = RV("X", continuous=False)
    A = RV("A", continuous=False)
    Y = RV("Y", continuous=True)
    delta = sp.Symbol("delta", positive=True)
    m = sequential_intervention_model(
        stages=[Stage(covariates=(X,), action=A, kernel=_ipsi_kernel(delta))],
        outcome=Y)
    weights = m.indicators["A"]
    assert set(weights) == {0, 1}
    assert any(n.func.__name__ == "g_1" for w in weights.values()
               for n in sp.preorder_traversal(w) if isinstance(n, sp.Function))
    res = autoeif.derive(m.estimand)
    assert res.provenance.root.varies_with_P
    assert delta in res.raw.free_symbols


def test_a_kernel_that_reads_the_natural_value_is_refused():
    X = RV("X", continuous=False)
    A = RV("A", continuous=False)
    Y = RV("Y", continuous=True)
    with pytest.raises(SequentialOrderError, match="natural value"):
        sequential_intervention_model(
            stages=[Stage(covariates=(X,), action=A,
                          kernel=lambda level, h, g: A.symbol() * level + (1 - level) * (1 - A.symbol()))],
            outcome=Y)


def test_a_stage_takes_exactly_one_of_map_and_kernel():
    X = RV("X", continuous=False)
    A = RV("A", continuous=False)
    with pytest.raises(ValueError, match="exactly one"):
        Stage(covariates=(X,), action=A)
    with pytest.raises(ValueError, match="exactly one"):
        Stage(covariates=(X,), action=A, intervention=lambda a, h: a,
              kernel=lambda level, h, g: sp.Rational(1, 2))


def test_the_kernel_spelling_and_the_direct_dsl_spelling_agree_exactly():
    """Two valid representations of one functional give one influence function.

    The incremental propensity score intervention at ``T = 1`` written through
    the constructor, and written directly on the DSL with
    ``IncrementalPropensityShift`` (the spelling used in the corpus), are compared
    value by value on an exact finite law. Both are public routes; if the
    canonicalisation depended on the spelling the two would disagree, and that
    would be an architecture defect, not a modelling one.
    """
    from fractions import Fraction

    import autoeif
    from autoeif import E, Estimand, IncrementalPropensityShift, Nuisance
    from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator

    delta = sp.Rational(3, 2)

    X = RV("X", continuous=False)
    A = RV("A", continuous=False)
    Y = RV("Y", continuous=True)
    via_constructor = autoeif.derive(sequential_intervention_model(
        stages=[Stage(covariates=(X,), action=A, kernel=_ipsi_kernel(delta))],
        outcome=Y).estimand).raw

    reset_registry()
    X = RV("X", continuous=False)
    A = RV("A", continuous=False)
    Y = RV("Y", continuous=True)
    x, a, y = X.symbol(), A.symbol(), Y.symbol()
    pi = Nuisance("pi", E(A | x))
    mu1 = Nuisance("mu1", E(Y | (sp.Eq(a, 1), x)))
    mu0 = Nuisance("mu0", E(Y | (sp.Eq(a, 0), x)))
    q1 = IncrementalPropensityShift(propensity=pi(x), delta=delta, level=1)
    q0 = IncrementalPropensityShift(propensity=pi(x), delta=delta, level=0)
    direct = autoeif.derive(Estimand(E(mu1(x) * q1 + mu0(x) * q0, over=(X,)))).raw

    coords = ("X", "A", "Y")
    masses = {(0, 0, 0): 3, (0, 0, 1): 5, (0, 1, 0): 2, (0, 1, 1): 6,
              (1, 0, 0): 4, (1, 0, 1): 1, (1, 1, 0): 5, (1, 1, 1): 3}
    tot = sum(masses.values())
    table = {k: Fraction(v, tot) for k, v in masses.items()}

    class _L:
        def __init__(self):
            self.coords = coords

        def support(self):
            return [({n: Fraction(k[i]) for i, n in enumerate(coords)}, m) for k, m in table.items()]

        def values(self, name):
            return [Fraction(0), Fraction(1)]

        def prob(self, pred):
            return sum((m for k, m in table.items()
                        if pred({n: Fraction(k[i]) for i, n in enumerate(coords)})), Fraction(0))

        def marginal_prob(self, values):
            return sum((m for k, m in table.items()
                        if all(Fraction(k[coords.index(n)]) == v for n, v in values.items())),
                       Fraction(0))

    law = _L()

    def nuis(name):
        # the direct spelling names its nuisances; give them their meaning.
        # A declared function receives (evaluated_args, scope).
        def pi_fn(args, scope):
            xx = args[0]
            return law.marginal_prob({"A": Fraction(1), "X": xx}) / law.marginal_prob({"X": xx})

        def mu(level):
            def fn(args, scope):
                xx = args[0]
                num = sum((Fraction(k[2]) * m for k, m in table.items()
                           if k[0] == xx and k[1] == level), Fraction(0))
                return num / law.marginal_prob({"A": Fraction(level), "X": xx})
            return fn

        def g1(args, scope):
            # the constructor's mechanism g_1(a, X) = P(A = a | X); the history
            # is an explicit argument after the level, else read from scope
            xx = args[1] if len(args) > 1 else scope["X"]
            return law.marginal_prob({"A": Fraction(args[0]), "X": xx}) / law.marginal_prob({"X": xx})

        def m1(args, scope):
            xx = args[1] if len(args) > 1 else scope["X"]
            return mu(int(args[0]))([xx], scope)

        return {"pi": pi_fn, "mu1": mu(1), "mu0": mu(0), "g_1": g1, "m_1": m1}[name]

    functions = {n: nuis(n) for n in ("pi", "mu1", "mu0", "g_1", "m_1")}

    def kennedy(k):
        """Kennedy (2019), Corollary 2 plus the propensity term, by hand."""
        xx, aa, yy = (Fraction(v) for v in k)
        pi = functions["pi"]([xx], {})
        mu1_, mu0_ = functions["mu1"]([xx], {}), functions["mu0"]([xx], {})
        d = Fraction(3, 2)
        q1 = d * pi / (d * pi + 1 - pi)
        psi = sum((m * (functions["mu1"]([Fraction(kk[0])], {}) * (d * functions["pi"]([Fraction(kk[0])], {}) / (d * functions["pi"]([Fraction(kk[0])], {}) + 1 - functions["pi"]([Fraction(kk[0])], {})))
                        + functions["mu0"]([Fraction(kk[0])], {}) * (1 - d * functions["pi"]([Fraction(kk[0])], {}) / (d * functions["pi"]([Fraction(kk[0])], {}) + 1 - functions["pi"]([Fraction(kk[0])], {}))))
                   for kk, m in table.items()), Fraction(0))
        term_ipw = q1 * aa * (yy - mu1_) / pi + (1 - q1) * (1 - aa) * (yy - mu0_) / (1 - pi)
        term_plug = q1 * mu1_ + (1 - q1) * mu0_ - psi
        term_pi = d * (mu1_ - mu0_) * (aa - pi) / (d * pi + 1 - pi) ** 2
        return term_ipw + term_plug + term_pi

    for k in table:
        obs = {n: Fraction(k[i]) for i, n in enumerate(coords)}
        v1 = FiniteEvaluator(law, obs, functions=functions).value(via_constructor)
        v2 = FiniteEvaluator(law, obs, functions=functions).value(direct)
        ref = kennedy(k)
        assert v2 == ref, ("direct spelling vs Kennedy", k, v2, ref)
        assert v1 == ref, ("constructor vs Kennedy", k, v1, ref)


def test_the_stage_regressions_are_named_in_the_output():
    """``m_2(0)``, ``m_2(1)`` and ``m_1(·)`` appear as atoms of the derived EIF."""
    import autoeif

    m = _design(2)
    res = autoeif.derive(m.estimand)
    # a named regression carries its level first and then its conditioning
    # coordinates (possibly at levels): m_2(a, l_1, a_1, l_2)
    calls = {(f.func.__name__, f.args[0]) for f in res.raw.atoms(sp.Function)
             if f.func.__name__ in {"m_1", "m_2"}}
    assert ("m_2", sp.Integer(0)) in calls or ("m_2", sp.Integer(1)) in calls, calls
    assert any(name == "m_1" for name, _ in calls), calls
