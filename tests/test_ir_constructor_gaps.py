"""IR constructors for five kinds of expression, and which of them are encoded.

Three are encoded with their own constructors; the surviving DiracDelta is
refused permanently because there is nothing correct to encode, and an
unevaluated Integral is refused unless a recorded density binding supplies the
law (see tests/test_ir_modified_measure.py).

    expression                   decision
    ---------------------------  ----------------------------------------------
    Max/Min selector             ENCODED -> ir.Select
    Heaviside(gap, 0)            ENCODED -> ir.StrictStep  (distinct from Step)
    E[Y | A = a, W]              ENCODED -> ir.EventCondExp (distinct from
                                           CondExp; emits a positivity
                                           obligation)
    surviving DiracDelta         REFUSED - not an L2 function
    unevaluated Integral         REFUSED without a recorded density binding -
                                 a MODIFIED measure, not E_P

Every closed gap gets a positive case AND a negative control showing that the
distinction the refusal was protecting is still protected: the new node must
never become a second spelling of the old one, and must never share its hash.

Encoding into IR is an encoding fact only. Nothing here claims verification.
"""
from fractions import Fraction

import pytest
import sympy as sp

from autoeif import ir
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    EventCondExp,
    Expectation,
    Mul,
    Nuisance,
    Obs,
    ScalarParam,
    Select,
    Step,
    StrictStep,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    obligations,
    serialize,
    to_sympy,
)
from autoeif.symbols import Expectation as SymExpectation

MU0 = sp.Function("mu0")
MU1 = sp.Function("mu1")
X_STAR = sp.Symbol("X_star", real=True)
A_STAR = sp.Symbol("A_star", real=True)
L_STAR = sp.Symbol("L_star", real=True)
Z_STAR = sp.Symbol("Z_star", real=True)
A = sp.Symbol("A", real=True)
L = sp.Symbol("L", real=True)
Y = sp.Symbol("Y", real=True)
Z = sp.Symbol("Z", real=True)
NUIS = ("mu0", "mu1")


def enc(expr, **kw):
    kw.setdefault("nuisance_names", NUIS)
    return from_sympy(expr, **kw)


# ===========================================================================
# Max/Min selector. Encoded with `Select`.
#
# A selector conflates nothing: the pointwise maximum of finitely many real
# measurable functions is one totally determined function. It was refused only
# because it was missing from the node set.
# ===========================================================================
class TestGap1Selector:
    def test_positive_max_of_two_nuisances_encodes(self):
        node = enc(sp.Max(MU0(X_STAR), MU1(X_STAR)))
        assert isinstance(node, Select)
        assert node.op == "max"
        assert set(node.args) == {
            Nuisance("mu0", (Obs("X"),)),
            Nuisance("mu1", (Obs("X"),)),
        }

    def test_positive_model_selector_subclass_encodes_the_same(self):
        """`ModelMax` is a CAS-evaluation workaround, not a different object."""
        from autoeif._pipeline.selector import ModelMax

        stock = enc(sp.Max(MU0(X_STAR), MU1(X_STAR)))
        model = enc(ModelMax(MU0(X_STAR), MU1(X_STAR), evaluate=False))
        assert candidate_hash(stock) == candidate_hash(model)

    def test_negative_max_and_min_never_share_a_hash(self):
        a, b = Nuisance("mu0", (Obs("X"),)), Nuisance("mu1", (Obs("X"),))
        assert candidate_hash(Select("max", (a, b))) != candidate_hash(
            Select("min", (a, b))
        )

    def test_operand_order_is_canonicalised_not_decided(self):
        a, b = Nuisance("mu0", (Obs("X"),)), Nuisance("mu1", (Obs("X"),))
        assert candidate_hash(Select("max", (a, b))) == candidate_hash(
            Select("max", (b, a))
        )

    def test_negative_construction_never_orders_operands_by_value(self):
        """The prohibition from `_pipeline/selector.py`, kept.

        Building the node must not decide which operand is larger. Both
        operands survive construction even when they ARE numerically
        comparable -- the sort is over serialisations, not values.
        """
        node = Select("max", (Const(Fraction(2)), Const(Fraction(5))))
        assert len(node.args) == 2
        assert "2/1" in serialize(node) and "5/1" in serialize(node)

    def test_negative_selector_over_one_distinct_operand_is_rejected(self):
        a = Nuisance("mu0", (Obs("X"),))
        with pytest.raises(UnsupportedConstruct):
            Select("max", (a, a))

    def test_negative_unknown_op_is_rejected(self):
        a, b = Obs("X"), Obs("Y")
        with pytest.raises(UnsupportedConstruct):
            Select("argmax", (a, b))

    def test_round_trip_renders_a_model_scoped_selector(self):
        from autoeif._pipeline.selector import _ModelSelector

        node = enc(sp.Max(MU0(X_STAR), MU1(X_STAR)))
        rendered = to_sympy(node)
        assert isinstance(rendered, _ModelSelector)
        assert candidate_hash(enc(rendered)) == candidate_hash(node)


# ===========================================================================
# Heaviside(gap, 0) strict step. Encoded with `StrictStep`,
# which must never be confusable with `Step`.
# ===========================================================================
class TestGap2StrictStep:
    def test_positive_strict_heaviside_encodes_as_strict_step(self):
        node = enc(sp.Heaviside(MU1(X_STAR) - MU0(X_STAR), 0))
        assert isinstance(node, StrictStep)

    def test_closed_convention_still_encodes_as_step(self):
        node = enc(sp.Heaviside(MU1(X_STAR) - MU0(X_STAR), 1))
        assert isinstance(node, Step)
        assert not isinstance(node, StrictStep)

    def test_negative_step_and_strict_step_never_share_a_hash(self):
        """The load-bearing control: 1{x >= 0} and 1{x > 0} differ on the tie,
        and for the exceptional laws that produce StrictStep the tie has
        POSITIVE probability."""
        arg = Obs("X")
        assert serialize(Step(arg)) != serialize(StrictStep(arg))
        assert candidate_hash(Step(arg)) != candidate_hash(StrictStep(arg))

    def test_negative_half_at_zero_is_still_refused(self):
        """The 1/2 convention averages the two one-sided derivatives at a tie,
        inventing a derivative where none exists. It is a THIRD function and
        gets no node."""
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(sp.Heaviside(MU1(X_STAR) - MU0(X_STAR), sp.Rational(1, 2)))
        assert "one-sided" in str(exc.value)

    def test_round_trip_preserves_the_convention(self):
        node = StrictStep(Obs("X"))
        rendered = to_sympy(node)
        assert rendered == sp.Heaviside(sp.Symbol("X_star", real=True), 0)
        assert candidate_hash(enc(rendered)) == candidate_hash(node)


# ===========================================================================
# Conditioning on an EVENT. Encoded with a
# SEPARATE constructor carrying explicit levels and a positivity obligation.
# Never as "CondExp divided by P(A = a)".
# ===========================================================================
class TestGap3EventConditioning:
    def test_positive_event_conditioning_encodes(self):
        node = enc(SymExpectation(Y, sp.Eq(A, 2), sp.Eq(L, 0)))
        assert isinstance(node, EventCondExp)
        assert node.events == (("A", Const(Fraction(2))), ("L", Const(Fraction(0))))
        assert node.given == ()

    def test_positive_mixed_event_and_sigma_algebra(self):
        node = enc(
            SymExpectation(Y, sp.Eq(A, sp.Symbol("c", real=True)), Z_STAR),
            param_names=("c",),
        )
        assert isinstance(node, EventCondExp)
        assert node.events == (("A", ScalarParam("c")),)
        assert node.given == ("Z",)

    def test_positive_level_may_depend_on_the_current_observation(self):
        """An LMTP shift fixes `A = A* + delta`. The level is a function of the
        observation, which is exactly what a shift intervention is."""
        node = enc(
            SymExpectation(Y, sp.Eq(A, A_STAR + sp.Symbol("delta", real=True)),
                           sp.Eq(L, L_STAR)),
            param_names=("delta",),
        )
        assert isinstance(node, EventCondExp)
        (coord, level), = node.events
        assert coord == "A"
        assert level == Add((Obs("A"), ScalarParam("delta")))
        # `Eq(L, L_star)` is the sigma-algebra spelling, NOT a second event.
        assert node.given == ("L",)

    # -- negative controls ---------------------------------------------------
    def test_negative_star_pair_still_encodes_as_a_plain_condexp(self):
        """THE discriminator. `Eq(Z, Z_star)` is sigma(Z) written as an
        already-evaluated random function, not an analyst-chosen event."""
        node = enc(SymExpectation(Y, sp.Eq(Z, Z_STAR)))
        assert isinstance(node, CondExp)
        assert not isinstance(node, EventCondExp)
        assert node.given == ("Z",)
        # ... and it hashes identically to the bare-symbol spelling.
        assert candidate_hash(node) == candidate_hash(enc(SymExpectation(Y, Z_STAR)))

    def test_negative_event_conditioning_is_not_a_condexp(self):
        event = enc(SymExpectation(Y, sp.Eq(A, 1)))
        sigma = CondExp(Obs("Y"), ("A",))
        assert not isinstance(event, CondExp)
        assert serialize(event) != serialize(sigma)
        assert candidate_hash(event) != candidate_hash(sigma)

    def test_negative_no_division_by_the_event_probability(self):
        """The conflation this node set exists to prevent. Encoding must
        introduce no quotient, and no `P(A = a)` factor."""
        node = enc(SymExpectation(Y, sp.Eq(A, 1)))
        s = serialize(node)
        assert "(^" not in s
        assert "(* " not in s

    def test_negative_positivity_surfaces_as_an_obligation(self):
        node = enc(SymExpectation(Y, sp.Eq(A, 1)))
        obs = obligations(node)
        assert len(obs) == 1
        assert "positivity/overlap" in obs[0]
        assert "not discharged" in obs[0]

    def test_negative_sigma_conditioning_carries_no_obligation(self):
        """Conditioning on a sigma-algebra needs no overlap condition. If this
        ever produced one, the two nodes would have been conflated."""
        assert obligations(CondExp(Obs("Y"), ("Z",))) == ()
        assert obligations(Expectation(Obs("Y"))) == ()

    def test_negative_obligations_travel_through_enclosing_arithmetic(self):
        node = Add((Const(Fraction(1)), enc(SymExpectation(Y, sp.Eq(A, 1)))))
        assert any("positivity/overlap" in o for o in obligations(node))

    def test_negative_same_coordinate_at_two_levels_is_rejected(self):
        with pytest.raises(UnsupportedConstruct):
            EventCondExp(Obs("Y"), (("A", Const(Fraction(1))),
                                    ("A", Const(Fraction(2)))))

    def test_negative_coordinate_both_fixed_and_conditioned_is_rejected(self):
        with pytest.raises(UnsupportedConstruct):
            EventCondExp(Obs("Y"), (("A", Const(Fraction(1))),), ("A",))

    def test_negative_empty_event_set_is_rejected(self):
        with pytest.raises(UnsupportedConstruct):
            EventCondExp(Obs("Y"), ())

    def test_negative_event_on_a_starred_coordinate_is_refused(self):
        """`Eq(A_star, 1)` is an indicator on the observed data, not a
        conditioning constraint. It must not be reinterpreted as one."""
        with pytest.raises(UnsupportedConstruct):
            enc(SymExpectation(Y, sp.Eq(A_STAR, 1)))

    def test_negative_the_sigma_path_itself_still_refuses_an_event(self):
        """Defence in depth. `_conditioning_spec` routes events away from
        `_cond_coord`, but `_cond_coord` must keep refusing them, so that no
        future caller can turn an event into a `CondExp` coordinate."""
        arg = sp.Eq(A, 1)
        with pytest.raises(UnsupportedConstruct) as exc:
            ir._cond_coord(arg, SymExpectation(Y, arg), bound=False)
        assert "is not a sigma-algebra" in str(exc.value)

    @pytest.mark.parametrize("label,cond", [
        ("literal level", lambda: sp.Eq(A, 1)),
        ("cross coordinate", lambda: sp.Eq(Z, sp.Symbol("W_star", real=True))),
        ("offset", lambda: sp.Eq(Z, Z_STAR + 1)),
    ])
    def test_every_event_shape_routes_to_the_event_node_never_to_condexp(
            self, label, cond):
        """Every event shape below lands in :class:`EventCondExp` and none of them
        in :class:`CondExp`: none of these is a sigma-algebra.
        """
        node = enc(SymExpectation(Y, cond()))
        assert isinstance(node, EventCondExp), label
        assert not isinstance(node, CondExp), label

    def test_an_undeclared_level_symbol_is_still_refused(self):
        """An `Eq(A, a)` with an undeclared `a` stays refused -- not because events are unsupported, but
        because a candidate depending on an undeclared free symbol is a
        derivation bug."""
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(SymExpectation(Y, sp.Eq(A, sp.Symbol("a", real=True))))
        assert "derivation bug" in str(exc.value)

    def test_the_mar_shape_encodes_with_its_event_kept_separate(self):
        """`E[Y | R = 1, Z]` mixes a genuine event with a genuine
        sigma-algebra. The valid `Z` must not launder the `R = 1`, and the
        `R = 1` must not contaminate the `Z`: they land in different slots."""
        R = sp.Symbol("R", real=True)
        node = enc(SymExpectation(Y, sp.Eq(R, 1), Z_STAR))
        assert isinstance(node, EventCondExp)
        assert node.events == (("R", Const(Fraction(1))),)
        assert node.given == ("Z",)
        assert any("P(R = level) > 0" in o for o in obligations(node))

    def test_negative_compound_sigma_argument_is_still_refused(self):
        with pytest.raises(UnsupportedConstruct):
            enc(SymExpectation(Y, sp.Function("g")(Z_STAR)))

    def test_events_are_canonically_ordered(self):
        a = EventCondExp(Obs("Y"), (("A", Const(Fraction(1))),
                                    ("L", Const(Fraction(0)))))
        b = EventCondExp(Obs("Y"), (("L", Const(Fraction(0))),
                                    ("A", Const(Fraction(1)))))
        assert candidate_hash(a) == candidate_hash(b)

    def test_different_levels_never_share_a_hash(self):
        a = EventCondExp(Obs("Y"), (("A", Const(Fraction(1))),))
        b = EventCondExp(Obs("Y"), (("A", Const(Fraction(2))),))
        assert candidate_hash(a) != candidate_hash(b)

    def test_round_trip(self):
        node = enc(SymExpectation(Y, sp.Eq(A, 2), sp.Eq(L, 0)))
        assert candidate_hash(enc(to_sympy(node))) == candidate_hash(node)


# ===========================================================================
# A DiracDelta surviving in the candidate.
# Refused. Not a missing node: over a continuous coordinate
# the expression is a distribution, not an element of L2(P), so there is no
# square-integrable function to represent.
# ===========================================================================
class TestGap4SurvivingDirac:
    def test_dirac_is_refused_and_the_message_says_why(self):
        expr = sp.DiracDelta(A_STAR - sp.Symbol("c", real=True))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr, param_names=("c",))
        msg = str(exc.value)
        assert "L2(P)" in msg
        assert "not an influence function" in msg

    def test_the_refusal_is_not_a_nonexistence_claim(self):
        expr = sp.DiracDelta(A_STAR - sp.Symbol("c", real=True))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr, param_names=("c",))
        assert "separate question" in str(exc.value)

    def test_the_independent_regularity_check_agrees(self):
        """`ir` and `regularity` reach the same verdict by different routes."""
        from autoeif import regularity
        from autoeif.symbols import register_rv, reset_registry

        reset_registry()
        register_rv("A", continuous=True)
        expr = sp.Symbol("Y_star", real=True) * sp.DiracDelta(
            A_STAR - sp.Symbol("c", real=True)
        )
        rep = regularity.analyse(expr)
        reset_registry()
        assert rep.status == regularity.SINGULAR_TERM_SURVIVES
        assert rep.is_l2_candidate is False

    def test_negative_control_the_same_candidate_without_the_dirac_encodes(self):
        """It is the Dirac specifically that is refused, not the shape."""
        node = enc(sp.Symbol("Y_star", real=True) - MU0(X_STAR))
        assert isinstance(node, Add)

    def test_negative_control_a_dirac_is_never_silently_an_indicator(self):
        """A Dirac must not be admitted by being read as a KroneckerDelta."""
        kron = enc(sp.KroneckerDelta(1, sp.Symbol("R_star", real=True)))
        with pytest.raises(UnsupportedConstruct):
            enc(sp.DiracDelta(sp.Symbol("R_star", real=True) - 1))
        assert "indicator" in serialize(kron)


# ===========================================================================
# An unevaluated Integral in the candidate. Without a recorded density binding
# it is refused. These integrate against a MODIFIED measure -- a
# product of marginals, or a shifted density -- not against the ambient law P.
# Folding one into `Expectation` would assert E_P, which it is not.
# ===========================================================================
class TestGap5UnevaluatedIntegral:
    def _product_measure_integral(self):
        # Product-of-marginals shape: an independent redraw of A from its own marginal, with
        # L held at the current observation.
        f_A = sp.Function("f_A")
        return sp.Integral(
            f_A(A) * SymExpectation(Y, A, sp.Eq(L, L_STAR)), (A, -sp.oo, sp.oo)
        )

    def _shifted_measure_integral(self):
        # Shifted-law shape: the joint density evaluated at a SHIFTED argument.
        f_A_L = sp.Function("f_A_L")
        return sp.Integral(
            SymExpectation(Y, A, L) * f_A_L(A - sp.Symbol("delta", real=True), L),
            (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo),
        )

    def test_integral_is_refused(self):
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(self._product_measure_integral())
        assert "MODIFIED measure" in str(exc.value)

    def test_the_refusal_states_what_a_correct_node_would_carry(self):
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(self._product_measure_integral())
        msg = str(exc.value)
        for required in ("which coordinates are redrawn", "dominating measure",
                         "integrability"):
            assert required in msg

    def test_a_shifted_measure_integral_is_refused_too(self):
        with pytest.raises(UnsupportedConstruct):
            enc(self._shifted_measure_integral(), param_names=("delta",))

    def test_negative_control_an_integral_is_never_folded_into_expectation(self):
        """The conflation being prevented: two DIFFERENT modified measures
        would otherwise flatten onto the one `Expectation` node, which means
        E_P."""
        e_p = enc(SymExpectation(Y))
        assert isinstance(e_p, Expectation)
        assert serialize(e_p) == "(E (obs Y))"
        for bad in (self._product_measure_integral(),
                    self._shifted_measure_integral()):
            with pytest.raises(UnsupportedConstruct):
                enc(bad, param_names=("delta",))

    def test_negative_control_an_integral_inside_a_product_still_refuses(self):
        expr = sp.Symbol("Y_star", real=True) * self._product_measure_integral()
        with pytest.raises(UnsupportedConstruct):
            enc(expr)


# ===========================================================================
# The whole node set stays canonical: every constructor serialises with its own
# head, so no two of them can collide.
# ===========================================================================
def test_every_constructor_has_a_distinct_serialisation_head():
    arg = Obs("X")
    nodes = [
        Const(Fraction(1)),
        Obs("X"),
        ScalarParam("psi"),
        Nuisance("mu", (arg,)),
        ir.Indicator(arg, Fraction(1)),
        Step(arg),
        StrictStep(arg),
        Select("max", (Obs("X"), Obs("Y"))),
        Select("min", (Obs("X"), Obs("Y"))),
        ir.Exp(arg),
        Expectation(arg),
        CondExp(arg, ("Z",)),
        EventCondExp(arg, (("A", Const(Fraction(1))),)),
        Add((Obs("X"), Obs("Y"))),
        Mul((Obs("X"), Obs("Y"))),
        ir.Pow(arg, 2),
    ]
    hashes = {candidate_hash(n) for n in nodes}
    assert len(hashes) == len(nodes)
