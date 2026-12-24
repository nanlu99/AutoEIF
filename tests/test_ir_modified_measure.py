"""An integral against a MODIFIED measure: a shifted law or a product of marginals.

The surviving ``DiracDelta`` is refused permanently, because there is no
square-integrable function to encode. An unevaluated ``Integral`` is refused on
a different ground, which its own message states: not that nothing could be
encoded, but that an ``Integral`` node does not CARRY what the object needs.
This module covers the node that carries it.

    shifted law   ∫ E[Y | A, L] f_{A,L}(A − δ, L) dA dL      a SHIFTED law
    product       ∫ f_A(A) f_L(L) E[Y | A, L] dA dL          a PRODUCT of marginals
                  ∫ f_A(A) E[Y | A, L = L*] dA               ... with L held at the
                  ∫ f_L(L) E[Y | A = A*, L] dL               current observation

None of these is ``E_P``. Every one of them is refused unless a RECORDED
density binding supplies the law: the coordinate order and the dominating
measure come from the binding, never from the integral, whose limits read
``(-oo, oo)`` even for a coordinate the model declares discrete.

``tests/test_ir_constructor_gaps.py::TestGap5UnevaluatedIntegral`` checks that the
same integrals are refused when no binding table is supplied: what admits these
objects is a binding, not a name and not a shape.

Encoding into IR is an encoding fact only. Nothing here claims verification.
"""
import pytest
import sympy as sp

from autoeif import ir
from autoeif.density_binding import DensityBinding
from autoeif.ir import (
    Add,
    CondExp,
    Expectation,
    ModifiedMeasureIntegral,
    Mul,
    Nuisance,
    Obs,
    RedrawLaw,
    ScalarParam,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    obligations,
    serialize,
    to_sympy,
)
from autoeif.symbols import Expectation as SymExpectation

A = sp.Symbol("A", real=True)
L = sp.Symbol("L", real=True)
Y = sp.Symbol("Y", real=True)
A_STAR = sp.Symbol("A_star", real=True)
L_STAR = sp.Symbol("L_star", real=True)
DELTA = sp.Symbol("delta", positive=True)

f_A = sp.Function("f_A")
f_L = sp.Function("f_L")
f_A_L = sp.Function("f_A_L")


def _binding(name, coordinates, modality, integrated_out=("Y",)):
    """A binding with a discrete L and a continuous A, as recorded for a shifted-law
    and a product-of-marginals estimand.

    The fields this module depends on are ``coordinates`` (order) and
    ``modality`` (dominating measure); the rest are carried verbatim by the
    sealed table and are irrelevant here.
    """
    return DensityBinding(
        name=name, coordinates=coordinates, modality=modality,
        integrated_out=integrated_out, role="rv_marginal_of_joint", base="f",
        perturbed=True, definition_srepr="", definition_str="")


#: The table: L is DISCRETE, A is continuous.
TABLE = {
    "f_A": _binding("f_A", ("A",), ("continuous",), ("Y", "L")),
    "f_L": _binding("f_L", ("L",), ("discrete",), ("Y", "A")),
    "f_A_L": _binding("f_A_L", ("A", "L"), ("continuous", "discrete")),
}


def enc(expr, table=TABLE, **kw):
    kw.setdefault("param_names", ("delta",))
    return from_sympy(expr, density_bindings=table, **kw)


# --- the four shapes --------------------------
def shifted():
    """Shifted law: the joint law read at a SHIFTED argument."""
    return sp.Integral(SymExpectation(Y, A, L) * f_A_L(A - DELTA, L),
                       (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo))


def product():
    """Product of marginals: an independent redraw of both coordinates from their marginals."""
    return sp.Integral(SymExpectation(Y, A, L) * f_A(A) * f_L(L),
                       (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo))


def redraw_A():
    """Product of marginals: A redrawn from its marginal, L held at the current observation."""
    return sp.Integral(f_A(A) * SymExpectation(Y, A, sp.Eq(L, L_STAR)),
                       (A, -sp.oo, sp.oo))


def redraw_L():
    """Product of marginals: the mirror image -- L redrawn, A held."""
    return sp.Integral(f_L(L) * SymExpectation(Y, L, sp.Eq(A, A_STAR)),
                       (L, -sp.oo, sp.oo))


# ===========================================================================
# Positive: the two recognised shapes encode, and carry what they must.
# ===========================================================================
class TestTheShapesEncode:
    def test_shifted_law_encodes_with_its_shift_recorded(self):
        node = enc(shifted())
        assert isinstance(node, ModifiedMeasureIntegral)
        (law,) = node.laws
        assert law.head == "f_A_L"
        assert law.coords == ("A", "L")
        assert law.shifts == (ScalarParam("delta"), None)
        assert node.fixed == ()
        assert node.redrawn() == ("A", "L")

    def test_product_of_marginals_encodes_as_two_laws(self):
        node = enc(product())
        assert isinstance(node, ModifiedMeasureIntegral)
        assert sorted(l.head for l in node.laws) == ["f_A", "f_L"]
        assert node.redrawn() == ("A", "L")
        assert node.fixed == ()

    def test_a_held_coordinate_is_recorded_as_held(self):
        node = enc(redraw_A())
        assert [l.head for l in node.laws] == ["f_A"]
        assert node.redrawn() == ("A",)
        assert node.fixed == ("L",)

        mirror = enc(redraw_L())
        assert mirror.redrawn() == ("L",)
        assert mirror.fixed == ("A",)

    def test_the_integrand_is_ordinary_IR(self):
        """Inside the binder a redrawn coordinate is the integration variable,
        exactly as inside an expectation body."""
        node = enc(redraw_A())
        assert node.integrand == CondExp(Obs("Y"), ("A", "L"))

    def test_a_factor_at_the_current_observation_stays_in_the_integrand(self):
        """`f_L(L*)` is constant in the integration coordinate, so it is part
        of the function being integrated, not part of the measure -- even
        though the same head elsewhere IS a law."""
        expr = sp.Integral(
            f_A(A) * f_L(L_STAR) * SymExpectation(Y, A, sp.Eq(L, L_STAR)),
            (A, -sp.oo, sp.oo))
        node = enc(expr)
        assert [l.head for l in node.laws] == ["f_A"]
        assert "(nuisance f_L (obs L))" in serialize(node)


# ===========================================================================
# The dominating measure comes from the BINDING, never from the integral.
# ===========================================================================
class TestTheMeasureComesFromTheBinding:
    def test_a_discrete_coordinate_carries_counting_measure(self):
        """SymPy writes EVERY limit as (-oo, oo). L is declared discrete, so
        its dominating measure is counting, and reading the measure off the
        limits would silently certify a Lebesgue integral instead."""
        assert "(L, -oo, oo)" in str(product())
        node = enc(product())
        by_head = {l.head: l for l in node.laws}
        assert by_head["f_L"].measures == ("counting",)
        assert by_head["f_A"].measures == ("Lebesgue",)

    def test_flipping_the_declared_modality_changes_the_hash(self):
        """The measure is part of the object, so it is part of the hash."""
        flipped = dict(TABLE)
        flipped["f_L"] = _binding("f_L", ("L",), ("continuous",), ("Y", "A"))
        assert candidate_hash(enc(product())) != candidate_hash(
            enc(product(), table=flipped))

    def test_an_unknown_modality_establishes_no_measure_and_is_refused(self):
        unknown = dict(TABLE)
        unknown["f_A"] = _binding("f_A", ("A",), ("unknown",), ("Y", "L"))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(redraw_A(), table=unknown)
        assert "modality 'unknown'" in str(exc.value)
        assert "never" in str(exc.value) and "integration limits" in str(exc.value)

    def test_the_binding_fixes_the_coordinate_order(self):
        permuted = dict(TABLE)
        permuted["f_A_L"] = _binding("f_A_L", ("L", "A"),
                                     ("discrete", "continuous"))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(shifted(), table=permuted)
        assert "coordinate order" in str(exc.value)


# ===========================================================================
# Obligations: integrability is recorded as open, never assumed.
# ===========================================================================
class TestObligations:
    def test_every_such_integral_carries_an_integrability_obligation(self):
        for shape in (shifted(), product(), redraw_A(), redraw_L()):
            texts = obligations(enc(shape))
            assert any(o.startswith("integrability:") for o in texts), shape
            assert any("not discharged by encoding" in o for o in texts)

    def test_a_shift_adds_a_domination_obligation(self):
        shifted_texts = obligations(enc(shifted()))
        unshifted_texts = obligations(enc(product()))
        assert any(o.startswith("domination under the shift:")
                   for o in shifted_texts)
        assert not any(o.startswith("domination under the shift:")
                       for o in unshifted_texts)

    def test_the_obligation_names_the_measure_it_is_taken_against(self):
        (integrability,) = [o for o in obligations(enc(redraw_A()))
                            if o.startswith("integrability:")]
        assert "A ~ f_A wrt Lebesgue" in integrability
        assert "[L] held" in integrability
        assert "not the ambient law P" in integrability

    def test_obligations_survive_being_nested_in_a_larger_candidate(self):
        """The walker must reach the node wherever it sits in the candidate."""
        whole = sp.Symbol("Y_star", real=True) - shifted()
        texts = obligations(enc(whole))
        assert any(o.startswith("integrability:") for o in texts)


# ===========================================================================
# Negative controls: what must keep being refused.
# ===========================================================================
class TestRefusals:
    def test_an_unbound_density_head_is_refused_and_named(self):
        expr = sp.Integral(sp.Function("f_W")(A) * SymExpectation(Y, A, L),
                           (A, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        message = str(exc.value)
        assert "'f_W'" in message
        assert "has no recorded binding" in message
        assert "dominating measure" in message

    def test_a_names_only_binding_argument_does_not_build_a_measure(self):
        """A name admits the ATOM. It establishes no coordinate order and no
        dominating measure, so it cannot build a law."""
        with pytest.raises(UnsupportedConstruct) as exc:
            from_sympy(redraw_A(), density_bindings=("f_A", "f_L", "f_A_L"),
                       param_names=("delta",))
        assert "has no recorded binding" in str(exc.value)

    def test_a_shift_by_an_undeclared_symbol_is_refused(self):
        expr = sp.Integral(
            SymExpectation(Y, A, L) * f_A_L(A - sp.Symbol("w", real=True), L),
            (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        message = str(exc.value)
        assert "A - w" in message
        assert "DECLARED scalar parameter" in message

    def test_the_same_shift_is_admitted_once_the_parameter_is_declared(self):
        """The refusal above is about the DECLARATION, not the syntax."""
        expr = sp.Integral(
            SymExpectation(Y, A, L) * f_A_L(A - sp.Symbol("w", real=True), L),
            (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo))
        node = enc(expr, param_names=("w",))
        (law,) = node.laws
        assert law.shifts == (ScalarParam("w"), None)

    def test_a_shift_the_other_way_is_a_different_measure_and_is_refused(self):
        expr = sp.Integral(SymExpectation(Y, A, L) * f_A_L(A + DELTA, L),
                           (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        assert "different measure" in str(exc.value)

    def test_a_law_read_at_a_function_of_the_observation_is_refused(self):
        expr = sp.Integral(
            SymExpectation(Y, A, L) * f_A_L(A - sp.Function("mu")(L_STAR), L),
            (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr, nuisance_names=("mu",))
        assert "does not name a point this law can be read at" in str(exc.value)

    def test_an_undrawn_coordinate_is_refused_and_named(self):
        expr = sp.Integral(SymExpectation(Y, A, L), (A, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        assert "['A'] are drawn from no bound law" in str(exc.value)

    def test_a_squared_density_is_not_a_law_and_leaves_the_coordinate_undrawn(self):
        """SymPy collapses ``f_A(A) f_A(A)`` to ``f_A(A)**2``, which is not a
        density factor at all. Nothing then draws A, and the refusal says so
        rather than quietly treating the square as the law."""
        expr = sp.Integral(f_A(A) * f_A(A) * SymExpectation(Y, A, L),
                           (A, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        assert "['A'] are drawn from no bound law" in str(exc.value)

    def test_a_restricted_domain_is_a_different_measure_and_is_refused(self):
        expr = sp.Integral(f_A(A) * SymExpectation(Y, A, L), (A, 0, 1))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        assert "restricted domain" in str(exc.value)

    def test_a_redrawn_coordinate_written_starred_is_refused(self):
        """Inside the binder the redrawn coordinate is bare and the held one is
        starred. Both spellings of one coordinate would translate to the same
        Obs node and the scope would not be recoverable."""
        expr = sp.Integral(f_A(A) * SymExpectation(Y, sp.Eq(A, A_STAR), L),
                           (A, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        assert "redrawn" in str(exc.value)
        expr2 = sp.Integral(f_A(A) * A_STAR * SymExpectation(Y, A, L),
                            (A, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr2)
        assert "not be recoverable" in str(exc.value)

    def test_nesting_inside_an_expectation_body_is_refused(self):
        expr = SymExpectation(redraw_A())
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        assert "inside an expectation body" in str(exc.value)

    def test_nesting_one_modified_measure_in_another_is_refused(self):
        inner = sp.Integral(f_A(A) * SymExpectation(Y, A, L), (A, -sp.oo, sp.oo))
        expr = sp.Integral(f_L(L) * inner, (L, -sp.oo, sp.oo))
        with pytest.raises(UnsupportedConstruct) as exc:
            enc(expr)
        assert "nested modified" in str(exc.value)

    def test_every_refusal_still_states_what_the_object_is(self):
        """Whatever the specific reason, the standing fact travels with it."""
        bad = sp.Integral(sp.Function("f_W")(A) * SymExpectation(Y, A, L),
                          (A, -sp.oo, sp.oo))
        message = str(pytest.raises(UnsupportedConstruct, enc, bad).value)
        for required in ("MODIFIED measure", "which coordinates are redrawn",
                         "dominating measure", "integrability"):
            assert required in message


# ===========================================================================
# Constructor-level controls: the node itself refuses a contradictory spec.
# ===========================================================================
class TestTheConstructorItself:
    def test_a_coordinate_both_redrawn_and_held_is_refused(self):
        law = RedrawLaw("f_A", ("A",), ("Lebesgue",), (None,))
        with pytest.raises(UnsupportedConstruct) as exc:
            ModifiedMeasureIntegral(CondExp(Obs("Y"), ("A",)), (law,), ("A",))
        assert "both redrawn from a law and held" in str(exc.value)

    def test_two_laws_for_one_coordinate_are_refused(self):
        law = RedrawLaw("f_A", ("A",), ("Lebesgue",), (None,))
        other = RedrawLaw("g_A", ("A",), ("Lebesgue",), (None,))
        with pytest.raises(UnsupportedConstruct) as exc:
            ModifiedMeasureIntegral(Obs("Y"), (law, other))
        assert "more than one law" in str(exc.value)

    def test_an_integral_with_no_law_is_not_an_integral(self):
        with pytest.raises(UnsupportedConstruct):
            ModifiedMeasureIntegral(Obs("Y"), ())

    def test_only_a_declared_scalar_may_shift_a_law(self):
        with pytest.raises(UnsupportedConstruct) as exc:
            RedrawLaw("f_A", ("A",), ("Lebesgue",), (Obs("W"),))
        assert "not a declared scalar parameter" in str(exc.value)

    def test_an_unmodelled_measure_is_refused(self):
        with pytest.raises(UnsupportedConstruct):
            RedrawLaw("f_A", ("A",), ("Haar",), (None,))

    def test_law_order_is_canonical_but_coordinate_order_is_not_touched(self):
        a = RedrawLaw("f_A", ("A",), ("Lebesgue",), (None,))
        l = RedrawLaw("f_L", ("L",), ("counting",), (None,))
        body = CondExp(Obs("Y"), ("A", "L"))
        assert (ModifiedMeasureIntegral(body, (a, l))
                == ModifiedMeasureIntegral(body, (l, a)))
        joint = RedrawLaw("f_A_L", ("A", "L"), ("Lebesgue", "counting"),
                          (None, None))
        assert joint.coords == ("A", "L")  # the head's order, never sorted


# ===========================================================================
# Canonicity: this node never collides with the ones it was split from.
# ===========================================================================
class TestHashing:
    def test_it_is_never_a_second_spelling_of_an_expectation(self):
        """The conflation the refusal existed to prevent: E_P is not ∫ dQ."""
        node = enc(product())
        body = node.integrand
        for other in (Expectation(body), CondExp(Obs("Y"), ("A", "L")),
                      ir.EventCondExp(Obs("Y"), (("A", Obs("A")),))):
            assert candidate_hash(node) != candidate_hash(other)
        assert serialize(node).startswith("(intQ ")

    def test_the_four_corpus_shapes_are_four_different_objects(self):
        hashes = {candidate_hash(enc(s))
                  for s in (shifted(), product(), redraw_A(), redraw_L())}
        assert len(hashes) == 4

    def test_the_header_is_what_separates_two_identical_integrands(self):
        """`∫ f_A(A) E[Y|A,L=L*] dA` and `∫ f_L(L) E[Y|A=A*,L] dL` translate to
        the SAME integrand node. Only the redrawn/held header tells them apart,
        which is why it is recorded rather than inferred."""
        one, two = enc(redraw_A()), enc(redraw_L())
        assert one.integrand == two.integrand
        assert candidate_hash(one) != candidate_hash(two)

    def test_dropping_the_shift_changes_the_hash(self):
        unshifted = sp.Integral(SymExpectation(Y, A, L) * f_A_L(A, L),
                                (A, -sp.oo, sp.oo), (L, -sp.oo, sp.oo))
        assert candidate_hash(enc(shifted())) != candidate_hash(enc(unshifted))

    def test_the_serialisation_head_is_distinct_from_every_other_node(self):
        law = RedrawLaw("f_A", ("A",), ("Lebesgue",), (None,))
        node = ModifiedMeasureIntegral(Obs("Y"), (law,))
        heads = {serialize(n).split()[0] for n in (
            node, Expectation(Obs("Y")), CondExp(Obs("Y"), ("A",)),
            ir.EventCondExp(Obs("Y"), (("A", Obs("A")),)),
            Nuisance("mu", (Obs("A"),)), Add((Obs("A"), Obs("Y"))),
            Mul((Obs("A"), Obs("Y"))))}
        assert len(heads) == 7


# ===========================================================================
# Rendering: the node prints back as the formula it came from.
# ===========================================================================
class TestRendering:
    def test_the_two_recognised_shapes_round_trip(self):
        """Printed form, not object identity: ``to_sympy`` rebuilds symbols
        with the IR's own assumptions (``real``), so a parameter the input
        declared ``positive`` is a different SymPy object carrying the same
        name. The hash test below is the one that binds the meaning."""
        for shape in (shifted(), product()):
            assert str(to_sympy(enc(shape))) == str(shape)

    def test_a_held_coordinate_prints_starred_and_a_redrawn_one_bare(self):
        rendered = str(to_sympy(enc(redraw_A())))
        assert "f_A(A)" in rendered
        assert "L_star" in rendered and "A_star" not in rendered

    def test_the_rendering_reencodes_to_the_same_hash(self):
        """The rendering is a display, so it has to mean the same thing."""
        for shape in (shifted(), product(), redraw_A(), redraw_L()):
            node = enc(shape)
            assert candidate_hash(enc(to_sympy(node))) == candidate_hash(node)
