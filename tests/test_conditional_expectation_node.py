"""The conditional-expectation node and what it is allowed to mean.

`CondExp(body, given)` denotes the RANDOM FUNCTION `E_P[body | σ(given)]`
evaluated at the observation, never a scalar. Almost every way of getting this
wrong turns a function into a number somewhere downstream and still produces a
plausible formula, so the tests below are written to catch exactly that:

* the node's value must MOVE with the conditioning coordinate (a scalar would
  not), and it must not move with the integrated coordinate;
* the discrete and the continuous backends are independent implementations of
  the same specification and must agree;
* the sigma-algebra is a SET of coordinates, so cosmetic order must
  canonicalise while different conditioning sets must not collide;
* conditioning on an EVENT (`A = a`) uses its own node with open positivity
  obligations, never a sigma-algebra node or a division approximation;
* on a null cell the conditional expectation is not identified, so the verifier
  must report a domain failure instead of filling in a value.

The acceptance case `Ψ(P) = E[(Y − m_P(Z))²]` is exercised at the end:
correct candidate survives, wrong conditioning set and frozen-nuisance mutations
are refuted, on correlated and heteroskedastic laws.
"""
from __future__ import annotations

import re
from fractions import Fraction as F

import pytest
import sympy as sp

from autoeif.ir import (
    Add,
    CondExp,
    Const,
    EventCondExp,
    Expectation,
    Mul,
    Obs,
    Pow,
    ScalarParam,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    obligations,
    serialize,
    to_sympy,
)
from autoeif.numeric import (
    DiscreteLaw,
    ZeroMassCell,
    eval_ir,
    psi_evaluator,
    verify_candidate,
)
from autoeif.spec import EstimandSpec, ModelSpec, ProblemSpec


# ---------------------------------------------------------------------------
# Laws. Deliberately NOT product laws: an independent (Y, Z) makes
# E[Y | Z] constant, and a node that silently collapsed to E[Y] would pass.
# ---------------------------------------------------------------------------
def _law(coords, entries, label):
    support = tuple(tuple(F(v) for v in pt) for pt, _ in entries)
    probs = tuple(F(p) for _, p in entries)
    return DiscreteLaw(coords=tuple(coords), support=support, probs=probs,
                       label=label)


def correlated_law() -> DiscreteLaw:
    """E[Y|Z] genuinely varies with Z: 1/2 at Z=0 and 3/2 at Z=1."""
    return _law(
        ("Y", "Z"),
        [((0, 0), F(1, 4)), ((1, 0), F(1, 4)),
         ((1, 1), F(1, 4)), ((2, 1), F(1, 4))],
        "correlated",
    )


def heteroskedastic_law() -> DiscreteLaw:
    """Conditional mean AND conditional variance both move with Z.

    Var(Y) = 51/32 here while E[Var(Y|Z)] = 7/8, so a candidate that confused
    the marginal variance with the expected conditional variance is refuted —
    which a law where the two happen to agree would not do.
    """
    return _law(
        ("Y", "Z"),
        [((0, 0), F(1, 4)), ((2, 0), F(1, 4)),
         ((3, 1), F(3, 8)), ((5, 1), F(1, 8))],
        "heteroskedastic",
    )


def three_coord_law() -> DiscreteLaw:
    """(Y, Z, W) with all three dependent, for tower-property tests."""
    entries = []
    weights = {(0, 0, 0): 3, (1, 0, 0): 1, (1, 0, 1): 2, (2, 0, 1): 1,
               (1, 1, 0): 1, (2, 1, 0): 3, (2, 1, 1): 2, (3, 1, 1): 3}
    total = sum(weights.values())
    for pt, w in weights.items():
        entries.append((pt, F(w, total)))
    return _law(("Y", "Z", "W"), entries, "three-coord")


def _spec_ecv(of="Y", given=("Z",), coords=("Y", "Z")) -> ProblemSpec:
    """Ψ(P) = E[(Y − E[Y|Z])²] on a nonparametric model.

    Built by constructing the typed records directly, which keeps this test
    about the conditional-expectation SEMANTICS rather than about the parser.
    """
    return ProblemSpec(
        estimand=EstimandSpec(kind="expected_conditional_variance",
                              params={"of": of, "given": tuple(given)}),
        model=ModelSpec(kind="nonparametric", observation=tuple(coords)),
    )


def _ecv_candidate(of="Y", given=("Z",)):
    """φ = (Y − E[Y|Z])² − Ψ, the nonparametric EIF of the acceptance case."""
    resid = Add((Obs(of), Mul((Const(F(-1)), CondExp(Obs(of), tuple(given))))))
    return Add((Pow(resid, 2), Mul((Const(F(-1)), ScalarParam("psi_plug")))))


# ---------------------------------------------------------------------------
# What the node means
# ---------------------------------------------------------------------------
def test_the_node_is_a_function_of_the_conditioning_coordinate():
    """The decisive property. A scalar cannot do this."""
    law = correlated_law()
    node = CondExp(Obs("Y"), ("Z",))
    at_z0 = eval_ir(node, {"Y": F(0), "Z": F(0)}, law)
    at_z1 = eval_ir(node, {"Y": F(0), "Z": F(1)}, law)
    assert at_z0 == F(1, 2)
    assert at_z1 == F(3, 2)
    assert at_z0 != at_z1, "E[Y|Z] collapsed to a constant"


def test_the_node_does_not_depend_on_the_integrated_coordinate():
    """`Y` inside the body is bound; only `Z` is read off the observation."""
    law = correlated_law()
    node = CondExp(Obs("Y"), ("Z",))
    values = {eval_ir(node, {"Y": y, "Z": F(0)}, law) for y in (F(0), F(1), F(2))}
    assert values == {F(1, 2)}


def test_unconditional_expectation_is_not_the_same_node():
    law = correlated_law()
    scalar = eval_ir(Expectation(Obs("Y")), {"Y": F(0), "Z": F(1)}, law)
    assert scalar == F(1)                       # E[Y] = 1
    assert eval_ir(CondExp(Obs("Y"), ("Z",)), {"Y": F(0), "Z": F(1)}, law) == F(3, 2)


def test_conditioning_on_every_coordinate_returns_the_body():
    """σ(Y, Z) is the whole sigma-algebra, so E[Y | Y, Z] = Y pointwise."""
    law = correlated_law()
    node = CondExp(Obs("Y"), ("Y", "Z"))
    for pt in law.support:
        obs = dict(zip(law.coords, pt))
        assert eval_ir(node, obs, law) == obs["Y"]


def test_conditioning_on_no_coordinate_is_rejected_as_a_second_spelling():
    """σ(∅) is trivial and `Expectation` already denotes it canonically."""
    with pytest.raises(UnsupportedConstruct) as exc:
        CondExp(Obs("Y"), ())
    assert "unconditional expectation" in str(exc.value)


def test_conditioning_order_canonicalises_but_the_set_does_not():
    a = CondExp(Obs("Y"), ("W", "Z"))
    b = CondExp(Obs("Y"), ("Z", "W"))
    assert serialize(a) == serialize(b)
    assert candidate_hash(a) == candidate_hash(b)
    assert serialize(CondExp(Obs("Y"), ("Z",))) != serialize(CondExp(Obs("Y"), ("W",)))
    assert serialize(CondExp(Obs("Y"), ("Z",))) != serialize(a)


def test_duplicate_conditioning_coordinate_is_refused():
    with pytest.raises(UnsupportedConstruct,
                       match="duplicate conditioning coordinate"):
        CondExp(Obs("Y"), ("Z", "Z"))


def test_conditioning_on_an_event_has_its_own_node_and_open_obligation():
    """EventCondExp closes the missing constructor without changing CondExp."""
    from autoeif.symbols import Expectation as SE

    Y = sp.Symbol("Y", real=True)
    A = sp.Symbol("A", real=True)
    node = from_sympy(SE(Y, sp.Eq(A, 1)))
    assert node == EventCondExp(Obs("Y"), (("A", Const(F(1))),))
    assert not isinstance(node, CondExp)
    sigma = CondExp(Obs("Y"), ("A",))
    assert serialize(node) != serialize(sigma)
    assert candidate_hash(node) != candidate_hash(sigma)
    required = obligations(node)
    assert len(required) == 1
    assert "positivity/overlap" in required[0]
    assert "not discharged" in required[0]
    assert obligations(sigma) == ()
    assert candidate_hash(from_sympy(to_sympy(node))) == candidate_hash(node)


def test_conditioning_on_a_derived_quantity_is_refused():
    from autoeif.symbols import Expectation as SE

    Y = sp.Symbol("Y", real=True)
    Z = sp.Symbol("Z", real=True)
    with pytest.raises(
            UnsupportedConstruct,
            match="is not a declared observation coordinate"):
        from_sympy(SE(Y, Z ** 2))


def test_scope_is_lexical_and_the_star_convention_is_enforced():
    """A conditioning symbol from the wrong scope would mean conditioning on an
    enclosing observation, which this node does not model."""
    from autoeif.symbols import Expectation as SE

    Y = sp.Symbol("Y", real=True)
    Z = sp.Symbol("Z", real=True)
    Zs = sp.Symbol("Z_star", real=True)
    # Top level: the current observation is starred.
    assert from_sympy(SE(Y, Zs)) == CondExp(Obs("Y"), ("Z",))
    with pytest.raises(UnsupportedConstruct,
                       match="appears at the top level"):
        from_sympy(SE(Y, Z))
    # Inside an expectation body: it is the integration variable.
    assert from_sympy(SE(SE(Y, Z))) == Expectation(CondExp(Obs("Y"), ("Z",)))
    with pytest.raises(UnsupportedConstruct,
                       match="appears inside an expectation body"):
        from_sympy(SE(SE(Y, Zs)))


def test_sympy_round_trip_preserves_the_node():
    node = _ecv_candidate()
    back = from_sympy(to_sympy(node), param_names={"psi_plug"})
    assert back == node
    assert candidate_hash(back) == candidate_hash(node)


def test_renaming_a_coordinate_changes_the_candidate():
    """Coordinate names are part of the mathematical content, not cosmetics."""
    assert candidate_hash(_ecv_candidate(given=("Z",))) != \
        candidate_hash(_ecv_candidate(given=("W",)))


# ---------------------------------------------------------------------------
# Discrete evaluation
# ---------------------------------------------------------------------------
def test_cell_mean_matches_the_written_formula():
    law = three_coord_law()
    node = CondExp(Obs("Y"), ("Z", "W"))
    for pt in law.support:
        obs = dict(zip(law.coords, pt))
        num = sum((p * q[0] for q, p in zip(law.support, law.probs)
                   if q[1] == obs["Z"] and q[2] == obs["W"]), F(0))
        den = sum((p for q, p in zip(law.support, law.probs)
                   if q[1] == obs["Z"] and q[2] == obs["W"]), F(0))
        assert eval_ir(node, obs, law) == num / den


def test_tower_property_holds_numerically():
    """E[E[Y | Z, W] | Z] = E[Y | Z], computed rather than assumed."""
    law = three_coord_law()
    inner = CondExp(Obs("Y"), ("Z", "W"))
    outer = CondExp(inner, ("Z",))
    direct = CondExp(Obs("Y"), ("Z",))
    for pt in law.support:
        obs = dict(zip(law.coords, pt))
        assert eval_ir(outer, obs, law) == eval_ir(direct, obs, law)


def test_tower_property_down_to_the_unconditional_mean():
    law = three_coord_law()
    assert eval_ir(Expectation(CondExp(Obs("Y"), ("Z",))), {}, law) == \
        eval_ir(Expectation(Obs("Y")), {}, law)


def test_a_zero_mass_cell_is_a_domain_failure_not_a_value():
    """Values on a null cell are version choices, not identified."""
    law = _law(("Y", "Z"), [((0, 0), F(1, 2)), ((1, 0), F(1, 2))], "z-only-0")
    node = CondExp(Obs("Y"), ("Z",))
    assert eval_ir(node, {"Y": F(0), "Z": F(0)}, law) == F(1, 2)
    with pytest.raises(ZeroMassCell) as exc:
        eval_ir(node, {"Y": F(0), "Z": F(7)}, law)
    assert "not identified" in str(exc.value)


def test_conditioning_on_a_coordinate_the_law_does_not_have_is_an_error():
    law = correlated_law()
    with pytest.raises(KeyError, match="is not a coordinate of the law"):
        eval_ir(CondExp(Obs("Y"), ("Q",)), {"Y": F(0), "Z": F(0)}, law)


# ---------------------------------------------------------------------------
# The continuous backend, an INDEPENDENT implementation
# ---------------------------------------------------------------------------
def test_continuous_backend_agrees_with_the_written_conditional_integral():
    """A known joint density, integrated explicitly, against nested quadrature.

    f(y, z) ∝ 1 + y·z on [−1,1]², so E[Y | Z = z] = (z/3) / 1 = z/3 exactly
    (the normalising constants cancel). No model is fitted anywhere.
    """
    import numpy as np

    from autoeif.numeric_continuous import build_law, eval_ir_continuous

    law = build_law(("Y", "Z"), [(-1.0, 1.0)] * 2,
                    lambda pts: 1.0 + pts[:, 0] * pts[:, 1], nodes=16,
                    label="tilted")
    law = law.reweighted(law.weights / law.mass, "tilted")
    got = eval_ir_continuous(CondExp(Obs("Y"), ("Z",)), law)
    want = law.col("Z") / 3.0
    assert np.max(np.abs(got - want)) < 1e-10


def test_continuous_backend_keeps_the_node_a_function():
    import numpy as np

    from autoeif.numeric_continuous import build_law, eval_ir_continuous

    law = build_law(("Y", "Z"), [(-1.0, 1.0)] * 2,
                    lambda pts: 1.0 + pts[:, 0] * pts[:, 1], nodes=12)
    law = law.reweighted(law.weights / law.mass, "tilted")
    got = eval_ir_continuous(CondExp(Obs("Y"), ("Z",)), law)
    assert np.ptp(got) > 0.1, "the conditional expectation came out constant"


# ---------------------------------------------------------------------------
# Lean rendering
# ---------------------------------------------------------------------------
def test_lean_rendering_uses_condExp_and_applies_it():
    from autoeif.formal.lean_codegen import lean_expr

    term = lean_expr(CondExp(Obs("Y"), ("Z",)))
    assert "P[fun" in term and "| (MeasurableSpace.comap" in term
    # Applied to the current observation: a bare `P[…|m]` is a FUNCTION and
    # would be a type error waiting to happen wherever a real is expected.
    assert term.rstrip().endswith("ω)")
    assert "(Z ω')" in term


def test_lean_rendering_distinguishes_conditioning_sets():
    from autoeif.formal.lean_codegen import lean_expr

    one = lean_expr(CondExp(Obs("Y"), ("Z",)))
    two = lean_expr(CondExp(Obs("Y"), ("Z", "W")))
    assert one != two
    assert "(W ω'), (Z ω')" in two or "(Z ω'), (W ω')" in two


def test_lean_rendering_is_deterministic():
    from autoeif.formal.lean_codegen import lean_expr

    node = _ecv_candidate()
    assert lean_expr(node) == lean_expr(node)


CONDEXP_LEAN = ("condExp_affinePath", "condExp_residual_score",
                "hasDerivAt_condExp_ratio", "hasDerivAt_condExp_path_pointwise",
                "residual_condExp_eq_zero", "residual_orthogonal",
                "condExp_one_add_smul")


def test_the_lean_condexp_lemma_file_declares_what_it_claims():
    """Runs without Lean: a rename must not silently empty the formal claim."""
    from pathlib import Path

    from autoeif.formal.runner import _scan_source

    src = (Path(__file__).resolve().parents[1] / "lean" / "proofs"
           / "CondExpPath.lean").read_text(encoding="utf-8")
    assert _scan_source(src) is None, _scan_source(src)
    for thm in CONDEXP_LEAN:
        assert f"theorem {thm}" in src, f"{thm} missing"
        assert f"#print axioms {thm}" in src, f"no axiom print for {thm}"


def _condexp_lean_source():
    from pathlib import Path

    return (Path(__file__).resolve().parents[1] / "lean" / "proofs"
            / "CondExpPath.lean").read_text(encoding="utf-8")


def _scope_block(src: str) -> str:
    """The `SCOPE AND LIMITS.` section of the file header."""
    m = re.search(r"SCOPE AND LIMITS\.(.*?)^-/", src,
                  flags=re.S | re.M)
    return m.group(1) if m else ""


#: Objects the scope block must NAME, with why each one matters. Naming the
#: objects rather than matching a form of words keeps the check sensitive: a
#: phrase-matching guard on `PsiDeriv.lean` misses most mutations and goes red
#: on an honest improvement, while naming the objects catches each mutation.
_SCOPE_MUST_NAME = (
    ("affinePath", "the single path class every result here is proved for"),
    ("PathwiseDifferentiableAt", "the class they are NOT proved for"),
    ("QMD", "the path family the stronger statement quantifies over"),
    # "bounded" alone is not enough: the path-class bullet also says it, so a
    # deleted integrand caveat would still satisfy the check. Name the case
    # that is EXCLUDED instead.
    ("unbounded", "the case the boundedness restriction on the integrand rules out"),
    ("hasDerivAt_condExp_ratio",
     "the theorem whose reading is limited to a closed form at fixed ω"),
    ("differentiation under the integral",
     "the analytic step between this file and the acceptance case"),
    ("m_P(Z)", "the acceptance-case functional this file does not close"),
    ("certificate", "that none of this is wired into a generated proof"),
)


def test_the_lean_condexp_file_states_what_it_does_not_establish():
    """Scope discipline. The density-path rule here differentiates a CLOSED
    FORM at a fixed ω; it is not a derivative of the functional, because
    nothing here interchanges it with the outer integral. The file must say so
    rather than let a reader infer the acceptance case is formally closed.

    **The text is the contract here**, deliberately: this file ships no
    certificate, so the only thing standing between a reader and an overclaim
    is the header. That is why the check asserts the caveat *names the
    objects* — the path class, the theorem, the missing analytic step, the
    functional — instead of matching phrases like `"ONE PATH CLASS"`, which a
    rewrite that said the same thing better would break and an edit that
    deleted the substance around them would not.
    """
    src = _condexp_lean_source()
    block = _scope_block(src)
    assert block, "the header has no `SCOPE AND LIMITS.` section"
    # Whitespace-normalised: a caveat must not stop counting because the
    # paragraph was rewrapped.
    low = re.sub(r"\s+", " ", block).lower()
    for obj, why in _SCOPE_MUST_NAME:
        assert obj.lower() in low, (
            f"the scope block does not name {obj!r} — {why}"
        )
    # A caveat about a theorem that no longer exists is an empty caveat: a
    # rename must break this rather than leave prose pointing at nothing.
    for thm in CONDEXP_LEAN:
        if thm in block:
            assert f"theorem {thm}" in src, (
                f"the scope block discusses {thm}, which the file no longer declares"
            )
    # The blacklist stays deliberately short: it forbids claims that are FALSE,
    # never accurate prose (a blacklist that punishes honest statements
    # trains people to write vague ones).
    for overclaim in ("closes the gap", "gap is closed",
                      "the acceptance case is proved"):
        assert overclaim not in src, f"overclaim: {overclaim!r}"


# ---------------------------------------------------------------------------
# The acceptance case Ψ(P) = E[(Y − m_P(Z))²]
# ---------------------------------------------------------------------------
def test_psi_evaluator_computes_the_expected_conditional_variance():
    spec = _spec_ecv()
    psi = psi_evaluator(spec)
    law = correlated_law()
    # Within each Z stratum Y is uniform on two adjacent integers, so the
    # conditional variance is 1/4 in both; Ψ = 1/4.
    assert psi(law) == F(1, 4)
    # …and it is NOT the marginal variance, which is 1/2 here.
    ys = [pt[0] for pt in law.support]
    m = sum((p * y for p, y in zip(law.probs, ys)), F(0))
    marginal = sum((p * (y - m) ** 2 for p, y in zip(law.probs, ys)), F(0))
    assert marginal == F(1, 2) != psi(law)


@pytest.mark.parametrize("law_factory", [correlated_law, heteroskedastic_law])
def test_acceptance_case_survives_discrete_falsification(law_factory):
    spec = _spec_ecv()
    res = verify_candidate(spec, _ecv_candidate(), laws=[law_factory()])
    assert res.status == "PASS", res.to_dict()
    assert res.n_directions > 0
    assert res.max_derivative_error < 1e-6


def test_acceptance_case_with_the_wrong_conditioning_set_is_refuted():
    """A wrong conditioning set must FAIL."""
    law = three_coord_law()
    spec = _spec_ecv(given=("Z",), coords=("Y", "Z", "W"))
    wrong = _ecv_candidate(given=("W",))
    res = verify_candidate(spec, wrong, laws=[law])
    assert res.status == "FAIL", res.to_dict()


def test_acceptance_case_with_a_frozen_nuisance_is_refuted():
    """Replacing E[Y|Z] by the unconditional E[Y] is the classic mistake: it is
    the same formula with the conditioning dropped, and it must not pass."""
    law = correlated_law()
    spec = _spec_ecv()
    resid = Add((Obs("Y"), Mul((Const(F(-1)), Expectation(Obs("Y"))))))
    frozen = Add((Pow(resid, 2), Mul((Const(F(-1)), ScalarParam("psi_plug")))))
    res = verify_candidate(spec, frozen, laws=[law])
    assert res.status == "FAIL", res.to_dict()


def test_acceptance_case_missing_the_centring_term_is_refuted():
    law = correlated_law()
    spec = _spec_ecv()
    resid = Add((Obs("Y"), Mul((Const(F(-1)), CondExp(Obs("Y"), ("Z",))))))
    res = verify_candidate(spec, Pow(resid, 2), laws=[law])
    assert res.status == "FAIL", res.to_dict()


def test_acceptance_case_on_a_three_coordinate_law():
    """The conditioning set is a strict subset of the observation."""
    spec = _spec_ecv(given=("Z",), coords=("Y", "Z", "W"))
    res = verify_candidate(spec, _ecv_candidate(given=("Z",)),
                           laws=[three_coord_law()])
    assert res.status == "PASS", res.to_dict()


def _continuous_run(candidate, label="correlated"):
    """Run the continuous verifier on one reference law.

    `psi_plug` is the value of Ψ AT THE BASE LAW, so it is resolved per law
    rather than passed as a fixed number: φ is the influence function at P, and
    its centring constant must not move when the law is perturbed.
    """
    from autoeif.numeric_continuous import (
        default_continuous_laws,
        psi_evaluator_continuous,
        verify_candidate_continuous,
    )

    spec = _spec_ecv()
    law = next(l for l in default_continuous_laws(spec, nodes=24)
               if l.label == label)
    psi0 = psi_evaluator_continuous(spec)(law)
    return verify_candidate_continuous(spec, candidate, laws=[law],
                                       params={"psi_plug": psi0})


def test_acceptance_case_survives_continuous_falsification():
    """The `correlated` reference density is the one that exercises the
    conditional node; a product law would be passed by a candidate that had
    collapsed E[Y|Z] to E[Y]."""
    res = _continuous_run(_ecv_candidate())
    assert res.status == "PASS", res.to_dict()
    assert res.n_directions > 0


def test_continuous_falsification_refutes_the_frozen_nuisance():
    resid = Add((Obs("Y"), Mul((Const(F(-1)), Expectation(Obs("Y"))))))
    frozen = Add((Pow(resid, 2), Mul((Const(F(-1)), ScalarParam("psi_plug")))))
    res = _continuous_run(frozen)
    assert res.status != "PASS", res.to_dict()


def test_discrete_and_continuous_backends_agree_on_the_same_node():
    """Two independent implementations of one specification.

    The discrete one groups exactly-rational support points; the continuous one
    integrates a fibre of a tensor quadrature rule. A law that is a product of
    two-point marginals is representable in both, so they can be compared.
    """
    import numpy as np

    from autoeif.numeric_continuous import build_law, eval_ir_continuous

    # A piecewise-constant density on [−1,1]² that puts its mass on the four
    # quadrant centres in the same proportions as the discrete law below.
    def dens(pts):
        y, z = pts[:, 0], pts[:, 1]
        return np.where(z < 0,
                        np.where(y < 0, 3.0, 1.0),
                        np.where(y < 0, 1.0, 3.0))

    claw = build_law(("Y", "Z"), [(-1.0, 1.0)] * 2, dens, nodes=8,
                     breaks=[[0.0], [0.0]], label="quadrants")
    claw = claw.reweighted(claw.weights / claw.mass, "quadrants")
    cvals = eval_ir_continuous(CondExp(Obs("Y"), ("Z",)), claw)

    # The discrete analogue: Y ∈ {−1/2, 1/2} at the quadrant centres.
    dlaw = _law(("Y", "Z"),
                [((F(-1, 2), F(-1, 2)), F(3, 8)), ((F(1, 2), F(-1, 2)), F(1, 8)),
                 ((F(-1, 2), F(1, 2)), F(1, 8)), ((F(1, 2), F(1, 2)), F(3, 8))],
                "quadrants")
    node = CondExp(Obs("Y"), ("Z",))
    dneg = float(eval_ir(node, {"Y": F(0), "Z": F(-1, 2)}, dlaw))
    dpos = float(eval_ir(node, {"Y": F(0), "Z": F(1, 2)}, dlaw))

    zs = claw.col("Z")
    assert abs(float(cvals[zs < 0][0]) - dneg) < 1e-9
    assert abs(float(cvals[zs > 0][0]) - dpos) < 1e-9


# ---------------------------------------------------------------------------
# The evaluated-at-the-observation spelling, and the guard that keeps it narrow
# ---------------------------------------------------------------------------
def _sym(name):
    return sp.Symbol(name, real=True)


def test_the_evaluated_conditional_form_is_the_same_node():
    """`E[g | Z = z*]` IS `E[g | sigma(Z)]` evaluated at the observation.

    AutoEIF's recogniser writes a conditional expectation that has already been
    applied to the current observation as `Eq(Z, Z_star)`, because `z*` is the
    star symbol for that very coordinate of that very observation. That is the
    random function at a point, not an event the analyst chose — so it must
    canonicalise to the SAME node as the bare-star spelling, with the same
    hash. A bridge that produced a second object for one input formula would
    defeat the point of having a canonical IR.
    """
    from autoeif.symbols import Expectation as SE

    Y, Z, Zs = _sym("Y"), _sym("Z"), _sym("Z_star")
    via_eq = from_sympy(SE(Y, sp.Eq(Z, Zs)))
    via_star = from_sympy(SE(Y, Zs))
    assert via_eq == CondExp(Obs("Y"), ("Z",))
    assert via_eq == via_star
    assert candidate_hash(via_eq) == candidate_hash(via_star)
    # Argument order inside the Eq is cosmetic.
    assert from_sympy(SE(Y, sp.Eq(Zs, Z))) == via_eq


def test_the_two_spellings_may_be_mixed_across_conditioners():
    from autoeif.symbols import Expectation as SE

    Y, Z, W = _sym("Y"), _sym("Z"), _sym("W")
    Zs, Ws = _sym("Z_star"), _sym("W_star")
    want = CondExp(Obs("Y"), ("W", "Z"))
    assert from_sympy(SE(Y, sp.Eq(Z, Zs), sp.Eq(W, Ws))) == want
    assert from_sympy(SE(Y, sp.Eq(Z, Zs), Ws)) == want


@pytest.mark.parametrize("label,cond,coordinate,level", [
    ("literal level", lambda: sp.Eq(_sym("A"), 1), "A", Const(F(1))),
    # Another coordinate's value is a level, not a sigma-algebra spelling.
    ("cross coordinate", lambda: sp.Eq(_sym("Z"), _sym("W_star")),
     "Z", Obs("W")),
    ("offset", lambda: sp.Eq(_sym("Z"), _sym("Z_star") + 1),
     "Z", Add((Obs("Z"), Const(F(1))))),
])
def test_event_conditioning_is_encoded_without_coercing_the_event(
        label, cond, coordinate, level):
    """An event is encoded as its own node, distinct from a sigma-algebra node."""
    from autoeif.symbols import Expectation as SE

    node = from_sympy(SE(_sym("Y"), cond()))
    assert node == EventCondExp(Obs("Y"), ((coordinate, level),)), label
    assert not isinstance(node, CondExp), label
    sigma = CondExp(Obs("Y"), (coordinate,))
    assert serialize(node) != serialize(sigma), label
    assert candidate_hash(node) != candidate_hash(sigma), label
    required = obligations(node)
    assert len(required) == 1, label
    assert "positivity/overlap" in required[0], label
    assert "not discharged" in required[0], label


def test_an_event_with_an_undeclared_free_level_is_still_refused():
    """Adding an event constructor does not admit unknown free symbols."""
    from autoeif.symbols import Expectation as SE

    with pytest.raises(UnsupportedConstruct, match="derivation bug"):
        from_sympy(SE(_sym("Y"), sp.Eq(_sym("A"), _sym("a"))))


def test_the_mar_shape_keeps_event_and_sigma_conditions_separate():
    """A valid sigma-algebra conditioner must not launder the selection event."""
    from autoeif.symbols import Expectation as SE

    node = from_sympy(SE(_sym("Y"), sp.Eq(_sym("R"), 1), _sym("Z_star")))
    assert node == EventCondExp(Obs("Y"), (("R", Const(F(1))),), ("Z",))
    assert not isinstance(node, CondExp)
    assert candidate_hash(node) != candidate_hash(CondExp(Obs("Y"), ("R", "Z")))
    assert candidate_hash(node) != candidate_hash(
        EventCondExp(Obs("Y"), (("R", Const(F(0))),), ("Z",)))
    required = obligations(node)
    assert len(required) == 1
    assert "P(R = level) > 0" in required[0]
    assert "not discharged" in required[0]


def test_the_evaluated_form_is_refused_inside_an_expectation_body():
    """Inside a body the current observation IS the integration variable, so a
    star symbol there would condition on an ENCLOSING observation."""
    from autoeif.symbols import Expectation as SE

    Y, Z, Zs = _sym("Y"), _sym("Z"), _sym("Z_star")
    with pytest.raises(UnsupportedConstruct) as exc:
        from_sympy(SE(SE(Y, sp.Eq(Z, Zs))))
    assert "ENCLOSING observation" in str(exc.value)


def test_the_acceptance_case_runs_end_to_end_from_a_json_spec():
    """The acceptance case, through the front door: typed spec -> derivation ->
    canonical IR -> both independent numerical layers.

    This is what the conditional node was for. The derivation emits the inner
    conditional mean in the bound scope (`E[Y | Z]`) and the outer one already
    evaluated at the observation (`E[Y | Z = Z*]`); both canonicalise to the one
    `CondExp` node, which is why the IR below carries a single serialisation
    for them.
    """
    from autoeif.pipeline import run

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expected_conditional_variance",
                     "of": "Y", "given": "Z"},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
    })
    out = run(spec, skip_formal=True)
    assert out.verdict == "NUMERICALLY_VERIFIED_ONLY", out.verdict
    assert "(E| (Z) (obs Y))" in out.candidate_ir, out.candidate_ir
    assert out.numerical.status == "PASS", out.numerical.to_dict()
    assert out.numerical_continuous.status == "PASS", \
        out.numerical_continuous.to_dict()
