"""The factorised tangent space, and what is actually proved of it.

`compile_factorized` derives `T = ⊕_j T_j` from per-factor statuses. These tests
cover three things.

1. THE DECOMPOSITION BEHAVES. Known factors really exclude directions; an
   all-unrestricted chain really is the nonparametric model; a parametric factor
   really contributes a conditionally centred subspace of its own block; a
   factorisation with a missing parent is refused rather than computed wrongly.
   These are exact rational computations on CORRELATED laws — a product law
   makes every block look orthogonal for the wrong reason.

2. THE ALL-KNOWN EDGE CASE. `compile_factorized` does not reject it saying "no
   estimand is pathwise differentiable in it" (that reason would be wrong): a singleton
   model has no nonconstant submodel, hence no score, hence `T = {0}` — a
   well-defined tangent space on which every functional is trivially
   differentiable with the zero derivative, and whose only influence function is
   `0`. The case is supported, and what it buys is a refusal in the other
   direction: a NONZERO candidate is refuted.

3. THE FORMAL SCOPE IS NOT OVERSTATED. `lean/proofs/FactorizedTangent.lean`
   proves the pieces of the decomposition. It does NOT prove score
   attainability, so a genuinely restricted compiled tangent must still report
   `TANGENT_UNVERIFIED`, and `formal/scope.py`'s `tangent_connection="proved"`
   must still be unreached.
"""
from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import pytest

from autoeif.ir import Add, Const, Mul, Obs, ScalarParam
from autoeif.model_compiler import (
    Factor,
    ModelCompileError,
    compile_factorized,
)
from autoeif.numeric import DiscreteLaw, verify_candidate
from autoeif.projection import inner, project, tangent_diagnostics
from autoeif.spec import EstimandSpec, ModelSpec, ProblemSpec

PROOFS = Path(__file__).resolve().parents[1] / "lean" / "proofs"
LEAN_FILE = PROOFS / "FactorizedTangent.lean"

#: The theorems the compiler's docstring and status text point at. A rename
#: must break this test rather than silently empty the claim.
BLOCK_THEOREMS = (
    "inner_eq_zero_of_condExp_eq_zero",
    "blocks_orthogonal",
    "block_projection_memBlock",
    "blocks_orthogonal_of_projections",
    "telescope",
    "block_sum_eq_centred",
    "exists_nonzero_block_of_not_ae_const",
    "norm_zero_of_mem_span_other_blocks",
)


def correlated_law() -> DiscreteLaw:
    """A law on (X, A, Y) where every coordinate depends on the previous ones.

    Written out rather than generated: the point is that no pair is independent,
    so an orthogonality that holds here holds for the right reason.
    """
    weights = {
        (0, 0, 0): 5, (0, 0, 1): 1, (0, 1, 0): 1, (0, 1, 1): 3,
        (1, 0, 0): 2, (1, 0, 1): 2, (1, 1, 0): 1, (1, 1, 1): 6,
        (2, 0, 0): 1, (2, 0, 1): 4, (2, 1, 0): 3, (2, 1, 1): 1,
    }
    total = sum(weights.values())
    return DiscreteLaw(
        coords=("X", "A", "Y"),
        support=tuple(tuple(F(v) for v in pt) for pt in weights),
        probs=tuple(F(w, total) for w in weights.values()),
        label="correlated-chain",
    )


def chain(*statuses, generators=None):
    """p(X)·p(A|X)·p(Y|X,A) with the given per-factor statuses."""
    gens = generators or {}
    return [
        Factor(of="X", given=(), status=statuses[0],
               generators=tuple(gens.get("X", ()))),
        Factor(of="A", given=("X",), status=statuses[1],
               generators=tuple(gens.get("A", ()))),
        Factor(of="Y", given=("X", "A"), status=statuses[2],
               generators=tuple(gens.get("Y", ()))),
    ]


COORDS = ("X", "A", "Y")


# ---------------------------------------------------------------------------
# The decomposition behaves
# ---------------------------------------------------------------------------
def test_all_unrestricted_chain_is_the_nonparametric_model():
    t = compile_factorized(COORDS, chain("unrestricted", "unrestricted",
                                         "unrestricted"))
    assert t.is_full
    assert not t.is_zero
    assert t.status == "TANGENT_PROVED"
    law = correlated_law()
    # Π_T f must be plain centring, exactly — the telescoping identity.
    for name in COORDS:
        i = law.coords.index(name)
        f = [pt[i] for pt in law.support]
        m = sum((p * v for p, v in zip(law.probs, f)), F(0))
        assert project(t, law, f) == [v - m for v in f]


def test_a_known_factor_shrinks_the_tangent_space():
    law = correlated_law()
    restricted = compile_factorized(COORDS, chain("unrestricted", "known",
                                                  "unrestricted"))
    assert not restricted.is_full
    assert restricted.status == "TANGENT_UNVERIFIED"
    excluded = restricted.excluded_directions(law)
    assert excluded, "a dropped block contributed no excluded direction"
    for label, s in excluded:
        # The excluded direction is nonzero…
        assert inner(law, s, s) != 0, label
        # …and completely invisible to the restricted tangent space.
        assert project(restricted, law, s) == [F(0)] * len(law.support), label


def test_the_excluded_direction_is_orthogonal_to_every_retained_block():
    """The numerical counterpart of `blocks_orthogonal`."""
    law = correlated_law()
    restricted = compile_factorized(COORDS, chain("unrestricted", "known",
                                                  "unrestricted"))
    for _label, s in restricted.excluded_directions(law):
        for _name, proj in restricted.block_projections.items():
            for k in range(len(law.support)):
                probe = [F(0)] * len(law.support)
                probe[k] = F(1)
                assert inner(law, s, proj(law, probe)) == 0


def test_a_known_propensity_is_a_different_model_from_an_unrestricted_one():
    """Same factorisation, one status changed; the spaces must differ."""
    law = correlated_law()
    full = compile_factorized(COORDS, chain("unrestricted", "unrestricted",
                                            "unrestricted"))
    known_a = compile_factorized(COORDS, chain("unrestricted", "known",
                                               "unrestricted"))
    probe = [F(0)] * len(law.support)
    probe[0] = F(1)
    assert project(full, law, probe) != project(known_a, law, probe)


def test_the_compiled_projection_is_a_projection_on_a_correlated_law():
    law = correlated_law()
    for statuses in [("unrestricted",) * 3,
                     ("unrestricted", "known", "unrestricted"),
                     ("known", "unrestricted", "unrestricted")]:
        t = compile_factorized(COORDS, chain(*statuses))
        d = tangent_diagnostics(t, law)
        assert d.ok, (statuses, d.to_dict())


def test_a_parametric_factor_is_centred_within_its_own_block():
    """A parametric factor contributes the span of its score INSIDE the
    block, so its projections must still have zero conditional mean given the
    preceding coordinates."""
    law = correlated_law()
    t = compile_factorized(
        COORDS,
        chain("unrestricted", "parametric", "unrestricted",
              generators={"A": [("a_score", (("A", 1),))]}),
    )
    assert not t.is_full
    proj = t.block_projections["A"]
    from autoeif.projection import conditional_expectation

    for k in range(len(law.support)):
        probe = [F(0)] * len(law.support)
        probe[k] = F(1)
        s = proj(law, probe)
        # E[s | X] = 0 for every stratum of the preceding coordinates.
        assert conditional_expectation(law, s, ("X",)) == [F(0)] * len(law.support)


def test_a_parametric_factor_is_a_proper_subspace_of_its_block():
    law = correlated_law()
    para = compile_factorized(
        COORDS,
        chain("unrestricted", "parametric", "unrestricted",
              generators={"A": [("a_score", (("A", 1),))]}),
    )
    unre = compile_factorized(COORDS, chain("unrestricted", "unrestricted",
                                            "unrestricted"))
    probe = [F(0)] * len(law.support)
    probe[0] = F(1)
    assert project(para, law, probe) != project(unre, law, probe)


def test_a_missing_parent_is_refused_by_name():
    """A strict subset of the preceding coordinates declares a conditional
    independence, whose tangent space is NOT this telescoping sum."""
    factors = [
        Factor(of="X", given=(), status="unrestricted"),
        Factor(of="A", given=("X",), status="unrestricted"),
        Factor(of="Y", given=("A",), status="unrestricted"),   # X missing
    ]
    with pytest.raises(ModelCompileError) as exc:
        compile_factorized(COORDS, factors)
    assert "conditional independence" in str(exc.value)


def test_a_parametric_factor_without_generators_is_refused():
    with pytest.raises(ModelCompileError,
                       match="names no score generators"):
        compile_factorized(COORDS, chain("unrestricted", "parametric",
                                         "unrestricted"))


# ---------------------------------------------------------------------------
# The all-known edge case: T = {0}, with the RIGHT reason
# ---------------------------------------------------------------------------
def test_all_known_factors_compile_to_the_zero_tangent_space():
    t = compile_factorized(COORDS, chain("known", "known", "known"))
    assert t.is_zero
    assert not t.is_full
    assert "T = {0}" in t.describe()
    assert t.status == "TANGENT_STRUCTURAL"


def test_the_all_known_reason_is_the_vacuous_derivative():
    """The all-known case gives the correct reason.

    "No estimand is pathwise differentiable in it" confuses a VACUOUS
    derivative with a MISSING one. On `{0}` every functional is differentiable
    with derivative zero.
    """
    # It does not raise…
    t = compile_factorized(COORDS, chain("known", "known", "known"))
    # …and the reason it gives is the correct one.
    text = " ".join(t.obligations())
    assert "is a tangent space, not a missing one" in text
    assert "identically zero" in text.lower()
    assert "trivially pathwise differentiable" in text
    # The wrong reason must not appear anywhere in the compiled object's own
    # prose.
    assert "no estimand is pathwise differentiable" not in text
    assert "no estimand is pathwise differentiable" not in t.describe()


def test_the_zero_tangent_space_refuses_a_nonzero_candidate():
    """The content of supporting `T = {0}`: 0 is the only element of T, so a
    nonzero candidate cannot be the efficient influence function."""
    spec = ProblemSpec(
        estimand=EstimandSpec(kind="mean", params={"of": "Y"}),
        model=ModelSpec(
            kind="factorized", observation=COORDS,
            factors=tuple(
                (("of", f.of), ("given", f.given), ("status", f.status),
                 ("generators", f.generators))
                for f in chain("known", "known", "known")),
        ),
    )
    law = correlated_law()
    # The nonparametric EIF of E[Y] is Y − ψ; it is NOT in T = {0}.
    nonzero = Add((Obs("Y"), Mul((Const(F(-1)), ScalarParam("psi_plug")))))
    bad = verify_candidate(spec, nonzero, laws=[law])
    assert bad.status == "FAIL", bad.to_dict()
    assert any("identically zero" in f for f in bad.failures)
    # …and the zero candidate is not refuted.
    good = verify_candidate(spec, Const(F(0)), laws=[law])
    assert good.status == "PASS", good.to_dict()
    assert good.n_directions > 0, "a PASS on zero directions is not evidence"


def test_the_zero_tangent_space_reports_what_it_tested():
    spec = ProblemSpec(
        estimand=EstimandSpec(kind="mean", params={"of": "Y"}),
        model=ModelSpec(
            kind="factorized", observation=COORDS,
            factors=tuple(
                (("of", f.of), ("given", f.given), ("status", f.status),
                 ("generators", f.generators))
                for f in chain("known", "known", "known")),
        ),
    )
    res = verify_candidate(spec, Const(F(0)), laws=[correlated_law()])
    assert res.paths == ("zero_tangent_membership",)


# ---------------------------------------------------------------------------
# The formal scope is not overstated
# ---------------------------------------------------------------------------
def test_the_lean_block_file_declares_what_it_claims():
    """Runs without Lean. A rename must not silently empty the Lean test."""
    from autoeif.formal.runner import _scan_source

    src = LEAN_FILE.read_text(encoding="utf-8")
    assert _scan_source(src) is None, _scan_source(src)
    for thm in BLOCK_THEOREMS:
        assert f"theorem {thm}" in src, f"{thm} missing from FactorizedTangent.lean"
        assert f"#print axioms {thm}" in src, f"no axiom print for {thm}"


def test_the_lean_block_file_states_that_attainability_is_open():
    """The decomposition is proved; that these blocks are exactly the MODEL's
    scores is not. The file must say so, because the difference is precisely
    what separates `tangent_connection = "numerically_checked"` from
    `"proved"`."""
    src = LEAN_FILE.read_text(encoding="utf-8")
    assert "SCORE ATTAINABILITY IS OPEN" in src
    for overclaim in ("the tangent space is proved",
                      "tangent_connection = \"proved\"" + " is reached",
                      "closes §7",
                      "closes the attainability gap"):
        assert overclaim not in src, f"overclaim: {overclaim!r}"


def test_a_restricted_compiled_tangent_is_not_promoted():
    """Scope discipline, enforced rather than described."""
    restricted = compile_factorized(COORDS, chain("unrestricted", "known",
                                                  "unrestricted"))
    assert restricted.status == "TANGENT_UNVERIFIED"
    obligations = " ".join(restricted.obligations())
    # what is proved (block orthogonality) and what is open (score attainability) are both named
    assert "`blocks_orthogonal`" in obligations and "(score attainability)" in obligations
    assert "TANGENT_UNVERIFIED" in obligations


def test_no_route_claims_a_proved_tangent_connection():
    """`formal/scope.py` reserves `tangent_connection="proved"` for an actual
    Lean proof that the declared model's tangent space is what the compiler
    says. `FactorizedTangent.lean` proves the DECOMPOSITION, not attainability,
    so nothing may claim it.
    """
    import autoeif.formal.routes as routes

    source = Path(routes.__file__).read_text(encoding="utf-8")
    offenders = [line.strip() for line in source.splitlines()
                 if 'tangent_connection="proved"' in line.replace("'", '"')]
    assert not offenders, (
        "a route claims a proved tangent connection; the Lean proof covers the block "
        f"decomposition, not score attainability: {offenders}"
    )


@pytest.mark.parametrize("statuses", [
    ("unrestricted", "unrestricted", "unrestricted"),
    ("unrestricted", "known", "unrestricted"),
    ("known", "known", "known"),
])
def test_every_compiled_status_is_a_declared_vocabulary_value(statuses):
    from autoeif.model_compiler import TANGENT_STATUSES

    t = compile_factorized(COORDS, chain(*statuses))
    assert t.status in TANGENT_STATUSES
