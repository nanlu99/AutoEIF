"""Integral linearity: decomposition, emission, and what it does *not* unlock.

The representer template closes `φ = h − ∫h` with `ring` alone, which
treats every `∫…` as an opaque atom. That only works when the candidate's
centring is literally the single atom `E[h]`. Covariance distributes it
(`−E[YZ] + 2E[Y]E[Z]`), so the two sides sit over different atoms and `ring`
alone cannot produce a certificate.

`autoeif.formal.integral_linearity` closes that gap by *generating a Lean
theorem* for each decomposable expectation body, proved from Mathlib's
`integral_add` / `integral_const_mul` / `integral_const`. The tests below check
three separate things:

1. the decomposition is mathematically right (pure Python);
2. the integrability side conditions surface as assumptions rather than being
   silently assumed;
3. the extra proving power did not make the template able to certify a *wrong*
   candidate — the only way generated linearity could be dangerous.
"""
from __future__ import annotations

from fractions import Fraction

import pytest
from _adversarial import assert_lean_refused

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.integral_linearity import (
    decompose,
    distinct_kernels,
    distributed_integral,
    expectation_bodies,
    is_omega_free,
    is_trivial,
    linearity_artifact,
)
from autoeif.formal.routes import RepresenterFullTangent, representer_for
from autoeif.ir import (
    Add,
    Const,
    Expectation,
    Mul,
    Obs,
    Pow,
    ScalarParam,
    from_sympy,
    serialize,
)
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

Y, Z = Obs("Y"), Obs("Z")
EY, EZ = Expectation(Y), Expectation(Z)


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


COV_SPEC = {
    "estimand": {"kind": "covariance", "of": "Y", "other": "Z"},
    "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
}


# ---------------------------------------------------------------------------
# ω-dependence
# ---------------------------------------------------------------------------
def test_expectation_is_omega_free():
    """`E[Y]` is a number. Its binder shadows the outer ω, so it factors out."""
    assert is_omega_free(EY)
    assert not is_omega_free(Y)
    assert not is_omega_free(Mul((EY, Y)))
    assert is_omega_free(Mul((EY, EZ)))
    assert is_omega_free(Const(Fraction(3)))
    assert is_omega_free(ScalarParam("psi"))
    assert is_omega_free(Pow(EY, 2))
    assert not is_omega_free(Pow(Y, 2))


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------
def test_decompose_splits_coefficient_from_kernel():
    h = Mul((EY, Const(Fraction(-1)), Z))
    (s,) = decompose(h)
    assert s.kernel == Z
    assert is_omega_free(s.coeff)


def test_decompose_constant_summand_has_no_kernel():
    """A summand free of ω integrates to itself, because P is a probability."""
    (s,) = decompose(Pow(EY, 2))
    assert s.kernel is None
    assert s.coeff == Pow(EY, 2)


def test_covariance_representer_distributes_correctly():
    """∫(YZ − E[Y]Z − E[Z]Y) = E[YZ] − 2E[Y]E[Z]."""
    h = representer_for(_spec(COV_SPEC))
    kernels = {serialize(k) for k in distinct_kernels(h)}
    assert kernels == {"(obs Y)", "(obs Z)", "(* (obs Y) (obs Z))"}

    dist = distributed_integral(h)
    # Every ω-dependent piece is under its own expectation, and nothing
    # outside an expectation mentions an observation coordinate.
    assert is_omega_free(dist)
    assert serialize(Expectation(Mul((Y, Z)))) in serialize(dist)


def test_distributed_integral_of_an_atom_is_that_atom():
    assert distributed_integral(Y) == Mul((Const(Fraction(1)), EY))
    assert is_trivial(Y)
    assert not is_trivial(Add((Y, Z)))


def test_expectation_bodies_finds_nested_atoms():
    node = Add((Mul((Const(Fraction(2)), EY, EZ)), Expectation(Mul((Y, Z)))))
    bodies = {serialize(b) for b in expectation_bodies(node)}
    assert bodies == {"(obs Y)", "(obs Z)", "(* (obs Y) (obs Z))"}


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------
def test_no_lemma_is_emitted_when_none_is_needed():
    """A representer that is already a single atom needs no linearity step.

    `rw []` is a Lean syntax error, so the template must be able to degenerate
    back to the plain `ring` proof.
    """
    art = linearity_artifact(Y, coord="Y")
    assert art.n_lemmas == 0
    assert art.rw_chain == ""
    assert art.source == ""


def test_scan_targets_do_not_get_their_own_lemma():
    """The candidate is never integrated — only the `E[·]` atoms inside it are.

    Emitting `∫ candidate` would state a theorem about an integral that does not
    occur anywhere in the goal, and the `rw` would fail.
    """
    h = representer_for(_spec(COV_SPEC))
    cand = Add((Mul((Y, Z)), Mul((Const(Fraction(-1)), Expectation(Mul((Y, Z)))))))
    art = linearity_artifact(h, scan=(cand,), coord="Y Z")
    # Exactly one body needs splitting: h itself. `E[YZ]` is already an atom.
    assert art.n_lemmas == 1


def test_integrability_hypotheses_are_surfaced_not_assumed():
    """Linearity's side conditions must appear as stated assumptions."""
    h = representer_for(_spec(COV_SPEC))
    art = linearity_artifact(h, coord="Y Z")
    assert art.n_lemmas == 1
    assert len(art.assumptions) == 3
    assert all("integrable" in a.lower() for a in art.assumptions)
    # And they must say they constrain the model, not the candidate — an
    # assumption about the candidate would be circular.
    assert all("not" in a and "candidate" in a for a in art.assumptions)
    for name in ("hk0", "hk1", "hk2"):
        assert name in art.hyp_binders
        assert name in art.hyp_args


def test_generated_lemma_never_mentions_the_candidate():
    """The linearity step is about `h`. If it mentioned φ it could be circular."""
    spec = _spec(COV_SPEC)
    h = representer_for(spec)
    art = linearity_artifact(h, coord="Y Z")
    # The prose docstring explains the trust boundary and says the word; the
    # Lean *code* must not, or the lemma could depend on what it certifies.
    code = art.source.split("-/", 1)[1]
    assert "candidate" not in code
    assert "sorry" not in art.source
    assert "axiom" not in art.source


def test_route_carries_linearity_assumptions_into_the_artifact(tmp_path):
    spec = _spec(COV_SPEC)
    cand = from_sympy(
        run(spec, artifact_dir=tmp_path, skip_formal=True).candidate_sympy
    )
    art = RepresenterFullTangent().generate(spec, cand)
    integrability = [a for a in art.assumptions if "P-integrable" in a]
    assert len(integrability) == 3, art.assumptions
    assert "linint0" in art.source


# ---------------------------------------------------------------------------
# End to end: the covariance
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def covariance_formal_baseline(tmp_path_factory):
    """Accepted control for the mutation test below: the honest covariance
    candidate, through the same `run(...)`, really does get a certificate."""
    r = run(_spec(COV_SPEC), artifact_dir=tmp_path_factory.mktemp("cov-ok"))
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    return r


@lean_available
def test_covariance_is_formally_verified(covariance_formal_baseline):
    """Cov(Y, Z) is formally verified through generated integral linearity."""
    res = covariance_formal_baseline
    assert res.formal.status == "VERIFIED"
    assert "sorryAx" not in res.formal.axioms


@lean_available
@pytest.mark.parametrize("perturb", ["drop_center", "sign_flip", "scale"])
def test_wrong_covariance_candidate_is_still_rejected(
        perturb, tmp_path, covariance_formal_baseline):
    """Linearity gives the template more power. It must not be power to prove
    anything: a corrupted candidate must still fail to compile.

    `verdict is not FORMALLY_VERIFIED` alone would also
    hold if the mutant never reached Lean, or if the linearity lemmas failed to
    emit for the mutant so that a *different* proof was attempted.
    `assert_lean_refused` requires the same route as the control, an artifact
    quoting the mutant's own hash, and a non-zero `lean` exit.
    """
    import sympy as sp

    good = covariance_formal_baseline.candidate_sympy
    bad = {
        "drop_center": good + sp.sympify("Expectation(Y*Z)"),
        "sign_flip": good - 4 * sp.Symbol("Y_star") * sp.sympify("Expectation(Z)"),
        "scale": 2 * good,
    }[perturb]
    res = run(_spec(COV_SPEC), artifact_dir=tmp_path,
              candidate_override=from_sympy(bad))
    assert_lean_refused(res, covariance_formal_baseline, perturb)
