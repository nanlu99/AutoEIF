"""The hand-written Lean lemmas must keep checking, with no `sorry`.

These are not generated artifacts, so nothing else in the suite would notice if
one of them rotted against a StatLean or mathlib bump. They are load-bearing:

* ``PsiDeriv.lean``  differentiates Ψ along BOUNDED AFFINE paths,
  in the linear case and — through the tower property — for the iterated mean.
  It does **not** close the Ψ → representer step. Its admissibility hypothesis
  must not be quantified over all real ``t``: that forces the score to vanish
  identically, so the statement would compile, with clean axioms, and establish
  nothing. ``forall_t_pos_forces_zero`` is that degeneracy as a theorem, and
  ``test_the_vacuous_hypothesis_cannot_return`` below is the guard.
* ``Contrast.lean``  is the contrast route: the generic lemma that
  turns two certified estimands into a certified linear combination, which is
  what the ATE needs.
* ``CondExpPath.lean``  makes a conditional expectation a function of the
  measure along the density path.
* ``FactorizedTangent.lean``  proves the block decomposition of the factorised
  tangent space.

They are fed through ``check_artifact``, the same entry point generated
certificates use, so they face the same trust conditions: no ``sorry``, no
bespoke ``axiom``, and an axiom set that is reported rather than assumed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    _scan_source,
    check_artifact,
    parse_axioms,
)

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

PROOFS = Path(__file__).resolve().parents[1] / "lean" / "proofs"

#: file -> the theorems whose ``#print axioms`` line must be present and clean.
HAND_PROOFS = {
    "PsiDeriv.lean": (
        "AutoEIF.PsiDeriv.forall_t_pos_forces_zero",
        "AutoEIF.PsiDeriv.affine_density_pos",
        "AutoEIF.PsiDeriv.affinePath_isProbabilityMeasure",
        "AutoEIF.PsiDeriv.psiMean_affine",
        "AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine",
        # `affinePath_zero` is what collapses the product rule's base-point
        # factors to baseline moments; without it a composed derivative would
        # have to ASSUME the baseline value, which is the frozen-mean error.
        "AutoEIF.PsiDeriv.affinePath_zero",
        "AutoEIF.PsiDeriv.psiMean_affinePath_zero",
        # The tower property, and the iterated mean differentiated through
        # it. `Ψ = E[Y]` for E[E[Y|Z]] is a THEOREM here, not a Python rewrite.
        "AutoEIF.PsiDeriv.psiIterated_eq_psiMean",
        "AutoEIF.PsiDeriv.psiIterated_hasDerivAt_affine",
        # The instantiated example. A name check cannot tell a real theorem
        # from a vacuous one, so the statements are exercised on an actual
        # probability space with a nonzero score and a nonzero derivative.
        "AutoEIF.PsiDeriv.Example.coin_hasDerivAt",
        "AutoEIF.PsiDeriv.Example.coin_path_isProbabilityMeasure",
    ),
    "Contrast.lean": (
        "AutoEIF.Contrast.isEfficientInfluenceFunction_sub",
        "AutoEIF.Contrast.isEfficientInfluenceFunction_add",
        "AutoEIF.Contrast.isEfficientInfluenceFunction_smul",
        "AutoEIF.Contrast.isEfficientInfluenceFunction_linear_combination",
    ),
    # `condExp_affinePath` is the one that makes a conditional expectation a
    # function OF THE MEASURE — conditional Bayes along the density path — which
    # is what the pointwise derivative rule is assembled from.
    "CondExpPath.lean": (
        "AutoEIF.CondExpPath.condExp_affinePath",
        "AutoEIF.CondExpPath.condExp_residual_score",
        "AutoEIF.CondExpPath.hasDerivAt_condExp_path_pointwise",
        "AutoEIF.CondExpPath.residual_condExp_eq_zero",
        "AutoEIF.CondExpPath.residual_orthogonal",
        # The INSTANTIATED example. Everything above is stated for an arbitrary
        # sub-σ-algebra `m`, and a theorem no interesting object satisfies
        # compiles with clean axioms and says nothing (`PsiDeriv.lean`'s header
        # gives an instance). Four equally likely atoms,
        # independent Z and V, Y = s = Z + V: `mZ_does_not_see_V` proves the
        # conditioning σ-algebra is strictly between ⊥ and the full one,
        # `coin4_condExp_affinePath` instantiates the Bayes formula with BOTH
        # the numerator and the denominator moving, and `coin4_hasDerivAt`
        # gives derivative 1 — not zero.
        "AutoEIF.CondExpPath.Example.mZ_does_not_see_V",
        "AutoEIF.CondExpPath.Example.condExp_Ys_eq_Zc",
        "AutoEIF.CondExpPath.Example.condExp_Ys_sq",
        "AutoEIF.CondExpPath.Example.Ys_mean_zero",
        "AutoEIF.CondExpPath.Example.coin4_condExp_affinePath",
        "AutoEIF.CondExpPath.Example.coin4_hasDerivAt",
    ),
    # `block_sum_eq_centred` is the theorem behind `FactorizedTangent.is_full`, and
    # `exists_nonzero_block_of_not_ae_const` is the non-vacuity argument: the
    # blocks cannot all vanish unless f is a.e. constant.
    "FactorizedTangent.lean": (
        "AutoEIF.FactorizedTangent.inner_eq_zero_of_condExp_eq_zero",
        "AutoEIF.FactorizedTangent.blocks_orthogonal",
        "AutoEIF.FactorizedTangent.block_projection_memBlock",
        "AutoEIF.FactorizedTangent.blocks_orthogonal_of_projections",
        "AutoEIF.FactorizedTangent.block_sum_eq_centred",
        "AutoEIF.FactorizedTangent.exists_nonzero_block_of_not_ae_const",
        "AutoEIF.FactorizedTangent.norm_zero_of_mem_span_other_blocks",
    ),
}


@pytest.mark.parametrize("name,theorems", sorted(HAND_PROOFS.items()))
def test_hand_proof_source_declares_what_it_claims(name, theorems):
    """Runs without Lean. A rename must not silently empty the Lean test."""
    source = (PROOFS / name).read_text(encoding="utf-8")
    assert _scan_source(source) is None, f"{name}: {_scan_source(source)}"
    for thm in theorems:
        short = thm.split(".")[-1]
        assert f"theorem {short}" in source, f"{short} missing from {name}"
        assert f"#print axioms {short}" in source, f"no axiom print for {short}"


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("name,theorems", sorted(HAND_PROOFS.items()))
def test_hand_proof_checks_with_standard_axioms(name, theorems, tmp_path):
    source = (PROOFS / name).read_text(encoding="utf-8")
    # One compile per file; the remaining theorems are read off the same output.
    res = check_artifact(source, theorems[0], tmp_path / name, timeout=1800)
    assert res.status == "VERIFIED", f"{name}: {res.status} — {res.reason}\n{res.stderr}"
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in theorems:
        axioms = parse_axioms(combined, thm)
        assert axioms is not None, f"no `#print axioms` output for {thm}"
        assert not any("sorryAx" in a for a in axioms), f"{thm} depends on sorryAx"
        assert set(axioms) <= STANDARD_AXIOMS, f"{thm} has extra axioms: {axioms}"


# ---------------------------------------------------------------------------
# The vacuous hypothesis cannot return
# ---------------------------------------------------------------------------
def test_the_vacuous_hypothesis_cannot_return():
    """`∀ t ω, 0 ≤ 1 + t·s ω` forces `s ≡ 0`, so any theorem carrying it says
    nothing about a nonzero tangent direction.

    A theorem carrying that hypothesis compiles and reports clean axioms while
    establishing nothing. This is a source-level guard: the admissibility hypothesis
    must be bounded to a neighbourhood of zero, never quantified over all `t`.

    It is deliberately a cheap textual check that runs without Lean. The
    mathematical content is `forall_t_pos_forces_zero`, which the Lean test
    above compiles.
    """
    source = (PROOFS / "PsiDeriv.lean").read_text(encoding="utf-8")
    body = source.split("-/", 1)[1]          # skip the explanatory header
    offenders = [
        line.strip() for line in body.splitlines()
        if "∀ t ω" in line and "0 ≤ 1 + t" in line
    ]
    assert not offenders, (
        "an admissibility hypothesis is quantified over ALL real t, which "
        f"forces the score to vanish: {offenders}"
    )
    # And the degeneracy must still be recorded as a theorem.
    assert "theorem forall_t_pos_forces_zero" in source


#: Phrases that would announce a step this file does not take. Kept as a
#: blacklist because the failure mode is a *claim*, and a claim is made in
#: words; a reader who reads only the header must not come away believing the
#: Ψ → representer step is finished.
#: Only phrases that CANNOT be part of an honest caveat belong here. "every QMD
#: path", for instance, is what `derivative_spec` genuinely quantifies over, so
#: banning it would punish a correct sentence — the blacklist must not become a
#: trap that pushes a later editor into vaguer wording.
_OVERCLAIMS = (
    "closes the gap", "gap is closed", "now a theorem rather",
    "closes §A1", "discharges §A1", "§A1 is closed", "§A1 is now",
    "closes that step", "closes the Ψ", "no longer open", "fully closes",
    "is a model-valid pathwise derivative",
    "implies derivative_spec", "establishes derivative_spec",
)


def test_psideriv_states_the_limit_of_its_path_class():
    """Scope discipline: this file covers ONE path class.

    StatLean's `PathwiseDifferentiableAt.derivative_spec` quantifies over every
    QMD path with score in T. Nothing here bridges the two, so the file must say
    so and must not advertise itself as closing the Ψ → representer step.

    A check for the literal words "is OPEN" would be a slogan test: it would pass
    on any file that contained the phrase and fail on a rewrite that made the
    same point more precisely. What has to hold is the SUBSTANCE, so the assertions below name the objects the caveat
    is about — `derivative_spec`, QMD paths, the absence of a bridge — and the
    local admissibility used in place of the vacuous hypothesis, rather than a form
    of words. The overclaim blacklist is checked as well.
    """
    source = (PROOFS / "PsiDeriv.lean").read_text(encoding="utf-8")

    # The caveat, by the objects it is about rather than by its wording.
    assert "derivative_spec" in source, (
        "PsiDeriv.lean must name the StatLean statement it does NOT establish")
    assert "QMD" in source, (
        "PsiDeriv.lean must say which path class `derivative_spec` quantifies "
        "over, or the restriction to affine paths is invisible")
    assert re.search(r"no theorem here bridges", source), (
        "PsiDeriv.lean must state that affine-path differentiability does not "
        "reach `derivative_spec` and that nothing here bridges the two")
    assert "SCOPE AND LIMITS." in source, (
        "PsiDeriv.lean must keep a block stating what it does not establish")

    # Local admissibility, not the vacuous global hypothesis: the neighbourhood
    # has to be visible in the source, not merely asserted in prose.
    assert "|t| < 1 / M" in source, (
        "the admissibility interval must be explicit; a file without it cannot "
        "be read as covering a genuine neighbourhood of zero")
    assert "theorem forall_t_pos_forces_zero" in source, (
        "the vacuity record must not be dropped")

    # No bespoke axiom may sit beside the theorems: `check_artifact` would
    # reject it, and a source-level check says so without a Lean run.
    assert not re.search(r"(?m)^\s*axiom\s", source), (
        "PsiDeriv.lean must not introduce an axiom")

    for overclaim in _OVERCLAIMS:
        assert overclaim not in source, f"overclaim in PsiDeriv.lean: {overclaim!r}"
