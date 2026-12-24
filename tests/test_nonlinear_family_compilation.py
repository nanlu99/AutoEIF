"""Ψ compiled from the estimand for NONLINEAR families, and the attacks.

The Ψ→representer gap is closed for functionals that are literally `∫ g dP`;
here it is closed for the families whose Ψ is built out of several moments —
variance, covariance, polynomial moments, ratios — and to the iterated mean,
whose Ψ is `∫ E_Q[Y|Z] dQ` and needs the tower property as a THEOREM rather than
a Python-side rewrite.

The gate for all of it: each of the following must fail **in
formal isolation**, i.e. with `check_artifact` alone and every numerical layer
bypassed.

* swap numerator and denominator representers in a ratio;
* differentiate a variance with a BASELINE-FROZEN mean;
* remove the denominator-nonzero condition from a ratio.

Two families (`ratio_*`, `iterated_mean`) need Mathlib modules that the base
certificate template does not import. `functional_codegen.HOST_EXTRA_IMPORTS`
admits `Deriv.Inv` and the conditional-expectation module, and the hosts splice
`FunctionalBlock.extra_imports` into the import list. The compile tests below
generate each certificate with `HOST_EXTRA_IMPORTS` set explicitly and splice
the block's `extra_imports` into the generated source (`_patched_header`), so
the generated Lean text is compiled as written.
"""
from __future__ import annotations

import functools
from fractions import Fraction

import pytest

from autoeif.formal import functional_codegen as FC
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, Const, Expectation, Mul, Obs, Pow
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _np(*coords):
    return {"kind": "nonparametric", "observation": list(coords)}


VARIANCE = {"estimand": {"kind": "variance", "of": "Y"}, "model": _np("Y")}
COVARIANCE = {"estimand": {"kind": "covariance", "of": "Y", "other": "Z"},
              "model": _np("Y", "Z")}
POLYNOMIAL = {"estimand": {"kind": "polynomial_moment", "terms": [
    {"coeff": 3, "moments": [{"Y": 2}, {"Z": 1}]},
    {"coeff": -1, "moments": [{"Y": 1}, {"Y": 1}, {"Y": 1}]},
    {"coeff": 2, "moments": []}]}, "model": _np("Y", "Z")}
RATIO_MEANS = {"estimand": {"kind": "ratio_of_means", "numerator": "Y",
                            "denominator": "Z"}, "model": _np("Y", "Z")}
RATIO_POLY = {"estimand": {"kind": "ratio_of_polynomials",
                           "numerator": {"terms": [
                               {"coeff": 1, "moments": [{"Y": 1, "Z": 1}]},
                               {"coeff": -1, "moments": [{"Y": 1}, {"Z": 1}]}]},
                           "denominator": {"terms": [
                               {"coeff": 1, "moments": [{"Z": 2}]},
                               {"coeff": -1, "moments": [{"Z": 1}, {"Z": 1}]}]}},
               "model": _np("Y", "Z")}
ITERATED = {"estimand": {"kind": "iterated_mean", "of": "Y", "given": "Z"},
            "model": _np("Y", "Z")}


# ---------------------------------------------------------------------------
# Ψ is read off the SPECIFICATION
# ---------------------------------------------------------------------------
def test_variance_is_the_second_moment_form():
    """`Ψ(Q) = ∫Y²dQ − (∫YdQ)²`, both moments at Q.

    The encoding is fixed. It matters that the second term is a
    PRODUCT OF TWO MOMENTS and not a squared baseline number: that is the only
    reason the product rule has two branches to produce, and therefore the only
    reason the factor 2 in `dΨ(s) = E[Y²s] − 2E[Y]E[Ys]` is derived rather than
    written down.
    """
    poly = FC.moment_polynomial_for(_spec(VARIANCE))
    assert poly.terms == (
        (Fraction(1), (Pow(Obs("Y"), 2),)),
        (Fraction(-1), (Obs("Y"), Obs("Y"))),
    )


def test_covariance_and_polynomial_moments_read_off_the_spec():
    cov = FC.moment_polynomial_for(_spec(COVARIANCE))
    assert cov.terms == (
        (Fraction(1), (Mul((Obs("Y"), Obs("Z"))),)),
        (Fraction(-1), (Obs("Y"), Obs("Z"))),
    )
    poly = FC.moment_polynomial_for(_spec(POLYNOMIAL))
    # Three terms, the last of them constant in P and so contributing nothing
    # to the derivative.
    assert len(poly.terms) == 3
    assert poly.terms[2][1] == ()


def test_ratio_splits_into_two_moment_polynomials():
    num, den = FC.ratio_polynomials_for(_spec(RATIO_MEANS))
    assert num.terms == ((Fraction(1), (Obs("Y"),)),)
    assert den.terms == ((Fraction(1), (Obs("Z"),)),)


def test_nothing_in_psi_is_evaluated_at_the_baseline_measure():
    """Every moment inside Ψ is taken at Ψ's own bound measure `Q`.

    This is the structural form of the frozen-baseline check: if any moment of
    `psiFun` were written at `P`, Ψ would be a different (linear) functional
    that merely agrees with the declared one in value at `P`. The adversarial
    test below fires that mutation at the kernel; this one makes it visible in
    the source.
    """
    blk = FC.functional_block_for(_spec(VARIANCE), "Y")
    body = blk.source.split("noncomputable def psiFun")[1].split("\n\n")[0]
    # Three moments: ∫Y², and ∫Y twice — the product whose two branches the
    # product rule turns into the factor 2.
    assert body.count("psiMean") == 3
    # …and every one of them taken at `Q`, never at the ambient `P`.
    assert body.count(") Q)") == 3
    assert "∂P" not in body and ") P)" not in body


# ---------------------------------------------------------------------------
# Scope: nothing here is stronger than one path class
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("payload", [VARIANCE, COVARIANCE, POLYNOMIAL])
def test_new_families_claim_a_named_path_class_only(payload):
    blk = FC.functional_block_for(_spec(payload), "Y Z")
    assert blk.scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    assert blk.scope.certified_eif_relative_to_compiled_derivative is False
    assert any("QMD" in n for n in blk.scope.notes)


def test_the_bridge_admits_its_own_limit():
    """It pins the representer's KERNEL, not its centring."""
    blk = FC.functional_block_for(_spec(VARIANCE), "Y")
    assert any("up to an additive ω-free constant" in n for n in blk.scope.notes)
    assert any("second-moment form" in n for n in blk.scope.notes)


def test_the_generated_statement_carries_the_score_conditions():
    """`∫s = 0` appears as a HYPOTHESIS, because the variance representer has an
    ω-free term that only vanishes against a mean-zero score."""
    src = FC.functional_block_for(_spec(VARIANCE), "Y").source
    assert "(hsmean : ∫ ω, s ω ∂P = 0)" in src


# ---------------------------------------------------------------------------
# Import-gated families and the representer-only downgrade
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("payload", [RATIO_MEANS, RATIO_POLY, ITERATED])
def test_import_gated_families_are_emitted_with_their_imports(payload):
    """These three families need imports beyond the certificate template's
    (`Deriv.Inv`, the conditional-expectation module).

    Both hosts forward `FunctionalBlock.extra_imports`, so each family travels
    with exactly the import its proof needs.
    """
    spec = _spec(payload)
    blk = FC.functional_block_for(spec, "Y Z")
    assert blk is not None
    assert set(blk.extra_imports) <= set(FC.HOST_EXTRA_IMPORTS)
    assert blk.extra_imports, (
        "these families need a module beyond the template's base imports; an "
        "empty list means the requirement was silently dropped")
    assert FC.why_not_covered(spec) == "covered"


def test_a_refused_family_keeps_the_representer_only_scope(tmp_path):
    """Refusing must be a DOWNGRADE, not a crash: the route still produces a
    certificate, it just may not claim Ψ was defined."""
    spec = _spec(RATIO_MEANS)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node

    # Forced rather than found: `ratio_of_means` is covered, so naming an
    # uncovered family here would make this test decay the next time coverage
    # grows. The downgrade path itself must hold for every family.
    real = R.functional_block_for
    R.functional_block_for = lambda *a, **k: None
    try:
        art = R.RepresenterFullTangent().generate(spec, node)
    finally:
        R.functional_block_for = real

    assert art.scope.functional_derivative_lean == "NONE"
    assert "psiFun" not in art.source


def test_multi_coordinate_conditioning_is_refused_rather_than_narrowed():
    spec = _spec({"estimand": {"kind": "iterated_mean", "of": "Y",
                               "given": ["Z", "W"]},
                  "model": _np("Y", "Z", "W")})
    assert FC.iterated_mean_for(spec) is None
    assert "more than one conditioning coordinate" in FC.why_not_covered(spec)


def test_an_unencoded_family_says_so():
    spec = _spec({"estimand": {"kind": "mar_mean", "outcome": "Y",
                               "indicator": "R", "covariate": "Z"},
                  "model": _np("Y", "R", "Z")})
    assert FC.functional_block_for(spec, "Y R Z") is None
    assert "no Lean definition of Ψ is encoded" in FC.why_not_covered(spec)


def test_unknown_attacks_are_rejected():
    with pytest.raises(ValueError):
        FC.functional_block_for(_spec(VARIANCE), "Y", attack="not_an_attack")


def test_an_attack_that_would_be_a_no_op_is_refused():
    """An adversarial test whose mutation changes nothing would pass by
    accident. Each attack declares the shape it needs."""
    with pytest.raises(ValueError, match="product rule"):
        FC.functional_block_for(
            _spec({"estimand": {"kind": "mean", "of": "Y"}, "model": _np("Y")}),
            "Y", attack="freeze_baseline_mean")
    with pytest.raises(ValueError, match="denominator"):
        FC.functional_block_for(_spec(VARIANCE), "Y",
                                attack="drop_denominator_nonzero")


# ---------------------------------------------------------------------------
# Compiling for real
# ---------------------------------------------------------------------------
def _patched_header(source: str, extra) -> str:
    """Forward the functional block's `extra_imports` into the certificate.

    `_header_with` builds the certificate's import list; applying the extra
    imports to the generated text lets the import-gated families be compiled
    for real.
    """
    lines = source.splitlines(keepends=True)
    last = max(i for i, line in enumerate(lines) if line.startswith("import "))
    return "".join(lines[:last + 1] + [f"import {m}\n" for m in extra]
                   + lines[last + 1:])


def _artifact(tmp_path, payload, *, host=(), attack=None):
    spec = _spec(payload)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    old_host, old_fbf = FC.HOST_EXTRA_IMPORTS, R.functional_block_for
    FC.HOST_EXTRA_IMPORTS = tuple(host)
    if attack is not None:
        R.functional_block_for = functools.partial(FC.functional_block_for,
                                                   attack=attack)
    try:
        art = R.RepresenterFullTangent().generate(spec, node)
    finally:
        FC.HOST_EXTRA_IMPORTS = old_host
        R.functional_block_for = old_fbf
    source = _patched_header(art.source, host) if host else art.source
    return art, source


def _check(tmp_path, name, art, source):
    from autoeif.formal.runner import check_artifact

    return check_artifact(source, art.theorem_name, tmp_path / f"{name}.lean",
                          timeout=1800)


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("name,payload", [
    ("variance", VARIANCE), ("covariance", COVARIANCE), ("poly", POLYNOMIAL),
])
def test_the_nonlinear_certificates_check(tmp_path, name, payload):
    art, source = _artifact(tmp_path, payload)
    assert "psiFun_derivative_is_hRepr_inner" in source
    res = _check(tmp_path, name, art, source)
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[:3000]}"
    assert "sorryAx" not in res.axioms


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("name,payload", [
    ("ratio_means", RATIO_MEANS), ("ratio_poly", RATIO_POLY),
])
def test_the_ratio_certificates_check_once_the_import_is_available(tmp_path,
                                                                   name, payload):
    """Compiled with the `Deriv.Inv` import spliced in; see `_patched_header`."""
    art, source = _artifact(tmp_path, payload, host=(FC.DERIV_INV_IMPORT,))
    assert "(hden : psiDen P" in source, "B(P) ≠ 0 must be a Lean hypothesis"
    res = _check(tmp_path, name, art, source)
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[:3000]}"
    assert "sorryAx" not in res.axioms


@lean_available
@pytest.mark.slow
def test_the_iterated_mean_certificate_checks_once_the_import_is_available(tmp_path):
    """The tower property is PROVED, at the path measure, not substituted."""
    art, source = _artifact(tmp_path, ITERATED, host=(FC.CONDEXP_IMPORT,))
    assert "psiIterated" in source
    assert "integral_condExp" in source
    res = _check(tmp_path, "iterated", art, source)
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[:3000]}"
    assert "sorryAx" not in res.axioms


# ---------------------------------------------------------------------------
# The gate: three attacks, each rejected by the kernel alone
# ---------------------------------------------------------------------------
@lean_available
@pytest.mark.slow
def test_a_baseline_frozen_variance_derivative_is_rejected(tmp_path):
    """**Formal isolation.** Freeze `E_P[Y]` while differentiating `Var(Y)`.

    Doing so keeps only one branch of the product rule, giving
    `dΨ(s) = E[Y²s] − E[Y]E[Ys]` instead of `… − 2E[Y]E[Ys]`. Ψ itself is
    emitted correctly — every moment at the path measure — so the kernel is
    asked to attach the frozen rate to the real functional, and refuses.
    """
    art, source = _artifact(tmp_path, VARIANCE, attack="freeze_baseline_mean")
    res = _check(tmp_path, "attack_freeze", art, source)
    assert res.status == "PROOF_FAILED", (
        f"expected the kernel to reject a baseline-frozen variance derivative, "
        f"got {res.status}: {res.reason}"
    )
    # Rejected by the mathematics, not by a malformed file: `ring` is asked to
    # equate `E[Y²s] − E[Y]E[Ys]` with `E[Y²s] − 2E[Y]E[Ys]` and will not.
    out = res.stdout + res.stderr
    assert "ring" in out, out[:2000]


@lean_available
@pytest.mark.slow
def test_removing_the_denominator_condition_stops_the_ratio_elaborating(tmp_path):
    """**Formal isolation.** `B(P) ≠ 0` is load-bearing, and is in the Lean statement.

    Dropping the hypothesis leaves `HasDerivAt.fun_div` with an unprovable side
    goal — the certificate no longer elaborates. That is the point of keeping
    the condition in Lean rather than as a Python-side assumption.
    """
    art, source = _artifact(tmp_path, RATIO_MEANS, host=(FC.DERIV_INV_IMPORT,),
                            attack="drop_denominator_nonzero")
    assert "(hden : psiDen P Y Z ≠ 0)" not in source.split(
        "theorem psiFun_hasDerivAt")[1].split(":=")[0]
    res = _check(tmp_path, "attack_nodenom", art, source)
    assert res.status == "PROOF_FAILED", f"{res.status}: {res.reason}"
    # The open goal is literally `¬ psiDen P … = 0`: nothing in the certificate
    # establishes it once the hypothesis is gone.
    assert "psiDen" in res.stdout + res.stderr


def _swapped_ratio_representer(spec):
    """The representer of `E[Z]/E[Y]` handed to a certificate for `E[Y]/E[Z]`."""
    p = spec.estimand.params
    num, den = Obs(p["numerator"]), Obs(p["denominator"])
    inv = Pow(Expectation(num), -2)          # divides by E[N], not E[D]
    return Add((Mul((den, Expectation(num), inv)),
                Mul((Const(Fraction(-1)), num, Expectation(den), inv))))


@lean_available
@pytest.mark.slow
def test_swapping_a_ratios_numerator_and_denominator_representers_is_rejected(tmp_path):
    """**Formal isolation**: no numerical layer is involved.

    Patched exactly like `test_a_wrong_representer_fails_in_formal_isolation`:
    `routes.representer_for` is replaced, so the certificate defines the wrong
    `hRepr` while Ψ is still compiled from the declared estimand. The bridge
    then asks the kernel to prove an identity that is false, and it will not.
    """
    original = R.representer_for
    R.representer_for = (
        lambda sp: _swapped_ratio_representer(sp)
        if sp.estimand.kind == "ratio_of_means" else original(sp))
    try:
        art, source = _artifact(tmp_path, RATIO_MEANS, host=(FC.DERIV_INV_IMPORT,))
    finally:
        R.representer_for = original
    res = _check(tmp_path, "attack_swap", art, source)
    assert res.status == "PROOF_FAILED", (
        "a ratio certificate accepted the representer of the RECIPROCAL "
        f"functional; the nonlinear bridge is not load-bearing (got {res.status})"
    )
    # Lean reports the failure by position, not by theorem name, so pin it to
    # the representer identity by the hypothesis that step introduces.
    out = res.stdout + res.stderr
    assert "hsplit" in out, out[:2000]
    assert "ring" in out, out[:2000]
