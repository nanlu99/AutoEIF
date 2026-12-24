"""Ψ compiled from the estimand, and the bridge that makes a wrong
representer a COMPILE error.

The representer routes define `dψ := ⟪h,·⟫` for an `h`
Python produced and prove the candidate represents *that*, so "h is the
representer of the declared estimand" would sit outside the formal boundary.
Without the bridge, substituting a different functional's representer yields a
certificate the kernel accepts; only the numerical layers catch it.

`formal/functional_codegen.py` closes that for LINEAR estimands: Ψ is defined in
Lean from the specification, its derivative is proved along bounded affine
paths, and a bridge theorem ties the certificate's `hRepr` to the kernel of that
Ψ. For a linear Ψ the bridge elaborates only when the two are definitionally
equal.

The acceptance test is `test_a_wrong_representer_fails_in_formal_isolation`: declare `E[Y]`,
inject the representer of `E[Y²]`, and require the certificate to fail **in
formal isolation** — numerical checks bypassed entirely.

The nonlinear families are covered elsewhere; those tests live in
`tests/test_nonlinear_family_compilation.py` so that this file keeps testing exactly the linear
claim.
"""
from __future__ import annotations

import pathlib

import pytest

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.functional_codegen import (
    CONDEXP_IMPORT,
    DERIV_INV_IMPORT,
    HOST_EXTRA_IMPORTS,
    LINEAR_KINDS,
    functional_block_for,
    linear_kernel_for,
    psideriv_prelude,
    why_not_covered,
)
from autoeif.formal.prelude_pin import binding_heads
from autoeif.ir import Obs, Pow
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


MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}
MOMENT = {"estimand": {"kind": "moment", "of": "Y", "power": 2},
          "model": {"kind": "nonparametric", "observation": ["Y"]}}
CDF = {"estimand": {"kind": "cdf", "of": "Y", "at": "1/2"},
       "model": {"kind": "nonparametric", "observation": ["Y"]}}
VARIANCE = {"estimand": {"kind": "variance", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]}}


# ---------------------------------------------------------------------------
# Which estimands are linear, and which are refused
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("payload", [MEAN, MOMENT, CDF])
def test_linear_estimands_get_a_kernel(payload):
    lin = linear_kernel_for(_spec(payload))
    assert lin is not None


def test_a_nonlinear_estimand_is_refused_rather_than_approximated():
    """Var(Y) is not ∫g dP for any g readable off the spec. Returning some
    plausible kernel would be the exact failure this module exists to avoid.

    The variance has its own encoding as a polynomial in moments; what must
    never happen is for it to be passed off as LINEAR."""
    assert linear_kernel_for(_spec(VARIANCE)) is None
    assert "variance" not in LINEAR_KINDS


def test_iterated_mean_is_never_treated_as_a_plain_mean():
    """E[E[Y|Z]] equals E[Y] under a nonparametric model — by the TOWER
    PROPERTY, which is a theorem, not a licence to substitute the kernel in
    Python.

    This is the part that must never change: the family is emitted because
    `PsiDeriv.psiIterated_eq_psiMean` PROVES the tower equality at the path
    measure, not because Python quietly swapped in the kernel for `E[Y]`. So it
    is still NOT a linear kernel, and `linear_kernel_for` must still refuse it.
    """
    spec = _spec({"estimand": {"kind": "iterated_mean", "of": "Y", "given": "Z"},
                  "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}})
    assert linear_kernel_for(spec) is None, (
        "iterated_mean must never acquire a linear kernel — that would be the "
        "Python substitution the tower theorem exists to replace")
    assert "iterated_mean" not in LINEAR_KINDS

    # It IS emitted, and carries the conditional-expectation import it needs.
    blk = functional_block_for(spec, "Y Z")
    assert blk is not None
    assert CONDEXP_IMPORT in blk.extra_imports
    assert why_not_covered(spec) == "covered"


def test_the_host_import_gate_still_gates():
    """The gate is data, not a guess: nothing is emitted that the certificate's
    import list cannot support.

    It is OPEN for the two modules the hosts forward, and is still a
    gate. A family declaring a requirement outside `HOST_EXTRA_IMPORTS` must be
    refused rather than emitted and left to fail as `Unknown constant` — a BUILD
    failure dressed up as a mathematical verdict.
    """
    from autoeif.formal import functional_codegen as fc

    assert set(HOST_EXTRA_IMPORTS) == {DERIV_INV_IMPORT, CONDEXP_IMPORT}

    spec = _spec(MEAN)
    real = fc._required_imports

    # A family that suddenly needs a module nobody forwards.
    fc._required_imports = lambda kind: ("Mathlib.Nonexistent.Module",)
    try:
        assert fc.functional_block_for(spec, "Y") is None, (
            "a family needing an unforwarded import was emitted; the gate is "
            "decorative")
        why = fc.why_not_covered(spec)
        assert "Mathlib.Nonexistent.Module" in why and "does not import" in why
    finally:
        fc._required_imports = real


def test_the_prelude_follows_this_certificates_imports_not_a_global():
    """The conditional-expectation section is gated on the certificate's own
    block, not on the module-level `HOST_EXTRA_IMPORTS`, because the `import` line
    is emitted PER CERTIFICATE from the block.

    Were the section gated globally, every certificate would inline the `condExp`
    proof while only the iterated-mean ones imported `condExp`, and `mean`,
    `variance` and `cdf` would fail to verify.
    """
    bare = psideriv_prelude()
    assert "condExp" not in bare, (
        "a certificate that does not import condExp must not inline a proof "
        "that uses it")
    withce = psideriv_prelude((CONDEXP_IMPORT,))
    assert "condExp" in withce
    # The core affine-path lemmas travel either way.
    for name in ("forall_t_pos_forces_zero", "psiMean_hasDerivAt_affine"):
        assert name in bare and name in withce


# ---------------------------------------------------------------------------
# The inlined prelude
# ---------------------------------------------------------------------------
def test_the_prelude_comes_from_the_hand_proof_file():
    """One source of truth: the inlined lemmas are read from
    `lean/proofs/PsiDeriv.lean`, so the copy inside a certificate cannot drift
    from the file the hand-proof tests actually compile."""
    p = psideriv_prelude()
    for name in ("forall_t_pos_forces_zero", "affine_density_pos",
                 "affinePath_isProbabilityMeasure", "psiMean_hasDerivAt_affine"):
        assert name in p, name
    # The worked example is excluded: a certificate does not need it and it
    # only slows elaboration.
    assert "coin_hasDerivAt" not in p
    assert "sorry" not in p


# ---------------------------------------------------------------------------
# Scope: what the functional block licenses, and what it does not
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("payload", [MEAN, MOMENT, CDF])
def test_a_linear_certificate_claims_a_named_path_class_not_the_model(payload, tmp_path):
    """Bounded affine paths are ONE family. StatLean's `derivative_spec`
    quantifies over every QMD path with score in T, and nothing bridges the two,
    so the target-derivative value must stop at `PROVED_NAMED_PATH_CLASS` and
    never reach `PROVED_DECLARED_MODEL`."""
    spec = _spec(payload)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    art = R.RepresenterFullTangent().generate(spec, node)
    assert art.scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    assert art.scope.candidate_representation == "PROVED"
    # Still not the whole chain — and the report must not say otherwise.
    assert art.scope.certified_eif_relative_to_compiled_derivative is False
    assert any("QMD" in n for n in art.scope.notes)
    assert "psiFun" in art.source


def test_a_certificate_with_no_functional_block_keeps_the_weaker_scope(tmp_path):
    """When Ψ is not defined in Lean, the scope must COLLAPSE to the
    representer-only reading rather than inherit the stronger one.

    Exercised by forcing `functional_block_for` to decline, rather than by
    naming a family that happens to be uncovered today. Coverage is a moving
    target, and the MECHANISM is what must hold for every family, covered or
    not.
    """
    spec = _spec(MEAN)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node

    real = R.functional_block_for
    R.functional_block_for = lambda *a, **k: None
    try:
        art = R.RepresenterFullTangent().generate(spec, node)
    finally:
        R.functional_block_for = real

    assert art.scope.functional_derivative_lean == "NONE"
    assert art.scope.certified_eif_relative_to_compiled_derivative is False
    assert "psiFun" not in art.source


# ---------------------------------------------------------------------------
# The proof preludes are PACKAGE RESOURCES, not checkout paths
# ---------------------------------------------------------------------------
def test_the_preludes_are_read_through_the_resource_loader():
    """Every inlined proof must go through `proof_source`.

    A path such as `Path(__file__).parents[3]/lean/proofs` exists in a source
    checkout and in no wheel; an installed `autoeif` run outside the checkout
    would hit `FileNotFoundError` BEFORE the Lean-unavailable downgrade could
    fire — a packaging defect surfacing as a crash. This asserts the mechanism
    rather than the outcome: no module that inlines a proof may compute the path
    itself.
    """
    import ast

    from autoeif.formal import functional_codegen as fc
    from autoeif.formal import routes as rt
    from autoeif.formal import span_codegen as sc

    # Substance, not a form of words: WHICH function performs the read. A text
    # search for the path expression would also fire on a comment that
    # explains it, and on the checkout fallback itself — a blacklist that
    # forbids accurate prose.
    allowed = {"_checkout_proofs", "proof_source"}
    for mod in (fc, rt, sc):
        tree = ast.parse(pathlib.Path(mod.__file__).read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "read_text"
                        and fn.name not in allowed):
                    raise AssertionError(
                        f"{mod.__name__}.{fn.name} reads a file directly; every "
                        f"inlined proof must go through `proof_source` so an "
                        f"installed wheel works outside the checkout")
    for name in ("PsiDeriv.lean", "Contrast.lean", "Projection.lean"):
        assert len(fc.proof_source(name)) > 1000, name


def test_a_missing_prelude_downgrades_instead_of_raising():
    """With the packaged proofs absent the
    family must be REFUSED with a reason — the representer-only scope — not
    raise out of certificate generation.

    Forced, rather than exercised by uninstalling something: the mechanism must
    hold whatever the packaging happens to do today.
    """
    from autoeif.formal import functional_codegen as fc

    real = fc.proof_sources_available
    fc.proof_sources_available = lambda *names: False
    try:
        spec = _spec(MEAN)
        assert fc.functional_block_for(spec, "Y") is None
        why = fc.why_not_covered(spec)
        assert "PsiDeriv.lean" in why and "not available" in why
    finally:
        fc.proof_sources_available = real


# ---------------------------------------------------------------------------
# The headline's type, and what depends on the functional block
# ---------------------------------------------------------------------------
def test_the_default_headline_is_bound_to_a_declared_type(tmp_path):
    """`representer_full_tangent` declares an `expected_type`, so the runner can
    say WHICH proposition the kernel accepted.

    The type is rebuilt from the estimand's representer and the candidate's
    linearity requirement list, not spliced from the proof template, so it pins
    the derivative and the exact candidate.
    """
    spec = _spec(MEAN)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    art = R.RepresenterFullTangent().generate(spec, node)
    assert art.expected_type
    assert "deriv P Y hh (⊤ : Submodule ℝ ↥(L2ZeroMean P))" in art.expected_type
    assert "(candidate P Y hh" in art.expected_type
    assert "IsEfficientInfluenceFunction" in art.expected_type
    # Rebuilt from the problem, so it is available without the template.
    assert R.representer_expected_type(spec, node) == art.expected_type
    # And it moves with the estimand rather than being a constant.
    other = _spec(VARIANCE)
    other_node = run(other, artifact_dir=tmp_path / "v", skip_formal=True,
                     skip_continuous=True).candidate_node
    assert R.representer_expected_type(other, other_node) != art.expected_type


def test_the_default_headline_does_not_quote_the_functional_block(tmp_path):
    """The core certificate's scope, asserted so it cannot drift silently.

    `docs/trust-model.md`: the core certificate starts at the compiled
    derivative, and Ψ → DΨ is proved in Lean only by the target-derivative
    certificate. So the default headline is
    the representation statement, and its type does not mention `psiFun`. The
    consequence — deleting the whole functional block leaves a
    certificate that still compiles — is expected, not a defect, and
    `STRONG_BRIDGE_HEADLINE` is what changes it.
    """
    spec = _spec(MEAN)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    art = R.RepresenterFullTangent().generate(spec, node)
    head = art.source[art.source.index("theorem autoeif_certificate"):]
    statement = head[:head.index(":=")]
    assert "psiFun" not in statement
    # The block is still THERE, and still audited, so the target-derivative
    # value is a claim about a declaration the kernel checked.
    assert "theorem psiFun_derivative_is_hRepr_inner" in art.source
    assert "#print axioms psiFun_derivative_is_hRepr_inner" in art.source


def test_the_strong_headline_makes_the_block_load_bearing(tmp_path):
    """TARGET-DERIVATIVE CERTIFICATE. The headline's own TYPE carries the derivative of
    the declared Ψ, at the rate `deriv … g` — the same continuous linear
    functional the influence-function clause is about.

    Deleting the functional block then makes `psiFun` an unknown identifier in
    the headline's statement. Against the kernel the deleted-block certificate
    FAILS in this mode and COMPILES in the default one.
    """
    spec = _spec(MEAN)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    R.STRONG_BRIDGE_HEADLINE = True
    try:
        art = R.RepresenterFullTangent().generate(spec, node)
    finally:
        R.STRONG_BRIDGE_HEADLINE = False
    head = art.source[art.source.index("theorem autoeif_certificate"):]
    statement = head[:head.index(":= by")]
    assert "psiFun (AutoEIF.PsiDeriv.affinePath P s t)" in statement
    # The rate is the SAME `deriv` the EIF clause is stated against, applied to
    # the tangent vector — not a separately written integral that resembles it.
    assert "(deriv P Y hh (⊤ : Submodule ℝ ↥(L2ZeroMean P)) g) 0" in statement
    assert "theorem deriv_apply_eq_integral" in art.source
    # Not yet rendered independently of the template, so it declares no type
    # rather than carrying a witness that would be true by construction.
    assert art.expected_type == ""


# ---------------------------------------------------------------------------
# The acceptance test: wrong representer must fail IN FORMAL ISOLATION
# ---------------------------------------------------------------------------
def _inject_wrong_representer(spec, node):
    """Declare Ψ = E[Y] but hand the route the representer of E[Y²]."""
    original = R.representer_for
    R.representer_for = (
        lambda sp: Pow(Obs("Y"), 2) if sp.estimand.kind == "mean" else original(sp))
    try:
        return R.RepresenterFullTangent().generate(spec, node)
    finally:
        R.representer_for = original


@lean_available
@pytest.mark.slow
def test_the_correct_linear_certificate_checks(tmp_path):
    from autoeif.formal.runner import check_artifact

    spec = _spec(MEAN)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    art = R.RepresenterFullTangent().generate(spec, node)
    res = check_artifact(art.source, art.theorem_name, tmp_path / "ok.lean",
                         timeout=1800,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[:3000]}"
    assert "sorryAx" not in res.axioms


@lean_available
@pytest.mark.slow
def test_a_wrong_representer_fails_in_formal_isolation(tmp_path):
    """**The bridge gate.** No numerical layer is involved: the kernel alone must
    reject it.

    `psiFun Q = ∫ g ∂Q` and `psiMean (hRepr ..) Q = ∫ hRepr ∂Q` are
    definitionally equal exactly when `g` and `hRepr` agree. Injecting `Y²`
    where Ψ = E[Y] breaks that, so the bridge theorem fails to elaborate.
    """
    from autoeif.formal.runner import check_artifact

    spec = _spec(MEAN)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    art = _inject_wrong_representer(spec, node)
    res = check_artifact(art.source, art.theorem_name, tmp_path / "attack.lean",
                         timeout=1800,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", (
        "a representer for a DIFFERENT functional produced an accepted "
        "certificate; the bridge is not load-bearing"
    )
    # And it must fail at the bridge, not incidentally somewhere else.
    assert "psiMean" in res.stdout + res.stderr


# ---------------------------------------------------------------------------
# The deleted-block measurement, against the kernel
# ---------------------------------------------------------------------------
def _delete_functional_block(source: str) -> str:
    """Remove the whole `psiFun` block from a generated certificate.

    The cut an attacker would make. Used on `MEAN`, whose certificate
    needs no generated integral-linearity lemmas, so the cut removes the
    functional block and nothing else.
    """
    i = source.index("/-! ### Ψ itself, compiled from the estimand")
    j = source.index(
        "/-- The AutoEIF candidate, rendered verbatim from the canonical IR. -/", i)
    out = source[:i] + source[j:]
    # The DECLARATION must be gone. A bare mention may legitimately survive: in
    # STRONG_BRIDGE_HEADLINE mode the headline theorem's own type references the
    # bridge, and that dangling reference is exactly what makes the cut file
    # fail to elaborate. Asserting "no mention anywhere" would flag the
    # mechanism under test as a failed cut.
    assert "theorem psiFun_derivative_is_hRepr_inner" not in out
    assert "noncomputable def psiFun" not in out
    return out


@lean_available
@pytest.mark.slow
def test_the_default_certificate_survives_deleting_the_block(tmp_path):
    """The DESIGNED outcome, asserted so that nobody can present the default
    certificate as a stronger guarantee.

    `docs/trust-model.md`: the core certificate starts at the compiled
    derivative, so the default headline is the representation statement and the functional block is a
    regression check rather than a dependency of the headline's type.
    """
    from autoeif.formal.runner import check_artifact

    spec = _spec(MEAN)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    art = R.RepresenterFullTangent().generate(spec, node)
    res = check_artifact(_delete_functional_block(art.source), art.theorem_name,
                         tmp_path / "cut.lean", timeout=1800,
                         expected_type=art.expected_type,
                         statement_names=binding_heads(art.candidate_binding))
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[:2000]}"
    assert res.type_checked


@lean_available
@pytest.mark.slow
def test_the_strong_certificate_does_not(tmp_path):
    """The target-derivative certificate, and its acceptance gate.

    With the derivative clause in the headline's own type, deleting the block
    makes `psiFun` an unknown identifier IN THE STATEMENT, so the file does not
    elaborate. The error is:

        error: Function expected at
          psiFun
        ... The identifier `psiFun` is unknown
        error: Unknown constant `autoeif_certificate`
    """
    from autoeif.formal.runner import check_artifact

    spec = _spec(MEAN)
    node = run(spec, artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node
    R.STRONG_BRIDGE_HEADLINE = True
    try:
        art = R.RepresenterFullTangent().generate(spec, node)
    finally:
        R.STRONG_BRIDGE_HEADLINE = False

    ok = check_artifact(art.source, art.theorem_name, tmp_path / "strong.lean",
                        timeout=1800,
                        prelude_pins=getattr(art, "prelude_pins", ()))
    assert ok.status == "VERIFIED", f"{ok.reason}\n{ok.stderr[:2000]}"

    cut = check_artifact(_delete_functional_block(art.source), art.theorem_name,
                         tmp_path / "strong_cut.lean", timeout=1800)
    assert cut.status != "VERIFIED", (
        "the strong headline compiled without its functional block; the "
        "derivative clause is not load-bearing")
    assert "psiFun" in cut.stdout + cut.stderr
