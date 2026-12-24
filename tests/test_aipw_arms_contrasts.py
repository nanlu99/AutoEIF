"""Functional-connected AIPW arms, and contrasts of them.

TWO SEPARATE CLAIMS, TESTED SEPARATELY.

**Binding.** StatLean's MAR theorem is about a specific observation record:
`o.ry` is the OBSERVED response `R·Y`, `o.r` the response indicator, `o.x` the
covariate, and the parameter is keyed to the event `{o.r = true}`. AutoEIF's
correspondence to all of that is recorded in the Lean file itself — in
particular the arm's LEVEL is a literal in the rendered indicator, so a
certificate generated for a different arm does not render identically, and the
level has to be discharged by `armIndicator`, which is false at every level
but 1.

**Composition, and its scope.** The ATE is certified by proving each arm
separately and composing with `AutoEIF.Contrast`. Both arms are
representer-only, so the contrast is too: a contrast of representer-only results
inherits their missing connection and must never be recorded as stronger than
its weakest arm. The treated arm has a stronger library route available in
isolation; it is deliberately NOT borrowed here, because the contrast lemma
needs both arms on the same measure and tangent space.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.prelude_pin import binding_heads
from autoeif.formal.scope import ProofScope
from autoeif.ir import Add, Const, Mul
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

MAR = {"estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                    "covariate": "Z"},
       "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]}}
ARM1 = {"estimand": {"kind": "potential_outcome_mean", "outcome": "Y",
                     "treatment": "X", "covariate": "Z", "level": 1},
        "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}
ARM0 = {"estimand": {"kind": "potential_outcome_mean", "outcome": "Y",
                     "treatment": "X", "covariate": "Z", "level": 0},
        "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}
ATE = {"estimand": {"kind": "ate", "outcome": "Y", "treatment": "X",
                    "covariate": "Z", "levels": [1, 0]},
       "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _candidate(payload, tmp_path):
    return run(_spec(payload), artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node


# ---------------------------------------------------------------------------
# The bindings are in the Lean file, not in a Python dict
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("payload", [MAR, ARM1])
def test_every_binding_is_a_definition_or_a_theorem(payload, tmp_path):
    art = R.MARMeanLibraryAdapter().generate(
        _spec(payload), _candidate(payload, tmp_path))
    for name in ("def coordOut", "def coordTrt", "def coordCov",
                 "def armLevel", "theorem armIndicator",
                 "theorem armIndicator_at_armLevel",
                 "theorem coordOut_missing"):
        assert name in art.source, name


def test_the_arm_level_survives_into_the_lean_term(tmp_path):
    """The indicator is rendered with the level as a literal.

    The rendered indicator carries the arm level as a literal, so a
    certificate for a different arm is not byte-identical to this one.
    """
    art = R.MARMeanLibraryAdapter().generate(_spec(MAR), _candidate(MAR, tmp_path))
    assert "if (coordTrt o) = (1 : ℝ)" in art.source
    assert "armLevel : ℝ := (1 : ℝ)" in art.source
    # And the binding theorem is USED, not merely stated beside the proof.
    assert "simp only [autoeifRaw, armIndicator," in art.source


def test_the_nuisances_are_bound_through_the_covariate_coordinate(tmp_path):
    art = R.MARMeanLibraryAdapter().generate(_spec(MAR), _candidate(MAR, tmp_path))
    assert "(π (coordCov o))" in art.source
    assert "(m (coordCov o))" in art.source
    # And their MEANING is pinned by StatLean's own model predicates, which are
    # hypotheses of the certificate rather than prose.
    assert "MARPropensity π" in art.source
    assert "MARRegression π m" in art.source


def test_the_route_still_declines_an_arm_it_does_not_cover(tmp_path):
    """StatLean has no theorem for the event `{R = 0}`; the route must say so
    rather than relabel the arm."""
    spec = _spec(ARM0)
    assert not R.MARMeanLibraryAdapter().applies(spec, _candidate(ARM0, tmp_path))
    why = R.MARMeanLibraryAdapter().why_not(spec, _candidate(ARM0, tmp_path))
    assert "indicator = 1" in why


# ---------------------------------------------------------------------------
# Scope of the library route: the clipped functional, not the declared one
# ---------------------------------------------------------------------------
def test_the_library_route_records_the_clipped_functional(tmp_path):
    """`marMean_isEIF` carries `marMeanBounded_pathwise`, the derivative of the
    CLIPPED extension `marMeanBounded_Ψ π C`. That equals the declared estimand
    AT P under the a.e. bound; an influence function is determined by a
    functional's behaviour in a neighbourhood, not at a point.

    So the route may NOT claim a target-derivative value, not even at a named
    path class: claiming a path class would assert the transfer from the clipped
    extension to the declared functional, and no theorem performs it. The field
    is `NONE` and the missing lemma is named in the notes, so the note and the
    structured value agree: a note cannot soften a structured value, but a
    value with no note leaves the reader unable to tell what is missing.
    """
    art = R.MARMeanLibraryAdapter().generate(_spec(MAR), _candidate(MAR, tmp_path))
    assert art.scope.functional_derivative_lean == "NONE"
    assert art.scope.candidate_representation == "PROVED"
    assert art.scope.certified_eif_relative_to_compiled_derivative is False
    assert any("marMeanBounded_Ψ" in n for n in art.scope.notes)
    assert any("MISSING LEMMA" in n for n in art.scope.notes)
    assert any("BINDINGS. The coordinate names" in n for n in art.scope.notes)


# ---------------------------------------------------------------------------
# The contrast is a composition, and its scope is the meet
# ---------------------------------------------------------------------------
def test_the_ate_reaches_the_contrast_route(tmp_path):
    spec = _spec(ATE)
    route = R.select_route(spec, _candidate(ATE, tmp_path))
    assert route.name == "contrast_of_arms"


def test_the_contrast_route_declines_a_single_arm(tmp_path):
    for payload in (ARM1, ARM0, MAR):
        spec = _spec(payload)
        assert not R.ContrastOfArms().applies(spec, _candidate(payload, tmp_path))
        assert "is not 'ate'" in R.ContrastOfArms().why_not(
            spec, _candidate(payload, tmp_path))


def test_each_arm_is_certified_on_its_own_and_then_composed(tmp_path):
    art = R.ContrastOfArms().generate(_spec(ATE), _candidate(ATE, tmp_path))
    # Two independent arm certificates…
    assert "theorem arm1_certificate" in art.source
    assert "theorem arm0_certificate" in art.source
    # …joined by the generic contrast lemma, not by one monolithic `ring`.
    assert "AutoEIF.Contrast.isEfficientInfluenceFunction_sub" in art.source
    assert "(arm1_certificate" in art.source and "(arm0_certificate" in art.source
    # The contrast library travels inside the artifact.
    assert "namespace AutoEIF.Contrast" in art.source
    # Each arm has its own derivative, and the contrast is their DIFFERENCE.
    assert "deriv1 P" in art.source and "deriv0 P" in art.source
    assert " - deriv0 " in art.source
    # Both derivatives are typed on the same `⊤`, which is what makes the
    # contrast lemma applicable at all — a type constraint, not a comment.
    assert art.source.count(
        "↥(⊤ : Submodule ℝ ↥(L2ZeroMean P)) →L[ℝ] ℝ") == 2


def test_the_two_levels_are_distinct_and_checked(tmp_path):
    art = R.ContrastOfArms().generate(_spec(ATE), _candidate(ATE, tmp_path))
    assert "def levelTreated : ℝ := (1 : ℝ)" in art.source
    assert "def levelControl : ℝ := (0 : ℝ)" in art.source
    assert "theorem levels_distinct" in art.source
    # And each arm's indicator carries its own level.
    assert "= (1 : ℝ) then" in art.source
    assert "= (0 : ℝ) then" in art.source


def test_the_contrast_scope_is_the_meet_of_its_arms(tmp_path):
    """Scope rule. Both arms are representer-only, so the
    contrast is representer-only. Composing does not repair the gap."""
    art = R.ContrastOfArms().generate(_spec(ATE), _candidate(ATE, tmp_path))
    assert art.scope.functional_derivative_lean == "NONE"
    assert art.scope.certified_eif_relative_to_compiled_derivative is False
    assert any("MEET" in n for n in art.scope.notes)
    # And it explicitly records WHY the stronger treated-arm route is not used.
    assert any("mar_mean_library_adapter" in n for n in art.scope.notes)


def test_the_contrast_scope_is_never_the_stronger_arm(tmp_path):
    """Composing arms must not manufacture a claim neither arm's route makes.

    Written against the MECHANISM rather than against today's values: comparing
    the MAR adapter's scope with the contrast's and asserting they differ would
    keep passing while testing nothing once the adapter is at
    `functional_derivative_lean="NONE"` and the two are equal.

    So the stronger arm is FORCED here, and the contrast is required to stay at
    `NONE` regardless.
    """
    ate_spec, ate_node = _spec(ATE), _candidate(ATE, tmp_path)
    baseline = R.ContrastOfArms().generate(ate_spec, ate_node)
    assert baseline.scope.functional_derivative_lean == "NONE"

    real = R.functional_block_for
    strong = _Blk(scope=ProofScope(
        candidate_representation="PROVED",
        tangent_connection="STRUCTURAL",
        candidate_membership="PROVED",
        functional_derivative_lean="PROVED_DECLARED_MODEL"))
    R.functional_block_for = lambda *a, **k: strong
    try:
        art = R.ContrastOfArms().generate(ate_spec, ate_node)
    finally:
        R.functional_block_for = real
    assert art.scope.functional_derivative_lean == "NONE", (
        "the contrast route inherited a per-arm functional claim; a contrast of "
        "representer-only arms is representer-only")


def test_the_contrast_binds_its_statement_from_the_specification(tmp_path):
    """The typed witness must name both arms' derivatives and the exact
    contrast candidate, and must be rebuilt from the declared estimand rather
    than spliced from the proof template."""
    art = R.ContrastOfArms().generate(_spec(ATE), _candidate(ATE, tmp_path))
    t = art.expected_type
    assert t, "the contrast route must bind its statement"
    assert "deriv1 P" in t and "deriv0 P" in t and " - deriv0 " in t
    assert "(candidateATE P" in t and ".toL2ZeroMean" in t
    assert "hnz_pi0" in t and "hnz_pi1" in t
    assert t not in art.source


def test_the_contrast_supplies_four_outside_equations(tmp_path):
    """candidate, both arm representers, and each arm's `deriv`.

    The artifact's own `ate_raw_eq` is a theorem inside the artifact about
    definitions it chose; these are elaborated by `rfl` outside it.
    """
    spec, node = _spec(ATE), _candidate(ATE, tmp_path)
    art = R.ContrastOfArms().generate(spec, node)
    cand, pair, d1, d0 = art.candidate_binding
    assert "(candidateATE P" in cand and ").raw =" in cand
    assert "(hRepr1 P" in pair and "hRepr0 P" in pair
    assert "deriv1 P" in d1 and "_root_.innerSL" in d1 and "hh1" in d1
    assert "deriv0 P" in d0 and "_root_.innerSL" in d0 and "hh0" in d0
    for eq in art.candidate_binding:
        assert eq not in art.source


def test_only_the_candidate_equation_moves_with_the_candidate(tmp_path):
    """The derivative equations come from the ESTIMAND: a wrong candidate
    changes the candidate equation and nothing else."""
    spec, node = _spec(ATE), _candidate(ATE, tmp_path)
    good = R.ContrastOfArms().generate(spec, node)
    bad = R.ContrastOfArms().generate(spec, Mul((Const(Fraction(-1)), node)))
    assert bad.candidate_binding[0] != good.candidate_binding[0]
    assert bad.candidate_binding[1:] == good.candidate_binding[1:]


def test_the_arm_pair_equation_is_level_sensitive():
    """Swapping the arms, or the declared levels, changes the pair equation."""
    spec = _spec(ATE)
    honest = R.contrast_hrepr_binding(spec)
    assert R.contrast_hrepr_binding(spec, swap=True) != honest
    flipped = dict(ATE, estimand=dict(ATE["estimand"], levels=[0, 1]))
    assert R.contrast_hrepr_binding(_spec(flipped)) != honest


def test_the_contrast_expected_type_tracks_the_declared_levels():
    """Change the levels and the bound statement changes with them — that is
    what makes the witness about THIS contrast."""
    other = dict(ATE)
    other["estimand"] = dict(ATE["estimand"], levels=[1, "1/2"])
    a = R.contrast_expected_type(_spec(ATE))
    b = R.contrast_expected_type(_spec(other))
    assert a != b
    assert "pi1_2" in b and "pi1_2" not in a


def test_overlap_is_bound_for_both_arms(tmp_path):
    art = R.ContrastOfArms().generate(_spec(ATE), _candidate(ATE, tmp_path))
    assert "hnz_pi1" in art.source and "hnz_pi0" in art.source
    assert sum("Overlap/positivity" in a for a in art.assumptions) == 2


# ---------------------------------------------------------------------------
# Adversarial, in FORMAL isolation
# ---------------------------------------------------------------------------
def _force_level(route, spec):
    """THE ATTACK: make the library route accept an arm StatLean does not cover.

    Nothing else changes — same candidate, same nuisances, same model. Only the
    claim that this arm matches the `{R = 1}` theorem.
    """
    p = spec.estimand.params
    route._arm_params = (
        lambda sp, _p=p: (_p["outcome"], _p["treatment"], _p["covariate"]))
    return route


def test_the_level_attack_changes_the_generated_lean(tmp_path):
    """Cheap precondition for the Lean test below: if the two files were
    identical the formal test would prove nothing."""
    good = R.MARMeanLibraryAdapter().generate(_spec(ARM1), _candidate(ARM1, tmp_path))
    bad = _force_level(R.MARMeanLibraryAdapter(), _spec(ARM0)).generate(
        _spec(ARM0), _candidate(ARM0, tmp_path))
    assert "armLevel : ℝ := (0 : ℝ)" in bad.source
    assert good.source != bad.source


@lean_available
@pytest.mark.slow
def test_the_bound_mar_certificate_still_checks(tmp_path):
    from autoeif.formal.runner import check_artifact

    art = R.MARMeanLibraryAdapter().generate(_spec(MAR), _candidate(MAR, tmp_path))
    res = check_artifact(art.source, art.theorem_name, tmp_path / "mar.lean",
                         timeout=2400,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[-4000:]}"
    assert "sorryAx" not in res.axioms


@lean_available
@pytest.mark.slow
def test_changing_the_arm_level_fails_in_formal_isolation(tmp_path):
    """No numerical layer runs. `armIndicator` at level 0 is false, so the
    kernel alone rejects the file."""
    from autoeif.formal.runner import check_artifact

    art = _force_level(R.MARMeanLibraryAdapter(), _spec(ARM0)).generate(
        _spec(ARM0), _candidate(ARM0, tmp_path))
    res = check_artifact(art.source, art.theorem_name, tmp_path / "arm0.lean",
                         timeout=2400,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", (
        "an arm StatLean's theorem does not cover produced an accepted "
        "certificate; the level binding is not load-bearing"
    )
    assert "armIndicator" in res.stdout + res.stderr


@lean_available
@pytest.mark.slow
def test_the_contrast_certificate_checks(tmp_path):
    from autoeif.formal.runner import check_artifact

    art = R.ContrastOfArms().generate(_spec(ATE), _candidate(ATE, tmp_path))
    # With the statement and all four equations: an artifact checked without
    # them says nothing about WHICH contrast or WHICH derivative was proved.
    res = check_artifact(art.source, art.theorem_name, tmp_path / "ate.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[-4000:]}"
    assert "sorryAx" not in res.axioms
    assert res.type_checked and res.candidate_bound and res.derivative_bound, (
        res.to_dict())


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("attack", ["dropped_arm", "sign", "scaled", "offset"])
def test_a_broken_contrast_fails_in_formal_isolation(attack, tmp_path):
    """Each attack the guide names, run with the numerical layers bypassed."""
    from autoeif.formal.runner import check_artifact

    spec = _spec(ATE)
    node = _candidate(ATE, tmp_path)
    mutant = {
        # One arm dropped: the candidate is the treated arm alone.
        "dropped_arm": _candidate(ARM1, tmp_path),
        "sign": Mul((Const(Fraction(-1)), node)),
        "scaled": Mul((Const(Fraction(4, 3)), node)),
        "offset": Add((node, Const(Fraction(1, 5)))),
    }[attack]
    art = R.ContrastOfArms().generate(spec, mutant)
    res = check_artifact(art.source, art.theorem_name,
                         tmp_path / f"{attack}.lean", timeout=2400,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", (
        f"the {attack} mutation produced an accepted contrast certificate"
    )


def _tamper_deriv1_to_its_candidate(src: str, app: str) -> str:
    """`deriv1 := ⟪h₁ − (∫h₁)·1, ·⟫` — the Riesz map of arm 1's CANDIDATE class.

    With that definition `arm1_certificate` needs no mathematics: it unfolds.
    Everything else, comments and provenance included, is the route's own text.
    """
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P)).subtypeL)"
    old = (f"  (innerSL ℝ (hh1.toLp (hRepr1 {app}))).comp\n"
           f"    ((L2ZeroMean P).subtypeL.comp {top}")
    assert src.count(old) == 1
    src = src.replace(old, (
        f"  (innerSL ℝ (hh1.toLp (hRepr1 {app})\n"
        f"      - (∫ ω, hRepr1 {app} ω ∂P) • oneL2 P)).comp\n"
        f"    ((L2ZeroMean P).subtypeL.comp {top}"))
    i = src.index("theorem arm1_certificate")
    j = src.index("  rw [hcoe, inner_sub_left, real_inner_smul_left]\n", i)
    k = src.index("  ring\n", j) + len("  ring\n")
    return src[:j] + """  rw [hcoe]
  first
    | rfl
    | (simp only [deriv1, ContinuousLinearMap.coe_comp', Function.comp_apply,
        Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]; done)
    | (simp only [deriv1, ContinuousLinearMap.coe_comp', Function.comp_apply,
        Submodule.coe_subtypeL', Submodule.coe_subtype, innerSL_apply_apply]; rfl)
""" + src[k:]


@lean_available
@pytest.mark.slow
def test_the_contrast_refuses_a_deriv_built_from_its_candidate(tmp_path):
    """Tampered Lean definitions with unchanged hashes are refused.

    With no outside equations the tampered file is VERIFIED. With the four
    equations it is refused, by the `deriv1` one. Same file both times, so the first run also
    proves the tampered artifact compiles and the refusal is attributable.
    """
    from autoeif.formal.runner import check_artifact

    spec, node = _spec(ATE), _candidate(ATE, tmp_path)
    art = R.ContrastOfArms().generate(spec, node)
    bad = _tamper_deriv1_to_its_candidate(art.source, R._contrast_parts(spec)["app"])
    comments = [ln for ln in art.source.splitlines() if ln.lstrip().startswith("--")]
    assert comments == [ln for ln in bad.splitlines() if ln.lstrip().startswith("--")]

    old = check_artifact(bad, art.theorem_name, tmp_path / "old.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=(),
                         statement_names=binding_heads(art.candidate_binding))
    assert old.status == "VERIFIED", old.to_dict()
    new = check_artifact(bad, art.theorem_name, tmp_path / "new.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding)
    assert new.status != "VERIFIED", new.to_dict()
    assert "deriv1 P" in new.reason, new.reason


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("which", ["swapped_arms", "scaled_deriv0", "wrong_candidate"])
def test_each_contrast_equation_discriminates(which, tmp_path):
    """On the HONEST artifact, a false version of each equation is refused.

    Positive sibling: `test_the_contrast_certificate_checks`, the same artifact
    with the four true equations.
    """
    from autoeif.formal.runner import check_artifact

    spec, node = _spec(ATE), _candidate(ATE, tmp_path)
    art = R.ContrastOfArms().generate(spec, node)
    cand, pair, d1, d0 = art.candidate_binding
    binding = {
        "swapped_arms": (cand, R.contrast_hrepr_binding(spec, swap=True), d1, d0),
        "scaled_deriv0": (cand, pair, d1, R.contrast_deriv_binding(spec, 0, scale="2")),
        "wrong_candidate": (R.contrast_candidate_binding(
            spec, Mul((Const(Fraction(-1)), node))), pair, d1, d0),
    }[which]
    assert binding != art.candidate_binding
    res = check_artifact(art.source, art.theorem_name, tmp_path / f"{which}.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()
    assert res.candidate_bound is False and res.derivative_bound is False


class _Blk:
    """A stand-in `FunctionalBlock` carrying only the scope a test forces."""

    def __init__(self, scope):
        self.source = ""
        self.scope = scope
        self.extra_imports = ()
        from autoeif.formal.functional_codegen import BridgeSpec
        self.bridge = BridgeSpec()


# ---------------------------------------------------------------------------
# The typed witness: which proposition did the kernel accept?
# ---------------------------------------------------------------------------
def test_the_mar_route_binds_its_statement(tmp_path):
    """`mar_mean_library_adapter` declares an `expected_type`, so the reported Lean
    dimensions refer to an artifact whose headline is tied to a declared type.

    Limitation: this route's binders do not
    vary with the specification, so the witness pins the SHAPE (the observed-data
    measure, the coarsening tangent space, the derivative of the clipped
    extension, and AutoEIF's own `candidate`) and catches template drift. What
    ties the certificate to the declared ARM is `armIndicator`, a theorem in the
    file that is false at any level but 1.
    """
    art = R.MARMeanLibraryAdapter().generate(_spec(MAR), _candidate(MAR, tmp_path))
    t = art.expected_type
    assert t
    assert "marObservedTangent Q r" in t
    assert "marMeanBounded_pathwise" in t
    assert "(candidate (marObsMeasure Q r) π m" in t
    # Fully qualified: the witness is appended AFTER the file's `end`, outside
    # the `open ProbabilityTheory in` that scopes the theorem itself.
    assert "ProbabilityTheory.Kernel" in t
    assert "theorem armIndicator" in art.source


def test_the_nuisance_route_binds_its_statement(tmp_path):
    """The AIPW route's ∀-type, rebuilt from `nuisance_binders` — the same DATA
    the template consumes — so it pins the nuisance binders, every positivity
    side condition, the centring identity, the derivative and the candidate."""
    art = R.NuisanceRepresenterFullTangent().generate(
        _spec(ARM0), _candidate(ARM0, tmp_path))
    t = art.expected_type
    assert t
    assert "IsEfficientInfluenceFunction" in t
    assert "deriv P" in t and "(candidate P" in t
    assert "hcentre" in t
    assert "≠ 0" in t, "the positivity side condition is not bound"
    # Rebuilt from the problem, not spliced from the proof template.
    assert R.nuisance_expected_type(_spec(ARM0), _candidate(ARM0, tmp_path)) == t


def test_every_route_that_applies_declares_a_type(tmp_path):
    """No route may leave the runner unable to say WHICH proposition was proved.

    Asserted over the ROUTE TABLE rather than over a list of families, so adding
    a route without a witness fails here instead of silently reporting
    `lean_typechecked=False` downstream.
    """
    unbound = []
    for payload in (MAR, ARM1, ARM0, ATE):
        spec = _spec(payload)
        node = _candidate(payload, tmp_path)
        route = R.select_route(spec, node)
        assert route is not None, payload
        if not route.generate(spec, node).expected_type:
            unbound.append((payload["estimand"]["kind"], route.name))
    assert not unbound, f"routes with no declared statement: {unbound}"
