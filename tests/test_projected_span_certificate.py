"""The projected certificate for a finite declared span.

WHAT THIS ROUTE DOES. `project_symbolic` computes `Π_T φ` for a declared span
and the pipeline returns it; `ProjectedSpannedTangent` is the formal route that
accepts it (`RepresenterSpannedTangent` only admits the case where the
estimand's own coordinate IS the generator).

WHAT THESE TESTS PIN.

1. The acceptance case: `E[Y]` on `span{Z − E[Z]}` returns
   `Cov(Y,Z)/Var(Z)·(Z − E[Z])` AND gets a certificate that formally connects it.
2. The normal equations are a real obligation. The mutants below stay INSIDE the
   span — a rescaled projection is still in `T` — so membership alone cannot
   catch them. Only the projection content can.
3. A singular Gram is refused in Python, before any Lean is generated. This is
   The reason: Lean totalises `x / 0 = 0`, and a certificate carrying an
   UNSATISFIABLE `det G ≠ 0` would compile and establish nothing. A vacuous
   hypothesis makes the certificate compile and establish nothing.
4. Near-degeneracy is a numerical question and is tested as one. It never
   becomes a tolerance standing in for the mathematical hypothesis.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.prelude_pin import binding_heads
from autoeif.formal.span_codegen import projection_prelude, span_certificate
from autoeif.ir import Add, Const, Mul, Obs, to_sympy
from autoeif.numeric import default_laws, eval_ir
from autoeif.pipeline import Verdict, run
from autoeif.project_symbolic import project_symbolic
from autoeif.projection import inner, project
from autoeif.spec import ProblemSpec
from autoeif.tangent_space import SpannedTangent

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

#: The acceptance case. The nonparametric influence function `Y − E[Y]` is NOT
#: in `span{Z − E[Z]}`, so the efficient one is a genuinely different object.
SPAN_Z = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "score_span", "observation": ["Y", "Z"],
              "generator": {"of": "Z"}},
}
#: The case where the estimand's coordinate is the
#: generator, so nothing is projected.
SPAN_Y = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "score_span", "observation": ["Y", "Z"],
              "generator": {"of": "Y"}},
}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _candidate(payload, tmp_path, **kw):
    return run(_spec(payload), artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True, **kw).candidate_node


def _tangent(coords):
    """A declared span over several coordinates, built directly as a
    `SpannedTangent` (no spec round trip needed for the projection and
    certificate tests below)."""
    return SpannedTangent(
        generators=tuple((f"{c}_centred", (lambda o, _n=c: o[_n])) for c in coords),
        label="score span of " + ", ".join(coords),
        generator_coords=tuple(coords),
    )


# ---------------------------------------------------------------------------
# The route is reached at all
# ---------------------------------------------------------------------------
def test_the_projected_span_has_a_route(tmp_path):
    """A spec on a declared span with a projected candidate has a formal route."""
    spec = _spec(SPAN_Z)
    node = _candidate(SPAN_Z, tmp_path)
    route = R.select_route(spec, node)
    assert route is not None
    assert route.name == "projected_spanned_tangent"


def test_the_self_generator_case_keeps_its_shorter_route(tmp_path):
    """Ordering matters: where the candidate IS the generator the older route's
    proof is shorter, and the projected route would have to prove
    `(E[b²]/E[b²])·b = b`, which needs the non-degeneracy hypothesis it does not
    have at that point."""
    spec = _spec(SPAN_Y)
    node = _candidate(SPAN_Y, tmp_path)
    assert R.select_route(spec, node).name == "representer_spanned_tangent"


def test_the_route_does_not_inspect_the_candidate(tmp_path):
    """Applicability is a property of the ESTIMAND and the MODEL.

    Deciding in Python whether this candidate is the projection would make
    Python the arbiter of candidate correctness, which is the self-certification
    the architecture exists to avoid. Lean decides; the route only offers.
    """
    spec = _spec(SPAN_Z)
    good = _candidate(SPAN_Z, tmp_path)
    wrong = Mul((Const(Fraction(-1)), good))
    assert R.ProjectedSpannedTangent().applies(spec, good)
    assert R.ProjectedSpannedTangent().applies(spec, wrong)


# ---------------------------------------------------------------------------
# The acceptance case: the regression coefficient, and its certificate
# ---------------------------------------------------------------------------
def test_the_answer_is_the_regression_coefficient(tmp_path):
    text = str(to_sympy(_candidate(SPAN_Z, tmp_path)))
    assert "Z_star - Expectation(Z)" in text
    assert "Expectation((Y - Expectation(Y))*(Z - Expectation(Z)))" in text
    assert "Expectation((Z - Expectation(Z))**2)" in text


def test_the_certificate_states_all_four_obligations(tmp_path):
    spec = _spec(SPAN_Z)
    art = R.ProjectedSpannedTangent().generate(spec, _candidate(SPAN_Z, tmp_path))
    for name in ("normal_eq0", "candidate_mem", "autoeif_certificate",
                 "residual_orthogonal",
                 "projection_does_not_increase_variance"):
        assert name in art.source, name
    # The reusable half travels inside the artifact, so a third party needs only
    # `lean` and the pinned StatLean to re-check it.
    assert "AutoEIF.Projection.isEIF_of_normal_equations" in art.source
    assert "namespace AutoEIF.Projection" in art.source


def test_the_prelude_comes_from_the_hand_proof_file():
    """One source of truth: the inlined lemmas are read from
    `lean/proofs/Projection.lean`, so the copy inside a certificate cannot drift
    from the file the hand-proof test compiles."""
    p = projection_prelude()
    for name in ("inner_eq_on_span", "isEIF_of_normal_equations",
                 "projected_norm_le", "residual_orthogonal", "inner_candidate"):
        assert name in p, name
    assert "sorry" not in p


def test_the_nondegeneracy_is_an_explicit_hypothesis(tmp_path):
    """`E[b²] > 0` — here `det G ≠ 0` — must be visible in the theorem and in
    the reported assumptions, never implicit in a division."""
    spec = _spec(SPAN_Z)
    art = R.ProjectedSpannedTangent().generate(spec, _candidate(SPAN_Z, tmp_path))
    assert "(hdet : " in art.source and "≠ 0" in art.source
    assert any("NON-DEGENERACY" in a for a in art.assumptions)
    assert any("totalised" in a for a in art.assumptions)


def test_the_scope_stops_where_the_proof_does(tmp_path):
    spec = _spec(SPAN_Z)
    art = R.ProjectedSpannedTangent().generate(spec, _candidate(SPAN_Z, tmp_path))
    assert art.scope.candidate_membership == "PROVED"
    assert art.scope.candidate_representation == "PROVED"
    # Bounded affine paths are one path class, not every model-valid path.
    assert art.scope.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    assert art.scope.tangent_connection == "DECLARED"
    assert art.scope.certified_eif_relative_to_compiled_derivative is False
    assert any("DECLARED" in n for n in art.scope.notes)
    assert any("Gram determinant" in n for n in art.scope.notes)


# ---------------------------------------------------------------------------
# The typed witness is rendered from the SPECIFICATION
# ---------------------------------------------------------------------------
def test_the_expected_type_names_the_declared_model_not_the_template(tmp_path):
    """The witness must bind the theorem to the declared tangent space, the
    declared derivative and the exact candidate. A type spliced from the proof
    template would be true by construction."""
    spec = _spec(SPAN_Z)
    art = R.ProjectedSpannedTangent().generate(spec, _candidate(SPAN_Z, tmp_path))
    t = art.expected_type
    assert t, "the projected route must bind its statement"
    assert "Pathwise.IsEfficientInfluenceFunction" in t
    assert "(T P Y Z hZ)" in t          # the DECLARED restricted tangent space
    assert "(deriv P Y Z hh hZ)" in t   # the derivative built from the estimand
    assert "(candidate P Y Z hZ).toL2ZeroMean" in t
    assert "hdet" in t                  # the non-degeneracy, not hidden
    # It is not a substring of the template's own theorem statement line.
    assert t not in art.source


def test_the_expected_type_tracks_the_declared_generator(tmp_path):
    """Change the model's generator and the bound statement changes with it."""
    a = R.ProjectedSpannedTangent().generate(
        _spec(SPAN_Z), _candidate(SPAN_Z, tmp_path)).expected_type
    other = dict(SPAN_Z)
    other["model"] = dict(SPAN_Z["model"], observation=["Y", "Z", "W"],
                          generator={"of": "W"})
    b = R.ProjectedSpannedTangent().generate(
        _spec(other), _candidate(other, tmp_path)).expected_type
    assert a != b


# ---------------------------------------------------------------------------
# Singular and near-singular Gram matrices
# ---------------------------------------------------------------------------
def test_dependent_generators_are_refused_with_a_reason():
    """A repeated coordinate makes `det G` identically zero. Cramer's rule then
    divides by zero, and in Lean `x / 0 = 0` — so a generated certificate would
    carry `det G ≠ 0` as an UNSATISFIABLE hypothesis and compile vacuously.

    Refusing in Python is what keeps that certificate from ever existing.
    """
    proj = project_symbolic(_tangent(["Z", "Z"]), Obs("Y"))
    assert not proj.ok
    assert "linearly dependent" in proj.reason
    assert "singular" in proj.reason
    assert proj.node is None


def test_a_dependent_span_reaches_no_route():
    """And the refusal propagates: no certificate is generated at all."""
    class Dependent:
        kind = "spanned"
        is_full = False
        generator_coords = ("Z", "Z")

    assert not project_symbolic(Dependent(), Obs("Y")).ok


def test_near_degeneracy_is_a_numerical_question_not_a_tolerance(tmp_path):
    """Two nearly collinear generators still admit an exact projection.

    The point of this test is what it does NOT do: there is no tolerance below
    which the projection is refused. Degeneracy is a mathematical hypothesis
    (`det G ≠ 0`) carried by the theorem; "nearly degenerate" is a numerical
    conditioning question and is answered numerically.
    """
    spec = _spec(SPAN_Z)
    phi = R.centred_representer(R.representer_for(spec))
    tangent = _tangent(["Z", "Y"])
    proj = project_symbolic(tangent, phi)
    assert proj.ok, proj.reason

    for law in default_laws(spec):
        env = [dict(zip(law.coords, pt)) for pt in law.support]
        sym = [eval_ir(proj.node, e, law) for e in env]
        num = project(tangent, law, [eval_ir(phi, e, law) for e in env])
        assert sym == num, law.label


# ---------------------------------------------------------------------------
# The projection laws, on the returned candidate
# ---------------------------------------------------------------------------
def test_the_residual_is_orthogonal_to_every_declared_direction(tmp_path):
    spec = _spec(SPAN_Z)
    phi = R.centred_representer(R.representer_for(spec))
    projected = _candidate(SPAN_Z, tmp_path)
    for law in default_laws(spec):
        env = [dict(zip(law.coords, pt)) for pt in law.support]
        res = [eval_ir(phi, e, law) - eval_ir(projected, e, law) for e in env]
        for _name, direction in spec.model.tangent.score_directions(law):
            assert inner(law, res, direction) == 0, law.label


def test_projection_does_not_increase_variance(tmp_path):
    """`‖Π_T φ‖ ≤ ‖φ‖`, which in L²₀(P) is the variance bound. The generated
    certificate states this as a theorem; here it is also measured."""
    spec = _spec(SPAN_Z)
    phi = R.centred_representer(R.representer_for(spec))
    projected = _candidate(SPAN_Z, tmp_path)
    for law in default_laws(spec):
        env = [dict(zip(law.coords, pt)) for pt in law.support]
        v_raw = [eval_ir(phi, e, law) for e in env]
        v_proj = [eval_ir(projected, e, law) for e in env]
        assert inner(law, v_proj, v_proj) <= inner(law, v_raw, v_raw), law.label


def test_a_valid_influence_function_outside_T_gets_no_efficiency_claim(tmp_path):
    """`Y − E[Y]` represents the derivative but is not in `T`. Turning the
    projection off must yield the diagnosis, not a certificate."""
    r = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, project_onto_tangent=False)
    assert r.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert r.tangent.membership == "NOT_IN_TANGENT"


def test_the_adjudicator_explains_the_case_that_actually_occurred(tmp_path):
    """Symbolic restricted projection is returned — that is what
    `_project_if_needed` does and what the projected certificate certifies. The
    explanation depends on which of the three actual situations the reader is in.
    """
    opted_out = run(_spec(SPAN_Z), artifact_dir=tmp_path, skip_formal=True,
                    skip_continuous=True, project_onto_tangent=False)
    warn = " ".join(opted_out.warnings)
    assert "not yet returned as a symbolic candidate" not in warn
    assert "Projection was not attempted on this run" in warn

    factorised = run(_spec({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "factorized", "observation": ["X", "A", "Y"],
                  "factors": [
                      {"of": "X", "given": [], "status": "unrestricted"},
                      {"of": "A", "given": ["X"], "status": "known"},
                      {"of": "Y", "given": ["X", "A"], "status": "unrestricted"}]},
    }), artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    warn2 = " ".join(factorised.warnings)
    assert factorised.projection is not None and factorised.projection.ok
    assert factorised.projected_from_ir
    assert factorised.tangent.membership == "IN_TANGENT"
    assert "THE REPORTED EIF IS A PROJECTION" in warn2
    assert "No closed-form projection onto this tangent space is encoded" not in warn2
    assert "not yet returned as a symbolic candidate" not in warn2

    # Preserve the refusal explanation on a genuinely unsupported projector,
    # rather than calling the supported known-factor chain unsupported.
    parametric = run(_spec({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "factorized", "observation": ["X", "Y"],
                  "factors": [
                      {"of": "X", "given": [], "status": "known"},
                      {"of": "Y", "given": ["X"], "status": "parametric",
                       "generators": [{"name": "y_score", "monomial": {"Y": 1}}]}]},
    }), artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert parametric.projection is not None and not parametric.projection.ok
    assert parametric.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert "parametric" in parametric.projection.reason.lower()
    assert "No closed-form projection onto this tangent space is encoded" in " ".join(
        parametric.warnings)


# ---------------------------------------------------------------------------
# Higher dimensions, at the level the codegen supports
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("coords", [["Z"], ["Z", "W"], ["Z", "W", "V"]])
def test_the_generator_handles_spans_of_dimension_one_to_three(coords):
    """One reusable normal-equation theorem serves every dimension: the Lean
    that grows with `k` is the Gram system, never the Hilbert-space argument."""
    payload = {"estimand": {"kind": "mean", "of": "Y"},
               "model": {"kind": "score_span",
                         "observation": ["Y"] + coords,
                         "generator": {"of": coords[0]}}}
    spec = _spec(payload)
    h = R.representer_for(spec)
    proj = project_symbolic(_tangent(coords), R.centred_representer(h))
    assert proj.ok
    obs = sorted({n.name for n in R._obs_names(h)} | set(coords))
    cert = span_certificate(spec, proj.node, proj, h, obs,
                            "projected_spanned_tangent")
    for j in range(len(coords)):
        assert f"normal_eq{j}" in cert.source
    assert "AutoEIF.Projection.isEIF_of_normal_equations" in cert.source
    # No determinant is expanded inside the Hilbert-space reasoning.
    assert "isEIF_of_normal_equations hh" in cert.source


@pytest.mark.parametrize("estimand", [
    {"kind": "mean", "of": "Y"},
    {"kind": "variance", "of": "Y"},
    {"kind": "cdf", "of": "Y", "at": "1/2"},
])
def test_the_route_covers_every_estimand_with_an_encoded_representer(
        estimand, tmp_path):
    """The route is keyed on the ESTIMAND FAMILY and the MODEL, so it reaches
    whatever `representer_for` encodes — not just the mean.

    The generated certificates for all three compile against real Lean with axioms `[propext, Classical.choice, Quot.sound]`. That
    matters because a route that fired on families it could not actually prove
    would turn an honest `FORMAL_VERIFICATION_UNSUPPORTED` into a
    `FORMAL_PROOF_FAILED`, which reads as a defeat rather than a gap.
    """
    payload = {"estimand": estimand,
               "model": {"kind": "score_span", "observation": ["Y", "Z"],
                         "generator": {"of": "Z"}}}
    spec = _spec(payload)
    node = _candidate(payload, tmp_path)
    route = R.select_route(spec, node)
    assert route is not None and route.name == "projected_spanned_tangent"
    art = route.generate(spec, node)
    assert "normal_eq0" in art.source and art.expected_type


def test_the_spec_layer_can_declare_a_multi_generator_span():
    """`project_symbolic` and `span_codegen` both handle `k ≤ 3`, and `spec.py`
    accepts a two-dimensional span, so a *specification* can ask for one; the
    tangent carries both generators."""
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "score_span", "observation": ["Y", "Z", "W"],
                  "generator": {"of": ["Z", "W"]}},
    })
    spec.validate()
    assert spec.model.tangent.generator_coords == ("Z", "W")


def test_a_single_generator_may_still_be_declared_as_a_bare_string():
    """The common case must not have to become a list."""
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "score_span", "observation": ["Y", "Z"],
                  "generator": {"of": "Z"}},
    })
    spec.validate()
    assert spec.model.tangent.generator_coords == ("Z",)


def test_a_repeated_generator_is_refused_because_it_would_be_vacuous():
    """A repeated generator
    makes `det G` identically zero, so the Lean hypothesis `det G ≠ 0` would be
    UNSATISFIABLE and the certificate would compile while establishing nothing."""
    from autoeif.spec import SpecError

    with pytest.raises(SpecError, match="singular"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "score_span", "observation": ["Y", "Z", "W"],
                      "generator": {"of": ["Z", "Z"]}},
        }).validate()


def test_an_undeclared_generator_coordinate_is_refused():
    from autoeif.spec import SpecError

    with pytest.raises(SpecError, match="not among"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "mean", "of": "Y"},
            "model": {"kind": "score_span", "observation": ["Y", "Z"],
                      "generator": {"of": ["Z", "Q"]}},
        }).validate()


# ---------------------------------------------------------------------------
# Adversarial, in FORMAL isolation
# ---------------------------------------------------------------------------
def _mutants(node):
    return {
        # Still mean-zero, still a multiple of the generator, so still IN the
        # span. Membership cannot catch it; only the normal equations can.
        "scaled": Mul((Const(Fraction(4, 3)), node)),
        "sign": Mul((Const(Fraction(-1)), node)),
        "offset": Add((node, Const(Fraction(1, 5)))),
    }


def test_the_in_span_mutant_really_is_in_the_span(tmp_path):
    """Guards the sharpness of the adversarial test below: if the rescaled
    candidate left `T`, the Lean failure could be membership rather than the
    projection identity, and the test would prove less than it claims."""
    spec = _spec(SPAN_Z)
    node = _candidate(SPAN_Z, tmp_path)
    scaled = _mutants(node)["scaled"]
    for law in default_laws(spec):
        env = [dict(zip(law.coords, pt)) for pt in law.support]
        vals = [eval_ir(scaled, e, law) for e in env]
        assert project(spec.model.tangent, law, vals) == vals, law.label


@lean_available
@pytest.mark.slow
def test_the_projected_certificate_checks(tmp_path):
    from autoeif.formal.runner import check_artifact

    spec = _spec(SPAN_Z)
    art = R.ProjectedSpannedTangent().generate(spec, _candidate(SPAN_Z, tmp_path))
    res = check_artifact(art.source, art.theorem_name, tmp_path / "ok.lean",
                         timeout=2400, expected_type=art.expected_type,
                         prelude_pins=getattr(art, "prelude_pins", ()),
                         statement_names=binding_heads(art.candidate_binding))
    assert res.status == "VERIFIED", f"{res.reason}\n{res.stderr[-4000:]}"
    assert "sorryAx" not in res.axioms
    assert res.type_checked, "the headline theorem was not bound to its statement"


@lean_available
@pytest.mark.slow
def test_the_typed_witness_rejects_a_different_proposition(tmp_path):
    """The witness must bind the theorem, not merely resolve its name.

    Same artifact, same proof, same axioms — only the DECLARED statement is
    changed, to the (false) claim that the *unprojected* influence function is
    the EIF on this restricted space. A witness that tolerated that would
    establish nothing about which proposition was proved.
    """
    from autoeif.formal.runner import check_artifact

    spec = _spec(SPAN_Z)
    art = R.ProjectedSpannedTangent().generate(spec, _candidate(SPAN_Z, tmp_path))
    wrong = art.expected_type.replace("(candidate P Y Z hZ).toL2ZeroMean",
                                      "(hCentred P Y Z hh).toL2ZeroMean")
    assert wrong != art.expected_type, "the substitution did not apply"
    res = check_artifact(art.source, art.theorem_name, tmp_path / "wt.lean",
                         timeout=2400, expected_type=wrong,
                         prelude_pins=getattr(art, "prelude_pins", ()),
                         statement_names=binding_heads(art.candidate_binding))
    assert res.status != "VERIFIED"
    assert not res.type_checked


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("name", ["scaled", "sign", "offset"])
def test_a_candidate_that_is_not_the_projection_fails_in_formal_isolation(
        name, tmp_path):
    """No numerical layer runs here. The kernel alone must reject it."""
    from autoeif.formal.runner import check_artifact

    spec = _spec(SPAN_Z)
    node = _candidate(SPAN_Z, tmp_path)
    art = R.ProjectedSpannedTangent().generate(spec, _mutants(node)[name])
    res = check_artifact(art.source, art.theorem_name, tmp_path / f"{name}.lean",
                         timeout=2400, expected_type=art.expected_type,
                         prelude_pins=getattr(art, "prelude_pins", ()),
                         statement_names=binding_heads(art.candidate_binding))
    assert res.status != "VERIFIED", (
        f"the {name} mutant produced an accepted certificate; the projection "
        f"content of this route is not load-bearing"
    )
