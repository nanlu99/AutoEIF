"""MAR / AIPW mean, certified via the StatLean library-theorem adapter.

Separate module because this case needs the pinned MARMean StatLean modules
compiled locally (``lean/scripts/build_pinned.sh``); the prebuilt oleans for
that part of the library do not match the pinned revision.
"""
from __future__ import annotations

from fractions import Fraction

import pytest
from _adversarial import (
    DERIVATIVE,
    MEAN_ZERO,
    assert_lean_refused,
    assert_numerically_refuted,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.prelude_pin import binding_heads
from autoeif.ir import (
    Add,
    Const,
    Indicator,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
)
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

MAR_SPEC = {
    "estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R", "covariate": "Z"},
    "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]},
}

_IND = Indicator(Obs("R"), Fraction(1))
_PI = Nuisance("pi", (Obs("Z"),))
_MU = Nuisance("mu1", (Obs("Z"),))
_INV_PI = Pow(_PI, -1)
_PSI = ScalarParam("psi_plug")


def _spec():
    s = ProblemSpec.from_dict(MAR_SPEC)
    s.validate()
    return s


def _true_candidate():
    """φ = 1{R=1}(Y − μ(Z))/π(Z) + μ(Z) − ψ."""
    return Add((
        Mul((_IND, Obs("Y"), _INV_PI)),
        Mul((Const(Fraction(-1)), _IND, _MU, _INV_PI)),
        _MU,
        Mul((Const(Fraction(-1)), _PSI)),
    ))


def test_mar_candidate_passes_numerically(tmp_path):
    r = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS", r.numerical.failures
    assert r.numerical.max_mean_zero_error == 0.0
    assert r.numerical.n_directions >= 45


@lean_available
def test_mar_mean_is_formally_verified(mar_formal_baseline):
    """The candidate is AutoEIF's, the theorem is StatLean's, and the join
    between them is a *proved* pointwise identity rather than an assumption."""
    r = mar_formal_baseline
    assert r.route == "mar_mean_library_adapter"
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]
    from pathlib import Path

    src = Path(r.formal.artifact_path).read_text()
    assert r.candidate_sha in src
    assert "theorem autoeif_eq_statlean" in src
    assert "sorry" not in src
    # bound to the derived candidate and to the COMPILED derivative, the
    # latter through the proved agreement with the library's derivative.
    assert "theorem compiled_derivative_agrees" in src
    assert r.formal.candidate_bound and r.formal.derivative_bound, r.formal.to_dict()
    assert r.proof_scope.certified_eif_relative_to_compiled_derivative is True


#: mutation -> (candidate, the obligation it must break). The three
#: `DERIVATIVE` entries all keep E_P[φ] = 0 exactly, so centring cannot catch
#: them: only the derivative identity ⟨φ, s⟩ = dΨ(s) can. Tagging them is what
#: keeps the test from silently degrading into a centring check.
_MAR_MUTATIONS = {
    # Plug-in estimator only: the entire IPW correction dropped. This is the
    # statistically interesting corruption — it looks like a reasonable
    # estimator and is exactly what a careless derivation might produce. And
    # it is mean-zero, so it is invisible to everything but the derivative.
    "no_ipw_correction": (Add((_MU, Mul((Const(Fraction(-1)), _PSI)))), DERIVATIVE),
    # Weight forgotten: 1{R=1}(Y−μ) without the 1/π.
    "wrong_denominator": (Add((
        Mul((_IND, Obs("Y"))),
        Mul((Const(Fraction(-1)), _IND, _MU)),
        _MU,
        Mul((Const(Fraction(-1)), _PSI)),
    )), DERIVATIVE),
    "wrong_sign": (Mul((Const(Fraction(-1)), _true_candidate())), DERIVATIVE),
    "extra_constant": (Add((_true_candidate(), Const(Fraction(1)))), MEAN_ZERO),
}


@pytest.fixture(scope="module")
def mar_numeric_baseline(tmp_path_factory):
    """Accepted control for the numerical MAR mutations: same spec, same layer,
    honest candidate."""
    return run(_spec(), artifact_dir=tmp_path_factory.mktemp("mar-num-ok"),
               skip_formal=True)


@pytest.fixture(scope="module")
def mar_formal_baseline(tmp_path_factory):
    """Accepted control for the Lean MAR mutations."""
    r = run(_spec(), artifact_dir=tmp_path_factory.mktemp("mar-ok"))
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    return r


@pytest.mark.parametrize("name,mutant,violates",
                         [(k, m, v) for k, (m, v) in sorted(_MAR_MUTATIONS.items())])
def test_numerical_verifier_rejects_mutated_mar_candidates(
        name, mutant, violates, tmp_path, mar_numeric_baseline):
    r = run(_spec(), artifact_dir=tmp_path, skip_formal=True, candidate_override=mutant)
    assert_numerically_refuted(r, mar_numeric_baseline, name, violates)


@lean_available
@pytest.mark.parametrize("name,mutant",
                         [(k, m) for k, (m, _v) in sorted(_MAR_MUTATIONS.items())])
def test_mutated_mar_candidates_fail_the_generated_lean_proof(
        name, mutant, tmp_path, mar_formal_baseline):
    """The adapter route must be sensitive to the candidate.

    `formal is not None and status != "VERIFIED"` would also
    hold if the mutant had fallen off `mar_mean_library_adapter` onto a route
    that happens to fail, or if `lean` had never run. `assert_lean_refused`
    pins the route, the artifact, and a non-zero `lean` exit.
    """
    r = run(_spec(), artifact_dir=tmp_path, candidate_override=mutant)
    assert_lean_refused(r, mar_formal_baseline, name)


def test_numerical_error_blocks_a_clean_formally_verified_verdict(tmp_path):
    """A Lean proof the independent layer never corroborated must not be
    reported as a clean FORMALLY_VERIFIED.

    When the numerical evaluator cannot supply `psi_plug` it returns ERROR;
    adjudication must then not report FORMALLY_VERIFIED, because the certificate
    would have no independent corroboration.
    """
    from autoeif import pipeline as _pl

    r = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    r.numerical.status = "ERROR"
    r.numerical.reason = "simulated evaluator failure"

    class _FakeFormal:
        ok = True
        status = "VERIFIED"

    r.formal = _FakeFormal()
    # Output gate: an UNCORROBORATED certificate is incomplete, not a
    # contradiction -- nothing refuted it. It is still never a clean
    # FORMALLY_VERIFIED: the gate reports REQUIRED_CHECKS_INCOMPLETE and releases
    # no candidate (never INCONSISTENT_VERIFICATION_RESULTS).
    r.verdict = _pl._adjudicate(r)
    assert any("uncorroborated" in w for w in r.warnings)
    _pl._apply_output_gates(r, r.spec)
    assert r.verdict == Verdict.REQUIRED_CHECKS_INCOMPLETE
    assert r.verdict != Verdict.FORMALLY_VERIFIED
    assert "NUMERICAL_ERROR" in r.candidate_withheld["reason_codes"]


# ---------------------------------------------------------------------------
# the adapter's two outside equations
# ---------------------------------------------------------------------------
def test_the_mar_equations_are_rendered_in_statleans_own_coordinates():
    """One `rfl` then pins the candidate, the coordinate correspondence
    (`Y ↦ o.ry`, the OBSERVED response) and the centring together."""
    from autoeif.formal import routes as R

    art = R.MARMeanLibraryAdapter().generate(_spec(), _true_candidate())
    cand, hrepr = art.candidate_binding
    for eq in (cand, hrepr):
        assert "o.ry" in eq and "ind o.r" in eq and "o.x" in eq
        assert "coordOut" not in eq and "coordTrt" not in eq and "coordCov" not in eq
        assert eq not in art.source
    assert "marMean_Ψ π P" in cand and "(candidate P π m" in cand
    assert hrepr.startswith("∀ {X : Type*} [MeasurableSpace X] (π m : X → ℝ),")
    assert "hReprMAR π m" in art.expected_type and "∧ ∀ (hh" in art.expected_type


def test_the_mar_derivative_equation_does_not_move_with_the_candidate():
    from autoeif.formal import routes as R

    good = R.MARMeanLibraryAdapter().generate(_spec(), _true_candidate())
    bad = R.MARMeanLibraryAdapter().generate(
        _spec(), Mul((Const(Fraction(-1)), _true_candidate())))
    assert bad.candidate_binding[0] != good.candidate_binding[0]
    assert bad.candidate_binding[1] == good.candidate_binding[1]


def _swap_candidate_for_the_library_formula(src: str) -> str:
    """`autoeifRaw := marMean_eif` -- certify StatLean's formula, not the IR.

    The provenance header still names the DERIVED candidate's hash; only the
    Lean definition changed, plus the two proof steps that become trivial.
    """
    i = src.index("noncomputable def autoeifRaw (π m : X → ℝ) (ψ : ℝ) : MARObs X → ℝ :=\n")
    j = src.index("\n", src.index(":=\n", i) + 3)
    src = (src[:i] + "noncomputable def autoeifRaw (π m : X → ℝ) (ψ : ℝ) : "
           "MARObs X → ℝ :=\n  marMean_eif π m ψ" + src[j:])
    old = ("  simp only [autoeifRaw, armIndicator, coordOut, coordCov, marMean_eif]\n"
           "  field_simp\n  ring\n")
    assert src.count(old) == 1
    src = src.replace(old, "  first | rfl | simp [autoeifRaw]\n")
    old = "  congr 1\n  exact autoeif_eq_statlean π m _ hπ\n"
    assert src.count(old) == 1
    return src.replace(old, "  congr 1\n  try exact autoeif_eq_statlean π m _ hπ\n")


@lean_available
def test_a_candidate_swapped_for_the_library_formula_is_refused(tmp_path):
    """With no outside equation the swapped file is VERIFIED; with the candidate
    equation it is refused. Same file both times, so the refusal is attributable."""
    from autoeif.formal import routes as R
    from autoeif.formal.runner import check_artifact

    spec = _spec()
    node = run(spec, artifact_dir=tmp_path / "d", skip_formal=True).candidate_node
    art = R.MARMeanLibraryAdapter().generate(spec, node)
    bad = _swap_candidate_for_the_library_formula(art.source)
    assert art.candidate_sha in bad
    old = check_artifact(bad, art.theorem_name, tmp_path / "old.lean", timeout=2400,
                         expected_type=art.expected_type, candidate_binding=(),
                         statement_names=binding_heads(art.candidate_binding))
    assert old.status == "VERIFIED", old.to_dict()
    new = check_artifact(bad, art.theorem_name, tmp_path / "new.lean", timeout=2400,
                         expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding)
    assert new.status != "VERIFIED", new.to_dict()
    assert "(candidate P" in new.reason, new.reason


@lean_available
def test_a_false_mar_derivative_equation_is_refused(tmp_path):
    """Positive sibling: `test_mar_mean_is_formally_verified` (both equations)."""
    from autoeif.formal import routes as R
    from autoeif.formal.runner import check_artifact

    spec = _spec()
    node = run(spec, artifact_dir=tmp_path / "d", skip_formal=True).candidate_node
    art = R.MARMeanLibraryAdapter().generate(spec, node)
    res = check_artifact(art.source, art.theorem_name, tmp_path / "x.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=(art.candidate_binding[0],
                                            R.mar_hrepr_binding(spec, scale="2")),
                                            prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()
    assert "hReprMAR" in res.reason, res.reason


@lean_available
def test_the_level_one_arm_is_bound_through_the_adapter(tmp_path):
    """The potential-outcome mean at level 1 is the same observed-data
    functional; its certificate is bound to its own candidate and derivative."""
    arm1 = ProblemSpec.from_dict({
        "estimand": {"kind": "potential_outcome_mean", "outcome": "Y",
                     "treatment": "X", "covariate": "Z", "level": 1},
        "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}})
    arm1.validate()
    r = run(arm1, artifact_dir=tmp_path)
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.route == "mar_mean_library_adapter"
    assert r.formal.candidate_bound and r.formal.derivative_bound
    assert r.proof_scope.certified_eif_relative_to_compiled_derivative is True
