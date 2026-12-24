"""The potential-outcome mean and the average treatment effect.

`tests/cases/textbook/test_ex5_potential_outcome_mean.py` checks both arms
against the textbook AIPW form, and `mar_mean` is the a=1 arm with the
treatment coordinate renamed "indicator". The typed input layer can ASK for
them, so the single most commonly wanted estimand in causal inference is
reachable without dropping down to the Python DSL.

The tests below pin four things:

1. the derived ATE equals the textbook AIPW influence function, checked by
   symbolic subtraction rather than by reading;
2. a contrast carries one centring scalar PER ARM -- collapsing them onto a
   single plug-in Psi would be wrong, because they are different numbers;
3. the independent numerical layer, which computes Psi by the g-formula and
   never touches the derivation, fails to refute it;
4. identification is presented as an assumption, not as something established.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp
from _adversarial import (
    DERIVATIVE,
    MEAN_ZERO,
    assert_lean_refused,
    assert_numerically_refuted,
)

from autoeif.numeric import DiscreteLaw, psi_evaluator
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

COORDS = ("Y", "X", "Z")


def _spec(estimand, assumptions=()):
    s = ProblemSpec.from_dict({
        "estimand": estimand,
        "model": {"kind": "nonparametric", "observation": list(COORDS),
                  "assumptions": list(assumptions)},
    })
    s.validate()
    return s


ARM1 = {"kind": "potential_outcome_mean", "outcome": "Y", "treatment": "X",
        "covariate": "Z", "level": 1}
ARM0 = {"kind": "potential_outcome_mean", "outcome": "Y", "treatment": "X",
        "covariate": "Z", "level": 0}
ATE = {"kind": "ate", "outcome": "Y", "treatment": "X", "covariate": "Z",
       "levels": [1, 0]}


def _law():
    """A confounded law: X depends on Z, and Y depends on both."""
    raw = {
        (0, 0, 0): 5, (1, 0, 0): 3, (0, 1, 0): 2, (1, 1, 0): 4,
        (0, 0, 1): 2, (1, 0, 1): 2, (0, 1, 1): 3, (1, 1, 1): 7,
    }
    total = sum(raw.values())
    return DiscreteLaw(
        coords=COORDS,
        support=tuple(tuple(Fraction(v) for v in pt) for pt in raw),
        probs=tuple(Fraction(w, total) for w in raw.values()),
        label="confounded",
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def test_both_kinds_parse_and_describe():
    assert "X=1" in _spec(ARM1).estimand.describe()
    text = _spec(ATE).estimand.describe()
    assert "ATE" in text and "X=1" in text and "X=0" in text


def test_ate_requires_exactly_two_levels():
    with pytest.raises(SpecError, match="two-element list"):
        ProblemSpec.from_dict({
            "estimand": {**ATE, "levels": [1, 0, 2]},
            "model": {"kind": "nonparametric", "observation": list(COORDS)},
        })


def test_a_contrast_of_identical_levels_is_refused():
    """It is identically zero, which is not an average treatment effect."""
    with pytest.raises(SpecError, match="identically zero"):
        ProblemSpec.from_dict({
            "estimand": {**ATE, "levels": [1, 1]},
            "model": {"kind": "nonparametric", "observation": list(COORDS)},
        })


def test_treatment_coordinate_must_be_declared():
    """Cross-field checks live in `validate()`, not in `from_dict`."""
    with pytest.raises(SpecError, match="absent from"):
        _spec({**ATE, "treatment": "W"})


# ---------------------------------------------------------------------------
# The derived influence function is the textbook one
# ---------------------------------------------------------------------------
def test_the_arm_matches_the_textbook_aipw_form(tmp_path):
    derived = run(_spec(ARM1), artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True).candidate_sympy
    Ys, Xs, Zs = (sp.Symbol(n, real=True) for n in ("Y_star", "X_star", "Z_star"))
    psi1 = sp.Symbol("psi_1", real=True)
    m1, pi1 = sp.Function("m1"), sp.Function("pi1")
    textbook = (sp.KroneckerDelta(1, Xs) / pi1(Zs) * (Ys - m1(Zs))
                + m1(Zs) - psi1)
    assert sp.simplify(sp.expand(sp.together(derived - textbook))) == 0


def test_the_ate_matches_the_textbook_aipw_contrast(tmp_path):
    """φ = 1{X=1}/π₁·(Y−m₁) − 1{X=0}/π₀·(Y−m₀) + m₁ − m₀ − (Ψ₁−Ψ₀)."""
    derived = run(_spec(ATE), artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True).candidate_sympy
    Ys, Xs, Zs = (sp.Symbol(n, real=True) for n in ("Y_star", "X_star", "Z_star"))
    psi1, psi0 = sp.Symbol("psi_1", real=True), sp.Symbol("psi_0", real=True)
    m1, m0 = sp.Function("m1"), sp.Function("m0")
    pi1, pi0 = sp.Function("pi1"), sp.Function("pi0")
    textbook = (
        sp.KroneckerDelta(1, Xs) / pi1(Zs) * (Ys - m1(Zs))
        - sp.KroneckerDelta(0, Xs) / pi0(Zs) * (Ys - m0(Zs))
        + m1(Zs) - m0(Zs) - (psi1 - psi0)
    )
    assert sp.simplify(sp.expand(sp.together(derived - textbook))) == 0


def test_a_contrast_carries_one_centring_scalar_per_arm(tmp_path):
    """Ψ₁ and Ψ₀ are different numbers; a single plug-in would be wrong."""
    r = run(_spec(ATE), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    names = {s.name for s in r.candidate_sympy.free_symbols}
    assert "psi_1" in names and "psi_0" in names
    assert "psi_plug" not in names


# ---------------------------------------------------------------------------
# The independent numerical layer
# ---------------------------------------------------------------------------
def test_psi_is_the_g_formula_not_a_weighting_identity():
    """Ψ_a is evaluated as written: stratify, regress, average over Z."""
    law = _law()
    psi1 = psi_evaluator(_spec(ARM1))(law)
    psi0 = psi_evaluator(_spec(ARM0))(law)
    assert psi_evaluator(_spec(ATE))(law) == psi1 - psi0


@pytest.mark.parametrize("estimand", [ARM1, ARM0, ATE],
                         ids=["arm1", "arm0", "ate"])
def test_numerical_falsification_fails_to_refute(estimand, tmp_path):
    r = run(_spec(estimand), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    assert r.numerical.status == "PASS", r.numerical.failures


@pytest.mark.parametrize("mutation,violates", [("offset", MEAN_ZERO),
                                               ("scale", DERIVATIVE),
                                               ("sign", DERIVATIVE)])
def test_wrong_ate_candidates_are_refuted(mutation, violates, tmp_path):
    """`violates` is the obligation each corruption must break.

    `scale` and `sign` keep E_P[phi] = 0 exactly, so only the derivative
    identity can catch them; if the centring check is what fires, the
    derivative half has stopped being exercised without going red.
    """
    from autoeif.ir import Add, Const, Mul

    spec = _spec(ATE)
    control = run(spec, artifact_dir=tmp_path, skip_formal=True,
                  skip_continuous=True)
    good = control.candidate_node
    mutant = {
        "offset": Add((good, Const(Fraction(1, 5)))),
        "scale": Mul((Const(Fraction(4, 3)), good)),
        "sign": Mul((Const(Fraction(-1)), good)),
    }[mutation]
    r = run(spec, artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, candidate_override=mutant)
    assert_numerically_refuted(r, control, mutation, violates)


# ---------------------------------------------------------------------------
# Declined layers and stated assumptions
# ---------------------------------------------------------------------------
def test_the_continuous_layer_declines_the_ate_and_says_at_which_level():
    """The refusal is at the ESTIMAND-KIND level, not at the level of the model.

    The reason the layer returns is
    `no continuous Ψ evaluator for estimand kind 'ate'`: `ate` is simply not in
    `CONTINUOUS_SUPPORTED_KINDS`, and the decision is taken before any law is
    built; it is not a statement that the treatment coordinate is discrete, so
    the law is mixed and the tensor quadrature rule does not represent it.

    The accepted control is a kind that IS in the declared set, under the same
    call, so this cannot pass on an evaluator factory that refuses everything.
    """
    from autoeif.numeric_continuous import (
        CONTINUOUS_SUPPORTED_KINDS,
        ContinuousVerifierError,
        psi_evaluator_continuous,
    )

    mean = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": list(COORDS)},
    })
    mean.validate()
    assert "mean" in CONTINUOUS_SUPPORTED_KINDS
    assert callable(psi_evaluator_continuous(mean))     # accepted control

    assert "ate" not in CONTINUOUS_SUPPORTED_KINDS
    with pytest.raises(ContinuousVerifierError,
                       match="no continuous .* evaluator for estimand kind 'ate'"):
        psi_evaluator_continuous(_spec(ATE))


def test_the_ate_run_reports_the_declined_continuous_layer(tmp_path):
    """And the pipeline surfaces it rather than staying silent."""
    r = run(_spec(ATE), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical_continuous.status == "UNSUPPORTED"
    assert "estimand kind 'ate'" in r.numerical_continuous.reason
    assert any("continuous numerical verification not attempted" in w
               for w in r.warnings)


def test_identification_is_reported_as_an_assumption(tmp_path):
    """AutoEIF derives the EIF of the OBSERVED-DATA functional. That this
    equals a causal effect is an assumption it does not establish."""
    assumptions = [
        "No unmeasured confounding: Y(a) is independent of X given Z.",
        "Positivity: 0 < P(X = a | Z) for both levels.",
    ]
    r = run(_spec(ATE, assumptions), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True)
    joined = " ".join(str(a) for a in r.assumptions).lower()
    assert "unmeasured confounding" in joined
    assert "positivity" in joined


# ---------------------------------------------------------------------------
# Formal certification
# ---------------------------------------------------------------------------
from autoeif.formal.config import DEFAULT_CONFIG  # noqa: E402

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("estimand,route", [
    # The a=1 arm IS the MAR mean, so StatLean's own theorem covers it and that
    # route is preferred: it builds the derivative from the functional and so
    # does not inherit the Ψ→representer gap.
    (ARM1, "mar_mean_library_adapter"),
    (ARM0, "nuisance_representer_full_tangent"),
    # The contrast is certified by composing two separately proved arms
    # (`AutoEIF.Contrast.isEfficientInfluenceFunction_sub`) rather than by one
    # monolithic `ring` over the combined representer. Both arms are
    # representer-only, and a contrast inherits the meet; the two arms are
    # certified independently, so "the errors cancelled" is not a way to pass.
    # See `tests/test_aipw_arms_contrasts.py`.
    (ATE, "contrast_of_arms"),
], ids=["arm1", "arm0", "ate"])
def test_the_aipw_family_is_formally_certified(estimand, route, tmp_path):
    r = run(_spec(estimand), artifact_dir=tmp_path, skip_continuous=True)
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.route == route
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]
    if estimand == ARM0:
        assert r.formal.type_checked and r.formal.candidate_bound and r.formal.derivative_bound
        assert r.formal.contained
        binding = r.retained_derivative_binding
        assert binding["status"] in {"EQUAL", "EQUAL_MOD_CONSTANT"}
        assert binding["bound"] and binding["trusted_symbolic_step"]
        assert not binding["lean_proved"]
        assert binding["derivative_sha"] and binding["template_sha"]


def _check_nuisance_artifact(artifact, path, *, bindings=None, expected=None):
    import json

    from autoeif.formal.runner import check_artifact

    checked = check_artifact(
        artifact.source, artifact.theorem_name, path,
        expected_type=artifact.expected_type if expected is None else expected,
        candidate_binding=artifact.candidate_binding if bindings is None else bindings,
        prelude_pins=artifact.prelude_pins,
    )
    path.with_suffix(".json").write_text(json.dumps(
        {**checked.to_dict(), "stdout": checked.stdout, "stderr": checked.stderr}, indent=2))
    return checked


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("equation", ["candidate", "derivative", "representer"])
def test_nuisance_route_external_equations_are_load_bearing(equation, tmp_path):
    from autoeif.formal import routes as R
    from autoeif.formal.runner import STANDARD_AXIOMS
    from autoeif.ir import Add, Const

    spec = _spec(ARM0)
    candidate = run(spec, skip_formal=True, skip_continuous=True).candidate_node
    artifact = R.NuisanceRepresenterFullTangent().generate(spec, candidate)
    positive = _check_nuisance_artifact(artifact, tmp_path / "positive.lean")
    assert positive.status == "VERIFIED", positive.to_dict()
    assert positive.type_checked and positive.candidate_bound and positive.derivative_bound
    assert positive.contained and set(positive.axioms) <= STANDARD_AXIOMS
    bindings = list(artifact.candidate_binding)
    if equation == "candidate":
        wrong = Add((candidate, Const(Fraction(1))))
        bindings[0] = R.nuisance_binding_equations(spec, wrong)[0]
    elif equation == "derivative":
        lhs, rhs = bindings[1].split(" =\n", 1)
        bindings[1] = f"{lhs} =\n    (2 : ℝ) • ({rhs})"
    else:
        other = _spec(ARM1)
        other_candidate = run(other, skip_formal=True, skip_continuous=True).candidate_node
        bindings[2] = R.nuisance_binding_equations(other, other_candidate)[2]
    rejected = _check_nuisance_artifact(
        artifact, tmp_path / "wrong_expectation.lean", bindings=tuple(bindings))
    assert rejected.status == "REJECTED", rejected.to_dict()
    assert "BINDS-ERROR" in rejected.reason, rejected.to_dict()


@lean_available
@pytest.mark.slow
def test_a_well_typed_other_arm_cannot_rebind_the_nuisance_contract(tmp_path):
    from autoeif.formal import routes as R

    route = R.NuisanceRepresenterFullTangent()
    spec, other = _spec(ARM0), _spec(ARM1)
    candidate = run(spec, skip_formal=True, skip_continuous=True).candidate_node
    other_candidate = run(other, skip_formal=True, skip_continuous=True).candidate_node
    honest = route.generate(spec, candidate)
    foreign = route.generate(other, other_candidate)
    admissible = _check_nuisance_artifact(foreign, tmp_path / "admissible_other_arm.lean")
    assert admissible.status == "VERIFIED", admissible.to_dict()
    rejected = _check_nuisance_artifact(
        foreign, tmp_path / "rebound_other_arm.lean",
        bindings=honest.candidate_binding, expected=honest.expected_type)
    assert rejected.status == "REJECTED", rejected.to_dict()
    assert "BINDS-ERROR" in rejected.reason, rejected.to_dict()


@lean_available
@pytest.mark.slow
def test_the_ate_certificate_states_its_side_conditions(tmp_path):
    """Overlap and the nuisance-binder caveat must be in the report, not buried.

    The certificate quantifies over free `π_a` and `m_a`, so "these are the true
    propensity and regression" is an assumption the formal layer does NOT
    discharge. The report states this.
    """
    r = run(_spec(ATE), artifact_dir=tmp_path, skip_continuous=True)
    joined = " ".join(str(a) for a in r.assumptions).lower()
    assert "pi1" in joined and "pi0" in joined, joined
    assert "true propensity" in joined, joined
    src = Path(r.formal.artifact_path).read_text(encoding="utf-8")
    assert r.candidate_sha in src
    assert "sorry" not in src
    # The positivity hypothesis is a Lean binder, not prose.
    assert "hnz_pi1 : ∀ ω : Ω" in src
    assert "hnz_pi0 : ∀ ω : Ω" in src


def test_the_bundle_emits_a_runnable_estimator_for_the_ate(tmp_path):
    """The bundle's estimator codegen does not depend on a fixed nuisance set
    such as `{mu1, pi, fZ}`, the MAR model's: an estimand naming different
    nuisances still ships code, not `estimator_error.txt`.

    It generates from `candidate_node`, the canonical node the certificate
    is about, so the function in the bundle is the function that was proved.
    """
    from autoeif.bundle import write_bundle

    r = run(_spec(ATE), artifact_dir=tmp_path / "lean", skip_formal=True,
            skip_continuous=True)
    out = tmp_path / "bundle"
    write_bundle(r, out, spec_dict=None, pdf=False)

    assert not (out / "estimator_error.txt").exists(), \
        (out / "estimator_error.txt").read_text()
    src = (out / "estimator.py").read_text(encoding="utf-8")
    assert r.candidate_sha in src, "the estimator must quote what was certified"
    # The contrast's own nuisances and BOTH centring scalars, not the MAR set.
    for name in ("m0", "m1", "pi0", "pi1", "psi_0", "psi_1"):
        assert name in src, name
    assert "mu1" not in src and "fZ" not in src

    ns: dict = {}
    exec(compile(src, "estimator.py", "exec"), ns)  # noqa: S102 - generated here
    import numpy as np

    n = 6
    col = {"Y": np.arange(n, dtype=float), "X": np.array([1, 0] * (n // 2)),
           "Z": np.zeros(n)}
    nui = {"m1": np.full(n, 2.0), "m0": np.full(n, 1.0),
           "pi1": np.full(n, 0.6), "pi0": np.full(n, 0.4)}
    phi = ns["compute_eif"](col, nui, {"psi_1": 2.0, "psi_0": 1.0})
    assert phi.shape == (n,)
    assert np.all(np.isfinite(phi))


def test_the_nuisance_route_declines_estimands_it_does_not_cover():
    """Route selection is by mathematical applicability, not by trying names.

    The route must decline anything outside the AIPW family *with a reason*,
    rather than emit a template that happens to elaborate into something else.
    """
    from autoeif.formal.routes import (
        NuisanceRepresenterFullTangent,
        nuisance_representer_for,
    )

    route = NuisanceRepresenterFullTangent()

    # Accepted control under identical configuration: a family the route DOES
    # cover. Without it, "declines the mean" would be equally true of a route
    # that declines everything, and the test would still be green.
    covered = _spec(ATE)
    assert nuisance_representer_for(covered) is not None
    assert route.applies(covered, None), route.why_not(covered, None)

    mean = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": list(COORDS)},
    })
    mean.validate()
    assert nuisance_representer_for(mean) is None
    assert not route.applies(mean, None)
    assert "no nuisance-carrying representer" in route.why_not(mean, None)


def test_the_route_is_ordered_behind_the_statlean_library_adapter():
    """Where StatLean's own MAR theorem applies it is strictly stronger: it
    builds the derivative from the functional, so it does not inherit the
    Ψ→representer gap. Route order is the thing that encodes that."""
    from autoeif.formal.routes import (
        ALL_ROUTES,
        MARMeanLibraryAdapter,
        NuisanceRepresenterFullTangent,
    )

    names = [type(r) for r in ALL_ROUTES]
    assert names.index(MARMeanLibraryAdapter) < names.index(
        NuisanceRepresenterFullTangent
    )


#: name -> (builder key, the obligation the mutation must break). Four of
#: the five preserve E_P[phi] = 0 exactly — including the two that are
#: statistically interesting — so the derivative identity is the only
#: thing that can refuse them.
_ATE_MUTATIONS = {
    # The g-computation estimator: every IPW correction dropped. It is a
    # reasonable-looking estimator and it is NOT the efficient influence
    # function.
    "no_ipw_correction": ("plugin", DERIVATIVE),
    # The treated arm's influence function used for the contrast.
    "dropped_control_arm": ("arm1_only", DERIVATIVE),
    "wrong_sign": ("sign", DERIVATIVE),
    "extra_constant": ("offset", MEAN_ZERO),
    # ATC in place of ATE, up to sign.
    "swapped_arms": ("swap", DERIVATIVE),
}


def _ate_mutant(kind, good):
    from autoeif.ir import Add, Const, Indicator, Mul, Nuisance, Obs, Pow, ScalarParam

    Z = Obs("Z")

    def arm(level, sign):
        tag = str(level)
        ind = Indicator(Obs("X"), Fraction(level))
        inv = Pow(Nuisance(f"pi{tag}", (Z,)), -1)
        mu = Nuisance(f"m{tag}", (Z,))
        s, ns = Const(Fraction(sign)), Const(Fraction(-sign))
        return (Mul((s, ind, Obs("Y"), inv)), Mul((ns, ind, mu, inv)),
                Mul((s, mu)), Mul((ns, ScalarParam(f"psi_{tag}"))))

    if kind == "plugin":
        return Add((Nuisance("m1", (Z,)),
                    Mul((Const(Fraction(-1)), Nuisance("m0", (Z,)))),
                    Mul((Const(Fraction(-1)), ScalarParam("psi_1"))),
                    ScalarParam("psi_0")))
    if kind == "arm1_only":
        return Add(arm(1, 1))
    if kind == "swap":
        return Add(arm(0, 1) + arm(1, -1))
    if kind == "sign":
        return Mul((Const(Fraction(-1)), good))
    if kind == "offset":
        return Add((good, Const(Fraction(1))))
    raise AssertionError(kind)


@pytest.fixture(scope="module")
def ate_numeric_baseline(tmp_path_factory):
    """Accepted control for the ATE numerical mutations."""
    r = run(_spec(ATE), artifact_dir=tmp_path_factory.mktemp("ate-num-ok"),
            skip_formal=True, skip_continuous=True)
    assert r.numerical.status == "PASS", r.numerical.failures
    return r


@pytest.fixture(scope="module")
def ate_formal_baseline(tmp_path_factory):
    """Accepted control for the ATE Lean mutations: the honest candidate on
    the same route really does obtain a certificate."""
    r = run(_spec(ATE), artifact_dir=tmp_path_factory.mktemp("ate-ok"),
            skip_continuous=True)
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    return r


@pytest.mark.parametrize("name,kind,violates",
                         [(k, m, v) for k, (m, v) in sorted(_ATE_MUTATIONS.items())])
def test_the_numerical_layer_refuses_wrong_ate_candidates(
        name, kind, violates, tmp_path, ate_numeric_baseline):
    r = run(_spec(ATE), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True,
            candidate_override=_ate_mutant(kind,
                                           ate_numeric_baseline.candidate_node))
    assert_numerically_refuted(r, ate_numeric_baseline, name, violates)


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("name,kind",
                         [(k, m) for k, (m, _v) in sorted(_ATE_MUTATIONS.items())])
def test_the_lean_proof_refuses_wrong_ate_candidates(
        name, kind, tmp_path, ate_formal_baseline):
    """The formal layer independently. `field_simp; ring` relates the candidate
    to `h − ∫h`; anything that is not a rearrangement of it fails to check.

    A route that declines (`formal is None`) never shows the mutant to Lean,
    so it must not count as a refusal: `assert_lean_refused` requires the
    same route as the control, an artifact quoting the mutant's hash, and a
    non-zero `lean` exit.
    """
    r = run(_spec(ATE), artifact_dir=tmp_path, skip_continuous=True,
            candidate_override=_ate_mutant(kind,
                                           ate_formal_baseline.candidate_node))
    assert_lean_refused(r, ate_formal_baseline, name)
