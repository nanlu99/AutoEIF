"""Generality evidence: does the representer schema actually reuse?

The interesting assertion here is not "moment verifies" but "moment verified
**without any new Lean**". Adding an estimand to the representer route means
supplying its Riesz representer in `representer_for`; if that is all it takes,
the abstraction is real. If each new family needed a bespoke template, it would
not be.

The route is not a template per family: every family needs only its Riesz
representer. The ratio functional is certified once its representer is encoded,
and the covariance is certified through generated integral linearity; the tests
pin both the verdicts and the side conditions that come with them.
"""
from __future__ import annotations

import pytest
from _adversarial import (
    DERIVATIVE,
    MEAN_ZERO,
    assert_numerically_refuted,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.routes import (
    RepresenterFullTangent,
    centred_representer,
    representer_for,
    select_route,
)
from autoeif.ir import Obs, Pow
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


MOMENT2 = {"estimand": {"kind": "moment", "of": "Y", "power": 2},
           "model": {"kind": "nonparametric", "observation": ["Y"]}}
MOMENT3 = {"estimand": {"kind": "moment", "of": "Y", "power": 3},
           "model": {"kind": "nonparametric", "observation": ["Y"]}}
COVARIANCE = {"estimand": {"kind": "covariance", "of": "Y", "other": "Z"},
              "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}}
RATIO = {"estimand": {"kind": "ratio_of_means", "numerator": "Y",
                      "denominator": "Z"},
         "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}}


# ---------------------------------------------------------------------------
# The schema reuses
# ---------------------------------------------------------------------------
def test_representer_for_moment_is_the_power():
    assert representer_for(_spec(MOMENT2)) == Pow(Obs("Y"), 2)
    assert representer_for(_spec(MOMENT3)) == Pow(Obs("Y"), 3)


@pytest.mark.parametrize("spec_dict", [MOMENT2, MOMENT3])
def test_moment_passes_numerically(spec_dict, tmp_path):
    r = run(_spec(spec_dict), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS", r.numerical.failures


@lean_available
@pytest.mark.parametrize("spec_dict", [MOMENT2, MOMENT3])
def test_moment_is_formally_verified_with_no_new_lean(spec_dict, tmp_path):
    """Raw moments reuse the mean/variance template unchanged."""
    r = run(_spec(spec_dict), artifact_dir=tmp_path)
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.route == "representer_full_tangent"
    assert r.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]


# ---------------------------------------------------------------------------
# Covariance and ratio: Lean-free derivation and numerical refutation, then formal verification
# ---------------------------------------------------------------------------
def test_covariance_derives_and_survives_numerical_refutation(tmp_path):
    """The Lean-free half, split out so Python-only CI still checks something
    real rather than skipping the family entirely."""
    r = run(_spec(COVARIANCE), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS"


@lean_available
def test_covariance_is_certified_via_generated_integral_linearity(tmp_path):
    """Cov is certified: generated linearity supplies what a bare `ring` cannot.

    Its centring is distributed over several expectation atoms (`−E[YZ] +
    2E[Y]E[Z]`), so relating it to `∫h` needs linearity of the integral, which
    a bare `ring` cannot supply. `autoeif.formal.integral_linearity` emits
    that step as a *proved* Lean theorem with explicit integrability side
    conditions, so the certificate goes through.

    The side conditions must be visible: linearity is not free, and a report
    that hid them would be claiming more than was established.
    """
    spec = _spec(COVARIANCE)
    r = run(spec, artifact_dir=tmp_path)
    assert r.numerical.status == "PASS"
    assert r.verdict == Verdict.FORMALLY_VERIFIED
    assert r.formal is not None and r.formal.status == "VERIFIED"
    assert "sorryAx" not in r.formal.axioms
    integrability = [a for a in r.assumptions if "P-integrable" in str(a)]
    assert len(integrability) == 3, r.assumptions


def test_ratio_derives_and_survives_numerical_refutation(tmp_path):
    """The Lean-free half — see the covariance case above."""
    r = run(_spec(RATIO), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS"


@lean_available
def test_ratio_is_certified_once_its_representer_is_encoded(tmp_path):
    """The ratio has a Riesz representer, so there is no mathematical obstacle
    to certifying it.

    Ψ = N/D with N = E[Y], D = E[Z]. The quotient rule on two linear
    functionals gives dΨ(g) = ⟪Y,g⟫/D − (N/D²)⟪Z,g⟫, so
    h = (Y·E[Z] − Z·E[Y])/E[Z]². Encoding that is all that is needed.

    The positivity condition E[Z] ≠ 0 must appear as a stated assumption: the
    representer divides by it, and it is exactly the condition under which the
    functional is pathwise differentiable at P.
    """
    r = run(_spec(RATIO), artifact_dir=tmp_path)
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.formal is not None and r.formal.status == "VERIFIED"
    assert "sorryAx" not in r.formal.axioms
    assert any("denominator" in str(a) and "0" in str(a) for a in r.assumptions), \
        r.assumptions


def test_route_applicability_is_family_level_not_candidate_level():
    """Applicability must NOT depend on the candidate.

    Deciding `candidate == h − E[h]` in Python and refusing to generate would
    make Python the arbiter of candidate correctness — the self-certification
    this architecture exists to prevent. The route applies to the family; Lean
    rules on the candidate.
    """
    spec = _spec(MOMENT2)
    h = representer_for(spec)
    route = RepresenterFullTangent()
    assert route.applies(spec, centred_representer(h))
    assert route.applies(spec, h)          # wrong candidate: still attempted
    assert select_route(spec, h) is not None


# ---------------------------------------------------------------------------
# Numerical layer copes with the new families
# ---------------------------------------------------------------------------
def _canonical_node(result):
    """Re-canonicalise a derived candidate so mutations can be built from it."""
    import sympy as sp

    from autoeif.ir import from_sympy

    raw = result.candidate_sympy
    psi = sp.Symbol("psi_plug", real=True)
    raw = raw.xreplace({it: psi for it in raw.atoms(sp.Integral)})
    return from_sympy(raw, param_names={"psi_plug"})


@pytest.mark.parametrize("spec_dict,label", [(COVARIANCE, "cov"), (RATIO, "ratio")])
def test_numerical_layer_rejects_mutations_of_the_new_families(spec_dict, label, tmp_path):
    """The new families must be falsifiable, not merely derivable."""
    from fractions import Fraction

    from autoeif.ir import Add, Const, Mul

    control = run(_spec(spec_dict), artifact_dir=tmp_path, skip_formal=True)
    assert control.numerical.status == "PASS", control.numerical.failures
    node = _canonical_node(control)

    # The first two preserve E_P[phi] = 0, so only the derivative identity
    # can catch them; the third breaks centring.
    mutants = {
        "wrong_sign": (Mul((Const(Fraction(-1)), node)), DERIVATIVE),
        "wrong_scale": (Mul((Const(Fraction(3)), node)), DERIVATIVE),
        "extra_constant": (Add((node, Const(Fraction(1)))), MEAN_ZERO),
    }
    for name, (mutant, violates) in mutants.items():
        bad = run(_spec(spec_dict), artifact_dir=tmp_path, skip_formal=True,
                  candidate_override=mutant)
        assert_numerically_refuted(bad, control, f"{label}/{name}", violates)


# ---------------------------------------------------------------------------
# Spec validation for the new kinds
# ---------------------------------------------------------------------------
def test_covariance_rejects_identical_coordinates():
    with pytest.raises(SpecError, match="must differ"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "covariance", "of": "Y", "other": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]},
        })


def test_moment_rejects_absurd_power():
    with pytest.raises(SpecError, match="power"):
        ProblemSpec.from_dict({
            "estimand": {"kind": "moment", "of": "Y", "power": 99},
            "model": {"kind": "nonparametric", "observation": ["Y"]},
        })


def test_ratio_requires_both_coordinates_declared():
    s = ProblemSpec.from_dict({
        "estimand": {"kind": "ratio_of_means", "numerator": "Y",
                     "denominator": "W"},
        "model": {"kind": "nonparametric", "observation": ["Y", "Z"]},
    })
    with pytest.raises(SpecError, match="absent"):
        s.validate()
