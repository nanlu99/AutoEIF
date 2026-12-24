"""The CDF estimand and the `Step` threshold primitive.

`Step` is the CDF's integrand and also the Cox at-risk indicator, so one node
covers two families. These tests pin the three delicate points.

**The convention at zero.** SymPy's `Heaviside` defaults to the value 1/2 at
zero, which is a *different function* from `1{x >= 0}`. The IR refuses that
convention rather than quietly equating them — the two disagree on the event
`{x = 0}`, which is null for a continuous coordinate but not for a discrete law
with an atom there, and the numerical verifier works on exactly such laws.

**The quadrature.** Gauss-Legendre converges spectrally on smooth integrands and
barely at all across a jump, so an unsplit rule would make the continuous verifier
report UNSTABLE. The panel is split at the threshold the estimand names. That is
exactness, not a relaxed tolerance, and a test pins the resulting drift at machine
precision.

**Linearity of the estimand.** `Psi = E[1{Y <= q}]` is linear in P, so the
representer is the indicator itself. The CDF needs *no* density assumption; that
belongs to the quantile, which inverts it.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import sympy as sp
from _adversarial import (
    DERIVATIVE,
    MEAN_ZERO,
    assert_lean_refused,
    assert_numerically_refuted,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.integral_linearity import is_omega_free
from autoeif.formal.lean_codegen import lean_lambda
from autoeif.formal.routes import representer_for, select_route
from autoeif.ir import (
    Add,
    Const,
    Mul,
    Obs,
    Step,
    UnsupportedConstruct,
    from_sympy,
    serialize,
)
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.numeric_continuous import (
    build_law,
    default_continuous_laws,
    reference_breaks,
)
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

CDF = {"estimand": {"kind": "cdf", "of": "Y", "at": "1/2"},
       "model": {"kind": "nonparametric", "observation": ["Y"]}}


def _spec(d=CDF):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


# ---------------------------------------------------------------------------
# The Step node
# ---------------------------------------------------------------------------
def test_step_serialises_and_round_trips():
    node = Step(Obs("Y"))
    assert serialize(node) == "(step (obs Y))"
    assert node.children() == (Obs("Y"),)


def test_step_depends_on_omega_through_its_argument():
    """The linearity analysis must classify a new node, not guess."""
    assert not is_omega_free(Step(Obs("Y")))
    assert is_omega_free(Step(Const(Fraction(1))))


def test_heaviside_with_the_closed_convention_converts():
    node = from_sympy(sp.Heaviside(sp.Symbol("Y_star", real=True), 1))
    assert isinstance(node, Step)


def test_heaviside_with_the_half_convention_is_refused():
    """`Heaviside(x, 1/2)` is not `1{x >= 0}`; they differ at x = 0.

    SymPy's default is the half convention, so accepting it silently would mean
    the IR modelled a different function from the one the report displays. The
    refusal is what forced the derivation to state the closed threshold.
    """
    with pytest.raises(UnsupportedConstruct, match="value 1/2 at zero"):
        from_sympy(sp.Heaviside(sp.Symbol("Y_star", real=True)))


def test_step_renders_to_lean_as_a_real_valued_branch():
    lean = lean_lambda(Step(Obs("Y")))
    assert "if (0 : ℝ) ≤ (Y ω) then (1 : ℝ) else (0 : ℝ)" in lean


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------
def test_cdf_parses_and_describes():
    s = _spec()
    assert s.estimand.kind == "cdf"
    assert "P(Y ≤ 1/2)" in s.estimand.describe()


def test_cdf_threshold_must_be_an_exact_rational():
    with pytest.raises(SpecError, match="exact rational"):
        ProblemSpec.from_dict({"estimand": {"kind": "cdf", "of": "Y", "at": 0.5},
                               "model": CDF["model"]})


def test_cdf_coordinate_must_be_declared():
    with pytest.raises(SpecError, match="absent from"):
        _spec({"estimand": {"kind": "cdf", "of": "W", "at": 0},
               "model": {"kind": "nonparametric", "observation": ["Y"]}})


# ---------------------------------------------------------------------------
# The representer
# ---------------------------------------------------------------------------
def test_representer_is_the_indicator_itself():
    """Psi is linear in P, so h = 1{Y <= q} and the EIF is h - Psi."""
    h = representer_for(_spec())
    assert isinstance(h, Step)
    assert serialize(h) == serialize(
        Step(Add((Const(Fraction(1, 2)),
                  Mul((Const(Fraction(-1)), Obs("Y"))))))
    )


def test_a_route_claims_the_cdf(tmp_path):
    r = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    assert select_route(_spec(), r.candidate_node) is not None


def test_no_density_assumption_is_introduced(tmp_path):
    """The CDF is pathwise differentiable without one; the quantile is not.

    Asserting a density condition here would misattribute the quantile's
    assumption to a functional that does not need it.
    """
    r = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    joined = " ".join(str(a) for a in r.assumptions).lower()
    assert "density" not in joined


# ---------------------------------------------------------------------------
# Numerical semantics
# ---------------------------------------------------------------------------
def _law(points):
    return DiscreteLaw(coords=("Y",),
                       support=tuple((Fraction(v),) for v, _ in points),
                       probs=tuple(Fraction(p) for _, p in points))


def test_discrete_psi_counts_the_closed_lower_tail():
    law = _law([(0, Fraction(1, 4)), (1, Fraction(1, 4)), (2, Fraction(1, 2))])
    assert psi_evaluator(_spec())(law) == Fraction(1, 4)


def test_the_threshold_is_closed_at_an_atom():
    """`Psi = P(Y <= q)` includes an atom sitting exactly at q."""
    at_q = {"estimand": {"kind": "cdf", "of": "Y", "at": 1},
            "model": CDF["model"]}
    law = _law([(1, Fraction(1, 2)), (2, Fraction(1, 2))])
    assert psi_evaluator(_spec(at_q))(law) == Fraction(1, 2)
    # and the candidate's indicator agrees at that same point
    node = Step(Add((Const(Fraction(1)), Mul((Const(Fraction(-1)), Obs("Y"))))))
    assert eval_ir(node, {"Y": Fraction(1)}, law) == Fraction(1)


def test_step_evaluates_exactly_in_rational_arithmetic():
    law = _law([(0, Fraction(1))])
    node = Step(Add((Const(Fraction(1, 2)), Mul((Const(Fraction(-1)), Obs("Y"))))))
    assert eval_ir(node, {"Y": Fraction(1, 3)}, law) == Fraction(1)
    assert eval_ir(node, {"Y": Fraction(2, 3)}, law) == Fraction(0)


# ---------------------------------------------------------------------------
# Quadrature: the panel split is exactness, not a loosened tolerance
# ---------------------------------------------------------------------------
def test_the_quadrature_is_split_at_the_threshold():
    breaks = reference_breaks(_spec())
    assert breaks == [[0.5]]


def test_breaks_come_from_the_estimand_not_from_every_problem():
    mean = _spec({"estimand": {"kind": "mean", "of": "Y"},
                  "model": CDF["model"]})
    assert reference_breaks(mean) == [[]]


def test_panelled_quadrature_integrates_a_jump_exactly():
    """Without the split this is off by ~1e-3; with it, machine precision."""
    spec = _spec()
    law = default_continuous_laws(spec)[0]           # uniform on [-1, 1]
    indicator = (law.col("Y") <= 0.5).astype(float)
    # P(Y <= 1/2) under uniform[-1,1] is 3/4.
    assert abs(law.expect(indicator) - 0.75) < 1e-12


def test_an_unsplit_rule_really_does_fail_on_a_jump():
    """The control: this is why the panel split exists."""
    law = build_law(("Y",), [(-1.0, 1.0)],
                    lambda pts: np.full(pts.shape[0], 0.5), nodes=24)
    indicator = (law.col("Y") <= 0.5).astype(float)
    assert abs(law.expect(indicator) - 0.75) > 1e-6


def test_continuous_verifier_passes_the_cdf(tmp_path):
    r = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    c = r.numerical_continuous
    assert c.status == "PASS", c.to_dict()
    assert c.max_quadrature_drift < 1e-12


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------
def test_cdf_passes_both_numerical_layers(tmp_path):
    r = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    assert r.numerical.status == "PASS", r.numerical.failures
    assert r.numerical_continuous.status == "PASS"


@pytest.fixture(scope="module")
def cdf_baseline(tmp_path_factory):
    """Accepted control for the CDF mutation test.

    Same spec, same `run(...)`, honest candidate — and it is asserted to
    have obtained a certificate AND a numerical PASS, so neither half of
    the mutation test below can pass on a configuration that refuses
    everything.
    """
    r = run(_spec(), artifact_dir=tmp_path_factory.mktemp("cdf-ok"))
    assert r.verdict is Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.numerical.status == "PASS", r.numerical.failures
    return r


@lean_available
def test_cdf_is_formally_verified(cdf_baseline):
    """The CDF reaches a formally verified certificate."""
    assert cdf_baseline.formal.axioms == ["propext", "Classical.choice",
                                          "Quot.sound"]


#: mutation -> (builder, the obligation it must break). `offset` is the
#: only one that breaks centring; `scale` and `sign` leave E_P[phi] = 0
#: exactly, so only the derivative identity can catch them.
_CDF_MUTATIONS = {
    "offset": (lambda g: Add((g, Const(Fraction(1, 5)))), MEAN_ZERO),
    "scale": (lambda g: Mul((Const(Fraction(4, 3)), g)), DERIVATIVE),
    "sign": (lambda g: Mul((Const(Fraction(-1)), g)), DERIVATIVE),
}


@lean_available
@pytest.mark.parametrize("mutation", sorted(_CDF_MUTATIONS))
def test_a_wrong_cdf_candidate_is_refused(mutation, tmp_path, cdf_baseline):
    """Both layers, each for its own reason.

    Asserting only `verdict is not FORMALLY_VERIFIED` and `numerical.status == "FAIL"`
    would not distinguish the intended refusal from a route that
    declined, an absent toolchain, or a mutation that broke something else.
    """
    build, violates = _CDF_MUTATIONS[mutation]
    mutant = build(cdf_baseline.candidate_node)
    r = run(_spec(), artifact_dir=tmp_path, candidate_override=mutant)
    assert_lean_refused(r, cdf_baseline, mutation)
    assert_numerically_refuted(r, cdf_baseline, mutation, violates)
