"""A correct candidate written in another arrangement certifies; a wrong one still does not.

The candidate-proposal path (``run(spec, candidate_override=node)``) certifies correct
answers whatever their arrangement: the route's proof of "submitted candidate = canonical
candidate" is arrangement-robust (``docs/formal-verification.md``, "A candidate
proposal in another arrangement"), and the arrangement does not change what is
certified. These tests pin that, case by case, with the candidates of ``fixtures/arrangement_candidates.json``:

* ``reference`` -- the benchmark's reference formula bridged
  to the kernel's reference problem;
* ``arrangement`` -- another correct arrangement;
* ``control`` -- a known-wrong formula: it must still NOT certify.

Three cases keep no certified candidate and are listed in ``STILL_REFUSED`` with the reason
(C02, F02, F03: only their controls are checked). D01's reference divides by the propensity and certifies under Lean's x / 0 = 0 reading (almost-sure binding); A12's
``1 - pi1`` complement form needs a hypothesis the route's statement does not carry, so it
certifies only under the binary-support hypotheses its certificate states when the
specification declares ``treatment_levels`` (see "Binary support" below).

The Lean-backed tests follow the repository's skip pattern (``lean_available``). The
generation tests start no Lean process.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import sympy as sp

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import LeanResult
from autoeif.ir import candidate_hash, from_sympy
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "arrangement_candidates.json").read_text())
CASES = {c["case"]: c for c in FIXTURE["cases"]}

#: Cases (or candidates) whose certification is NOT claimed, with the reason.
STILL_REFUSED = {
    "C02_cox_beta_score_operator":
        "the route identifies each Stieltjes integral with a printed shape; a candidate that splits "
        "them needs integrability and L0 > 0 on the risk window, which the law does not state",
    "F02_finite_h2_mdp":
        "the Markov projection E[eta0 eta1 | S1, A1] written as a product of conditional "
        "expectations needs the Markov conditional independence as a Lean lemma",
    "F03_finite_h3_mdp": "as F02, at three stages",
}


# ---------------------------------------------------------------------------
# candidate -> IR, with the names the kernel itself admits for the reference problem
# ---------------------------------------------------------------------------
_HEADS = {"KroneckerDelta": sp.KroneckerDelta, "Heaviside": sp.Heaviside, "Integral": sp.Integral,
          "Eq": sp.Eq, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "Rational": sp.Rational,
          "Integer": sp.Integer, "oo": sp.oo, "Abs": sp.Abs, "Piecewise": sp.Piecewise,
          "Max": sp.Max, "Min": sp.Min}


def _kparse(text: str):
    from autoeif.symbols import Expectation

    loc = dict(_HEADS)
    loc["Expectation"] = Expectation
    for m in re.finditer(r"[A-Za-z_][A-Za-z_0-9]*", text):
        name = m.group(0)
        if name in loc:
            continue
        rest = text[m.end():].lstrip()
        loc[name] = sp.Function(name) if rest.startswith("(") else sp.Symbol(name, real=True)
    return sp.sympify(text, locals=loc)


def _spec(case: str) -> ProblemSpec:
    spec = ProblemSpec.from_dict(json.loads(json.dumps(CASES[case]["spec"])))
    spec.validate()
    return spec


class _CaptureFromSympy:
    """Records the keyword arguments of the pipeline's own ``from_sympy`` calls, so a submitted
    formula is converted with exactly the names the kernel admitted for the reference problem."""

    def __init__(self):
        self.kwargs = None

    def install(self, monkeypatch):
        import autoeif.pipeline as pipeline

        original = pipeline.from_sympy
        outer = self

        def wrapped(expr, **kw):
            if outer.kwargs is None:
                outer.kwargs = dict(kw)
            return original(expr, **kw)

        monkeypatch.setattr(pipeline, "from_sympy", wrapped)
        return self


@pytest.fixture
def submitted(monkeypatch, tmp_path):
    """``submitted(case, label) -> (spec, node)``."""
    cache: dict = {}

    def make(case: str, label: str):
        spec = _spec(case)
        if case not in cache:
            cap = _CaptureFromSympy().install(monkeypatch)
            run(spec, skip_formal=True, skip_continuous=True, artifact_dir=tmp_path / f"pass1-{case}")
            assert cap.kwargs is not None, "the pass-1 run did not convert a candidate"
            cache[case] = dict(cap.kwargs)
        text = next(c["kernel_sympy"] for c in CASES[case]["candidates"] if c["label"] == label)
        return spec, from_sympy(_kparse(text), **cache[case])

    return make


def _entries(role_filter):
    return [pytest.param(case["case"], cand["label"], id=f"{case['case']}::{cand['label']}")
            for case in CASES.values() for cand in case["candidates"] if role_filter(cand)]


def _certified(result) -> bool:
    from autoeif.execution import _certified as certified

    return bool(certified(result))


# ---------------------------------------------------------------------------
# the fixture itself
# ---------------------------------------------------------------------------
def test_each_case_has_a_control_and_the_certified_ones_two_candidates():
    assert set(CASES) == {"A09_quantile", "A12_ate", "B03_mar_mean", "A16_factorized_known_propensity",
                          "C02_cox_beta_score_operator", "D01_ipsi_single", "E01_lmtp_single_time",
                          "E04_transported_mediation", "F01_bandit_h1", "F02_finite_h2_mdp",
                          "F03_finite_h3_mdp", "F05_finite_h2_nmdp"}
    for name, case in CASES.items():
        roles = [c["role"] for c in case["candidates"]]
        assert "control" in roles, name
        certified = [c for c in case["candidates"] if c["expect"] == "certified"]
        if name in STILL_REFUSED:
            assert not certified, name
        else:
            assert {"reference", "arrangement"} <= {c["role"] for c in certified}, name
            assert {c["role"] for c in certified} <= {"reference", "arrangement", "complement"}, name


# ---------------------------------------------------------------------------
# Lean-backed: the certificate is about the SUBMITTED candidate
# ---------------------------------------------------------------------------
@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("case,label", _entries(lambda c: c["expect"] == "certified"))
def test_a_correct_candidate_certifies_in_every_arrangement(case, label, submitted, tmp_path):
    spec, node = submitted(case, label)
    result = run(spec, candidate_override=node, artifact_dir=tmp_path / "check")
    assert result.verdict is Verdict.FORMALLY_VERIFIED, (result.verdict, result.error,
                                                         getattr(result.formal, "reason", ""))
    assert _certified(result)
    # The certificate is about the candidate that was submitted, not a normalised one.
    assert result.candidate_sha == candidate_hash(node)
    assert result.formal.status == "VERIFIED"
    assert result.formal.type_checked and result.formal.candidate_bound and result.formal.derivative_bound
    assert result.formal.axioms == ["propext", "Classical.choice", "Quot.sound"]


@lean_available
@pytest.mark.slow
@pytest.mark.parametrize("case,label", _entries(lambda c: c["role"] == "control"))
def test_a_known_wrong_control_is_still_not_certified(case, label, submitted, tmp_path):
    spec, node = submitted(case, label)
    result = run(spec, candidate_override=node, artifact_dir=tmp_path / "check")
    assert not _certified(result)
    assert result.verdict is not Verdict.FORMALLY_VERIFIED
    assert not (getattr(result, "proof_scope", None) and
                result.proof_scope.to_dict().get("certification_basis") not in (None, "NONE"))


# ---------------------------------------------------------------------------
# generation tests: which proof is emitted for which arrangement (no Lean process)
# ---------------------------------------------------------------------------
@pytest.fixture
def lean_stub(monkeypatch):
    calls: list = []

    def stub(source, theorem, path, **kwargs):
        calls.append(source)
        return LeanResult(status="UNAVAILABLE", theorem=theorem, reason="stub: Lean not invoked")

    monkeypatch.setattr("autoeif.pipeline.check_artifact", stub)
    return calls


def _generated(spec, node, tmp_path, lean_stub):
    run(spec, candidate_override=node, skip_continuous=True, artifact_dir=tmp_path / "gen")
    assert lean_stub, "no artifact was generated"
    return lean_stub[-1]


def test_f01_value_function_written_through_the_regression_uses_the_prelude_lemma(
        submitted, lean_stub, tmp_path):
    spec, node = submitted("F01_bandit_h1", "reference")
    source = _generated(spec, node, tmp_path, lean_stub)
    assert "exact h.condExp_weight_q" in source
    # ... and it binds sigma(S0) to the law's own sigma-algebra, never to a fresh one.
    assert "| sS]" in source


def test_f05_nested_conditional_expectations_use_the_prelude_lemmas(submitted, lean_stub, tmp_path):
    spec, node = submitted("F05_finite_h2_nmdp", "reference")
    source = _generated(spec, node, tmp_path, lean_stub)
    for lemma in ("h.condExp_W1_q1", "h.condExp_W0_q0"):
        assert lemma in source
    for sigma in ("| sS1]", "| sH0]", "| sS0]"):
        assert sigma in source


def test_the_kernels_own_f01_candidate_still_gets_its_original_proof(lean_stub, tmp_path):
    spec = _spec("F01_bandit_h1")
    run(spec, skip_continuous=True, artifact_dir=tmp_path / "own")
    # (the prelude declares the lemma; only the arrangement-robust proof USES it)
    assert lean_stub and "h.condExp_weight_q" not in lean_stub[-1]
    assert "have hv0" not in lean_stub[-1]


def test_e04_cells_do_not_end_in_a_bare_ring1_after_field_simp(submitted, lean_stub, tmp_path):
    spec, node = submitted("E04_transported_mediation", "reference")
    source = _generated(spec, node, tmp_path, lean_stub)
    assert "(field_simp; done)" in source
    assert not re.search(r"^\s*field_simp\s*\n\s*ring1\)", source, re.M)


def test_e01_cell_masses_are_available_as_positivity_facts(submitted, lean_stub, tmp_path):
    spec, node = submitted("E01_lmtp_single_time", "reference")
    source = _generated(spec, node, tmp_path, lean_stub)
    assert "have hp_0_0 : 0 < fAL" in source and "have hp_2_1 : 0 < fAL" in source


def test_d01_binary_treatment_arrangement_is_closed_cell_by_cell(submitted, lean_stub, tmp_path):
    spec, node = submitted("D01_ipsi_single", "arrangement")
    source = _generated(spec, node, tmp_path, lean_stub)
    assert "rcases h.A_binary ω with hA | hA" in source


def test_a16_other_arrangement_is_proved_through_almost_sure_linearity(submitted, lean_stub, tmp_path):
    spec, node = submitted("A16_factorized_known_propensity", "reference")
    source = _generated(spec, node, tmp_path, lean_stub)
    assert "theorem candidate_raw_ae_eq" in source
    assert "RetainedBlockProjection.condExp_const_add_ae (P := P)" in source


# ---------------------------------------------------------------------------
# Binary support: the hypotheses are stated, only when the levels are declared
# ---------------------------------------------------------------------------
def test_a_declared_binary_ate_states_hbin_and_hcompl_in_its_theorem(submitted, lean_stub, tmp_path):
    spec, node = submitted("A12_ate", "complement")
    source = _generated(spec, node, tmp_path, lean_stub)
    assert "(hbin : ∀ᵐ ω ∂P, (X ω) = (0 : ℝ) ∨ (X ω) = (1 : ℝ))" in source
    assert "(hcompl : ∀ᵐ ω ∂P, (pi0 (Z ω)) = (1 : ℝ) - (pi1 (Z ω)))" in source
    assert "theorem ate_raw_ae_eq" in source and "theorem ate_raw_eq" not in source


def test_an_undeclared_ate_has_no_binary_support_hypothesis(lean_stub, tmp_path):
    data = json.loads(json.dumps(CASES["A12_ate"]["spec"]))
    del data["estimand"]["treatment_levels"]
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    run(spec, skip_continuous=True, artifact_dir=tmp_path / "undeclared")
    source = lean_stub[-1]
    assert "theorem ate_raw_eq" in source
    for needle in ("hbin", "hcompl", "ate_raw_ae_eq", "Binary support"):
        assert needle not in source


def test_the_mar_adapter_proves_binary_support_only_when_declared(lean_stub, tmp_path):
    spec = _spec("B03_mar_mean")
    run(spec, skip_continuous=True, artifact_dir=tmp_path / "declared")
    assert "theorem coordTrt_binary" in lean_stub[-1] and "theorem armComplement" in lean_stub[-1]
    data = json.loads(json.dumps(CASES["B03_mar_mean"]["spec"]))
    del data["estimand"]["indicator_levels"]
    plain = ProblemSpec.from_dict(data)
    plain.validate()
    run(plain, skip_continuous=True, artifact_dir=tmp_path / "plain")
    assert "coordTrt_binary" not in lean_stub[-1] and "armComplement" not in lean_stub[-1]


# ---------------------------------------------------------------------------
# the retained-derivative binding of a submitted quantile candidate
# ---------------------------------------------------------------------------
def test_a_submitted_threshold_candidate_equal_to_the_compiled_derivative_is_bound():
    from fractions import Fraction

    from autoeif.formal.retained_template_bridge import bind_retained_derivative
    from autoeif.formal.routes import ScalarEstimatingEquationThreshold
    from autoeif.ir import Add, Const, Density, Mul, Obs, Pow, ScalarParam, Step

    spec = _spec("A09_quantile")
    f = Density("Y", ScalarParam("q"))
    step = Step(Add((Mul((Const(Fraction(-1)), Obs("Y"))), ScalarParam("q"))))
    kernels_own = Mul((Add((Mul((Const(Fraction(-3)), step)), Const(Fraction(1)))), Pow(f, -1),
                       Const(Fraction(1, 3))))
    submitted_form = Mul((Add((Const(Fraction(1, 3)), Mul((Const(Fraction(-1)), step)))), Pow(f, -1)))
    assert candidate_hash(kernels_own) != candidate_hash(submitted_form)
    route = ScalarEstimatingEquationThreshold()
    binding = bind_retained_derivative(spec, route, kernels_own, candidate=submitted_form)
    assert binding.bound and binding.status in ("EQUAL", "EQUAL_MOD_CONSTANT")
    assert binding.to_dict()["trusted_symbolic_step"] and not binding.lean_proved
    # a candidate that is NOT the derivative (wrong sign) is not bound
    wrong = Mul((Add((Const(Fraction(-1, 3)), step)), Pow(f, -1)))
    assert not bind_retained_derivative(spec, route, kernels_own, candidate=wrong).bound
