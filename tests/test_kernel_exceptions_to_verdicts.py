"""A candidate the proof route cannot render is a verdict, never an exception.

The candidate-proposal path (``run(spec, candidate_override=node)``, also the
system ablation) returns a verdict for every candidate, never an exception, in
four families. A crash is not an acceptable outcome. Each family yields the ordinary "no proof
route for this candidate" result (no certificate; the verdict the numerical layers
and the output gate decide; ``formal_unsupported_code`` names the exact reason):

====  ===========================================================  =====================================================
F1a   ``LeanRenderError``: marginal density at a point              ``LEAN_RENDER_UNSUPPORTED_MARGINAL_DENSITY_AT_POINT``
F1b   ``LeanRenderError``: ``EventCondExp``                          ``LEAN_RENDER_UNSUPPORTED_EVENTCONDEXP``
F1c   ``ValueError``: denominator is not a multiple of D or D²       ``IPSI_DENOMINATOR_NOT_D_POWER``
F1d   ``ValueError``: denominator is not c·D₁^k₁·D₂^k₂               ``IPSI_LONGITUDINAL_DENOMINATOR_NOT_D_PRODUCT``
====  ===========================================================  =====================================================

The reproducers are stored candidates
(``tests/fixtures/kernel_exception_reproducers.json``). Lean is never started by a
refusal test: ``pipeline.check_artifact`` is replaced by a stub that fails the test
if it is reached.
"""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

from autoeif import refusal as refusals
from autoeif.formal import lean_codegen
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import LeanResult
from autoeif.ir import (
    Add,
    Const,
    Density,
    EventCondExp,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
    Step,
    candidate_hash,
    serialize,
)
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

REPO = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "kernel_exception_reproducers.json").read_text())
CASES = {c["id"]: c for c in FIXTURE["cases"]}


def _params(*ids):
    return [pytest.param(i, marks=pytest.mark.slow) if CASES[i]["slow"] else i for i in ids]


#: Reproducers whose candidate the route RENDERS (the F1c pole form, ``A/π`` and ``(1−A)/(1−π)``):
#: they are not refusals; see ``test_a_candidate_dividing_by_the_propensity_is_rendered``.
RENDERED_CASES = ("D01_ipsi_single", "D03_ipsi_delta_one")
#: The stored D01 candidate in the fixture is WRONG (the propensity term is missing): the pole
#: form is rendered and the numerical layer refutes it. The correct textbook arrangement:
AIPW_REFERENCE = json.loads((Path(__file__).parent / "fixtures" / "ipsi_aipw_reference.json").read_text())
FAST_AND_SLOW = _params(*[i for i in CASES if i not in RENDERED_CASES])

#: Verdicts that are not a certificate and not a crash (the existing fail-closed set).
NOT_CERTIFIED = {
    Verdict.NUMERICAL_VERIFICATION_FAILED,
    Verdict.REQUIRED_CHECKS_INCOMPLETE,
    Verdict.NUMERICALLY_VERIFIED_ONLY,
    Verdict.FORMAL_VERIFICATION_UNSUPPORTED,
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _tokens(text: str):
    return re.findall(r"\(|\)|[^\s()]+", text)


def _decode(text: str) -> IRNode:
    """The inverse of ``ir.serialize`` for the node kinds the reproducers use."""
    toks = _tokens(text)
    pos = 0

    def frac(t: str) -> Fraction:
        return Fraction(t)

    def parse():
        nonlocal pos
        tok = toks[pos]
        assert tok == "(", tok
        pos += 1
        head = toks[pos]
        pos += 1
        if head == "const":
            node = Const(frac(toks[pos]))
            pos += 1
        elif head == "obs":
            node = Obs(toks[pos])
            pos += 1
        elif head == "param":
            node = ScalarParam(toks[pos])
            pos += 1
        elif head == "nuisance":
            name = toks[pos]
            pos += 1
            args = []
            while toks[pos] != ")":
                args.append(parse())
            node = Nuisance(name, tuple(args))
        elif head in ("+", "*"):
            args = []
            while toks[pos] != ")":
                args.append(parse())
            node = (Add if head == "+" else Mul)(tuple(args))
        elif head == "^":
            base = parse()
            node = Pow(base, int(toks[pos]))
            pos += 1
        elif head == "E":
            node = Expectation(parse())
        elif head == "step":
            node = Step(parse())
        elif head == "indicator":
            target = parse()
            node = Indicator(target, frac(toks[pos]))
            pos += 1
        elif head == "density":
            coord = toks[pos]
            pos += 1
            node = Density(coord, parse())
        elif head == "E|event":
            assert toks[pos] == "("
            pos += 1
            events = []
            while toks[pos] != ")":
                assert toks[pos] == "("
                pos += 1
                coord = toks[pos]
                pos += 1
                events.append((coord, parse()))
                assert toks[pos] == ")"
                pos += 1
            pos += 1
            assert toks[pos] == "("
            pos += 1
            given = []
            while toks[pos] != ")":
                given.append(toks[pos])
                pos += 1
            pos += 1
            node = EventCondExp(parse(), tuple(events), tuple(given))
        else:  # pragma: no cover - a node kind the reproducers do not use
            raise AssertionError(f"decoder has no rule for {head!r}")
        assert toks[pos] == ")", (head, toks[pos])
        pos += 1
        return node

    node = parse()
    assert pos == len(toks)
    assert serialize(node) == text, "the decoder must reproduce the stored candidate exactly"
    return node


def _spec(raw: dict) -> ProblemSpec:
    spec = ProblemSpec.from_dict(json.loads(json.dumps(raw)))
    spec.validate()
    return spec


@pytest.fixture
def no_lean(monkeypatch):
    """Lean must not be reached: a refusal happens before any proof is generated."""
    def stub(*args, **kwargs):
        raise AssertionError("Lean was invoked: the route should have refused this candidate first")

    monkeypatch.setattr("autoeif.pipeline.check_artifact", stub)


@pytest.fixture
def lean_stub(monkeypatch):
    """Records what would be handed to Lean and answers UNAVAILABLE; no Lean process starts."""
    calls: list = []

    def stub(source, theorem, path, **kwargs):
        calls.append({"theorem": theorem, "source": source, "kwargs": kwargs})
        return LeanResult(status="UNAVAILABLE", theorem=theorem, reason="stub: Lean not invoked")

    monkeypatch.setattr("autoeif.pipeline.check_artifact", stub)
    return calls


# ---------------------------------------------------------------------------
# the four families: a verdict, a reason code, no certificate, no crash
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_id", FAST_AND_SLOW)
def test_a_candidate_the_route_cannot_render_is_a_verdict_not_an_exception(case_id, no_lean, tmp_path):
    case = CASES[case_id]
    node = _decode(case["candidate_ir"])

    res = run(_spec(case["spec"]), candidate_override=node, artifact_dir=tmp_path)

    # An ordinary, existing verdict that is not a certificate.
    assert res.verdict in NOT_CERTIFIED, res.verdict
    assert res.verdict != Verdict.FORMALLY_VERIFIED
    # The route was selected and then declined THIS candidate: no route is claimed, no Lean result exists.
    assert res.route == ""
    assert res.formal is None and res.proof_scope is None
    assert res.route_unsupported_code == case["expected_code"]
    report = res.to_dict()
    assert report["formal_unsupported_code"] == case["expected_code"]
    assert report["formal_verification"] is None and report["proof_route"] == ""
    # The reason names the route and the code and never quotes the candidate.
    reason = res.route_unsupported_reason
    assert reason.startswith("proof route '") and reason.endswith(f"[{case['expected_code']}]")
    for fragment in ("Obs(", "Nuisance(", "Density(", "EventCondExp(", "_star", "pi(", "mu1("):
        assert fragment not in reason
    # Nothing is certified: the uniform refusal record is not None.
    record = refusals.from_result(res)
    assert record is not None
    if res.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY:
        assert record["reason_code"] == case["expected_code"]
    # A candidate that is not established is never released as the EIF.
    if res.verdict != Verdict.NUMERICALLY_VERIFIED_ONLY:
        assert not res.eif_established
        assert res.candidate_withheld or res.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED


@pytest.mark.parametrize("case_id", ["A08_cdf_at_point", "B07_reference_population_mean_discrete"])
def test_the_numerical_layers_still_ran_on_the_refused_candidate(case_id, no_lean, tmp_path):
    """The refusal replaces no check: only the proof step is skipped, and the checked
    candidate stays identified by its hash."""
    case = CASES[case_id]
    node = _decode(case["candidate_ir"])
    res = run(_spec(case["spec"]), candidate_override=node, artifact_dir=tmp_path)
    assert res.numerical is not None and res.tangent is not None
    assert res.candidate_sha == candidate_hash(node)


# ---------------------------------------------------------------------------
# only RouteRefusal is converted; everything else still raises
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("exc", [RuntimeError("boom"), ValueError("an unrelated ValueError"), KeyError("k")])
def test_other_exceptions_still_propagate(exc, no_lean, tmp_path, monkeypatch):
    case = CASES["A08_cdf_at_point"]

    def broken(*args, **kwargs):
        raise exc

    monkeypatch.setattr("autoeif.formal.request_contract.request_contract", broken)
    with pytest.raises(type(exc)):
        run(_spec(case["spec"]), candidate_override=_decode(case["candidate_ir"]), artifact_dir=tmp_path)


def test_the_refusal_types_and_codes():
    assert issubclass(lean_codegen.LeanRenderError, lean_codegen.RouteRefusal)
    assert issubclass(lean_codegen.DenominatorFormUnsupported, lean_codegen.RouteRefusal)
    # Still a ValueError, as the denominator errors were before they became refusals.
    assert issubclass(lean_codegen.DenominatorFormUnsupported, ValueError)
    # An unrelated error is not a refusal.
    assert not issubclass(ValueError, lean_codegen.RouteRefusal)
    with pytest.raises(lean_codegen.LeanRenderError) as info:
        lean_codegen.lean_expr(Density("Y", Const(Fraction(1, 2))))
    assert info.value.code == "LEAN_RENDER_UNSUPPORTED_MARGINAL_DENSITY_AT_POINT"
    assert "Density(" in str(info.value)            # the message is for developers ...
    assert "Density(" not in info.value.summary
    event = EventCondExp(Obs("Y"), (("A", Const(Fraction(1))),), ("X",))
    with pytest.raises(lean_codegen.LeanRenderError) as info:
        lean_codegen.lean_expr(event)
    assert info.value.code == "LEAN_RENDER_UNSUPPORTED_EVENTCONDEXP"
    assert "EventCondExp(" not in info.value.summary  # ... and the summary never quotes the candidate


def test_the_refusal_record_carries_the_specific_code():
    report = {"verdict": "NUMERICALLY_VERIFIED_ONLY", "numerical_verification": {"status": "PASS"},
              "formal_verification": None,
              "formal_unsupported_reason": "proof route 'r' cannot render this candidate: x [SOME_CODE]",
              "formal_unsupported_code": "SOME_CODE"}
    record = refusals.from_report(report)
    assert record["module"] == "M4" and record["reason_code"] == "SOME_CODE"
    # Without the specific code the generic one is unchanged.
    plain = {k: v for k, v in report.items() if k != "formal_unsupported_code"}
    assert refusals.from_report(plain)["reason_code"] == "NO_PROOF_ROUTE"


def test_an_ordinary_report_has_no_new_key(no_lean, tmp_path):
    """The code is serialised only when a route refused; every other record is unchanged."""
    spec = _spec(json.loads((REPO / "examples" / "specs" / "nonparametric_mean.json").read_text()))
    res = run(spec, skip_formal=True, artifact_dir=tmp_path)
    assert res.route_unsupported_code == ""
    assert "formal_unsupported_code" not in res.to_dict()


# ---------------------------------------------------------------------------
# correct candidates in the same families are NOT refused
# ---------------------------------------------------------------------------
def _spec_file(name: str) -> ProblemSpec:
    raw = json.loads((REPO / "examples" / "specs" / name).read_text())
    raw.pop("_comment", None)
    return _spec(raw)


def _ipsi_spec(delta) -> ProblemSpec:
    return _spec({"estimand": {"kind": "incremental_propensity_mean", "outcome": "Y", "treatment": "A",
                               "covariate": "X", "delta": delta},
                  "model": {"kind": "nonparametric", "observation": ["Y", "A", "X"]}})


#: (family, spec factory): AutoEIF's own candidate for a problem of each refused route.
CORRECT = {
    "F1a_cdf_at_point": lambda: _spec_file("cdf_at_point.json"),
    "F1a_fixed_reference_discrete": lambda: _spec_file("fixed_reference_selected_mean_discrete.json"),
    "F1c_ipsi_delta_one": lambda: _ipsi_spec(1),
}


@pytest.mark.parametrize("key", list(CORRECT))
def test_the_kernels_own_candidate_still_reaches_lean(key, lean_stub, tmp_path):
    """Derived candidate, and the same candidate submitted as an override: the route
    renders it, builds the artifact and hands it to Lean exactly as before."""
    spec = CORRECT[key]()
    derived = run(spec, artifact_dir=tmp_path / "derived")
    assert derived.route and derived.route_unsupported_code == "", derived.route_unsupported_reason
    assert len(lean_stub) == 1
    first_source = lean_stub[0]["source"]
    lean_stub.clear()
    overridden = run(spec, candidate_override=derived.candidate_node, artifact_dir=tmp_path / "override")
    assert overridden.route == derived.route and overridden.route_unsupported_code == ""
    assert len(lean_stub) == 1
    assert overridden.candidate_sha == derived.candidate_sha
    # Same candidate, same generated artifact: nothing about the proof changed.
    assert lean_stub[0]["source"] == first_source


@lean_available
@pytest.mark.parametrize("key", list(CORRECT))
def test_the_kernels_own_candidate_still_certifies(key, tmp_path):
    spec = CORRECT[key]()
    derived = run(spec, artifact_dir=tmp_path / "derived")
    assert derived.verdict == Verdict.FORMALLY_VERIFIED, derived.to_dict()
    overridden = run(spec, candidate_override=derived.candidate_node, artifact_dir=tmp_path / "override")
    assert overridden.verdict == Verdict.FORMALLY_VERIFIED, overridden.to_dict()
    assert overridden.route_unsupported_code == ""


# ---------------------------------------------------------------------------
# F1c: a denominator that is the propensity itself (A/π, (1−A)/(1−π)) is rendered; any other is refused
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_id", RENDERED_CASES)
def test_a_candidate_dividing_by_the_propensity_is_rendered(case_id, lean_stub, tmp_path):
    """The AIPW arrangement is closed ALMOST SURELY (``A_zero_of_pi_zero_ae`` / ``A_one_of_pi_one_ae``),
    with no positivity hypothesis: the route is selected, no refusal code is set, and Lean is handed
    a proof that uses the two null-set lemmas."""
    case = AIPW_REFERENCE if case_id == "D01_ipsi_single" else CASES[case_id]
    res = run(_spec(case["spec"]), candidate_override=_decode(case["candidate_ir"]), artifact_dir=tmp_path)
    assert res.route_unsupported_code == "", res.route_unsupported_reason
    assert len(lean_stub) == 1
    source = lean_stub[0]["source"]
    assert "A_zero_of_pi_zero_ae" in source and "A_one_of_pi_one_ae" in source
    assert "theorem A_zero_of_pi_zero_ae" in source      # the prelude carries them


@lean_available
def test_the_aipw_arrangement_of_d01_certifies(tmp_path):
    case = AIPW_REFERENCE
    res = run(_spec(case["spec"]), candidate_override=_decode(case["candidate_ir"]), artifact_dir=tmp_path)
    assert res.verdict == Verdict.FORMALLY_VERIFIED, res.verdict


def test_the_pilots_wrong_d01_candidate_is_refuted_numerically(lean_stub, tmp_path):
    """The stored D01 candidate lacks the propensity term: the numerical layer (which does not end in
    an error at A/pi, pi = 0) refutes it."""
    case = CASES["D01_ipsi_single"]
    res = run(_spec(case["spec"]), candidate_override=_decode(case["candidate_ir"]), artifact_dir=tmp_path)
    assert res.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED, res.verdict


def test_a_denominator_that_is_neither_d_nor_the_propensity_is_still_refused():
    from autoeif.formal import incremental_propensity_codegen as ipc

    spec = _ipsi_spec(2)
    n = ipc.names(spec)
    pi = Nuisance("pi", (Obs("X"),))
    bad = Add((pi, Const(Fraction(2))))              # π + 2
    with pytest.raises(lean_codegen.DenominatorFormUnsupported) as info:
        ipc._nonzero([bad], n, None, [])
    assert info.value.code == "IPSI_DENOMINATOR_NOT_D_POWER"
    poles: list = []
    ipc._nonzero([Mul((Const(Fraction(3)), pi))], n, None, poles)    # 3π: a pole form, accepted
    assert len(poles) == 1
