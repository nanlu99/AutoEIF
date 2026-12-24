"""Rewrite slot (``autoeif.rewrite``): intake with confirmation, kernel unchanged.

Fake providers only; no model is called. The eligible baseline is a real
kernel refusal: a full-data MAR mean the kernel does not construct
(``DERIVATION_FAILED``, ``FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED``), and its
observed-data form ``mar_mean`` is the rewritten problem. Without Lean the
certificate for S′ is stood in by forcing the verdict on the S′ run only (as
``test_assist_labels_records`` does for proposals); the Lean-backed test at
the end runs the real certificate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from autoeif import execution, rewrite
from autoeif.bundle import spec_record
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.pipeline import Verdict
from autoeif.runtime_providers import ProviderReply, ProviderTransportError
from autoeif.spec import ProblemSpec

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "rewrite"
ORIGINAL = json.loads((FIXTURES / "full_data_mar_mean.json").read_text())
REWRITTEN = json.loads((FIXTURES / "observed_mar_mean.json").read_text())
lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)
VARIANCE = {"estimand": {"kind": "variance", "of": "Y"},
            "model": {"kind": "nonparametric", "observation": ["Y"]}}


def _spec(data):
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    return spec


def _sha(data):
    return execution._sha(spec_record(_spec(data)))


class Provider:
    """Returns one fixed reply; ``reply`` may be a callable of the prompt."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def request(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if isinstance(self.reply, BaseException):
            raise self.reply
        text = self.reply(prompt) if callable(self.reply) else self.reply
        return ProviderReply("test-double", "PROPOSAL_RETURNED", text, requested_model="unit-test-double")


def _reply(rewritten=REWRITTEN, *, sha=None):
    return json.dumps({"problem_sha256": sha or _sha(ORIGINAL), "rewritten_spec": rewritten})


@pytest.fixture
def kernel(monkeypatch):
    """Record every AutoEIF run; ``certify`` stands in for Lean on S′ only."""
    real = execution.run
    state = {"specs": [], "certify": False, "force": None}

    class _Scope:
        def to_dict(self):
            return {"certification_basis": "ESTIMAND_TEMPLATE", "tangent_connection": "STRUCTURAL"}

    def forced(spec, **kwargs):
        state["specs"].append(execution._sha(spec_record(spec)))
        result = real(spec, **{**kwargs, "skip_formal": True})
        if state["force"] is not None:
            state["force"](result)
        target = state["certify"] if isinstance(state["certify"], str) else _sha(REWRITTEN)
        if state["certify"] and execution._sha(spec_record(spec)) == target:
            result.verdict, result.proof_scope = Verdict.FORMALLY_VERIFIED, _Scope()
        return result
    monkeypatch.setattr(execution, "run", forced)
    return state


def _go(tmp_path, provider, spec=ORIGINAL, **options):
    return rewrite.rewrite_and_execute(_spec(spec), provider=provider, artifact_dir=tmp_path,
                                       skip_formal=True, **options)


class Forbidden:
    """The confirmed run must never ask a proposer."""

    def request(self, prompt, **kwargs):
        raise AssertionError("the confirmed run asked the proposer again")


def _confirm(tmp_path, kernel, confirmed=REWRITTEN, proposed=REWRITTEN):
    """An unconfirmed run records ``proposed``; the confirmed run then passes
    ``confirmed`` and never asks the proposer. Only the confirmed run's kernel
    runs are left in ``kernel["specs"]``."""
    first = _go(tmp_path, Provider(_reply(proposed)))
    assert first["status"] == rewrite.UNCONFIRMED
    kernel["specs"].clear()
    return _go(tmp_path, Forbidden(), confirmed_spec=confirmed)


# Eligible refusal, confirmation flow -------------------------------------------

def test_unconfirmed_rewrite_is_returned_for_confirmation_and_not_run(tmp_path, kernel):
    provider = Provider(_reply())
    record = _go(tmp_path, provider)
    assert record["status"] == rewrite.UNCONFIRMED and rewrite.exit_code(record) == 11
    assert list(record)[0] == "notice" and record["notice"] == rewrite.NOTICE_UNCERTIFIED
    assert "NOT proved" in record["notice"]
    # The kernel ran on S only; S′ is shown, never run.
    assert kernel["specs"] == [_sha(ORIGINAL)] and "rewritten_execution" not in record
    assert record["original_execution"]["result"]["verdict"] == "DERIVATION_FAILED"
    assert record["refusal"]["reason_code"] == "FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED"
    problems = record["problems"]
    assert problems["original"] == {"sha256": _sha(ORIGINAL), "spec": spec_record(_spec(ORIGINAL))}
    assert problems["rewritten"] == {"sha256": _sha(REWRITTEN), "spec": spec_record(_spec(REWRITTEN))}
    assert len(provider.prompts) == 1 and record["provider_calls"] == rewrite.MAX_REWRITE_PROPOSALS
    assert record["failure_detail_code"] == "REWRITE_UNCONFIRMED"
    # The proposal is recorded: the S′ file (to pass back unchanged) and an index row.
    saved = Path(record["rewritten_spec_file"])
    assert saved == tmp_path / "rewrite-proposals" / f"{_sha(REWRITTEN)}.json"
    assert _sha(json.loads(saved.read_text())) == _sha(REWRITTEN)
    assert str(saved) in record["reason"] and str(saved) in rewrite.markdown(record)
    [row] = [json.loads(line) for line in (tmp_path / rewrite.PROPOSALS_INDEX).read_text().splitlines()]
    assert row["problem_sha256"] == _sha(ORIGINAL) and row["rewritten_sha256"] == _sha(REWRITTEN)
    assert row["prompt_version"] == "runtime_rewrite_v1" and row["proposer"]["provider"] == "Provider"
    # Hashes only: the reply text is not in the index.
    assert "final_text" not in json.dumps(row) and provider.prompts[0] not in json.dumps(row)


def test_confirmed_certified_rewrite_exits_12_with_the_notice_and_provenance(tmp_path, kernel):
    kernel["certify"] = True
    record = _confirm(tmp_path, kernel)
    assert record["status"] == rewrite.CONFIRMED_CERTIFIED and record["answer"] == "rewritten"
    assert rewrite.exit_code(record) == 12
    assert list(record)[0] == "notice" and record["notice"] == rewrite.NOTICE_CERTIFIED
    assert record["notice"] == ("Certified for the rewritten problem shown below; that it is equivalent "
                                "to your original problem is NOT proved — you confirmed it.")
    assert record["certified_problem_sha256"] == _sha(REWRITTEN) != _sha(ORIGINAL)
    assert kernel["specs"] == [_sha(ORIGINAL), _sha(REWRITTEN)] and record["provider_calls"] == 0
    assert record["recorded_proposal"]["rewritten_sha256"] == _sha(REWRITTEN)
    executed = record["rewritten_execution"]
    assert executed["status"] == "FORMALLY_VERIFIED" and executed["assisted"] is True
    assert executed["provenance"] == {"problem": "rewrite", "candidate": "kernel", "proof_body": "kernel"}
    # The adopted result is S′'s: the record's top-level label says so.
    assert record["assisted"] is True and record["provenance"] == executed["provenance"]
    # The original refusal is kept in the record.
    assert record["original_execution"]["status"] == "DERIVATION_FAILED"
    assert record["failure_category"] == "CERTIFIED"
    md = rewrite.markdown(record)
    assert md.splitlines()[2] == f"**{rewrite.NOTICE_CERTIFIED}**"
    assert _sha(ORIGINAL) in md and _sha(REWRITTEN) in md and "S′ (rewritten)" in md
    assert "the certificate is for S′ only" in md and "**Assisted result**" in md and "problem `rewrite`" in md


def test_confirmed_but_uncertified_rewrite_keeps_the_original_result(tmp_path, kernel):
    record = _confirm(tmp_path, kernel)
    assert record["status"] == rewrite.NOT_CERTIFIED and record["notice"] == rewrite.NOTICE_UNCERTIFIED
    assert record["rewritten_execution"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    # Design rule: not certified -> "proposal, not certified", not an answer;
    # the original refusal for S stands with its original exit (22).
    assert record["outcome"] == "proposal, not certified" and record["answer"] == "original"
    # Not adopted: the top-level label is the original, unassisted result's.
    assert record["assisted"] is False and record["provenance"]["problem"] == "user"
    assert record["rewritten_execution"]["provenance"]["problem"] == "rewrite"
    assert rewrite.exit_code(record) == 22 and record["certified_problem_sha256"] is None
    assert record["original_execution"]["status"] == "DERIVATION_FAILED"
    assert list(record).index("original_execution") < list(record).index("rewritten_execution")
    md = rewrite.markdown(record)
    assert "proposal, not certified" in md and "It is not an answer" in md
    [row] = rewrite.assist_rows(record, proposer={"provider": "test"}, commit="test")
    assert row["slot"] == "rewrite" and row["accepted"] is False and row["certified"] is False
    assert row["final_verdict"] == rewrite.NOT_CERTIFIED and row["stage"] == "rewrite_confirmed"


@pytest.mark.parametrize("verdict", ["FORMAL_VERIFICATION_UNSUPPORTED", "FORMAL_PROOF_FAILED",
                                     "NUMERICAL_VERIFICATION_FAILED", "REQUIRED_CHECKS_INCOMPLETE"])
def test_every_uncertified_run_on_the_rewrite_keeps_the_original_refusal(tmp_path, kernel, verdict):
    def on_rewrite_only(result):
        if execution._sha(spec_record(result.spec)) == _sha(REWRITTEN):
            result.verdict = getattr(Verdict, verdict)
    kernel["force"] = on_rewrite_only
    record = _confirm(tmp_path, kernel)
    assert record["status"] == rewrite.NOT_CERTIFIED and record["outcome"] == "proposal, not certified"
    assert record["rewritten_execution"]["result"]["verdict"] == verdict
    assert rewrite.exit_code(record) == 22


def _other():
    other = json.loads(json.dumps(REWRITTEN))
    other["estimand"]["covariate"], other["estimand"]["outcome"] = "Yobs", "Z"
    return other


def test_confirmed_spec_that_was_not_proposed_is_a_mismatch_and_nothing_runs(tmp_path, kernel):
    other = _other()
    record = _confirm(tmp_path, kernel, confirmed=other)
    assert record["status"] == rewrite.MISMATCH and rewrite.exit_code(record) == 11
    assert record["notice"] == rewrite.NOTICE_UNCERTIFIED and record["confirmed_sha256"] == _sha(other)
    assert kernel["specs"] == [_sha(ORIGINAL)] and "rewritten_execution" not in record
    assert record["failure_detail_code"] == "REWRITE_NOT_A_RECORDED_PROPOSAL" and record["provider_calls"] == 0
    assert rewrite.assist_rows(record, proposer={}, commit="test") == []


def test_confirmation_without_an_earlier_proposal_is_a_mismatch(tmp_path, kernel):
    record = _go(tmp_path, None, confirmed_spec=REWRITTEN)
    assert record["status"] == rewrite.MISMATCH and rewrite.exit_code(record) == 11
    assert kernel["specs"] == [_sha(ORIGINAL)]


def test_a_proposal_recorded_for_another_problem_or_prompt_version_does_not_count(tmp_path, kernel, monkeypatch):
    # Recorded for VARIANCE (forced eligible), confirmed for ORIGINAL.
    kernel["force"] = lambda result: setattr(result, "verdict", Verdict.DERIVATION_FAILED)
    _go(tmp_path, Provider(_reply(REWRITTEN, sha=_sha(VARIANCE))), spec=VARIANCE)
    kernel["force"] = None
    rows = (tmp_path / rewrite.PROPOSALS_INDEX).read_text().splitlines()
    assert [json.loads(row)["problem_sha256"] for row in rows] == [_sha(VARIANCE)]
    assert _go(tmp_path, None, confirmed_spec=REWRITTEN)["status"] == rewrite.MISMATCH
    # Recorded for ORIGINAL under another prompt version.
    monkeypatch.setattr(rewrite, "PROMPT_VERSION", "runtime_rewrite_v0")
    _go(tmp_path, Provider(_reply()))
    monkeypatch.undo()
    assert _go(tmp_path, None, confirmed_spec=REWRITTEN)["status"] == rewrite.MISMATCH


def test_a_recorded_proposal_whose_file_was_changed_does_not_count(tmp_path, kernel):
    first = _go(tmp_path, Provider(_reply()))
    Path(first["rewritten_spec_file"]).write_text(json.dumps(_other()))
    assert _go(tmp_path, None, confirmed_spec=REWRITTEN)["status"] == rewrite.MISMATCH


def test_the_confirmed_run_does_not_depend_on_the_proposer(tmp_path, kernel):
    """A proposer that answers differently on every call (as a real model does)."""
    kernel["certify"] = True
    variants = []
    for index in range(4):
        variant = json.loads(json.dumps(REWRITTEN))
        variant["model"]["assumptions"] = variant["model"]["assumptions"] + [f"Wording variant {index}."]
        variants.append(variant)
    kernel["certify"] = _sha(variants[0])
    calls = iter(range(len(variants)))
    fickle = Provider(lambda prompt: _reply(variants[next(calls)]))
    first = _go(tmp_path, fickle)
    assert first["status"] == rewrite.UNCONFIRMED and _sha(variants[0]) == first["problems"]["rewritten"]["sha256"]
    # The file written by the first run, passed back unchanged, is run; the
    # proposer is not asked again (it would answer something else).
    confirmed = json.loads(Path(first["rewritten_spec_file"]).read_text())
    for provider in (Forbidden(), fickle, None):
        record = _go(tmp_path, provider, confirmed_spec=confirmed)
        assert record["status"] == rewrite.CONFIRMED_CERTIFIED and record["provider_calls"] == 0
        assert record["certified_problem_sha256"] == _sha(variants[0])
    assert len(fickle.prompts) == 1


def test_confirmed_spec_comparison_ignores_comments_only(tmp_path, kernel):
    kernel["certify"] = True
    bare = {key: value for key, value in REWRITTEN.items() if key != "_comment"}
    record = _confirm(tmp_path, kernel, proposed=bare, confirmed=REWRITTEN)
    assert record["status"] == rewrite.CONFIRMED_CERTIFIED


def test_malformed_confirmed_spec_raises_like_interpret(tmp_path, kernel):
    with pytest.raises(ValueError):
        _go(tmp_path, None, confirmed_spec={"estimand": {"kind": "nope"}})


def test_a_proposal_run_needs_a_provider(tmp_path, kernel):
    with pytest.raises(ValueError):
        _go(tmp_path, None)


# Rejected proposals: recorded, the baseline stands -----------------------------

@pytest.mark.parametrize("text, code", [
    ("not json at all", "REWRITE_JSONDECODEERROR"),
    (json.dumps({"rewritten_spec": REWRITTEN}), "REWRITE_VALUEERROR"),
    (lambda: _reply({"estimand": {"kind": "no_such_kind"}, "model": REWRITTEN["model"]}), "REWRITE_SPECERROR"),
    (lambda: _reply([1, 2]), "REWRITE_VALUEERROR"),
    (lambda: "```json\n" + _reply() + "\n```", "MARKDOWN_FENCED_JSON"),
    (lambda: _reply(sha="0" * 64), "REWRITE_PROBLEM_SHA256_MISMATCH"),
    (lambda: _reply(ORIGINAL), "REWRITE_IDENTICAL_TO_ORIGINAL"),
    (lambda: _reply(None), "MODEL_DECLINED_REWRITE"),
    # Over the reply bound.
    (lambda: _reply({**REWRITTEN, "_comment": "x" * rewrite.MAX_REPLY_BYTES}), "REWRITE_PROPOSALERROR"),
])
def test_rejected_rewrites_are_recorded_and_the_baseline_stands(tmp_path, kernel, text, code):
    record = _go(tmp_path, Provider(text() if callable(text) else text))
    assert record["status"] == rewrite.REJECTED and record["failure_detail_code"] == code
    assert kernel["specs"] == [_sha(ORIGINAL)]
    assert "rewritten" not in record["problems"] and "notice" not in record
    assert rewrite.exit_code(record) == 22 and record["provider_calls"] == 1
    rows = rewrite.assist_rows(record, proposer={"provider": "test"}, commit="test")
    assert len(rows) == 1 and rows[0]["slot"] == "rewrite" and rows[0]["accepted"] is False
    assert rows[0]["check_outcomes"]["failure_detail_code"] == code


def test_rewrite_over_the_spec_grammar_bounds_is_rejected(tmp_path, kernel):
    from autoeif.target import MAX_NODES
    body = {"op": "coord", "name": "Yobs"}
    for _ in range(MAX_NODES):
        body = {"op": "add", "args": [body, {"op": "const", "value": "0"}]}
    huge = {"estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {"op": "expectation", "law": "P", "over": ["Yobs"], "body": body}}},
        "model": {"kind": "nonparametric", "observation": ["Yobs"]}}
    record = _go(tmp_path, Provider(_reply(huge)))
    assert record["status"] == rewrite.REJECTED and record["failure_category"] in ("MODEL_MALFORMED",)


@pytest.mark.parametrize("error, category", [
    (ProviderTransportError("network down"), "INFRA_TRANSPORT"),
])
def test_provider_failures_are_labelled_and_the_baseline_stands(tmp_path, kernel, error, category):
    record = _go(tmp_path, Provider(error))
    assert record["status"] == rewrite.INFRASTRUCTURE_FAILURE and record["failure_category"] == category
    assert rewrite.exit_code(record) == 22 and kernel["specs"] == [_sha(ORIGINAL)]


def test_a_failed_receipt_is_labelled(tmp_path, kernel):
    class Failed:
        def request(self, prompt, **kwargs):
            return ProviderReply("test-double", "TRANSPORT_FAILED", blocker="local_http_500")
    record = _go(tmp_path, Failed())
    assert record["status"] == rewrite.INFRASTRUCTURE_FAILURE
    assert record["failure_category"] == "INFRA_SERVER_REJECT" and record["provider"]["status"] == "TRANSPORT_FAILED"


# Eligibility ----------------------------------------------------------------------

# (NUMERICALLY_VERIFIED_ONLY is eligible when no route exists: see the section above.)
def _never():
    def forbidden(prompt):
        raise AssertionError("an ineligible baseline must never ask for a rewrite")
    return Provider(forbidden)


@pytest.mark.parametrize("verdict, code", [
    ("NOT_IDENTIFIED", "VERDICT_NOT_ELIGIBLE_NOT_IDENTIFIED"),
    ("WITNESS_REPLAY_FAILED", "VERDICT_NOT_ELIGIBLE_WITNESS_REPLAY_FAILED"),
    ("REQUIRED_CHECKS_INCOMPLETE", "VERDICT_NOT_ELIGIBLE_REQUIRED_CHECKS_INCOMPLETE"),
    ("FORMAL_PROOF_FAILED", "VERDICT_NOT_ELIGIBLE_FORMAL_PROOF_FAILED"),
])
def test_ineligible_baselines_never_ask(tmp_path, kernel, verdict, code):
    kernel["force"] = lambda result: setattr(result, "verdict", getattr(Verdict, verdict))
    provider = _never()
    record = _go(tmp_path, provider)
    assert record["status"] == rewrite.NOT_OFFERED and record["reason_code"] == code
    assert provider.prompts == [] and record["provider_calls"] == 0 and "notice" not in record
    assert rewrite.assist_rows(record, proposer={"provider": "test"}, commit="test") == []


def test_a_real_not_identified_baseline_never_asks(tmp_path, kernel):
    unidentified = json.loads(json.dumps(ORIGINAL))
    unidentified["model"]["full_data"]["restrictions"] = unidentified["model"]["full_data"]["restrictions"][:1]
    provider = _never()
    record = _go(tmp_path, provider, spec=unidentified)
    assert record["original_execution"]["status"] == "NOT_IDENTIFIED"
    assert record["status"] == rewrite.NOT_OFFERED and provider.prompts == []
    assert rewrite.exit_code(record) == 40


def test_a_certified_baseline_never_asks(tmp_path, kernel):
    kernel["certify"] = True
    provider = _never()
    record = _go(tmp_path, provider, spec=REWRITTEN)
    assert record["status"] == rewrite.NOT_OFFERED and record["reason_code"] == "BASELINE_CERTIFIED"
    assert provider.prompts == [] and rewrite.exit_code(record) == 0
    assert record["original_execution"]["assisted"] is False


def test_disabled_or_unavailable_formal_layer_is_not_a_kernel_refusal(tmp_path, kernel):
    # Even under FORMAL_VERIFICATION_UNSUPPORTED, a skipped formal layer is not a refusal.
    kernel["force"] = lambda result: setattr(result, "verdict", Verdict.FORMAL_VERIFICATION_UNSUPPORTED)
    provider = _never()
    record = _go(tmp_path, provider, spec=VARIANCE)
    assert record["original_execution"]["status"] == "FORMAL_VERIFICATION_UNSUPPORTED"
    assert record["reason_code"] == "NOT_A_KERNEL_REFUSAL_FORMAL_CHECKING_DISABLED"
    assert provider.prompts == []


def test_no_proof_route_is_eligible(tmp_path, kernel):
    def no_route(result):
        result.verdict = Verdict.FORMAL_VERIFICATION_UNSUPPORTED
        result.route_unsupported_reason = "no formal route claims this candidate"
    kernel["force"] = no_route
    record = _go(tmp_path, Provider(_reply(REWRITTEN, sha=_sha(VARIANCE))), spec=VARIANCE)
    assert record["refusal"]["reason_code"] == "NO_PROOF_ROUTE"
    assert record["status"] == rewrite.UNCONFIRMED


# Numerically verified only, because no proof route exists ------------------------

def _numeric_only_without_route(route=""):
    """Force the original S (VARIANCE) to NUMERICALLY_VERIFIED_ONLY with no proof
    route; S′ keeps whatever the (formal-skipped) kernel gives it."""
    def force(result):
        if execution._sha(spec_record(result.spec)) == _sha(VARIANCE):
            result.verdict = Verdict.NUMERICALLY_VERIFIED_ONLY
            result.route_unsupported_reason = "no formal route claims this candidate"
            result.route = route
    return force


def _nvo_provider():
    return Provider(_reply(REWRITTEN, sha=_sha(VARIANCE)))


def _nvo_confirm(tmp_path, kernel):
    first = _go(tmp_path, _nvo_provider(), spec=VARIANCE)
    assert first["status"] == rewrite.UNCONFIRMED
    kernel["specs"].clear()
    return _go(tmp_path, Forbidden(), spec=VARIANCE, confirmed_spec=REWRITTEN)


def test_numerically_verified_only_without_a_route_is_offered_a_rewrite(tmp_path, kernel):
    kernel["force"] = _numeric_only_without_route()
    provider = _nvo_provider()
    record = _go(tmp_path, provider, spec=VARIANCE)
    assert record["original_execution"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert record["refusal"]["module"] == "M4" and record["refusal"]["reason_code"] == "NO_PROOF_ROUTE"
    assert record["status"] == rewrite.UNCONFIRMED and record["notice"] == rewrite.NOTICE_UNCERTIFIED
    assert len(provider.prompts) == 1 and record["provider_calls"] == 1
    assert '"reason_code": "NO_PROOF_ROUTE"' in provider.prompts[0]
    # Only S ran; the original verdict and its exit (10) stand; S′ is saved for confirmation.
    assert kernel["specs"] == [_sha(VARIANCE)] and "rewritten_execution" not in record
    assert record["assisted"] is False and rewrite.exit_code(record) == 11
    assert Path(record["rewritten_spec_file"]).is_file()
    assert "The original result for your problem stands" in record["reason"]


def test_unconfirmed_numeric_only_rewrite_is_not_run_and_reports_the_original_verdict(tmp_path, kernel):
    kernel["force"] = _numeric_only_without_route()
    record = _go(tmp_path, _nvo_provider(), spec=VARIANCE)
    assert _sha(REWRITTEN) not in kernel["specs"]
    md = rewrite.markdown(record)
    assert "Original result for your problem S: `NUMERICALLY_VERIFIED_ONLY`" in md
    assert "Nothing has been run on S′" in md and rewrite.NOTICE_UNCERTIFIED in md


def test_confirmed_certified_numeric_only_rewrite_certifies_s_prime_and_keeps_the_original(tmp_path, kernel):
    kernel["force"] = _numeric_only_without_route()
    kernel["certify"] = True
    record = _nvo_confirm(tmp_path, kernel)
    assert record["status"] == rewrite.CONFIRMED_CERTIFIED and rewrite.exit_code(record) == 12
    assert record["notice"] == rewrite.NOTICE_CERTIFIED
    assert "NOT proved" in record["notice"] and "you confirmed it" in record["notice"]
    # The certificate is for S′, never for S; the original result is reported unchanged.
    assert record["certified_problem_sha256"] == _sha(REWRITTEN) != _sha(VARIANCE)
    assert record["original_execution"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert record["original_execution"]["assisted"] is False
    assert record["rewritten_execution"]["provenance"]["problem"] == "rewrite"
    assert kernel["specs"] == [_sha(VARIANCE), _sha(REWRITTEN)]
    md = rewrite.markdown(record)
    assert rewrite.NOTICE_CERTIFIED in md and "the certificate is for S′ only" in md
    assert "Original result for your problem S: `NUMERICALLY_VERIFIED_ONLY`" in md
    [row] = rewrite.assist_rows(record, proposer={"provider": "test"}, commit="test")
    assert row["accepted"] is True and row["problem_sha256"] == _sha(VARIANCE)
    assert row["proposal_sha256"] == _sha(REWRITTEN)


def test_confirmed_numeric_only_rewrite_that_is_not_certified_keeps_the_original_result(tmp_path, kernel):
    kernel["force"] = _numeric_only_without_route()
    record = _nvo_confirm(tmp_path, kernel)
    assert record["status"] == rewrite.NOT_CERTIFIED and record["notice"] == rewrite.NOTICE_UNCERTIFIED
    assert record["outcome"] == "proposal, not certified" and record["answer"] == "original"
    assert record["certified_problem_sha256"] is None and record["assisted"] is False
    assert record["original_execution"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert record["original_execution"]["result"]["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    # The original NUMERICALLY_VERIFIED_ONLY exit (10), not 0 or 12.
    assert rewrite.exit_code(record) == 10
    assert "proposal, not certified" in rewrite.markdown(record)


def test_numeric_only_for_another_reason_is_not_offered_a_rewrite(tmp_path, kernel):
    # --no-formal: the pipeline's own reason is "skipped by caller" (a real run, not forced).
    kernel["force"] = lambda result: setattr(result, "verdict", Verdict.NUMERICALLY_VERIFIED_ONLY)
    provider = _never()
    record = _go(tmp_path, provider, spec=VARIANCE)
    assert record["original_execution"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert record["status"] == rewrite.NOT_OFFERED and provider.prompts == []
    assert record["refusal"]["reason_code"] == "FORMAL_CHECKING_DISABLED"
    assert rewrite.exit_code(record) == 10


def test_numeric_only_with_a_route_attached_is_not_offered_a_rewrite(tmp_path, kernel):
    # A route exists (so Lean was or could be asked): this is not a missing route.
    kernel["force"] = _numeric_only_without_route(route="some_route")
    provider = _never()
    record = _go(tmp_path, provider, spec=VARIANCE)
    assert record["status"] == rewrite.NOT_OFFERED and provider.prompts == []
    assert record["reason_code"] == "VERDICT_NOT_ELIGIBLE_NUMERICALLY_VERIFIED_ONLY"


def test_numeric_only_lean_unavailable_is_not_offered_a_rewrite(tmp_path, kernel):
    def unavailable(result):
        _numeric_only_without_route()(result)
        result.route_unsupported_reason = ""
        class Formal:
            status, reason, missing_modules = "UNAVAILABLE", "no toolchain", ()

            def to_dict(self):
                return {"status": self.status, "reason": self.reason}
        result.formal = Formal()
    kernel["force"] = unavailable
    provider = _never()
    record = _go(tmp_path, provider, spec=VARIANCE)
    assert record["refusal"]["reason_code"] == "LEAN_UNAVAILABLE"
    assert record["status"] == rewrite.NOT_OFFERED and provider.prompts == []
    assert rewrite.exit_code(record) == 10


def test_a_real_huber_location_problem_is_numerically_verified_only_and_offered_a_rewrite(tmp_path):
    """No stub on the verdict: the real kernel finds numerical agreement and no
    proof route (Lean is never invoked), and the rewrite is offered."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_estimating_equation as ee

    provider = Provider(_reply(REWRITTEN, sha=_sha(ee.HUBER)))
    record = rewrite.rewrite_and_execute(_spec(ee.HUBER), provider=provider, artifact_dir=tmp_path)
    assert record["original_execution"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert record["refusal"]["reason_code"] == "NO_PROOF_ROUTE"
    assert record["status"] == rewrite.UNCONFIRMED and len(provider.prompts) == 1
    assert rewrite.exit_code(record) == 11
    assert "rewritten_execution" not in record


# Prompt -------------------------------------------------------------------------

def test_prompt_is_fixed_versioned_and_carries_only_problem_and_refusal_code(tmp_path, kernel):
    provider = Provider(_reply())
    record = _go(tmp_path, provider)
    prompt = provider.prompts[0]
    assert prompt.startswith("AutoEIF rewrite request (runtime_rewrite_v1).")
    assert record["prompt_version"] == "runtime_rewrite_v1"
    assert record["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    # Pinned: changing the instructions requires a new prompt version.
    assert hashlib.sha256(rewrite._INSTRUCTIONS.encode()).hexdigest() == \
        "e23aa07650d3236f3636584707583c5d43127da924863046b494450e4bd44ff8"
    task = rewrite.rewrite_task(_spec(ORIGINAL), record["refusal"])
    assert json.dumps(task, sort_keys=True, indent=2, ensure_ascii=False) in prompt
    assert set(task["refusal"]) == {"module", "reason_code"}
    assert task["problem_sha256"] == _sha(ORIGINAL)
    # The refusal's free text is not sent.
    assert record["refusal"]["detail"] not in prompt
    assert "candidate" not in json.dumps(task)


def test_every_record_showing_a_rewritten_problem_carries_the_notice(tmp_path, kernel):
    seen = set()
    for confirmed, certify in ((None, False), (REWRITTEN, True), (REWRITTEN, False), (_other(), False)):
        kernel["certify"] = certify
        here = tmp_path / str(len(seen))
        record = (_go(here, Provider(_reply())) if confirmed is None
                  else _confirm(here, kernel, confirmed=confirmed))
        seen.add(record["status"])
        assert ("rewritten" in record["problems"]) is (record["status"] != rewrite.MISMATCH)
        assert list(record)[0] == "notice" and "is NOT proved" in record["notice"]
        assert record["notice"] in rewrite.markdown(record)
        assert json.loads(json.dumps(record))["notice"] == record["notice"]
    assert seen == {rewrite.UNCONFIRMED, rewrite.CONFIRMED_CERTIFIED, rewrite.NOT_CERTIFIED, rewrite.MISMATCH}


def test_assist_row_of_a_certified_rewrite(tmp_path, kernel):
    kernel["certify"] = True
    record = _confirm(tmp_path, kernel)
    [row] = rewrite.assist_rows(record, proposer={}, commit="test")
    assert row["slot"] == "rewrite" and row["accepted"] is True and row["certified"] is True
    assert row["stage"] == "rewrite_confirmed" and row["proposer"]["provider"] == "Provider"
    assert row["reply_sha256"] == record["recorded_proposal"]["reply_sha256"] is not None
    assert row["prompt_sha256"] == record["recorded_proposal"]["prompt_sha256"]
    assert row["problem_sha256"] == _sha(ORIGINAL) and row["proposal_sha256"] == _sha(REWRITTEN)
    assert row["module"] == "M1" and row["reason_code"] == "FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED"
    assert row["prompt_version"] == "runtime_rewrite_v1"
    assert row["check_outcomes"]["certification_basis"] == "ESTIMAND_TEMPLATE"


# CLI ----------------------------------------------------------------------------

def _cli(tmp_path, monkeypatch, provider, *extra, spec_data=None):
    from autoeif import execution_cli
    from autoeif.cli import main
    monkeypatch.setattr(execution_cli, "_provider", lambda path, mode: provider)
    spec = tmp_path / "S.json"
    spec.write_text(json.dumps(ORIGINAL if spec_data is None else spec_data))
    out = tmp_path / "out"
    code = main(["execute", "--spec", str(spec), "--rewrite", "--mode", "deterministic-first",
                 "--provider-config", "unused.json", "--out-dir", str(out), "--no-formal", *extra])
    return code, out


def test_cli_unconfirmed_then_confirmed(tmp_path, monkeypatch, kernel, capsys):
    code, out = _cli(tmp_path, monkeypatch, Provider(_reply()))
    printed = capsys.readouterr()
    record = json.loads(printed.out)
    assert code == 11 and record["status"] == rewrite.UNCONFIRMED
    assert rewrite.NOTICE_UNCERTIFIED in printed.err
    assert (out / "rewrite-report.md").read_text().splitlines()[2] == f"**{rewrite.NOTICE_UNCERTIFIED}**"
    proposed = record["rewritten_spec_file"]
    kernel["certify"] = True
    code, out = _cli(tmp_path, monkeypatch, Forbidden(), "--confirmed-spec", proposed)
    printed = capsys.readouterr()
    assert code == 12 and json.loads(printed.out)["status"] == rewrite.CONFIRMED_CERTIFIED
    assert rewrite.NOTICE_CERTIFIED in (out / "rewrite-report.md").read_text()
    rows = [json.loads(line) for line in (out / "assist-records.jsonl").read_text().splitlines()]
    assert [row["slot"] for row in rows] == ["rewrite", "rewrite"]
    assert [row["stage"] for row in rows] == ["rewrite", "rewrite_confirmed"]
    assert [row["accepted"] for row in rows] == [False, True]


def test_cli_numeric_only_without_route_unconfirmed_then_confirmed(tmp_path, monkeypatch, kernel, capsys):
    kernel["force"] = _numeric_only_without_route()
    code, out = _cli(tmp_path, monkeypatch, _nvo_provider(), spec_data=VARIANCE)
    record = json.loads(capsys.readouterr().out)
    assert code == 11 and record["status"] == rewrite.UNCONFIRMED
    assert record["original_execution"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    proposed = record["rewritten_spec_file"]
    # Confirmed but S′ not certified: the original NUMERICALLY_VERIFIED_ONLY exit (10).
    code, out = _cli(tmp_path, monkeypatch, Forbidden(), "--confirmed-spec", proposed, spec_data=VARIANCE)
    record = json.loads(capsys.readouterr().out)
    assert code == 10 and record["status"] == rewrite.NOT_CERTIFIED
    # Confirmed and certified: exit 12 with the unproven-equivalence sentence.
    kernel["certify"] = True
    code, out = _cli(tmp_path, monkeypatch, Forbidden(), "--confirmed-spec", proposed, spec_data=VARIANCE)
    record = json.loads(capsys.readouterr().out)
    assert code == 12 and record["status"] == rewrite.CONFIRMED_CERTIFIED
    assert record["original_execution"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    report = (out / "rewrite-report.md").read_text()
    assert rewrite.NOTICE_CERTIFIED in report
    assert "Original result for your problem S: `NUMERICALLY_VERIFIED_ONLY`" in report


def test_cli_confirmed_run_needs_no_provider_configuration(tmp_path, monkeypatch, kernel, capsys):
    from autoeif.cli import main
    code, out = _cli(tmp_path, monkeypatch, Provider(_reply()))
    proposed = json.loads(capsys.readouterr().out)["rewritten_spec_file"]
    kernel["certify"] = True
    spec = tmp_path / "S.json"
    code = main(["execute", "--spec", str(spec), "--rewrite", "--confirmed-spec", proposed,
                 "--out-dir", str(out), "--no-formal"])
    assert code == 12 and json.loads(capsys.readouterr().out)["status"] == rewrite.CONFIRMED_CERTIFIED
    # Another --out-dir has no recorded proposal: refused, exit 11, nothing run on S′.
    code = main(["execute", "--spec", str(spec), "--rewrite", "--confirmed-spec", proposed,
                 "--out-dir", str(tmp_path / "elsewhere"), "--no-formal"])
    record = json.loads(capsys.readouterr().out)
    assert code == 11 and record["status"] == rewrite.MISMATCH and "rewritten_execution" not in record


@pytest.mark.parametrize("args", [
    ["--rewrite"],                                   # deterministic-only has no provider
    ["--confirmed-spec", "x.json"],                  # confirmation without --rewrite
    ["--rewrite", "--mode", "deterministic-first", "--provider-config", "p.json", "--candidate-proposal", "c.json"],
])
def test_cli_invalid_combinations(tmp_path, monkeypatch, capsys, args):
    from autoeif import execution_cli
    from autoeif.cli import main
    monkeypatch.setattr(execution_cli, "_provider", lambda path, mode: Provider(_reply()))
    spec = tmp_path / "S.json"
    spec.write_text(json.dumps(ORIGINAL))
    assert main(["execute", "--spec", str(spec), "--out-dir", str(tmp_path / "o"), *args]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "INVALID_INPUT"


def test_execute_without_rewrite_never_enters_the_rewrite_path(tmp_path, monkeypatch, capsys):
    from autoeif.cli import main

    def forbidden(args):
        raise AssertionError("execute without --rewrite must not reach the rewrite path")
    monkeypatch.setattr(rewrite, "run_cli", forbidden)
    spec = tmp_path / "S.json"
    spec.write_text(json.dumps(VARIANCE))
    assert main(["execute", "--spec", str(spec), "--no-formal", "--out-dir", str(tmp_path / "o")]) == 10
    record = json.loads(capsys.readouterr().out)
    assert record["schema"] == "autoeif_execution_v1" and "notice" not in record


# Lean-backed end to end -------------------------------------------------------------

@lean_available
def test_real_full_data_refusal_rewritten_and_certified_with_lean(tmp_path):
    """The real kernel refuses S, and certifies the confirmed S′ in Lean."""
    first = rewrite.rewrite_and_execute(_spec(ORIGINAL), provider=Provider(_reply()), artifact_dir=tmp_path)
    assert first["status"] == rewrite.UNCONFIRMED
    confirmed = json.loads(Path(first["rewritten_spec_file"]).read_text())
    record = rewrite.rewrite_and_execute(_spec(ORIGINAL), provider=Forbidden(), confirmed_spec=confirmed,
                                         artifact_dir=tmp_path)
    assert record["original_execution"]["result"]["verdict"] == "DERIVATION_FAILED"
    assert record["refusal"]["reason_code"] == "FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED"
    assert record["status"] == rewrite.CONFIRMED_CERTIFIED, record["rewritten_execution"]["result"].get("formal_verification")
    assert rewrite.exit_code(record) == 12 and record["notice"] == rewrite.NOTICE_CERTIFIED
    assert record["rewritten_execution"]["provenance"]["problem"] == "rewrite"


# Saved proposals round-trip ---------------------------------------------------

ATE = {"estimand": {"kind": "ate", "outcome": "Y", "treatment": "X", "covariate": "Z", "levels": [1, 0],
                    "treatment_levels": [0, 1]},
       "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}
RATIO = {"estimand": {"kind": "ratio_of_polynomials",
                      "numerator": {"terms": [{"coeff": 1, "moments": [{"Y": 1}, {"Z": 1}]},
                                              {"coeff": "-1/2", "moments": [{"Y": 1}]}]},
                      "denominator": {"terms": [{"coeff": 1, "moments": [{"Z": 2}]}]}},
         "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}}


@pytest.mark.parametrize("proposed", [ATE, RATIO], ids=["ate", "ratio_of_polynomials"])
def test_a_saved_proposal_confirms_unchanged_and_keeps_its_hash(tmp_path, kernel, proposed):
    first = _go(tmp_path, Provider(_reply(proposed)))
    assert first["status"] == rewrite.UNCONFIRMED
    saved = Path(first["rewritten_spec_file"])
    text = saved.read_text()
    # The file is the typed request, not a display rendering of Python objects.
    assert "Fraction(" not in text
    confirmed = json.loads(text)
    assert _sha(confirmed) == _sha(proposed) == first["problems"]["rewritten"]["sha256"]
    assert saved.name == f"{_sha(proposed)}.json"
    kernel["specs"].clear()
    record = _go(tmp_path, Forbidden(), confirmed_spec=confirmed)
    assert record["status"] != rewrite.MISMATCH and record["status"] in (rewrite.NOT_CERTIFIED, rewrite.CONFIRMED_CERTIFIED)
    assert record["problems"]["rewritten"]["sha256"] == _sha(proposed)
    assert record["recorded_proposal"]["rewritten_sha256"] == _sha(proposed)
    assert kernel["specs"] == [_sha(ORIGINAL), _sha(proposed)]


def test_the_cli_confirms_a_saved_ate_proposal_without_editing_it(tmp_path, kernel, capsys):
    import types

    spec_file = tmp_path / "s.json"
    spec_file.write_text(json.dumps(ORIGINAL))
    out = tmp_path / "out"
    first = _go(out, Provider(_reply(ATE)))
    args = types.SimpleNamespace(rewrite=True, mode="deterministic-first", candidate_proposal=None,
                                 proof_proposal=None, confirmed_spec=first["rewritten_spec_file"],
                                 provider_config=None, spec=str(spec_file), out_dir=str(out), output=None,
                                 no_formal=True)
    assert rewrite.run_cli(args) in (12, 22)
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] in (rewrite.NOT_CERTIFIED, rewrite.CONFIRMED_CERTIFIED)
    assert printed["problems"]["rewritten"]["sha256"] == _sha(ATE)


def test_a_proposal_that_cannot_round_trip_is_not_recorded(tmp_path):
    view = rewrite.problem_view(_spec(ATE))
    with pytest.raises(ValueError, match="round-trip"):
        rewrite.record_proposal(tmp_path, original_sha256="0" * 64, rewritten=view, prompt_sha256="1" * 64,
                                receipt={}, accepted=_other())
    assert not (tmp_path / rewrite.PROPOSALS_DIR).exists()


def test_a_rejected_rewrite_request_is_named_in_the_record_report_and_stderr(tmp_path, kernel, capsys):
    rejected = ProviderReply(
        "r", "TRANSPORT_FAILED", "", requested_model="m", blocker="api_http_400",
        failure_diagnostics={"http_status": 400, "classification": "UNCLASSIFIED",
                             "error_message": "something is wrong with the request"})

    class Rejecting:
        def request(self, prompt, **kwargs):
            return rejected
    record = _go(tmp_path, Rejecting())
    assert record["status"] == rewrite.INFRASTRUCTURE_FAILURE
    assert record["failure_category"] == "INFRA_SERVER_REJECT" and record["failure_detail_code"] == "API_HTTP_400"
    assert ("proposal request rejected by the provider (HTTP 400): something is wrong with the request"
            in rewrite.markdown(record))
    from autoeif.execution_cli import _note_rejections
    _note_rejections({**record, "stage": "rewrite"})
    assert ("[rewrite: proposal request rejected by the provider (HTTP 400): something is wrong with the "
            "request (INFRA_SERVER_REJECT/API_HTTP_400)]") in capsys.readouterr().err
