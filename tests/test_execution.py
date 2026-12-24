"""Public runtime invariants; transport doubles are not provider evaluations."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from autoeif.execution import candidate_task, execute, translate_and_execute
from autoeif.formal.proof_proposals import ProofTask, ProposalError
from autoeif.formal.route_planner import plan_routes
from autoeif.formal.routes import select_route
from autoeif.ir import Const
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}


def _spec():
    return ProblemSpec.from_dict(MEAN)


def test_deterministic_mode_never_accesses_provider_and_preserves_derivative(tmp_path, monkeypatch):
    import autoeif.runtime_providers as transport
    def forbidden(*args, **kwargs):
        raise AssertionError("deterministic mode contacted a provider")
    monkeypatch.setattr(transport.RuntimeProvider, "request", forbidden)
    result = execute(_spec(), artifact_dir=tmp_path, skip_formal=True)
    assert result.provider_calls == 0
    assert result.selected.derivative_sha
    assert result.attempts[0]["stage"] == "deterministic"
    with pytest.raises(ValueError, match="does not accept"):
        execute(_spec(), provider=object(), artifact_dir=tmp_path, skip_formal=True)


def test_candidate_submission_checks_same_task_and_retained_derivative(tmp_path):
    base = run(_spec(), artifact_dir=tmp_path / "base", skip_formal=True)
    task = candidate_task(base)
    proposal = {"task_sha256": task["task_sha256"], "candidate_ir": task["candidate_ir"]}
    result = execute(_spec(), artifact_dir=tmp_path / "same", skip_formal=True,
                     candidate_proposal=proposal)
    checked = result.attempts[1]["result"]
    assert checked["compiled_derivative"]["sha256"] == base.derivative_sha
    assert checked["candidate"]["sha256"] == base.candidate_sha
    wrong = dict(proposal, task_sha256="0" * 64)
    refusal = execute(_spec(), artifact_dir=tmp_path / "stale", skip_formal=True,
                      candidate_proposal=wrong)
    assert refusal.attempts[1]["status"] == "REJECTED_PROPOSAL"


def test_wrong_user_candidate_is_not_promoted_and_does_not_replace_baseline(tmp_path):
    from fractions import Fraction

    from autoeif.ir import raw_to_json
    base = run(_spec(), skip_formal=True)
    task = candidate_task(base)
    proposal = {"task_sha256": task["task_sha256"],
                "candidate_ir": json.loads(raw_to_json(Const(Fraction(7))))}
    answer = execute(_spec(), artifact_dir=tmp_path, skip_formal=True, candidate_proposal=proposal)
    assert answer.selected.candidate_sha == base.candidate_sha
    assert answer.attempts[1]["result"]["verdict"] == "NUMERICAL_VERIFICATION_FAILED"
    assert answer.attempts[1]["result"]["compiled_derivative"]["sha256"] == base.derivative_sha
    assert answer.to_dict()["status"] == "USER_PROPOSAL_NOT_CERTIFIED"
    assert answer.to_dict()["requested_proposal_accepted"] is False
    from autoeif.execution_cli import _execution_exit
    assert _execution_exit(answer.to_dict()) == 21


@pytest.mark.parametrize("refold", [True, False])
def test_report_replay_transports_actual_checked_candidate(refold, tmp_path):
    from fractions import Fraction

    from autoeif.ir import candidate_hash, raw_from_json, raw_to_json, serialize

    # Raw execution requires the public expression grammar and declared
    # counting semantics; the named mean adapter intentionally refuses it.
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {"version": 2, "definitions": {},
                     "body": {"op": "expectation", "body": {"op": "coord", "name": "Y"},
                              "over": ["Y"], "law": "P"}}},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "iid"}, {"kind": "discrete", "of": "Y"}]}})
    baseline = run(spec, skip_formal=True, refold=refold)
    assert baseline.candidate_node is not None, baseline.to_dict()
    candidate = baseline.to_dict()["candidate"]
    node = raw_from_json(candidate["replay_json"])
    assert serialize(node) == candidate["canonical_ir"]
    assert candidate_hash(node) == candidate["sha256"]
    assert ("raw_replay" in candidate) is bool(baseline.raw_candidate_replay)
    assert candidate.get("representation") == ("raw" if baseline.raw_candidate_replay else None)

    task = candidate_task(baseline)
    wrong_node = Const(Fraction(7))
    answer = execute(spec, artifact_dir=tmp_path, skip_formal=True, refold=refold,
                     candidate_proposal={"task_sha256": task["task_sha256"],
                                         "candidate_ir": json.loads(raw_to_json(wrong_node))})
    rejected = answer.attempts[1]["result"]
    # A rejected answer keeps its identity and failure evidence, but is not
    # re-exported as an executable candidate alongside the accepted baseline.
    assert "replay_json" not in rejected["candidate"]
    assert rejected["candidate"]["sympy"] is None
    assert rejected["candidate_withheld"]["status"] == "WITHHELD"
    assert candidate_hash(wrong_node) == rejected["candidate"]["sha256"]
    assert rejected["candidate"]["sha256"] != candidate["sha256"]
    assert rejected["compiled_derivative"]["sha256"] == baseline.derivative_sha
    assert answer.selected.candidate_sha == baseline.candidate_sha


def test_planner_reuses_existing_route_order_and_exposes_refusals():
    base = run(_spec(), skip_formal=True)
    plan = plan_routes(_spec(), base.candidate_node)
    assert plan.selected.name == select_route(_spec(), base.candidate_node).name
    assert plan.attempts[-1].applicable
    assert not plan.to_dict()["certification_established"]
    assert plan_routes(_spec(), base.candidate_node, max_routes=1).selected is None


@pytest.mark.parametrize("estimand", [
    {"kind": "mar_mean", "outcome": "Y", "indicator": "R", "covariate": "Z"},
    {"kind": "ate", "outcome": "Y", "treatment": "R", "covariate": "Z", "levels": [1, 0]},
])
def test_named_nuisance_report_preserves_verdict_when_replay_is_unsupported(estimand, tmp_path):
    spec = ProblemSpec.from_dict({"estimand": estimand,
                                 "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]}})
    result = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS"
    before = (result.verdict, result.candidate_sha, result.derivative_sha)
    report = result.to_dict()
    assert before == (report["verdict"], report["candidate"]["sha256"],
                      report["compiled_derivative"]["sha256"])
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert "replay_json" not in report["candidate"]
    assert report["candidate"]["replay_status"] == "UNSUPPORTED_CAPABILITY"
    assert "raw replay vocabulary" in report["candidate"]["replay_reason"]


def test_deterministic_first_keeps_baseline_when_candidate_task_has_no_raw_replay(tmp_path):
    # A baseline whose candidate/derivative has no closed raw replay encoding
    # must not abort deterministic-first execution: the deterministic result
    # stays the answer and the candidate task is recorded as UNSUPPORTED.
    # Named nuisances AutoEIF registers are encodable (schema v2); the Cox
    # risk-set family S0(t) is a parameterised nuisance with no registration
    # offered.
    from autoeif.runtime_providers import ProviderNotRun
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "cox_score_root", "time": "T", "event": "D", "covariate": "X",
                     "parameter": "w"},
        "model": {"kind": "nonparametric", "observation": ["T", "D", "X"]}})
    base = run(spec, artifact_dir=tmp_path / "base", skip_formal=True, skip_continuous=True)
    with pytest.raises(ValueError, match="has no registration for this problem"):
        candidate_task(base)

    class Provider:
        requests = 0

        def request(self, prompt, **kwargs):
            Provider.requests += 1
            raise ProviderNotRun("transport double: no model call")

    # The unsupported-replay fallback is reached only when the baseline is NOT certified.
    # With Lean available the Cox score root has a formal route and the default joined
    # certificate is accepted, which ends the run before any candidate task is asked for
    # (correct behaviour). Point the run at an absent Lean tree so the test exercises the
    # fallback deterministically in every environment. Lean is required for a normal run,
    # so the requirement is waived for this internal check (as ``default_artifact`` does).
    from autoeif.formal.config import LeanConfig
    from autoeif.formal.requirement import lean_requirement_waived
    absent = LeanConfig(lean_bin=tmp_path / "absent", prebuilt_root=tmp_path / "absent",
                        statlean_src=tmp_path / "absent")
    with lean_requirement_waived():
        answer = execute(spec, mode="deterministic-first", provider=Provider(),
                         artifact_dir=tmp_path / "run", skip_continuous=True, lean_config=absent)
    assert answer.selected.candidate_sha == base.candidate_sha
    assert answer.selected.derivative_sha == base.derivative_sha
    candidate = [a for a in answer.attempts if a.get("stage") == "candidate"]
    assert len(candidate) == 1
    assert candidate[0]["status"] == "UNSUPPORTED"
    assert "has no registration for this problem" in candidate[0]["reason"]
    assert candidate[0]["failure_category"] == "NOT_ELIGIBLE"
    assert candidate[0]["failure_detail_code"] == "NO_CLOSED_RAW_REPLAY_ENCODING"
    assert answer.provider_calls == 0
    assert answer.to_dict()["provider_calls"] == 0


def test_fixed_proof_slot_retains_every_checker_input_and_refuses_stale_task():
    base = run(_spec(), skip_formal=True)
    route = select_route(_spec(), base.candidate_node)
    artifact = route.generate(_spec(), base.candidate_node)
    task = ProofTask.from_artifact(artifact, derivative_sha256=base.derivative_sha,
                                  source_spec_sha256="1" * 64)
    changed = task.apply(artifact, {"task_sha256": task.task_sha256, "proof_body": "  simp_all"})
    assert replace(changed, source=artifact.source) == artifact
    with pytest.raises(ProposalError, match="contract changed"):
        task.apply(replace(artifact, expected_type="True"),
                   {"task_sha256": task.task_sha256, "proof_body": "  trivial"})
    with pytest.raises(ProposalError, match="exact task"):
        task.apply(artifact, {"task_sha256": "0" * 64, "proof_body": "  trivial"})


def test_natural_language_deterministic_refusal_never_calls_provider():
    result = translate_and_execute("mean of an unspecified observation")
    assert result["status"] == "UNSUPPORTED_CAPABILITY"
    assert result["provider_calls"] == 0


def test_actual_translation_json_is_consumed_and_ambiguity_visible():
    from autoeif.runtime_providers import ProviderReply
    class Provider:
        def request(self, prompt, **kwargs):
            assert "THE USER'S DESCRIPTION" in prompt
            return ProviderReply("test-double", "PROPOSAL_RETURNED", json.dumps({
                "status": "needs_clarification", "questions": ["Which variable is observed?"], "notes": []}),
                requested_model="unit-test-double")
    result = translate_and_execute("What is its mean?", provider=Provider(), mode="deterministic-first")
    assert result["status"] == "NEEDS_CLARIFICATION"
    assert result["translation"]["questions"] == ["Which variable is observed?"]


def test_public_cli_modes_and_json_replay(tmp_path, capsys):
    from autoeif.cli import main
    request = tmp_path / "request.json"
    report = tmp_path / "report.json"
    request.write_text(json.dumps({"version": 1, "family": "scalar", "problem": MEAN}))
    assert main(["solve", "--request", str(request), "--no-formal", "--out-dir", str(tmp_path / "solve"),
                 "--output", str(report)]) == 10
    assert json.loads(capsys.readouterr().out)["family"] == "scalar"
    assert main(["replay-solve", "--request", str(report), "--no-formal", "--out-dir", str(tmp_path / "replay")]) == 10
    capsys.readouterr()
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    assert main(["execute", "--spec", str(spec), "--no-formal", "--out-dir", str(tmp_path / "runtime")]) == 10
    assert json.loads(capsys.readouterr().out)["provider_calls"] == 0
    assert main(["execute-request", "--request", str(request), "--no-formal",
                 "--out-dir", str(tmp_path / "envelope-runtime")]) == 10
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["request"] == {"version": 1, "family": "scalar", "problem": MEAN}
    assert envelope["result"]["provider_calls"] == 0


def test_public_provider_setup_refusal_is_structured_and_not_a_certificate(tmp_path, capsys):
    from autoeif.cli import main
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    config = tmp_path / "provider.json"
    config.write_text(json.dumps({"config": {"provider": "unauthorized_api", "requested_model": "test"},
                                  "paths": {"scratch_root": str(tmp_path)}, "ledger": str(tmp_path / "calls.jsonl")}))
    code = main(["execute", "--spec", str(spec), "--mode", "deterministic-first",
                 "--provider-config", str(config), "--out-dir", str(tmp_path / "out")])
    assert code == 14
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "NOT_RUN" and report["provider_calls"] == 0
    assert not (tmp_path / "calls.jsonl").exists()


@pytest.mark.formal_resource
def test_real_lean_fixed_statement_proof_body_positive_and_wrong_body(tmp_path):
    import os

    from autoeif.formal.config import DEFAULT_CONFIG
    from autoeif.formal.runner import STANDARD_AXIOMS
    if os.environ.get("AUTOEIF_REQUIRE_LEAN") != "1":
        pytest.skip("needs the pinned Lean environment; set AUTOEIF_REQUIRE_LEAN=1 to run")
    assert DEFAULT_CONFIG.available()
    baseline = run(_spec(), artifact_dir=tmp_path / "baseline", prepare_proof_task=True)
    assert baseline.verdict == "FORMALLY_VERIFIED", baseline.to_dict()
    task = baseline.proof_task
    assert task is not None
    # Reuse the fixed theorem's deterministic proof TERM through a tactic;
    # the independent expected type and candidate/retained bindings stay fixed.
    original = task.source[task.body_start:task.body_end].strip()
    body = original[2:].lstrip() if original.startswith("by\n") else "  exact " + original
    good = run(_spec(), artifact_dir=tmp_path / "proposal", prepare_proof_task=True,
               proof_proposal={"task_sha256": task.task_sha256, "proof_body": body})
    assert good.verdict == "FORMALLY_VERIFIED", good.to_dict()
    assert good.derivative_sha == baseline.derivative_sha
    assert good.formal.type_checked and good.formal.candidate_bound and good.formal.derivative_bound
    assert good.formal.contained and set(good.formal.axioms) <= STANDARD_AXIOMS
    bad = run(_spec(), artifact_dir=tmp_path / "mutant", prepare_proof_task=True,
              proof_proposal={"task_sha256": task.task_sha256, "proof_body": "  exact True.intro"})
    assert bad.formal.status == "PROOF_FAILED", bad.to_dict()
    assert bad.formal.returncode != 0 and not bad.formal_not_completed_reason
    assert bad.derivative_sha == baseline.derivative_sha
    assert bad.verdict != "FORMALLY_VERIFIED"


# Measurement labels, transport checksum and containment. Every
# provider below is a transport double; no model, Lean or network call is made.

def test_strict_raw_decoder_unchanged_and_adapter_decoder_recomputes_checksum():
    from fractions import Fraction

    from autoeif.ir import candidate_hash, raw_from_json, raw_from_json_recomputing, raw_to_json
    node = Const(Fraction(7))
    for version in (1, 2):
        record = json.loads(raw_to_json(node, version=version))
        absent = {key: value for key, value in record.items() if key != "sha256"}
        wrong = dict(record, sha256="0" * 64)
        assert raw_from_json(json.dumps(record)) == node
        with pytest.raises(ValueError):
            raw_from_json(json.dumps(absent))
        with pytest.raises(ValueError):
            raw_from_json(json.dumps(wrong))
        for payload, status in ((record, "MATCHED"), (absent, "ABSENT"), (wrong, "MISMATCHED")):
            decoded, transport = raw_from_json_recomputing(json.dumps(payload))
            assert decoded == node and transport["status"] == status
            assert transport["recomputed"] == candidate_hash(node)
        # Only the checksum is relaxed: envelope fields and version stay strict.
        with pytest.raises(ValueError, match="unsupported raw replay version"):
            raw_from_json_recomputing(json.dumps({key: value for key, value in absent.items() if key != "version"}))
        with pytest.raises(ValueError, match="fields"):
            raw_from_json_recomputing(json.dumps(dict(absent, extra=1)))


@pytest.mark.parametrize("change", ["absent", "wrong"])
def test_candidate_without_or_with_wrong_sha256_is_recomputed_and_fully_verified(tmp_path, change):
    from fractions import Fraction

    from autoeif.ir import raw_to_json
    base = run(_spec(), artifact_dir=tmp_path / "base", skip_formal=True)
    task = candidate_task(base)
    for label, candidate_ir, verdict, verification in (
            ("same", task["candidate_ir"], "NUMERICALLY_VERIFIED_ONLY", "UNVERIFIED_AGREEMENT"),
            ("seven", json.loads(raw_to_json(Const(Fraction(7)))), "NUMERICAL_VERIFICATION_FAILED", "MODEL_INCORRECT")):
        candidate = {key: value for key, value in candidate_ir.items() if key != "sha256"}
        if change == "wrong":
            candidate["sha256"] = "f" * 64
        answer = execute(_spec(), artifact_dir=tmp_path / label, skip_formal=True,
                         candidate_proposal={"task_sha256": task["task_sha256"], "candidate_ir": candidate})
        checked = answer.attempts[1]
        assert checked["stage"] == "user_candidate" and checked["result"]["verdict"] == verdict
        assert checked["result"]["compiled_derivative"]["sha256"] == base.derivative_sha
        assert checked["candidate_transport_hash"]["status"] == ("ABSENT" if change == "absent" else "MISMATCHED")
        assert checked["candidate_transport_hash"]["recomputed"] == checked["result"]["candidate"]["sha256"]
        assert checked["failure_category"] == verification
        if verdict == "NUMERICAL_VERIFICATION_FAILED":
            assert checked["failure_detail_code"] == verdict
        assert answer.selected.candidate_sha == base.candidate_sha
    # The frozen task binding is still mandatory.
    stale = execute(_spec(), artifact_dir=tmp_path / "stale", skip_formal=True,
                    candidate_proposal={"task_sha256": "0" * 64, "candidate_ir": task["candidate_ir"]})
    assert stale.attempts[1]["status"] == "REJECTED_PROPOSAL"
    assert stale.attempts[1]["failure_category"] == "MODEL_BINDING_ERROR"
    assert stale.attempts[1]["failure_detail_code"] == "TASK_SHA256_MISMATCH"


def _scalar_fallback(tmp_path, monkeypatch, respond, *, check_error=None):
    """Reach the scalar provider fallback without Lean.

    Every pipeline run is forced to skip the formal layer, so the baseline is
    NUMERICALLY_VERIFIED_ONLY, no proof task exists and exactly one
    candidate_ir task is offered to the double.
    """
    from autoeif import execution
    real_run = execution.run

    def forced(spec, **kwargs):
        if check_error is not None and "candidate_override" in kwargs:
            raise check_error
        return real_run(spec, **{**kwargs, "skip_formal": True})

    monkeypatch.setattr(execution, "run", forced)

    class Provider:
        def __init__(self):
            self.calls = 0

        def request(self, prompt, **kwargs):
            self.calls += 1
            return respond(json.loads(prompt.split("\n", 1)[1]))

    provider = Provider()
    answer = execute(_spec(), mode="deterministic-first", provider=provider, artifact_dir=tmp_path,
                     deterministic_proof_attempts=0)
    return answer, provider


def _returned(text):
    from autoeif.runtime_providers import ProviderReply
    return ProviderReply("test-double", "PROPOSAL_RETURNED", text, requested_model="unit-test-double")


def _failed(blocker, diagnostics=None):
    from autoeif.runtime_providers import ProviderReply
    return ProviderReply("test-double", "TRANSPORT_FAILED", "", requested_model="unit-test-double",
                         blocker=blocker, failure_diagnostics=diagnostics)


def _candidate_reply(task, **changes):
    candidate = dict(task["candidate_ir"])
    for key, value in changes.items():
        if value is None:
            candidate.pop(key, None)
        else:
            candidate[key] = value
    return {"task_sha256": task["task_sha256"], "candidate_ir": candidate}


def _raise(exc):
    raise exc


_SCALAR_PATHS = {
    "UNVERIFIED_AGREEMENT": lambda task: _returned(json.dumps(_candidate_reply(task))),
    "MODEL_INCORRECT": lambda task: _returned(json.dumps({
        "task_sha256": task["task_sha256"], "candidate_ir": {"version": 1, "node": {"op": "const", "value": "7"}}})),
    "MODEL_BINDING_ERROR": lambda task: _returned(json.dumps(dict(_candidate_reply(task), task_sha256="0" * 64))),
    "MODEL_MALFORMED": lambda task: _returned("The efficient influence function is Y minus its mean."),
    "ADAPTER_NONSEMANTIC_REJECT": lambda task: _returned("```json\n" + json.dumps(_candidate_reply(task)) + "\n```"),
    "INFRA_SERVER_REJECT": lambda task: _failed("local_http_400", {"classification": "CONTEXT_LENGTH_EXCEEDED"}),
    "INFRA_OUTPUT_LIMIT": lambda task: _failed("local_reply_incomplete_or_tool_call", {"finish_reason": "length"}),
    "INFRA_TRANSPORT": lambda task: _failed("local_wall_time_limit"),
}


@pytest.mark.parametrize("category", sorted(_SCALAR_PATHS))
def test_scalar_provider_paths_carry_their_failure_category(tmp_path, monkeypatch, category):
    from autoeif.failure_taxonomy import FAILURE_CATEGORIES, FAILURE_STAGES
    answer, provider = _scalar_fallback(tmp_path, monkeypatch, _SCALAR_PATHS[category])
    assert provider.calls == answer.provider_calls == 1
    receipt = next(row for row in answer.attempts if "provider" in row)
    outcome = answer.attempts[-1]
    assert outcome["failure_category"] == receipt["failure_category"] == category
    assert answer.attempts[0]["stage"] == "deterministic"
    assert answer.attempts[0]["failure_category"] == "UNVERIFIED_AGREEMENT"
    for row in answer.attempts:
        assert row["failure_category"] in FAILURE_CATEGORIES and row["failure_stage"] in FAILURE_STAGES
        assert row["failure_detail_code"]
    assert answer.selected.candidate_sha == answer.attempts[0]["result"]["candidate"]["sha256"]
    if category == "MODEL_BINDING_ERROR":
        assert outcome["status"] == "MALFORMED_OR_REJECTED_PROPOSAL"


def test_scalar_unversioned_candidate_is_nonsemantic_reject_not_accepted(tmp_path, monkeypatch):
    answer, _ = _scalar_fallback(tmp_path, monkeypatch, lambda task: _returned(json.dumps(
        _candidate_reply(task, version=None))))
    outcome = answer.attempts[-1]
    assert outcome["status"] == "MALFORMED_OR_REJECTED_PROPOSAL"
    assert outcome["failure_category"] == "ADAPTER_NONSEMANTIC_REJECT"
    assert outcome["failure_detail_code"] == "RAW_REPLAY_VERSION_TAG"
    assert "result" not in outcome


@pytest.mark.parametrize("error,category,detail", [
    ("cap", "NOT_DISPATCHED_CAP", "GLOBAL_MODEL_ATTEMPT_CAP_REACHED"),
    ("tokens", "NOT_DISPATCHED_CAP", "NOT_DISPATCHED_TOKEN_OVERFLOW"),
    ("preflight", "INFRA_TRANSPORT", "MATCHING_NO_TOOLS_ATTESTATION_REQUIRED"),
])
def test_scalar_undispatched_requests_are_labelled(tmp_path, monkeypatch, error, category, detail):
    from autoeif import runtime_providers as providers
    exc = {"cap": providers.ProviderLimit("global model-attempt cap reached"),
           "tokens": providers.ProviderTokenOverflow({"prompt_tokens": 9, "token_window": 8}),
           "preflight": providers.ProviderNotRun("matching_no_tools_attestation_required")}[error]
    answer, _ = _scalar_fallback(tmp_path, monkeypatch, lambda task: _raise(exc))
    assert answer.provider_calls == 0
    row = answer.attempts[-1]
    assert row["status"] == "NOT_RUN" and row["baseline_retained"] is True
    assert (row["failure_category"], row["failure_detail_code"]) == (category, detail)


def test_scalar_ineligible_fallback_row_is_labelled(tmp_path):
    class Refusing:
        def request(self, *args, **kwargs):
            raise AssertionError("an ineligible item reached the provider")

    skipped = execute(_spec(), mode="deterministic-first", provider=Refusing(), artifact_dir=tmp_path / "skip",
                      skip_formal=True)
    assert skipped.attempts[-1]["stage"] == "fallback"
    assert skipped.attempts[-1]["failure_category"] == "NOT_ELIGIBLE"
    assert skipped.attempts[-1]["failure_detail_code"] == "FORMAL_CHECKING_DISABLED"


@pytest.mark.parametrize("error", [RecursionError("synthetic checker recursion"), OverflowError("synthetic overflow"),
                                   ZeroDivisionError("synthetic division")])
def test_checker_exception_on_provider_proposal_is_contained(tmp_path, monkeypatch, error):
    answer, provider = _scalar_fallback(tmp_path, monkeypatch, _SCALAR_PATHS["UNVERIFIED_AGREEMENT"],
                                        check_error=error)
    assert provider.calls == 1
    outcome = answer.attempts[-1]
    assert outcome["status"] == "PROPOSAL_CHECK_INCOMPLETE" and outcome["baseline_retained"] is True
    assert outcome["exception_type"] == type(error).__name__
    assert outcome["failure_category"] == "VERIFIER_INCOMPLETE"
    assert outcome["failure_detail_code"] == "CHECK_EXCEPTION_" + type(error).__name__.upper()
    assert answer.selected.candidate_sha == answer.attempts[0]["result"]["candidate"]["sha256"]
    assert answer.to_dict()["result"]["verdict"] == "NUMERICALLY_VERIFIED_ONLY"


def test_checker_keyboard_interrupt_is_never_contained(tmp_path, monkeypatch):
    with pytest.raises(KeyboardInterrupt):
        _scalar_fallback(tmp_path, monkeypatch, _SCALAR_PATHS["UNVERIFIED_AGREEMENT"], check_error=KeyboardInterrupt())


def test_certified_category_mirrors_the_unchanged_certification_contract():
    from autoeif.failure_taxonomy import classify_native_formal, classify_pipeline_result
    certified = classify_pipeline_result({"verdict": "FORMALLY_VERIFIED",
                                          "proof_scope": {"certification_basis": "COMPILED_DERIVATIVE"}})
    assert certified["failure_category"] == "CERTIFIED"
    for scope in (None, {"certification_basis": "NONE"}, {}):
        assert classify_pipeline_result({"verdict": "FORMALLY_VERIFIED", "proof_scope": scope})[
            "failure_category"] == "UNVERIFIED_AGREEMENT"
    assert classify_native_formal({"accepted": True, "status": "CONDITIONAL_CERTIFICATE"})["failure_category"] == "CERTIFIED"
    assert classify_native_formal({"accepted": False, "status": "UNAVAILABLE",
                                   "runner": {"status": "UNAVAILABLE"}})["failure_category"] == "VERIFIER_INCOMPLETE"


def _nl(reply_or_error, **options):
    class Provider:
        def request(self, prompt, **kwargs):
            if isinstance(reply_or_error, BaseException):
                raise reply_or_error
            return reply_or_error
    return translate_and_execute("Estimate the mean of Y.", provider=Provider(), mode="deterministic-first", **options)


def test_natural_language_results_carry_failure_categories(monkeypatch):
    from autoeif import execution
    from autoeif import runtime_providers as providers
    assert translate_and_execute("mean of Y")["failure_category"] == "NOT_ELIGIBLE"
    overflow = _nl(providers.ProviderTokenOverflow({"prompt_tokens": 9, "token_window": 8}))
    assert overflow["status"] == "INFRASTRUCTURE_FAILURE" and overflow["failure_category"] == "NOT_DISPATCHED_CAP"
    rejected = _nl(_failed("local_http_400", {"classification": "CONTEXT_LENGTH_EXCEEDED"}))
    assert rejected["status"] == "INFRASTRUCTURE_FAILURE" and rejected["failure_category"] == "INFRA_SERVER_REJECT"
    retry_limit = providers.ProviderLimit("global model-attempt cap reached", last_reply=_failed(
        "local_reply_incomplete_or_tool_call", {"finish_reason": "length"}))
    retained = _nl(retry_limit)
    assert retained["failure_category"] == "INFRA_OUTPUT_LIMIT"
    assert retained["provider"]["status"] == "TRANSPORT_FAILED"
    question = {"status": "needs_clarification", "questions": ["Which variable?"], "notes": []}
    asked = _nl(_returned(json.dumps(question)))
    assert asked["status"] == "NEEDS_CLARIFICATION" and asked["failure_category"] == "UNVERIFIED_AGREEMENT"
    prose = _nl(_returned("Here is my answer: " + json.dumps(question)))
    assert prose["status"] == "MALFORMED_TRANSLATION" and prose["failure_category"] == "ADAPTER_NONSEMANTIC_REJECT"
    garbage = _nl(_returned("no structured answer"))
    assert garbage["status"] == "MALFORMED_TRANSLATION" and garbage["failure_category"] == "MODEL_MALFORMED"
    translated = _returned(json.dumps({"status": "ok", "spec": MEAN}))
    unconfirmed = _nl(translated)
    assert unconfirmed["status"] == "UNVERIFIED_TRANSLATION" and unconfirmed["failure_category"] == "UNVERIFIED_AGREEMENT"
    other = {"estimand": {"kind": "moment", "of": "Y", "power": 2}, "model": MEAN["model"]}
    mismatch = _nl(translated, confirmed_spec=other)
    assert mismatch["status"] == "TRANSLATION_MISMATCH" and mismatch["failure_category"] == "MODEL_INCORRECT"

    class Executed:
        def to_dict(self):
            return {"result": {"verdict": "NUMERICALLY_VERIFIED_ONLY", "formal_verification": None}}
    monkeypatch.setattr(execution, "execute", lambda *args, **kwargs: Executed())
    confirmed = _nl(translated, confirmed_spec=MEAN)
    assert confirmed["status"] == "TYPED_TASK_CONFIRMED" and confirmed["failure_category"] == "UNVERIFIED_AGREEMENT"
