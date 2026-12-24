"""Controlled transport/checker evidence; no live model or Lean execution."""
import copy
import json
from itertools import product
from pathlib import Path

import pytest

from autoeif import request_execution as runtime
from autoeif.formal.runner import LeanResult
from autoeif.runtime_providers import ProviderLimit, ProviderNotRun, ProviderReply
from autoeif.target import Node, TargetProgram


def _gaussian():
    program = TargetProgram(1, (), Node("pow", (Node("expectation", (Node("coord", name="Y"),), over=("Y",)),), power=2))
    return {"version": 1, "family": "lowrank_gaussian",
            "program": program.to_dict(),
            "model": {"kind": "lowrank_gaussian", "version": 1, "shape": [1, 1], "rank": 1,
                      "entry_layout": [["Y", [0, 0]]], "known_covariance": [["1"]]},
            "point": {"mean": [["2"]]}}


def _predictable():
    cells = tuple(product((0,), (0, 1), (-1, 2)))
    behavior, nuisance = [], []
    for t in (1, 2):
        for past in product(cells, repeat=t-1):
            probabilities = ["1/2", "1/2"] if not past else (["1/4", "3/4"] if past[-1][-1] == 2 else ["3/4", "1/4"])
            history = [list(row) for row in past]
            behavior.append({"round": t, "history": history, "x": 0, "probabilities": probabilities})
            nuisance.append({"round": t, "history": history,
                             "values": [{"x": 0, "a": a, "value": "0"} for a in (0, 1)]})
    problem = {"estimand": {"kind": "trajectory_policy_value", "stages": [["X", "A", "Y"]], "policy": "eta", "state_measure": "counting"},
               "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"]},
               "sampling_design": {"kind": "adaptive", "observation_unit": "round", "history": ["past_X", "past_A", "past_Y"],
                   "filtration": ["past", "current"], "reveal_order": ["X", "A", "Y"],
                   "policy": {"kind": "adaptive", "predictable": True, "definition": {
                       "kind": "finite_history_v1", "roles": {"context": "X", "action": "A", "outcome": "Y"},
                       "levels": {"context": [0], "action": [0, 1], "outcome": [-1, 2]},
                       "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                       "target_policy": {"id": "eta", "rows": [{"x": 0, "probabilities": ["1/3", "2/3"]}]},
                       "behavior": behavior, "nuisance": nuisance}},
                   "propensity": {"knowledge": "known", "recorded": True}, "positivity": {"declared": True, "lower_bound": "1/4"},
                   "stationarity": "stationary", "horizon": {"kind": "fixed", "value": 2}, "stopping": {"kind": "fixed_horizon"}}}
    return {"version": 1, "family": "predictable_functional", "components": [{"name": "value", "problem": problem}],
            "expression": {"op": "ref", "name": "value"},
            "law": {"coords": ["X", "A", "Y"], "support": [list(row) for row in cells],
                    "probs": ["1/6", "1/3", "1/4", "1/4"]},
            "budget": {"max_leaves": 32, "max_basis": 8, "max_gram_work": 2048}}


def _checker(monkeypatch, *, first="PROOF_FAILED", gate=None):
    calls = []
    def check(source, theorem, path, **kwargs):
        calls.append((source, kwargs))
        status = first if len(calls) == 1 else "VERIFIED"
        return LeanResult(status=status, theorem=theorem, artifact_path=str(path), returncode=0,
                          type_checked=gate != "statement", candidate_bound=gate != "candidate",
                          derivative_bound=gate != "derivative", contained=gate != "containment",
                          axioms=["sorryAx"] if gate == "axioms" else ["propext", "Classical.choice", "Quot.sound"])
    monkeypatch.setattr(runtime.public, "check_artifact", check)
    return calls


class Provider:
    def __init__(self, change=None):
        self.calls = 0
        self.change = change
        self.tasks = []

    def request(self, prompt, **kwargs):
        self.calls += 1
        task = json.loads(prompt.split("\n", 1)[1])
        self.tasks.append(task)
        proposal = {"task_sha256": task["task_sha256"], "proof_body": "exact existing_proof"}
        if self.change == "not_run":
            raise ProviderNotRun("synthetic subscription unavailable")
        if self.change == "retry_limit":
            raise ProviderLimit("global model-attempt cap reached", last_reply=ProviderReply(
                "synthetic", "TRANSPORT_FAILED", blocker="local_reply_incomplete_or_tool_call",
                failure_diagnostics={"finish_reason": "length"}, partial_text="{"))
        if self.change == "wrong_task":
            proposal["task_sha256"] = "0" * 64
        if self.change == "assumption":
            proposal["assumptions"] = "changed"
        return ProviderReply("synthetic", "PROPOSAL_RETURNED", json.dumps(proposal))


@pytest.mark.parametrize("factory", [_gaussian, _predictable])
def test_deterministic_only_native_has_zero_calls_and_frozen_independent_task(tmp_path, monkeypatch, factory):
    calls = _checker(monkeypatch)
    request = factory()
    answer = runtime.execute_request(request, tmp_path)
    assert len(calls) == 1 and answer["provider_calls"] == 0
    assert answer["request"] == request and answer["request_sha256"] == runtime._hash(request)
    assert answer["frozen_task"]["derivative_sha256"] and answer["frozen_task"]["source_spec_sha256"] == runtime._hash(request)
    assert len(answer["frozen_task"]["artifact_metadata"]["candidate_binding"]) >= 2
    assert json.loads(json.dumps(answer["frozen_task"])) == answer["frozen_task"]
    assert Path(answer["artifact_dir"], "frozen-task.json").is_file()
    assert answer["status"] == "NUMERICALLY_VERIFIED_ONLY" and not answer["result"]["formal"]["accepted"]


@pytest.mark.parametrize("factory", [_gaussian, _predictable])
def test_controlled_same_task_positive_uses_ordinary_bound_runner_and_separate_receipt(tmp_path, monkeypatch, factory):
    calls = _checker(monkeypatch)
    provider = Provider()
    answer = runtime.execute_request(factory(), tmp_path, mode="deterministic-first", provider=provider)
    assert provider.calls == answer["provider_calls"] == 1 and len(calls) == 2
    assert answer["status"] == answer["selection"]["status"] == "CONDITIONAL_CERTIFICATE"
    assert answer["result"]["status"] == "NUMERICALLY_VERIFIED_ONLY" and not answer["result"]["formal"]["accepted"]
    assert answer["selection"]["formal"]["accepted"]
    assert not answer["selection"]["formal"]["compiled_dependencies_authenticated"]
    assert answer["selection"]["formal"]["scope"]["tangent_connection"] == "DECLARED"
    assert "exact existing_proof" in calls[1][0]
    for key in ("expected_type", "candidate_binding", "prelude_pins", "statement_names", "required_modules"):
        assert calls[0][1][key] == calls[1][1][key]
    assert provider.tasks[0] == answer["frozen_task"]


@pytest.mark.parametrize("change", ["wrong_task", "assumption", "not_run", "retry_limit"])
def test_invalid_or_unavailable_provider_preserves_numerical_baseline_and_bound(tmp_path, monkeypatch, change):
    calls = _checker(monkeypatch)
    provider = Provider(change)
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider)
    assert len(calls) == 1
    if change == "not_run":
        assert provider.calls == 1 and answer["provider_calls"] == 0
        assert answer["attempts"][-1]["status"] == "NOT_RUN"
    else:
        assert provider.calls == answer["provider_calls"] <= 2
    if change == "retry_limit":
        assert answer["attempts"][-1]["failure_category"] == "INFRA_OUTPUT_LIMIT"
        assert answer["attempts"][-1]["provider"]["partial_text"] == "{"
    assert answer["status"] == answer["result"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert answer["selection"]["basis"] == "deterministic" and not answer["selection"]["formal"]["accepted"]


def test_accepted_baseline_prevents_speculative_calls_and_bad_user_proof_cannot_replace_it(tmp_path, monkeypatch):
    _checker(monkeypatch, first="VERIFIED")
    provider = Provider("wrong_task")
    baseline = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider)
    assert provider.calls == baseline["provider_calls"] == 0 and baseline["status"] == "CONDITIONAL_CERTIFICATE"
    frozen = copy.deepcopy(baseline["result"])
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider,
                                     proof_proposal={"task_sha256": "0"*64, "proof_body": "sorry"})
    assert provider.calls == 0 and not answer["requested_proposal_accepted"]
    assert answer["status"] == "USER_PROPOSAL_REJECTED"
    assert answer["selection"]["status"] == "CONDITIONAL_CERTIFICATE" and answer["result"]["formal"]["accepted"]
    assert baseline["result"] == frozen


def test_explicit_same_task_user_proof_has_separate_checked_receipt(tmp_path, monkeypatch):
    calls = _checker(monkeypatch)
    prepared = runtime.execute_request(_gaussian(), tmp_path)
    proposal = {"task_sha256": prepared["frozen_task"]["task_sha256"], "proof_body": "exact user_proof"}
    answer = runtime.execute_request(_gaussian(), tmp_path, proof_proposal=proposal)
    assert len(calls) == 3 and "exact user_proof" in calls[-1][0]
    assert answer["requested_proposal_accepted"] and answer["provider_calls"] == 0
    assert answer["user_submissions"][0]["accepted"]
    assert Path(answer["user_submissions"][0]["artifact_dir"], "proposal.json").is_file()


@pytest.mark.parametrize("change", ["derivative", "contract"])
def test_replay_and_original_artifact_contract_freeze_before_provider(tmp_path, monkeypatch, change):
    _checker(monkeypatch)
    original = runtime.public.solve_request
    def changed(*args, **kwargs):
        report = original(*args, **kwargs)
        if change == "derivative":
            report["evidence"]["retained_derivatives"][0] = {"version": 1, "node": {"kind": "const", "value": "0"}, "sha256": "0"*64}
        else:
            report["formal"]["artifact_contract"]["expected_type"] = "True"
        return report
    monkeypatch.setattr(runtime.public, "solve_request", changed)
    provider = Provider()
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider)
    assert provider.calls == 0 and not answer["result"]["formal"]["accepted"]
    assert answer["attempts"][0]["status"] == "UNSUPPORTED"


@pytest.mark.parametrize("change", ["point", "covariance", "program", "law", "design", "expression"])
def test_coherent_other_request_evidence_cannot_bind_original_request(tmp_path, monkeypatch, change):
    _checker(monkeypatch)
    request = _gaussian() if change in ("point", "covariance", "program") else _predictable()
    alternate = copy.deepcopy(request)
    if change == "point":
        alternate["point"]["mean"] = [["3"]]
    elif change == "covariance":
        alternate["model"]["known_covariance"] = [["2"]]
    elif change == "program":
        alternate["program"]["body"]["power"] = 3
    elif change == "law":
        alternate["law"]["probs"] = ["1/4"] * 4
    elif change == "design":
        alternate["components"][0]["problem"]["sampling_design"]["policy"]["definition"]["behavior"][0]["probabilities"] = ["1/3", "2/3"]
    else:
        alternate["expression"] = {"op": "pow", "base": alternate["expression"], "power": 2}
    original = runtime.public.solve_request
    def swapped(source, directory, **kwargs):
        report = original(source, directory, **kwargs)
        other = original(alternate, directory, **kwargs)
        assert other["evidence"] != report["evidence"]
        # Swap a coherent report plus its matching artifact metadata, while
        # retaining the original outer source and numerical baseline status.
        report["evidence"] = other["evidence"]
        report["formal"]["artifact_contract"] = other["formal"]["artifact_contract"]
        return report
    monkeypatch.setattr(runtime.public, "solve_request", swapped)
    provider = Provider()
    answer = runtime.execute_request(request, tmp_path, mode="deterministic-first", provider=provider)
    assert provider.calls == answer["provider_calls"] == 0
    assert answer["frozen_task"] is None
    assert answer["attempts"][0]["status"] == "UNSUPPORTED"
    assert "original source" in answer["attempts"][0]["reason"]
    assert answer["request"] == request and not answer["selection"]["formal"]["accepted"]


def test_zero_proof_budget_calls_no_provider_and_boolean_budget_refused(tmp_path, monkeypatch):
    _checker(monkeypatch)
    provider = Provider()
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider, max_proposals=0)
    assert provider.calls == answer["provider_calls"] == 0
    with pytest.raises(ValueError, match="max_proposals"):
        runtime.execute_request(_gaussian(), tmp_path, max_proposals=True)


@pytest.mark.parametrize("error", [KeyError("missing_adapter_field"), IndexError("missing_adapter_row")])
def test_internal_adapter_failure_is_infrastructure_and_preserves_baseline(tmp_path, monkeypatch, error):
    _checker(monkeypatch)
    def broken(*args, **kwargs):
        raise error
    monkeypatch.setattr(runtime, "_bound_task", broken)
    provider = Provider()
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider)
    assert provider.calls == answer["provider_calls"] == 0
    assert answer["attempts"][0]["status"] == "INFRASTRUCTURE_FAILURE"
    assert answer["status"] == answer["result"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert not answer["selection"]["formal"]["accepted"]


@pytest.mark.parametrize("gate", ["statement", "candidate", "derivative", "containment", "axioms"])
def test_proposed_proof_requires_every_external_gate(tmp_path, monkeypatch, gate):
    _checker(monkeypatch, gate=gate)
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=Provider())
    assert answer["status"] == "NUMERICALLY_VERIFIED_ONLY" and not answer["selection"]["formal"]["accepted"]
    assert all(not row.get("accepted") for row in answer["attempts"] if "formal" in row)


def test_skip_and_native_candidate_proposal_explicitly_unsupported(tmp_path):
    provider = Provider()
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider,
                                     skip_formal=True, candidate_proposal={"candidate_ir": "arbitrary"})
    assert provider.calls == 0 and answer["provider_calls"] == 0
    assert answer["status"] == "USER_PROPOSAL_REJECTED" and not answer["requested_proposal_accepted"]
    assert answer["attempts"][0]["status"] == "UNSUPPORTED"
    assert answer["result"]["status"] == "NUMERICALLY_VERIFIED_ONLY"


def test_scalar_uses_existing_executor_and_original_problem(tmp_path, monkeypatch):
    captured = {}
    class Result:
        def to_dict(self):
            return {"status": "NUMERICALLY_VERIFIED_ONLY", "attempts": [], "provider_calls": 0,
                    "user_submissions": [], "requested_proposal_accepted": None}
    def execute(spec, **kwargs):
        captured.update(spec=spec, options=kwargs)
        return Result()
    monkeypatch.setattr(runtime, "execute", execute)
    problem = {"estimand": {"kind": "mean", "of": "Y"}, "model": {"kind": "nonparametric", "observation": ["Y"]}}
    answer = runtime.execute_request({"version": 1, "family": "scalar", "problem": problem}, tmp_path, skip_formal=True)
    assert captured["spec"].estimand.kind == "mean" and captured["options"]["skip_formal"]
    assert captured["options"]["max_proposals"] == 2 and answer["selection"]["basis"] == "scalar_executor"


# Measurement labels on native rows; controlled checker doubles only.

def _categories(answer):
    from autoeif.failure_taxonomy import FAILURE_CATEGORIES, FAILURE_STAGES
    for row in answer["attempts"]:
        assert row["failure_category"] in FAILURE_CATEGORIES and row["failure_stage"] in FAILURE_STAGES, row
    return [(row["stage"], row["failure_category"], row["failure_detail_code"]) for row in answer["attempts"]]


class ReplyProvider:
    def __init__(self, respond):
        self.calls = 0
        self.respond = respond

    def request(self, prompt, **kwargs):
        self.calls += 1
        return self.respond(json.loads(prompt.split("\n", 1)[1]))


@pytest.mark.parametrize("change,category,detail", [
    (None, "CERTIFIED", "CONDITIONAL_CERTIFICATE"),
    ("wrong_task", "MODEL_BINDING_ERROR", "TASK_SHA256_MISMATCH"),
    ("assumption", "MODEL_MALFORMED", "PROOF_PROPOSAL_KEYS"),
    ("not_run", "INFRA_TRANSPORT", "SYNTHETIC_SUBSCRIPTION_UNAVAILABLE"),
])
def test_native_provider_rows_carry_failure_categories(tmp_path, monkeypatch, change, category, detail):
    _checker(monkeypatch)
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=Provider(change))
    rows = _categories(answer)
    assert rows[-1][1:] == (category, detail)
    for receipt in (row for row in answer["attempts"] if row["stage"].endswith("_provider")):
        assert receipt["failure_category"] == category


@pytest.mark.parametrize("gate,category,detail", [
    ("axioms", "MODEL_INCORRECT", "AUDIT_GATES_ALLOWED_AXIOMS"),
    ("statement", "MODEL_INCORRECT", "AUDIT_GATES_STATEMENT_BOUND"),
    ("containment", "VERIFIER_INCOMPLETE", "AUDIT_GATE_UNCONTAINED"),
])
def test_native_failed_acceptance_gates_are_labelled(tmp_path, monkeypatch, gate, category, detail):
    _checker(monkeypatch, gate=gate)
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=Provider())
    assert answer["attempts"][-1]["status"] == "REJECTED_AUDIT_GATES"
    assert _categories(answer)[-1][1:] == (category, detail)
    assert answer["status"] == "NUMERICALLY_VERIFIED_ONLY"


@pytest.mark.parametrize("status,category", [("PROOF_FAILED", "MODEL_INCORRECT"), ("UNAVAILABLE", "VERIFIER_INCOMPLETE")])
def test_native_kernel_answers_and_unavailable_runs_are_distinguished(tmp_path, monkeypatch, status, category):
    calls = []

    def check(source, theorem, path, **kwargs):
        calls.append(1)
        return LeanResult(status="PROOF_FAILED" if len(calls) == 1 else status, theorem=theorem,
                          artifact_path=str(path), returncode=1)
    monkeypatch.setattr(runtime.public, "check_artifact", check)
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=Provider())
    assert answer["attempts"][-1]["status"] == status
    assert _categories(answer)[-1][1] == category


def test_native_ineligible_gates_and_budget_are_labelled(tmp_path, monkeypatch):
    _checker(monkeypatch)
    skipped = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=Provider(),
                                      skip_formal=True, candidate_proposal={"candidate_ir": "arbitrary"})
    assert _categories(skipped) == [
        ("user_candidate", "NOT_ELIGIBLE", "NATIVE_CANDIDATE_INTERFACE_UNSUPPORTED"),
        ("fallback", "NOT_ELIGIBLE", "FORMAL_CHECKING_DISABLED")]
    budget = runtime.execute_request(_gaussian(), tmp_path, max_proposals=0,
                                     proof_proposal={"task_sha256": "0" * 64, "proof_body": "exact user_proof"})
    assert _categories(budget)[-1] == ("user_proof", "NOT_DISPATCHED_CAP", "PROOF_ATTEMPT_BUDGET_EXHAUSTED")


def test_native_non_proof_failure_baseline_is_not_eligible(tmp_path, monkeypatch):
    _checker(monkeypatch, first="UNAVAILABLE")
    provider = Provider()
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider)
    assert provider.calls == 0
    assert _categories(answer)[-1] == ("fallback", "NOT_ELIGIBLE", "BASELINE_FORMAL_STATUS_UNAVAILABLE")


@pytest.mark.parametrize("respond,category", [
    (lambda task: ProviderReply("synthetic", "PROPOSAL_RETURNED", "a proof sketch, not JSON"), "MODEL_MALFORMED"),
    (lambda task: ProviderReply("synthetic", "PROPOSAL_RETURNED", "```json\n" + json.dumps(
        {"task_sha256": task["task_sha256"], "proof_body": "exact existing_proof"}) + "\n```"),
     "ADAPTER_NONSEMANTIC_REJECT"),
    (lambda task: ProviderReply("synthetic", "TRANSPORT_FAILED", blocker="local_http_400",
                                failure_diagnostics={"classification": "UNCLASSIFIED"}), "INFRA_SERVER_REJECT"),
])
def test_native_malformed_or_rejected_replies_are_labelled(tmp_path, monkeypatch, respond, category):
    _checker(monkeypatch)
    provider = ReplyProvider(respond)
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider)
    assert _categories(answer)[-1][1] == category
    assert answer["status"] == "NUMERICALLY_VERIFIED_ONLY"


@pytest.mark.parametrize("error", [RecursionError("synthetic"), ZeroDivisionError("synthetic"), OverflowError("synthetic")])
def test_native_checker_exception_on_provider_proposal_is_contained(tmp_path, monkeypatch, error):
    _checker(monkeypatch)
    real = runtime.public._conditional_formal
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise error
        return real(*args, **kwargs)
    monkeypatch.setattr(runtime.public, "_conditional_formal", flaky)
    provider = Provider()
    answer = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider)
    assert provider.calls == 2 and len(calls) == 3
    incomplete = [row for row in answer["attempts"] if row.get("status") == "PROPOSAL_CHECK_INCOMPLETE"]
    assert len(incomplete) == 2 and all(row["exception_type"] == type(error).__name__ for row in incomplete)
    assert all(row["failure_category"] == "VERIFIER_INCOMPLETE" for row in incomplete)
    assert answer["status"] == answer["result"]["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert answer["selection"]["basis"] == "deterministic"
    assert Path(answer["artifact_dir"], "execution.json").is_file()
