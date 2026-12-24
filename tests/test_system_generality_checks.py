"""Generality checks built from public inputs only: no benchmark answer or hidden input."""
from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace

import pytest

from autoeif import lowrank_gaussian as lg
from autoeif import runtime_providers as providers
from autoeif.formal.finite_score_codegen import FiniteScoreContract, finite_score_artifact
from autoeif.formal.proof_proposals import ProofTask, ProposalError
from autoeif.formal.runner import restricted_language_violation
from autoeif.ir import Add, Const, Mul, Obs
from autoeif.numeric import DiscreteLaw
from autoeif.sampling_experiment import FiniteExperimentBudget
from autoeif.sampling_predictable import (
    PredictableComponent,
    PredictableFunctional,
    evaluate_predictable_functional,
)
from autoeif.spec import ProblemSpec
from autoeif.target import Node, TargetProgram


def _scalar_gaussian():
    model = lg.LowRankGaussianModel((1, 1), 1, (("W", (0, 0)),), ((F(1),),))
    point = lg.LowRankGaussianPoint(((F(1),),))
    body = Node("expectation", (Node("coord", name="W"),), over=("W",))
    return model, point, body


@pytest.mark.parametrize("field", ["check", "version", "scope"])
def test_lowrank_replay_rejects_boolean_integer_alias_with_stale_hash(field):
    model, point, body = _scalar_gaussian()
    report = lg.derive_lowrank_gaussian(TargetProgram(1, (), body), model, point).to_dict()
    if field == "check":
        report["checks"]["candidate_in_score_span"] = 1
    elif field == "version":
        report["version"] = True
    else:
        report["qmd_proved"] = 0
    # Deliberately retain the original digest: the serialized bytes differ.
    with pytest.raises(ValueError, match="replay|binding|hash|canonical"):
        lg.replay_lowrank_gaussian_report(report)


def test_lowrank_honors_native_target_arithmetic_budget():
    model, point, body = _scalar_gaussian()
    # Only degree 512 at mean 1: cheap even without a budget guard.
    # The native lowering guard rejects degree >256 before SymPy construction.
    for _ in range(3):
        body = Node("pow", (body,), power=8)
    with pytest.raises(ValueError, match="arithmetic budget"):
        lg.derive_lowrank_gaussian(TargetProgram(1, (), body), model, point)


def test_lowrank_every_accepted_exact_point_round_trips():
    model, _, body = _scalar_gaussian()
    # 901 bits is below the explicit 1024-bit point cap, but its decimal
    # serialization exceeds a parser's string-length cap.
    point = lg.LowRankGaussianPoint(((1 << 900,),))
    record = lg.derive_lowrank_gaussian(TargetProgram(1, (), body), model, point).to_dict()
    assert lg.replay_lowrank_gaussian_report(record).to_dict() == record


def _evaluate_affine_ir(node, observations):
    if isinstance(node, Const):
        return node.value
    if isinstance(node, Obs):
        return observations[node.name]
    if isinstance(node, Add):
        return sum((_evaluate_affine_ir(child, observations) for child in node.args), F(0))
    if isinstance(node, Mul):
        answer = F(1)
        for child in node.args:
            answer *= _evaluate_affine_ir(child, observations)
        return answer
    raise AssertionError(f"unexpected emitted IR: {type(node)}")


def test_gaussian_anisotropic_normal_adjustment_and_chain_rule():
    names = ("U", "V", "W", "Z")
    sigma = ((4, 0, 0, 1), (0, 2, 0, 0), (0, 0, 3, 0), (1, 0, 0, 5))
    model = lg.LowRankGaussianModel(
        (2, 2), 1, tuple((name, divmod(i, 2)) for i, name in enumerate(names)), sigma)
    point = lg.LowRankGaussianPoint(((1, 0), (0, 0)))
    means = {name: Node("expectation", (Node("coord", name=name),), over=names)
             for name in names}
    body = Node("add", (Node("div", (
        Node("pow", (means["U"],), power=2),
        Node("add", (Node("const", value=1), means["V"])))), means["W"]))
    result = lg.derive_lowrank_gaussian(TargetProgram(1, (), body), model, point)
    # Along M(t)=[[1+t*a,t*b],[t*c,t^2*b*c/(1+t*a)]], dPsi=2a-b+c.
    # Noise mixes U with the normal Z coordinate. Regressing out Z gives
    # phi=2(U-1)-V+W-(2/5)Z; the ambient derivative lacks the last term.
    for values in ((1, 0, 0, 0), (2, 3, 5, 7), (-2, 4, -3, 1)):
        observations = dict(zip(names, map(F, values)))
        u, v, w, z = map(F, values)
        assert _evaluate_affine_ir(result.candidates[0], observations) == 2 * (u - 1) - v + w - F(2, 5) * z
        assert _evaluate_affine_ir(result.retained_derivatives[0], observations) == 2 * (u - 1) - v + w
    record = result.to_dict()
    assert record["target_value"] == ["1"]
    assert record["coefficient_contract"]["candidate_covariance"] == [["101/5"]]
    assert result.candidates != result.retained_derivatives
    assert record["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert record["qmd_proved"] is False


def _predictable_source(choose_high):
    cells = tuple(product((0,), (2, 5), (-1, 2)))
    behavior, nuisance = [], []
    for round_number in (1, 2):
        for history in product(cells, repeat=round_number - 1):
            high = F(1, 2) if not history else (F(3, 4) if history[-1][2] == 2 else F(1, 4))
            encoded = [list(map(str, cell)) for cell in history]
            behavior.append({"round": round_number, "history": encoded, "x": "0",
                             "probabilities": [str(1 - high), str(high)]})
            nuisance.append({"round": round_number, "history": encoded,
                             "values": [{"x": "0", "a": str(a), "value": "0"} for a in (2, 5)]})
    return ProblemSpec.from_dict({
        "estimand": {"kind": "trajectory_policy_value", "stages": [["C", "D", "R"]],
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": ["C", "D", "R"]},
        "sampling_design": {
            "kind": "adaptive", "observation_unit": "round",
            "history": ["past_C", "past_D", "past_R"], "filtration": ["past", "current"],
            "reveal_order": ["C", "D", "R"],
            "policy": {"kind": "adaptive", "predictable": True, "definition": {
                "kind": "finite_history_v1", "roles": {"context": "C", "action": "D", "outcome": "R"},
                "levels": {"context": [0], "action": [2, 5], "outcome": [-1, 2]},
                "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                "target_policy": {"id": "eta", "rows": [{"x": 0, "probabilities":
                    ["0", "1"] if choose_high else ["1", "0"]}]},
                "behavior": behavior, "nuisance": nuisance}},
            "propensity": {"knowledge": "known", "recorded": True},
            "positivity": {"declared": True, "lower_bound": "1/4"},
            "stationarity": "stationary", "horizon": {"kind": "fixed", "value": 2},
            "stopping": {"kind": "fixed_horizon"}},
    })


def test_predictable_actual_history_and_shared_kernel_information():
    cells = tuple(product((F(0),), (F(2), F(5)), (F(-1), F(2))))
    q = {(F(2), F(-1)): F(2, 3), (F(2), F(2)): F(1, 3),
         (F(5), F(-1)): F(1, 3), (F(5), F(2)): F(2, 3)}
    law = DiscreteLaw(("C", "D", "R"), cells, tuple(q[a, y] / 2 for _, a, y in cells), "fixture")
    components = (PredictableComponent("high", _predictable_source(True)),
                  PredictableComponent("low", _predictable_source(False)))
    expression = Node("div", (Node("pow", (Node("ref", name="high"),), power=2),
                              Node("add", (Node("const", value=2), Node("ref", name="low")))))
    result = evaluate_predictable_functional(
        PredictableFunctional(components, expression), law,
        budget=FiniteExperimentBudget(max_leaves=32, max_basis=2, max_gram_work=128))
    # E[Y|D=5]=1, E[Y|D=2]=0; shared-kernel reference scores are
    # v_2=(-1:1,2:-2), v_5=(-1:1,2:-1/2), each observed once in expectation.
    assert result.target == F(1, 2)
    assert result.partials == (F(1), F(-1, 4))
    assert result.representation.target_actions == (F(1, 2), F(-1))
    assert result.components[0].gram == ((F(2), F(0)), (F(0), F(1, 2)))
    assert result.representation.coefficients == (F(1, 4), F(-2))
    assert result.representation.variance == F(17, 8)
    for trajectory, candidate in zip(result.components[0].trajectories, result.representation.candidate):
        probability, score_low, score_high = F(1), F(0), F(0)
        for i, (_, action, outcome) in enumerate(trajectory.history):
            high = F(1, 2) if i == 0 else (F(3, 4) if trajectory.history[0][2] == 2 else F(1, 4))
            probability *= (high if action == 5 else 1 - high) * q[action, outcome]
            if action == 2:
                score_low += 1 if outcome == -1 else -2
            else:
                score_high += 1 if outcome == -1 else F(-1, 2)
        assert trajectory.probability == probability
        assert candidate == score_low / 4 - 2 * score_high
    assert result.to_dict()["formally_verified"] is False


def test_codex_final_answer_cannot_follow_host_symlink(tmp_path, monkeypatch):
    """Simulate a hostile subprocess artifact without network, auth, or model IO."""
    outside = tmp_path / "host-only-canary.txt"
    outside.write_text("SYNTHETIC_HOST_CANARY", encoding="utf-8")
    binary = tmp_path / "benign-hash-fixture"
    binary.write_bytes(b"test-only-not-executed")

    def fake_argv(paths, scratch, command):
        (scratch / "work").mkdir(exist_ok=True)
        return command

    def fake_process(argv, prompt, *, wall_s, max_bytes, cwd):
        if "login" in argv:
            return 0, b"Logged in using ChatGPT", b""
        (cwd / "work" / "answer.txt").symlink_to(outside)
        return 0, b'{"type":"turn.completed","usage":{}}\n', b""

    def fake_callcap(tool, provider, *, scratch, name, command, stdin, cli_wall_s, max_bytes, cap, offline,
                     mounts, env):
        # The call-cap wrapper and its receipt are covered in test_runtime_providers.py;
        # here only the model call's artifact matters.
        code, stdout, stderr = fake_process(command, stdin, wall_s=cli_wall_s, max_bytes=max_bytes, cwd=scratch)
        summary = {"inference": 1, "exhausted": False, "timed_out": False, "wrapper_status": "RUN"}
        return providers._CallcapOutcome(code, stdout, stderr, summary, {}, None)

    monkeypatch.setattr(providers, "codex_sandbox_argv", fake_argv)
    monkeypatch.setattr(providers, "_bounded_process", fake_process)
    monkeypatch.setattr(providers, "_callcap_tool", lambda paths: providers._CallcapTool(tmp_path / "callcap_run.sh", tmp_path))
    monkeypatch.setattr(providers, "_codex_layout", lambda paths, scratch: ([], {}))
    monkeypatch.setattr(providers, "_callcap_invoke", fake_callcap)
    # Bypass only the read-only CLI-capability preflight. The malicious
    # artifact must still reach the real descriptor-based answer reader.
    monkeypatch.setattr(providers, "_cli_support", lambda *args, **kwargs: {"version": "codex-cli fixture"})
    with pytest.raises(providers.ProviderTransportError, match="symlink|regular|answer"):
        providers._codex_transport(
            providers.ProviderConfig("codex_subscription", "gpt-6-luna"),
            providers.ProviderPaths(tmp_path, native_codex_binary=binary), "public probe", None)


@pytest.mark.parametrize("choice", [None, {"finish_reason": "stop", "message": None}])
def test_malformed_local_reply_has_terminal_failure_receipt(tmp_path, monkeypatch, choice):
    encoded = json.dumps({"choices": [choice]}).encode()

    class Response:
        status = 200
        sent = False

        def read1(self, size):
            if self.sent:
                return b""
            self.sent = True
            return encoded

    class Connection:
        sock = None

        def __init__(self, host, port, timeout):
            pass

        def connect(self):
            pass

        def request(self, method, path, body, headers):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(providers.http.client, "HTTPConnection", Connection)
    config = providers.ProviderConfig("local_llama", "Llama-fixture", local_base_url="http://127.0.0.1:8123")
    ledger = providers.ProviderLedger(tmp_path / "calls.jsonl")
    client = providers.RuntimeProvider(config, ledger, providers.ProviderPaths(tmp_path))
    reply = client.request("public probe")
    assert reply.status == "TRANSPORT_FAILED"
    assert [row["kind"] for row in ledger._records()] == ["attempt", "receipt"]


def test_canary_actual_prompt_still_obeys_prompt_byte_cap(tmp_path, monkeypatch):
    calls = []

    def fake_transport(*args, **kwargs):
        calls.append(1)
        return {"final_text": "safe"}

    monkeypatch.setattr(providers, "_codex_transport", fake_transport)
    config = providers.ProviderConfig("codex_subscription", "gpt-6-luna", max_prompt_bytes=8)
    client = providers.RuntimeProvider(config, providers.ProviderLedger(tmp_path / "calls.jsonl"),
                                       providers.ProviderPaths(tmp_path))
    with pytest.raises(providers.ProviderLimit, match="prompt"):
        client.request("short", attest_no_tools=True)
    assert calls == []


def _proof_artifact():
    node = Add((Obs("W"), Const(F(-1))))
    contract = FiniteScoreContract(
        observation_order=("W",), center=(F(1),), noise_covariance=((F(1),),),
        score_coefficients=((F(1),),), span_weights=((F(1),),),
        candidates=(node,), retained_derivatives=(node,), source_sha256="1" * 64,
        model_sha256="2" * 64, point_sha256="3" * 64)
    return finite_score_artifact(contract)


@pytest.mark.parametrize("field", ["expected_type", "candidate_binding", "prelude_pins", "assumptions",
                                  "scope", "statement_names", "theorem_name", "module_name", "route", "candidate_sha"])
def test_proposal_cannot_rebind_any_frozen_artifact_metadata(field):
    artifact = _proof_artifact()
    task = ProofTask.from_artifact(artifact, derivative_sha256="4" * 64, source_spec_sha256="5" * 64)
    changes = {
        "expected_type": "True", "candidate_binding": (), "prelude_pins": (),
        "assumptions": artifact.assumptions + ("The candidate is correct.",),
        "scope": replace(artifact.scope, tangent_connection="PROVED"),
        "statement_names": ("forgedHelper",), "theorem_name": "Other.fake",
        "module_name": "ForgedModule", "route": "forged_route", "candidate_sha": "9" * 64,
    }
    with pytest.raises(ProposalError, match="contract|changed|bound|frozen"):
        task.apply(replace(artifact, **{field: changes[field]}),
                   {"task_sha256": task.task_sha256, "proof_body": "  aesop"})


@pytest.mark.parametrize("field", ["candidate", "derivative", "source"])
@pytest.mark.parametrize("bad_hash", ["", "not-a-sha256"])
def test_proof_task_requires_all_source_bound_hashes(field, bad_hash):
    artifact = _proof_artifact()
    if field == "candidate":
        artifact = replace(artifact, candidate_sha=bad_hash)
    with pytest.raises(ProposalError, match="hash|SHA|binding|identity"):
        ProofTask.from_artifact(
            artifact, derivative_sha256=bad_hash if field == "derivative" else "4" * 64,
            source_spec_sha256=bad_hash if field == "source" else "5" * 64)


@pytest.mark.parametrize("bindings", [(), ("candidate_binding_only",), ("candidate_binding", "")])
def test_proof_task_requires_separate_candidate_and_derivative_bindings(bindings):
    artifact = replace(_proof_artifact(), candidate_binding=bindings)
    with pytest.raises(ProposalError, match="bound|binding|derivative"):
        ProofTask.from_artifact(artifact, derivative_sha256="4" * 64, source_spec_sha256="5" * 64)


@pytest.mark.parametrize("escape", [
    "  aesop\nsection Escape set_option debug.skipKernelTC true end Escape",
    "  aesop\naxiom forged : False",
    '  aesop\nmacro "evil" : tactic => `(tactic| sorry)',
])
def test_proof_command_escapes_do_not_replace_pins_or_escape_source_guard(escape):
    artifact = _proof_artifact()
    task = ProofTask.from_artifact(artifact, derivative_sha256="4" * 64, source_spec_sha256="5" * 64)
    try:
        proposed = task.apply(artifact, {"task_sha256": task.task_sha256, "proof_body": escape})
    except ProposalError:
        return  # An earlier explicit refusal is also safe.
    assert proposed.expected_type == artifact.expected_type
    assert proposed.candidate_binding == artifact.candidate_binding
    assert proposed.prelude_pins == artifact.prelude_pins
    assert proposed.scope == artifact.scope
    assert restricted_language_violation(proposed.source) is not None


def test_proof_slot_does_not_swallow_a_sibling_declaration():
    artifact = _proof_artifact()
    task = ProofTask.from_artifact(artifact, derivative_sha256="4" * 64, source_spec_sha256="5" * 64)
    sibling = "def originalSibling : Nat := 137\n\n"
    artifact = replace(artifact, source=artifact.source[:task.body_end] + sibling + artifact.source[task.body_end:])
    with pytest.raises(ProposalError, match="sibling|slot|declaration"):
        ProofTask.from_artifact(artifact, derivative_sha256="4" * 64, source_spec_sha256="5" * 64)


def test_nonaffine_gaussian_refuses_before_polynomial_expansion(monkeypatch):
    model, point, _ = _scalar_gaussian()
    nonlinear = Node("pow", (Node("add", (Node("coord", name="W"), Node("const", value=1))),), power=2)
    program = TargetProgram(1, (), Node("expectation", (nonlinear,), over=("W",)))

    def expansion_was_reached(*args, **kwargs):
        raise AssertionError("nonaffine Gaussian integrand reached eager polynomial expansion")

    # A larger legal multivariate power can have an enormous expansion. This
    # tiny sentinel probe discriminates admission order without doing that work.
    monkeypatch.setattr(lg.sp, "Poly", expansion_was_reached)
    with pytest.raises(ValueError, match="affine"):
        lg.derive_lowrank_gaussian(program, model, point)


@pytest.mark.parametrize("error_type", [providers.ProviderLimit, providers.ProviderNotRun])
def test_provider_admission_failure_preserves_structured_baseline(tmp_path, monkeypatch, error_type):
    from autoeif import execution
    from autoeif.pipeline import run

    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                 "model": {"kind": "nonparametric", "observation": ["Y"]}})
    baseline = run(spec, artifact_dir=tmp_path / "baseline", skip_formal=True)
    monkeypatch.setattr(execution, "run", lambda *args, **kwargs: baseline)

    class RefusingProvider:
        def request(self, *args, **kwargs):
            raise error_type("admission cap")

    answer = execution.execute(spec, mode="deterministic-first", provider=RefusingProvider(),
                               artifact_dir=tmp_path / "attempt", max_proposals=1,
                               deterministic_proof_attempts=0)
    assert answer.selected is baseline
    assert answer.selected.candidate_sha == baseline.candidate_sha
    assert any(attempt.get("status") == "NOT_RUN" and "admission cap" in attempt.get("reason", "")
               for attempt in answer.attempts)


@pytest.mark.parametrize("verdict,exit_code", [
    ("NUMERICAL_VERIFICATION_FAILED", 21), ("FORMAL_VERIFICATION_UNSUPPORTED", 11),
    ("FORMAL_VERIFICATION_NOT_COMPLETED", 14), ("FORMALLY_VERIFIED", 0),
])
def test_interpret_exit_propagates_nested_scientific_verdict(tmp_path, monkeypatch, capsys, verdict, exit_code):
    from autoeif import execution, execution_cli

    text = tmp_path / "question.txt"
    text.write_text("Estimate the mean of Y.", encoding="utf-8")
    monkeypatch.setattr(execution_cli, "_provider", lambda *args: None)
    monkeypatch.setattr(execution, "translate_and_execute", lambda *args, **kwargs: {
        "status": "TYPED_TASK_CONFIRMED", "execution": {"result": {
            "verdict": verdict, "proof_scope": {"certification_basis": "COMPILED_DERIVATIVE"}}}})
    args = SimpleNamespace(text=str(text), mode="deterministic-first", provider_config=None,
                           confirmed_spec=None, out_dir=str(tmp_path / "output"), output=None)
    assert execution_cli._interpret(args) == exit_code
    assert json.loads(capsys.readouterr().out)["execution"]["result"]["verdict"] == verdict


def test_cli_replays_its_own_report_above_proposal_size_limit(tmp_path, capsys):
    from autoeif.bundle import spec_record
    from autoeif.cli import main

    cells = tuple(product((0,), (2, 5), (-1, 2)))
    request = {
        "version": 1, "family": "predictable_functional",
        "components": [{"name": "high", "problem": spec_record(_predictable_source(True), typed_stages=True)}],
        "expression": Node("ref", name="high").to_dict(),
        "law": {"coords": ["C", "D", "R"], "support": [list(cell) for cell in cells],
                "probs": ["1/3", "1/6", "1/6", "1/3"], "label": "public-label-" + "x" * 70000},
        "budget": {"max_leaves": 16, "max_basis": 2, "max_gram_work": 64},
    }
    request_path, report_path = tmp_path / "request.json", tmp_path / "report.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    assert request_path.stat().st_size < 131072
    assert main(["solve", "--request", str(request_path), "--no-formal", "--out-dir", str(tmp_path / "solve"),
                 "--output", str(report_path)]) == 10
    capsys.readouterr()
    assert 131072 < report_path.stat().st_size < 16_000_000
    assert main(["replay-solve", "--request", str(report_path), "--no-formal",
                 "--out-dir", str(tmp_path / "replay")]) == 10
    replay = json.loads(capsys.readouterr().out)
    assert replay["replay"]["source_evidence_recomputed"] is True
    assert replay["formal"]["accepted"] is False


@pytest.mark.parametrize("gate", ["none", "kernel", "statement", "candidate", "derivative", "containment", "axioms"])
def test_public_scope_cannot_claim_proved_after_failed_acceptance_gate(tmp_path, monkeypatch, gate):
    from autoeif import system_request as public
    from autoeif.formal.runner import LeanResult

    def checked(source, theorem, path, **kwargs):
        return LeanResult(
            status="PROOF_FAILED" if gate == "kernel" else "VERIFIED", theorem=theorem,
            artifact_path=str(path), returncode=1 if gate == "kernel" else 0,
            type_checked=gate != "statement", candidate_bound=gate != "candidate",
            derivative_bound=gate != "derivative", contained=gate != "containment",
            axioms=["sorryAx"] if gate == "axioms" else ["propext", "Classical.choice", "Quot.sound"])

    monkeypatch.setattr(public, "check_artifact", checked)
    result = public._conditional_formal(_proof_artifact(), tmp_path, public.DEFAULT_CONFIG)
    assert result["accepted"] is (gate == "none")
    expected = "PROVED" if gate == "none" else "UNVERIFIED"
    assert result["scope"]["candidate_representation"] == expected
    assert result["scope"]["candidate_membership"] == expected


@pytest.mark.parametrize("error_type", [KeyError, IndexError])
def test_internal_adapter_failure_is_not_mathematical_unsupported(tmp_path, monkeypatch, error_type):
    from autoeif import system_request as public

    model, point, body = _scalar_gaussian()
    request = {"version": 1, "family": "lowrank_gaussian", "program": TargetProgram(1, (), body).to_dict(),
               "model": model.to_dict(), "point": point.to_dict()}

    def broken_adapter(source):
        raise error_type("internal adapter failure")

    monkeypatch.setattr(public, "_gaussian", broken_adapter)
    result = public.solve_request(request, tmp_path, skip_formal=True)
    assert result["status"] == "INFRASTRUCTURE_FAILURE"
    assert result["formal"]["accepted"] is False
    assert "internal adapter failure" in result["reason"]


@pytest.mark.parametrize("mutation,exit_code", [("wrong_candidate", 21), ("stale_task", 20)])
def test_rejected_user_candidate_cannot_borrow_certified_baseline(tmp_path, monkeypatch, mutation, exit_code):
    from autoeif import execution, execution_cli
    from autoeif.ir import raw_to_json
    from autoeif.pipeline import run

    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                 "model": {"kind": "nonparametric", "observation": ["Y"]}})
    baseline = run(spec, artifact_dir=tmp_path / "baseline", skip_formal=True)
    task = execution.candidate_task(baseline)
    proposal = {"task_sha256": "0" * 64 if mutation == "stale_task" else task["task_sha256"],
                "candidate_ir": json.loads(raw_to_json(Const(F(7))))}
    # Simulate an already certified deterministic result only to test result
    # selection. This fixture is not evidence of any kernel acceptance.
    baseline.verdict = "FORMALLY_VERIFIED"

    def run_attempt(*args, **kwargs):
        if "candidate_override" not in kwargs:
            return baseline
        return run(*args, **kwargs)

    monkeypatch.setattr(execution, "run", run_attempt)
    answer = execution.execute(spec, artifact_dir=tmp_path / "attempt", skip_formal=True,
                               candidate_proposal=proposal, deterministic_proof_attempts=0)
    report = answer.to_dict()
    assert answer.selected is baseline
    assert report["result"]["verdict"] == "FORMALLY_VERIFIED"
    assert report["requested_proposal_accepted"] is False
    assert report["status"].startswith("USER_PROPOSAL_")
    assert execution_cli._execution_exit(report) == exit_code


@pytest.mark.parametrize("binding", [None, "REFUSED", "BOUND", "ESTIMAND_TEMPLATE_BY_DESIGN"])
def test_scalar_public_acceptance_requires_its_own_contract3_scope(tmp_path, monkeypatch, capsys, binding):
    from autoeif import pipeline
    from autoeif import system_request as public
    from autoeif.cli import main
    from autoeif.formal.scope import ProofScope

    scope = None if binding is None else ProofScope(
        lean_typechecked=True, axiom_audit="PASS", candidate_representation="PROVED",
        candidate_membership="PROVED", tangent_connection="DECLARED",
        retained_derivative_binding=binding).to_dict()
    native = {"verdict": "FORMALLY_VERIFIED", "proof_scope": scope,
              "formal_verification": {"status": "VERIFIED"}}
    # Adapter-only gate control: a coarse verdict must not replace the
    # independently reported scope. No actual Lean result is asserted here.
    monkeypatch.setattr(pipeline, "run", lambda *args, **kwargs: SimpleNamespace(
        verdict="FORMALLY_VERIFIED", to_dict=lambda: native))
    request = {"version": 1, "family": "scalar", "problem": {
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}}
    accepted = binding in ("BOUND", "ESTIMAND_TEMPLATE_BY_DESIGN")
    result = public.solve_request(request, tmp_path / "direct")
    assert result["formal"]["accepted"] is accepted
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    exit_code = main(["solve", "--request", str(path), "--out-dir", str(tmp_path / "cli")])
    capsys.readouterr()
    assert (exit_code == 0) is accepted


def test_deep_json_is_structured_invalid_input_before_scientific_execution(tmp_path, capsys):
    from autoeif.cli import main

    path = tmp_path / "deep.json"
    path.write_text('{"version":1,"family":"scalar","problem":' + "[" * 2000 + "0" + "]" * 2000 + "}",
                    encoding="utf-8")
    assert main(["solve", "--request", str(path), "--out-dir", str(tmp_path / "output")]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "INVALID_INPUT"


def test_execution_cli_refuses_unknown_certification_basis():
    from autoeif.execution_cli import _execution_exit

    record = {"result": {"verdict": "FORMALLY_VERIFIED",
                         "proof_scope": {"certification_basis": "UNKNOWN_FUTURE_OR_FORGED_BASIS"}}}
    assert _execution_exit(record) != 0


@pytest.mark.parametrize("change", ["point", "target"])
def test_native_proof_task_rejects_coherent_evidence_from_another_request(tmp_path, change):
    from autoeif import request_execution as runtime
    from autoeif import system_request as public

    model, point, body = _scalar_gaussian()
    source = {"version": 1, "family": "lowrank_gaussian", "program": TargetProgram(1, (), body).to_dict(),
              "model": model.to_dict(), "point": point.to_dict()}
    different = json.loads(json.dumps(source))
    if change == "point":
        different["point"] = lg.LowRankGaussianPoint(((F(2),),)).to_dict()
    else:
        different["program"] = TargetProgram(1, (), Node("pow", (body,), power=2)).to_dict()
    # A fully self-consistent second report defeats tests that alter only one
    # coefficient/hash. Its own replay must not bind it to the first request.
    substituted = public.solve_request(different, tmp_path, skip_formal=True)
    substituted["request"] = source
    substituted["request_sha256"] = runtime._hash(source)
    with pytest.raises(ProposalError, match="source|request|evidence|point|target"):
        runtime._bound_task(source, substituted)
