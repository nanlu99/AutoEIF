"""The automated proof loop for the target-derivative task (``--target-derivative-proof-assist``).

No network and no real key: the provider is a scripted double (or, for the CLI tests, a fake
chat-completions server on a loopback port behind the real ``openai_compatible_api`` provider, with
a synthetic key). Lean is absent in most tests; the acceptance check is then either the REAL
``check_proof`` on a file it refuses before any compile (a ``sorry``), or a scripted stand-in whose
result shape is the real :class:`CheckResult`. One Lean-gated test (the repository's
``lean_available`` skip pattern) runs the real thing end to end on one kind: a
``sorry``, a wrong proof, then a proof that passes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_proof_task import FIX, KINDS, _certified_stub, _spec, _task, lean_available

from autoeif import runtime_providers as providers
from autoeif.proof_task import feedback as F
from autoeif.proof_task import loop as L
from autoeif.proof_task import prompt as P
from autoeif.proof_task import task as T
from autoeif.proof_task.task import CheckResult

KEY = "sk-SYNTHETIC-unit-test-key-0123456789abcdefNEVERREAL"
SORRY_REGION = "  sorry\n"
QUANTILE = "quantile_threshold"


# ---------------------------------------------------------------------------
# doubles
# ---------------------------------------------------------------------------
def _reply(text: str, *, status: str = "PROPOSAL_RETURNED", blocker: str = "") -> providers.ProviderReply:
    return providers.ProviderReply("req", status, final_text=text if status == "PROPOSAL_RETURNED" else "",
                                   requested_model="fake-model", resolved_model="fake-model", latency_s=0.01,
                                   usage={"prompt_tokens": 100, "completion_tokens": 20}, blocker=blocker)


def _answer(region: str, task=None) -> str:
    return json.dumps({"task_sha256": (task.task_sha256 if task else "x" * 64), "proof_region": region})


class Scripted:
    """A provider double: ``replies`` are returned (or raised, if an exception) in order; every prompt is kept."""

    def __init__(self, replies):
        self.replies, self.prompts, self.schemas = list(replies), [], []
        self.config = SimpleNamespace(provider="openai_compatible_api", requested_model="fake-model", max_calls=50)

    def request(self, prompt, *, output_schema=None, attest_no_tools=False):
        self.prompts.append(prompt)
        self.schemas.append(output_schema)
        item = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        if isinstance(item, BaseException):
            raise item
        return item


def _lean_out(prefix_lines: int, rel: int, message: str) -> str:
    return f"/tmp/audit/AuditModule.lean:{prefix_lines + rel}:4: error: {message}\n"


def _rejected(reason="Lean reported errors; the generated proof does not check", *, stdout="", status="PROOF_FAILED"):
    res = SimpleNamespace(status=status, stdout=stdout, stderr="")
    return CheckResult(False, reason, "runner", task_sha256="t", kind="k", proof_sha256="p" * 64,
                       lean_status=status, bound_to_spec=True, contained=True, containment="bwrap", lean=res)


def _accepted(scope="PROVED_BOUNDED_SCORE_PATH_CLASS"):
    return CheckResult(True, "accepted", "accepted", task_sha256="t", kind="k", proof_sha256="p" * 64,
                       certificate_sha256="c" * 64, scope_value=scope, lean_status="VERIFIED",
                       bound_to_spec=True, contained=True, containment="bwrap", candidate_bound=True,
                       derivative_bound=True)


class ScriptedCheck:
    """``check_proof`` stand-in: results in order (the last one repeats); records every file it was given."""

    def __init__(self, results):
        self.results, self.calls = list(results), []

    def __call__(self, task_dir, proof_path, **kwargs):
        self.calls.append(Path(proof_path).read_bytes())
        return self.results[min(len(self.calls), len(self.results)) - 1]


def _run(task, provider, tmp_path, *, rounds=6, check=None, wall_s=7200):
    return L.run_proof_loop(task, provider, tmp_path / "task", options=L.LoopOptions(max_rounds=rounds, wall_s=wall_s),
                            check=check, log=lambda m: None)


@pytest.fixture
def task():
    return _task(QUANTILE)


@pytest.fixture
def emitted(task, tmp_path):
    T.write_task(task, tmp_path / "task")
    return task


# ---------------------------------------------------------------------------
# feedback: Lean errors, relative to the proof region, inside a token budget
# ---------------------------------------------------------------------------
def test_feedback_lines_are_relative_to_the_region_and_quote_the_source_line():
    pl = 1000
    out = (_lean_out(pl, 3, "unsolved goals\nx : ℝ\nh : 0 < x\n⊢ x = 1")
           + "/tmp/audit/AuditModule.lean:1001:0: warning: unused variable\n"
           + _lean_out(pl, 9, "linarith failed to find a contradiction"))
    region = "\n".join(f"  line{i}" for i in range(1, 12)) + "\n"
    text = F.check_feedback(_rejected(stdout=out), prefix_lines=pl, region_text=region, round_index=2)
    assert "Round 2: NOT ACCEPTED" in text
    assert "proof-region line 3, column 4" in text and "source line:   line3" in text
    assert "⊢ x = 1" in text                                  # the goal state of the first error is kept
    assert "proof-region line 9" in text and "source line:   line9" in text
    assert "unused variable" not in text                      # warnings are not shown when there are errors


def test_feedback_names_errors_in_the_frozen_text_before_and_after_the_region():
    pl = 50
    out = _lean_out(pl, -4, "before") + _lean_out(pl, 7, "after")
    text = F.check_feedback(_rejected(stdout=out), prefix_lines=pl, region_text="  a\n  b\n  c\n", round_index=1)
    assert "frozen text BEFORE your region (file line 46)" in text
    assert "frozen text AFTER your region (file line 57, 4 line(s) past the end" in text


def test_feedback_is_bounded_keeps_the_goal_at_the_tail_and_the_first_k_errors():
    pl = 10
    big = "hyp : " + "x " * 20000 + "\n⊢ the_final_goal_line"
    out = _lean_out(pl, 1, "unsolved goals\n" + big) + "".join(_lean_out(pl, i, f"err{i} " + "y" * 5000)
                                                               for i in range(2, 12))
    text = F.check_feedback(_rejected(stdout=out), prefix_lines=pl, region_text="a\n" * 20, round_index=1)
    assert F.estimate_tokens(text) <= F.TOKEN_BUDGET + 600
    assert "⊢ the_final_goal_line" in text and "part of the message omitted" in text
    assert text.count("] error at") == F.MAX_ERRORS and "more error(s) not shown" in text


def test_feedback_without_a_compile_is_just_the_reason():
    chk = CheckResult(False, "the proof region declares an axiom", "text", task_sha256="t", kind="k")
    assert F.check_feedback(chk, prefix_lines=3, region_text="x", round_index=4) == \
        "Round 4: NOT ACCEPTED. the proof region declares an axiom"


def test_lean_messages_parse_multiline_bodies_and_severity():
    msgs = F.lean_messages("a/B.lean:5:2: error: first\ncont 1\ncont 2\nB.lean:9:0: warning: declaration uses 'sorry'\n")
    assert [(m.severity, m.line, m.col) for m in msgs] == [("error", 5, 2), ("warning", 9, 0)]
    assert msgs[0].text == "first\ncont 1\ncont 2"


# ---------------------------------------------------------------------------
# the prompt: brief, frozen text, exact signatures, contract; no proof text
# ---------------------------------------------------------------------------
_BLOCK = '''namespace Foo.Bar
variable {Ω : Type*}

/-- Doc of `foo`. -/
theorem foo (x : ℕ)
    (h : 0 < x) : x ≠ 0 := by
  have := h
  omega

private theorem hidden (x : ℕ) : x = x := rfl

/-- a def -/
noncomputable def bar (s : Ω → ℝ) : ℝ := 3

/- a plain block comment mentioning
theorem fake (x : ℕ) : False := sorry
-/
lemma baz : True := trivial
end Foo.Bar
'''


def test_signatures_are_statements_without_bodies():
    text = P.lemma_signatures(_BLOCK)
    assert "theorem foo (x : ℕ)\n    (h : 0 < x) : x ≠ 0" in text
    assert "noncomputable def bar (s : Ω → ℝ) : ℝ" in text and "lemma baz : True" in text
    assert "namespace Foo.Bar" in text and "variable {Ω : Type*}" in text and "end Foo.Bar" in text
    for body in (":=", "omega", "have := h", "rfl", "trivial", "hidden", "fake"):
        assert body not in text.replace("-- ", ""), body
    assert "Doc of `foo`" in text


@pytest.mark.parametrize("kind", KINDS)
def test_prompt_carries_what_the_agent_read_from_disk_and_no_proof(kind):
    t = _task(kind)
    prompt = P.build_prompt(t, round_index=1)
    f = t.frozen
    # the brief (without how to compile by hand), the output contract, the task id, the frozen theorem
    assert "Prover brief: target-derivative proof task" in prompt and "How to compile and check" not in prompt
    assert "sbatch" not in prompt and "lean -o" not in prompt
    assert t.task_sha256 in prompt and '"proof_region"' in prompt and "NO tools" in prompt
    assert "Start `proof_region` with the Lean comment line `-- region`" in prompt
    assert all(name in prompt for name in f.prover_theorems)
    before, _ = P.statement_excerpt(t)
    assert "theorem" in before and f.region.decode() not in before
    # the inlined preludes are replaced by markers, their signatures are listed instead
    for pin in t.prelude_pins:
        name = pin["source"].rsplit("/", 1)[-1]
        if name != "BoundedScorePath.lean":                    # that one sits inside the omitted bridge
            assert f"inlined repository prelude {name}" in prompt
    assert "bridge to the bounded-score affine paths omitted" in prompt or kind == "factorized_known_mechanism_mean"
    sigs, _missing = P.reusable_signatures(t)
    assert sigs and ":= by" not in sigs
    # no line of an accepted proof is in the prompt (lines that the frozen text itself contains do not count)
    region = (FIX / f"{kind}.region.lean").read_text(encoding="utf-8")
    frozen = f.data.decode("utf-8")
    leaked = [ln.strip() for ln in region.splitlines() if len(ln.strip()) >= 30 and ln.strip() not in frozen
              and ln.strip() in prompt]
    assert not leaked, leaked[:3]
    # the statement is the frozen one: the splice of any region keeps prefix and suffix byte for byte
    data, norm = L.splice(t, "  trivial")
    assert norm == "  trivial\n" and data == f.prefix + b"  trivial\n" + f.suffix


def test_a_later_prompt_adds_the_previous_region_the_errors_and_the_history(task):
    first = P.build_prompt(task, round_index=1)
    third = P.build_prompt(task, round_index=3, previous_region="  exact foo\n",
                           previous_feedback="Round 2: NOT ACCEPTED. boom", history=["round 1: NOT_ACCEPTED; sorry"])
    assert "This is round 1" in first and "previous proof region" not in first
    assert "exact foo" in third and "Round 2: NOT ACCEPTED. boom" in third and "round 1: NOT_ACCEPTED; sorry" in third
    assert third.startswith("AutoEIF target_derivative_proof_loop_v1. Round 3.")


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------
def test_sorry_then_wrong_then_pass(emitted, tmp_path):
    t = emitted
    pl = t.frozen.prefix.count(b"\n")
    provider = Scripted([_reply(_answer(SORRY_REGION, t)), _reply(_answer("  exact wrong\n", t)),
                         _reply(_answer("  exact good\n", t))])
    stdout = _lean_out(pl, 1, "unknown identifier 'wrong'\nx : ℝ\n⊢ False")
    scripted = ScriptedCheck([None, _rejected(stdout=stdout), _accepted()])
    real = T.check_proof
    first = []

    def check(*a, **k):
        if not first:                    # round 1 is the REAL check: a `sorry` is refused before any compile
            first.append(real(*a, **k))
            scripted.calls.append(Path(a[1]).read_bytes())
            return first[0]
        return scripted(*a, **k)
    out = _run(t, provider, tmp_path, rounds=6, check=check)
    assert out.accepted and out.stop == "accepted" and out.rounds_used == 3 and out.provider_calls == 3
    assert [r.outcome for r in out.rounds] == ["NOT_ACCEPTED", "NOT_ACCEPTED", "ACCEPTED"]
    assert not first[0].accepted and "sorry" in first[0].reason       # refused by the runner's scan, no compile
    # the model got feedback in the next prompt, relative to ITS region
    assert "sorry" in provider.prompts[1] and "Round 1: NOT ACCEPTED" in provider.prompts[1]
    assert "proof-region line 1, column 4" in provider.prompts[2] and "⊢ False" in provider.prompts[2]
    assert "exact wrong" in provider.prompts[2] and "round 1: NOT_ACCEPTED" in provider.prompts[2]
    # every file given to the check is the frozen prefix + the model's region + the frozen suffix
    for blob, region in zip(scripted.calls, [SORRY_REGION, "  exact wrong\n", "  exact good\n"]):
        assert blob == t.frozen.prefix + region.encode() + t.frozen.suffix
    assert all(s == L.REPLY_SCHEMA for s in provider.schemas)
    summary = json.loads((out.loop_dir / "loop.json").read_text())
    assert summary["accepted"] and summary["rounds_used"] == 3 and summary["provider"] == "openai_compatible_api/fake-model"
    for k in (1, 2, 3):
        rd = out.loop_dir / f"round-{k:02d}"
        assert {p.name for p in rd.iterdir()} >= {"prompt.txt", "reply.json", "region.lean", "Proof.lean",
                                                   "check.json", "feedback.txt", "round.json"}


def test_malformed_replies_never_reach_the_check(emitted, tmp_path):
    t = emitted
    provider = Scripted([_reply("not json at all"), _reply('{"proof_region": 5}'), _reply('{"foo": 1}'),
                         _reply('{"proof_region": "  x\\n", "proof_region": "y"}')])
    check = ScriptedCheck([_accepted()])
    out = _run(t, provider, tmp_path, rounds=4, check=check)
    assert not out.accepted and out.stop == "rounds_exhausted" and out.rounds_used == 4 and not check.calls
    assert [r.outcome for r in out.rounds] == ["MALFORMED_REPLY"] * 4
    codes = [r.failure["failure_detail_code"] for r in out.rounds]
    assert codes[0] == "PROPOSAL_NOT_JSON" and codes[1] == "PROOF_REGION_NOT_A_STRING"
    assert codes[2] == "PROOF_REGION_KEYS" and codes[3] == "PROPOSAL_DUPLICATE_KEY"
    assert "output contract" in provider.prompts[1]


def test_echoed_task_id_is_a_diagnostic_not_a_gate(emitted, tmp_path):
    t = emitted
    provider = Scripted([_reply(json.dumps({"task_sha256": "0" * 64, "proof_region": "  exact good\n"})),
                         _reply(json.dumps({"proof_region": "  exact good\n"}))])
    out = _run(t, provider, tmp_path, rounds=2, check=ScriptedCheck([_rejected()]))
    assert [r.task_echo for r in out.rounds] == ["mismatch", "absent"]
    assert out.rounds_used == 2 and all(r.outcome == "NOT_ACCEPTED" for r in out.rounds)   # both were CHECKED


def test_markdown_fences_are_not_repaired(emitted, tmp_path):
    """No bespoke clean-up of model output: a fenced region is checked as written (and fails in Lean)."""
    t = emitted
    check = ScriptedCheck([_rejected()])
    _run(t, Scripted([_reply(_answer("```lean\n  exact good\n```", t))]), tmp_path, rounds=1, check=check)
    assert check.calls[0] == t.frozen.prefix + b"```lean\n  exact good\n```\n" + t.frozen.suffix


def test_provider_failures_in_a_row_stop_the_loop(emitted, tmp_path):
    t = emitted
    provider = Scripted([providers.ProviderTransportError("api_http_500")])
    out = _run(t, provider, tmp_path, rounds=6, check=ScriptedCheck([_accepted()]))
    assert out.stop == "provider_failures" and out.rounds_used == 3 and not out.accepted
    assert all(r.outcome == "PROVIDER_FAILED" for r in out.rounds)
    assert "3 model requests in a row failed" in out.reason


def test_output_limit_failure_is_reported_to_the_model_and_the_loop_goes_on(emitted, tmp_path):
    t = emitted
    cut = providers.ProviderReply("r", "TRANSPORT_FAILED", requested_model="m", blocker="api_reply_incomplete_or_tool_call",
                                  failure_diagnostics={"finish_reason": "length"})
    provider = Scripted([cut, _reply(_answer("  exact good\n", t))])
    out = _run(t, provider, tmp_path, rounds=2, check=ScriptedCheck([_accepted()]))
    assert out.accepted and out.rounds_used == 2
    assert out.rounds[0].failure["failure_category"] == "INFRA_OUTPUT_LIMIT"
    assert "CUT OFF by the output-token limit" in provider.prompts[1]


def test_replies_cut_off_by_the_output_limit_do_not_stop_the_loop_early(emitted, tmp_path):
    t = emitted
    cut = providers.ProviderReply("r", "TRANSPORT_FAILED", requested_model="m", blocker="api_reply_incomplete_or_tool_call",
                                  failure_diagnostics={"finish_reason": "length"})
    provider = Scripted([cut])
    out = _run(t, provider, tmp_path, rounds=5, check=ScriptedCheck([_accepted()]))
    assert out.stop == "rounds_exhausted" and out.rounds_used == 5 and len(provider.prompts) == 5
    assert all(r.failure["failure_category"] == "INFRA_OUTPUT_LIMIT" for r in out.rounds)


def test_a_reply_that_did_not_fit_one_upstream_request_does_not_stop_the_loop_early(emitted, tmp_path):
    t = emitted
    provider = Scripted([providers.ProviderTransportError("CALLCAP_EXHAUSTED")])
    out = _run(t, provider, tmp_path, rounds=5, check=ScriptedCheck([_accepted()]))
    assert out.stop == "rounds_exhausted" and out.rounds_used == 5
    assert all(r.failure["failure_detail_code"] == "CALLCAP_EXHAUSTED" for r in out.rounds)


def test_a_transient_callcap_not_run_is_retried_a_few_times(emitted, tmp_path, monkeypatch):
    t = emitted
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    nr = _reply("", status="NOT_RUN", blocker="CALLCAP_UNAVAILABLE")
    provider = Scripted([nr, nr, _reply(_answer("  exact good\n", t))])
    out = _run(t, provider, tmp_path / "a", rounds=1, check=ScriptedCheck([_accepted()]))
    assert out.accepted and len(provider.prompts) == 3 and out.rounds[0].not_run_retries == 2
    provider = Scripted([nr])
    out = _run(t, provider, tmp_path / "b", rounds=3, check=ScriptedCheck([_accepted()]))
    assert out.stop == "provider_unavailable" and out.rounds[0].outcome == "NOT_DISPATCHED"
    assert len(provider.prompts) == 1 + L.NOT_RUN_RETRIES and out.rounds[0].not_run_retries == L.NOT_RUN_RETRIES
    # another NOT_RUN reason is not retried
    provider = Scripted([_reply("", status="NOT_RUN", blocker="matching_no_tools_attestation_required")])
    assert _run(t, provider, tmp_path / "c", rounds=3, check=ScriptedCheck([_accepted()])).rounds_used == 1
    assert len(provider.prompts) == 1


def test_provider_not_run_stops_at_once(emitted, tmp_path):
    t = emitted
    for item in (providers.ProviderNotRun("matching_no_tools_attestation_required"),
                 providers.ProviderLimit("global attempt cap reached"), _reply("", status="NOT_RUN", blocker="CALLCAP_UNAVAILABLE")):
        out = _run(t, Scripted([item]), tmp_path / str(id(item)), rounds=5, check=ScriptedCheck([_accepted()]))
        assert out.stop == "provider_unavailable" and out.rounds_used == 1 and out.rounds[0].outcome == "NOT_DISPATCHED"
        assert out.rounds[0].failure["failure_category"] in ("INFRA_TRANSPORT", "NOT_DISPATCHED_CAP")


def test_an_undecided_check_stops_the_loop_without_blaming_the_model(emitted, tmp_path):
    t = emitted
    unavailable = CheckResult(False, "the Lean toolchain is missing", "runner", task_sha256="t", kind="k",
                              lean_status="UNAVAILABLE", unavailable=True,
                              lean=SimpleNamespace(status="UNAVAILABLE", stdout="", stderr=""))
    provider = Scripted([_reply(_answer("  exact good\n", t))])
    out = _run(t, provider, tmp_path, rounds=5, check=ScriptedCheck([unavailable]))
    assert out.stop == "verifier_unavailable" and out.rounds[0].outcome == "NOT_DECIDED" and len(provider.prompts) == 1
    assert out.rounds[0].failure["failure_category"] == "VERIFIER_INCOMPLETE"


def test_wall_time_budget_stops_before_the_next_round(emitted, tmp_path):
    t = emitted
    ticks = iter(range(0, 10**6, 400))
    provider = Scripted([_reply(_answer("  exact a\n", t))])
    loop = L.ProofLoop(t, provider, tmp_path / "task", options=L.LoopOptions(max_rounds=10, wall_s=1000),
                       check=ScriptedCheck([_rejected()]), clock=lambda: float(next(ticks)), log=lambda m: None)
    out = loop.run()
    assert out.stop == "wall_budget" and 1 <= out.rounds_used < 10 and "wall-time budget" in out.reason


def test_the_reply_schema_is_not_sent_where_it_costs_a_second_upstream_request():
    api = SimpleNamespace(config=SimpleNamespace(provider="openai_compatible_api"))
    claude = SimpleNamespace(config=SimpleNamespace(provider="claude_subscription"))
    assert L.reply_schema_for(api) == L.REPLY_SCHEMA and L.reply_schema_for(claude) is None


def test_options_are_validated():
    for bad in (dict(max_rounds=0), dict(max_rounds=21), dict(max_rounds="3"), dict(wall_s=59)):
        with pytest.raises(L.LoopOptionsError):
            L.LoopOptions(**bad).validate()
    assert L.LoopOptions().max_rounds == 6 and L.MAX_ROUNDS_CAP == 20
    L.LoopOptions(max_rounds=20).validate()


# ---------------------------------------------------------------------------
# resumable and idempotent per round
# ---------------------------------------------------------------------------
def test_a_rerun_reuses_finished_rounds_and_rechecks_a_stored_acceptance(emitted, tmp_path):
    t = emitted
    provider = Scripted([_reply(_answer(f"  exact r{i}\n", t)) for i in range(1, 8)])
    check = ScriptedCheck([_rejected()])
    out = _run(t, provider, tmp_path, rounds=2, check=check)
    assert out.rounds_used == 2 and len(provider.prompts) == 2 and len(check.calls) == 2
    # same command again: nothing is asked, nothing is compiled
    again = _run(t, provider, tmp_path, rounds=2, check=check)
    assert len(provider.prompts) == 2 and len(check.calls) == 2
    assert again.provider_calls == 0 and all(r.resumed for r in again.rounds) and again.rounds_used == 2
    # more rounds: only the new one is asked; round 3 is accepted
    check.results = [_rejected(), _rejected(), _accepted()]
    more = _run(t, provider, tmp_path, rounds=4, check=check)
    assert more.accepted and more.rounds_used == 3 and len(provider.prompts) == 3 and len(check.calls) == 3
    # a stored acceptance is NEVER trusted: the same Proof.lean goes through the check again, no model call
    final = _run(t, provider, tmp_path, rounds=4, check=check)
    assert final.accepted and final.rounds[-1].resumed and len(provider.prompts) == 3 and len(check.calls) == 4
    assert check.calls[-1] == t.frozen.prefix + b"  exact r3\n" + t.frozen.suffix


def test_a_stored_acceptance_that_no_longer_passes_is_not_accepted(emitted, tmp_path):
    t = emitted
    provider = Scripted([_reply(_answer("  exact r1\n", t))])
    assert _run(t, provider, tmp_path, rounds=3, check=ScriptedCheck([_accepted()])).accepted
    out = _run(t, provider, tmp_path, rounds=3, check=ScriptedCheck([_rejected()]))
    assert not out.accepted and out.rounds[0].outcome == "NOT_ACCEPTED"


def test_a_round_with_a_reply_but_no_result_is_checked_again_without_asking_the_model(emitted, tmp_path):
    t = emitted
    provider = Scripted([_reply(_answer("  exact r1\n", t)), _reply(_answer("  exact r2\n", t))])
    check = ScriptedCheck([_rejected()])
    _run(t, provider, tmp_path, rounds=1, check=check)
    (tmp_path / "task" / "loop" / "round-01" / "round.json").unlink()              # killed after the reply
    (tmp_path / "task" / "loop" / "round-01" / "check.json").unlink()
    again = _run(t, provider, tmp_path, rounds=1, check=check)
    assert len(provider.prompts) == 1 and len(check.calls) == 2 and again.rounds[0].outcome == "NOT_ACCEPTED"
    assert again.rounds[0].provider_call is False


def test_a_stale_round_is_redone(emitted, tmp_path):
    t = emitted
    provider = Scripted([_reply(_answer("  exact r1\n", t))])
    check = ScriptedCheck([_rejected()])
    _run(t, provider, tmp_path, rounds=1, check=check)
    rj = tmp_path / "task" / "loop" / "round-01" / "round.json"
    data = json.loads(rj.read_text())
    data["prompt_sha256"] = "0" * 64                                                 # another task / prompt
    rj.write_text(json.dumps(data))
    (tmp_path / "task" / "loop" / "round-01" / "reply.json").write_text(json.dumps({"prompt_sha256": "0" * 64}))
    out = _run(t, provider, tmp_path, rounds=1, check=check)
    assert len(provider.prompts) == 2 and out.rounds[0].provider_call is True


# ---------------------------------------------------------------------------
# applied to a result (no Lean: the check is stubbed in task.check_proof)
# ---------------------------------------------------------------------------
def test_accepted_loop_upgrades_the_result_like_a_supplied_proof(monkeypatch, tmp_path, task):
    from autoeif.proof_task import apply as A
    from autoeif.target_derivative_request import markdown_lines, terminal_line

    res = _certified_stub(task)
    provider = Scripted([_reply(_answer("  exact a\n", task)), _reply(_answer("  exact b\n", task))])
    monkeypatch.setattr(T, "check_proof", ScriptedCheck([_rejected(), _accepted()]))
    monkeypatch.setattr(L, "_stderr_log", lambda m: None)
    out, info = A.apply_target_derivative_proof_assist(res, _spec(QUANTILE), provider, out_dir=tmp_path,
                                                       options=L.LoopOptions(max_rounds=4))
    assert info.skipped is None and info.outcome.accepted and info.outcome.rounds_used == 2
    sc = out.proof_scope
    assert sc.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS" and sc.end_to_end_relative_to_bounded_score_paths
    rec = out.target_derivative_request
    assert rec["status"] == "OBTAINED" and rec["proof_body"] == "proposal" and rec["origin"] == "proof_task"
    assert rec["option"] == "--target-derivative-proof-assist"
    assert rec["assist"]["rounds_used"] == 2 and rec["assist"]["provider"] == "openai_compatible_api/fake-model"
    assert [r["outcome"] for r in rec["assist"]["rounds"]] == ["NOT_ACCEPTED", "ACCEPTED"]
    text = "\n".join(markdown_lines(rec))
    assert "proof_body: proposal" in text and "automated proof loop" in text and "round 2 of at most 4" in text
    assert "- round 1: NOT_ACCEPTED" in text and "- round 2: ACCEPTED" in text
    assert "ACCEPTED" in terminal_line(rec) and "written by openai_compatible_api/fake-model in round 2 of 4" in terminal_line(rec)
    # the record holds hashes and codes, never a proof text
    assert "exact a" not in json.dumps(rec) and "exact b" not in json.dumps(rec)


def test_not_obtained_leaves_the_default_result_and_says_so(monkeypatch, tmp_path, task):
    from autoeif.proof_task import apply as A
    from autoeif.target_derivative_request import markdown_lines, terminal_line

    res = _certified_stub(task)
    before = res.proof_scope
    provider = Scripted([_reply(_answer("  exact a\n", task))])
    monkeypatch.setattr(T, "check_proof", ScriptedCheck([_rejected("Lean reported errors; the generated proof does not check",
                                                                   stdout=_lean_out(task.frozen.prefix.count(b"\n"), 1, "boom"))]))
    monkeypatch.setattr(L, "_stderr_log", lambda m: None)
    out, info = A.apply_target_derivative_proof_assist(res, _spec(QUANTILE), provider, out_dir=tmp_path,
                                                       options=L.LoopOptions(max_rounds=3))
    assert out.proof_scope is before and not info.outcome.accepted
    rec = out.target_derivative_request
    assert rec["status"] == "NOT_OBTAINED" and rec["fallback"] is True and rec["origin"] == "proof_task"
    assert rec["reason"].startswith("target-derivative proof requested from openai_compatible_api/fake-model, "
                                    "not obtained after 3 rounds: ")
    assert "boom" in rec["reason"]
    assert "NOT obtained" in "\n".join(markdown_lines(rec)) and "- round 3: NOT_ACCEPTED" in "\n".join(markdown_lines(rec))
    assert terminal_line(rec).startswith("[target-derivative proof requested from") and "unchanged]" in terminal_line(rec)


def test_no_model_is_asked_when_there_is_nothing_to_extend(tmp_path, task):
    from autoeif.proof_task import apply as A

    provider = Scripted([_reply("{}")])
    # already end-to-end: untouched, no record
    done = _certified_stub(task)
    import dataclasses

    done.proof_scope = dataclasses.replace(done.proof_scope, functional_derivative_lean="PROVED_BOUNDED_SCORE_PATH_CLASS")
    out, info = A.apply_target_derivative_proof_assist(done, _spec(QUANTILE), provider, out_dir=tmp_path)
    assert out is done and out.target_derivative_request is None and "already end-to-end" in info.skipped
    # no default certificate: the not-obtained line with 0 rounds
    bare = SimpleNamespace(verdict="NUMERICALLY_VERIFIED_ONLY", formal=None, proof_scope=None, target_derivative_request=None)
    out, info = A.apply_target_derivative_proof_assist(bare, _spec(QUANTILE), provider, out_dir=tmp_path)
    assert "not obtained after 0 rounds: the default certificate was not obtained" in out.target_derivative_request["reason"]
    # an uncovered spec
    from autoeif.spec import ProblemSpec

    variance = ProblemSpec.from_dict(json.loads((Path(__file__).resolve().parents[1] / "examples/specs/variance.json").read_text()))
    out, info = A.apply_target_derivative_proof_assist(_certified_stub(task), variance, provider, out_dir=tmp_path)
    assert "not covered by a statement template" in out.target_derivative_request["reason"]
    assert not provider.prompts


# ---------------------------------------------------------------------------
# provider config: the optional sampling fields leave the default request unchanged
# ---------------------------------------------------------------------------
def test_temperature_and_seed_are_optional_and_do_not_change_the_default_request(monkeypatch):
    seen = {}

    class Conn:
        def __init__(self, *a, **k):
            pass

        def connect(self):
            self.sock = SimpleNamespace(fileno=lambda: -1, settimeout=lambda t: None)

        def request(self, method, path, body=None, headers=None):
            seen["body"] = json.loads(body)

        def getresponse(self):
            raise OSError("stop here")

        def close(self):
            pass
    monkeypatch.setattr(providers.http.client, "HTTPConnection", Conn)
    monkeypatch.setenv("K", KEY)

    def body(**fields):
        cfg = providers.ProviderConfig("openai_compatible_api", "m", api_base_url="http://127.0.0.1:1/v1",
                                       api_key_env="K", **fields)
        cfg.validate()
        with pytest.raises(providers.ProviderTransportError):
            providers._api_transport(cfg, "p", None)
        return seen["body"], cfg
    default, cfg0 = body()
    assert default["temperature"] == 0 and default["seed"] == 0
    tuned, cfg1 = body(temperature=0.6, seed=7)
    assert tuned["temperature"] == 0.6 and tuned["seed"] == 7
    assert cfg0.sha256 != cfg1.sha256 and "temperature" not in json.dumps({k: v for k, v in cfg0.__dict__.items() if v is not None and v is not False})
    for bad in (dict(temperature=3), dict(temperature=-1), dict(seed=-1), dict(seed=1.5)):
        with pytest.raises(providers.ProviderLimit):
            providers.ProviderConfig("openai_compatible_api", "m", api_base_url="http://127.0.0.1:1/v1",
                                     api_key_env="K", **bad).validate()
    with pytest.raises(providers.ProviderNotRun, match="apply only to openai_compatible_api"):
        providers.ProviderConfig("local_llama", "Llama-x", local_base_url="http://127.0.0.1:1/v1", seed=1).validate()


# ---------------------------------------------------------------------------
# through the CLI, behind the real openai_compatible_api provider (fake server, synthetic key)
# ---------------------------------------------------------------------------
from test_assist_api_provider import FakeChatServer, _all_bytes, _completion  # noqa: E402


@pytest.fixture
def chat_server():
    servers = []

    def start(respond):
        server = FakeChatServer(respond)
        servers.append(server)
        return server
    yield start
    for server in servers:
        server.close()


def _provider_file(tmp_path, base_url, **config):
    path = tmp_path / "assist-provider.json"
    path.write_text(json.dumps({
        "config": {"provider": "openai_compatible_api", "requested_model": "served-model-1",
                   "api_base_url": base_url, "api_key_env": "AUTOEIF_TEST_API_KEY", "max_calls": 12,
                   "max_prompt_bytes": 900000, "max_output_bytes": 400000,
                   "max_total_output_bytes": 4000000, **config},
        "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}))
    return path


@pytest.fixture
def certified_default(monkeypatch):
    """The default pipeline reports a VERIFIED certificate (the runner is replaced by a stand-in that
    writes the file it was given and hashes it exactly as the real one does)."""
    from autoeif import pipeline
    from autoeif.formal.runner import LeanResult, type_witness

    def fake(source, theorem, path, *, expected_type=None, **kwargs):
        text = source + (type_witness(theorem, expected_type) if expected_type else "")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
        import hashlib
        return LeanResult(status="VERIFIED", theorem=theorem, artifact_path=str(path), candidate_bound=True,
                          derivative_bound=True, contained=True, containment="bwrap",
                          axioms=["propext", "Classical.choice", "Quot.sound"], type_checked=True,
                          expected_type=expected_type or "",
                          certificate_sha=hashlib.sha256(text.encode()).hexdigest())
    monkeypatch.setattr(pipeline, "check_artifact", fake)


def _derive(tmp_path, name, *extra):
    from autoeif.cli import main

    spec = tmp_path / "spec.json"
    spec.write_text((Path(__file__).resolve().parents[1] / "examples/specs/quantile_estimating_equation.json").read_text())
    out = tmp_path / name
    return main(["derive-report", "--spec", str(spec), "--out-dir", str(out), "--format", "json", *extra]), out


def test_the_transport_trims_a_string_field_so_the_region_starts_with_a_comment_line(tmp_path, monkeypatch, chat_server):
    """Why the output contract asks for `-- region` first: every provider reply goes through `_public_text`, which
    strips the whitespace at both ends of every JSON string, i.e. the indentation of a tactic block's first line."""
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    region = "-- region\n  constructor\n  · simp\n"
    bare = "  constructor\n  · simp\n"
    server = chat_server(lambda request: (200, _completion(json.dumps({"proof_region": region})), 0))
    cfg = providers.ProviderConfig("openai_compatible_api", "m", api_base_url=server.base_url, api_key_env="AUTOEIF_TEST_API_KEY")
    client = providers.RuntimeProvider(cfg, providers.ProviderLedger(tmp_path / "l.jsonl"), providers.ProviderPaths(tmp_path))
    got = json.loads(client.request("p").final_text)["proof_region"]
    assert got == region.strip() and got.startswith("-- region\n  constructor")        # the inner indentation survives
    server2 = chat_server(lambda request: (200, _completion(json.dumps({"proof_region": bare})), 0))
    cfg2 = providers.ProviderConfig("openai_compatible_api", "m", api_base_url=server2.base_url, api_key_env="AUTOEIF_TEST_API_KEY")
    client2 = providers.RuntimeProvider(cfg2, providers.ProviderLedger(tmp_path / "l2.jsonl"), providers.ProviderPaths(tmp_path))
    assert json.loads(client2.request("p").final_text)["proof_region"] == "constructor\n  · simp"   # the first indent is gone


def test_cli_accepts_on_a_lean_pass_and_records_hashes_only(tmp_path, monkeypatch, capsys, chat_server, certified_default):
    task = _task(QUANTILE)
    replies = iter([_completion(_answer(SORRY_REGION, task)), _completion(_answer("  exact distinctive_wrong_proof_text\n", task)),
                    _completion(_answer("  exact distinctive_good_proof_text\n", task))])
    server = chat_server(lambda request: (200, next(replies), 0))
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.setattr(L, "_stderr_log", lambda m: None)
    pl = task.frozen.prefix.count(b"\n")
    real = T.check_proof
    stub = ScriptedCheck([None, _rejected(stdout=_lean_out(pl, 1, "unknown identifier\n⊢ False")), _accepted()])

    def check(*a, **k):
        if not stub.calls:
            stub.calls.append(Path(a[1]).read_bytes())
            return real(*a, **k)            # the `sorry` goes through the REAL check (refused before any compile)
        return stub(*a, **k)
    monkeypatch.setattr(T, "check_proof", check)
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)), "--target-derivative-proof-assist",
                        "--max-proof-rounds", "5", "--require-end-to-end")
    streams = capsys.readouterr()
    assert code == 0, streams.err
    assert len(server.requests) == 3
    report = json.loads((out / "report.json").read_text())
    assert report["assisted"] is True and report["provenance"]["proof_body"] == "proposal"
    assert report["provenance"]["candidate"] == "kernel"
    req = report["target_derivative_request"]
    assert req["status"] == "OBTAINED" and req["assist"]["rounds_used"] == 3
    assert report["proof_scope"]["functional_derivative_lean"] == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert "proof_body: proposal" in (out / "report.md").read_text()
    # the third prompt carries the second round's Lean error relative to the region, and the previous region
    third = server.requests[2]["body"]["messages"][-1]["content"]
    assert "proof-region line 1" in third and "distinctive_wrong_proof_text" in third
    # hashes only in the assist records; one row per round; the slot is new
    rows = [json.loads(line) for line in (out / "assist-records.jsonl").read_text().splitlines()]
    assert [r["slot"] for r in rows] == ["target_derivative_proof"] * 3
    assert [r["accepted"] for r in rows] == [False, False, True]
    assert all(r["prompt_sha256"] and r["round"] == i + 1 for i, r in enumerate(rows))
    assert "distinctive_good_proof_text" not in (out / "assist-records.jsonl").read_text()
    assert rows[0]["check_outcomes"]["failure_category"] == "MODEL_INCORRECT"
    # the proof texts live only in the round directories (and the provider ledger), never in the key's company
    assert "distinctive_good_proof_text" in (out / "lean" / "target-derivative-proof-task" / "loop" / "round-03" / "region.lean").read_text()
    for blob in (_all_bytes(out), (tmp_path / "ledger.jsonl").read_bytes(), streams.out.encode(), streams.err.encode()):
        assert KEY.encode() not in blob
    assert server.requests[0]["headers"]["Authorization"] == "Bearer " + KEY


def test_cli_never_succeeding_leaves_the_default_result_and_exit_code(tmp_path, monkeypatch, capsys, chat_server, certified_default):
    task = _task(QUANTILE)
    server = chat_server(lambda request: (200, _completion(_answer("  exact nope\n", task)), 0))
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.setattr(L, "_stderr_log", lambda m: None)
    monkeypatch.setattr(T, "check_proof", ScriptedCheck([_rejected()]))
    ref_code, ref = _derive(tmp_path, "reference")
    capsys.readouterr()
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)), "--target-derivative-proof-assist",
                        "--max-proof-rounds", "2")
    streams = capsys.readouterr()
    assert code == ref_code and len(server.requests) == 2
    base, rep = json.loads((ref / "report.json").read_text()), json.loads((out / "report.json").read_text())
    assert rep["verdict"] == base["verdict"] and rep["candidate"]["sha256"] == base["candidate"]["sha256"]
    assert rep["proof_scope"] == base["proof_scope"]
    assert rep.get("assisted") is None
    line = ("target-derivative proof requested from openai_compatible_api/served-model-1, not obtained after 2 "
            "rounds: ")
    assert line in streams.err and line in (out / "report.md").read_text()
    assert rep["target_derivative_request"]["status"] == "NOT_OBTAINED"
    # --require-end-to-end exits exactly as it does without the option
    code2, _ = _derive(tmp_path, "assisted2", "--assist", "--assist-provider-config",
                       str(_provider_file(tmp_path, server.base_url)), "--target-derivative-proof-assist",
                       "--max-proof-rounds", "1", "--require-end-to-end")
    ref2, _ = _derive(tmp_path, "reference2", "--require-end-to-end")
    assert code2 == ref2 == 23
    for blob in (_all_bytes(out), (tmp_path / "ledger.jsonl").read_bytes(), streams.out.encode(), streams.err.encode()):
        assert KEY.encode() not in blob


def test_cli_malformed_json_from_the_server_is_a_failed_round_not_a_crash(tmp_path, monkeypatch, capsys, chat_server, certified_default):
    server = chat_server(lambda request: (200, _completion("this is not JSON " + KEY), 0))
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.setattr(L, "_stderr_log", lambda m: None)
    check = ScriptedCheck([_accepted()])
    monkeypatch.setattr(T, "check_proof", check)
    code, out = _derive(tmp_path, "assisted", "--assist", "--assist-provider-config",
                        str(_provider_file(tmp_path, server.base_url)), "--target-derivative-proof-assist",
                        "--max-proof-rounds", "3")
    streams = capsys.readouterr()
    assert code == 0 and not check.calls and len(server.requests) == 3
    rounds = json.loads((out / "report.json").read_text())["target_derivative_request"]["assist"]["rounds"]
    assert [r["outcome"] for r in rounds] == ["MALFORMED_REPLY"] * 3
    for blob in (_all_bytes(out), (tmp_path / "ledger.jsonl").read_bytes(), streams.out.encode(), streams.err.encode()):
        assert KEY.encode() not in blob


def test_cli_flag_conflicts_and_usage_errors(tmp_path, capsys, chat_server):
    from autoeif.cli import main

    server = chat_server(lambda request: (500, {}, 0))
    config = _provider_file(tmp_path, server.base_url)
    spec = str(Path(__file__).resolve().parents[1] / "examples/specs/quantile_estimating_equation.json")
    base = ["derive-report", "--spec", spec, "--out-dir", str(tmp_path / "o")]
    assert main(base + ["--target-derivative-proof-assist"]) == 2
    assert "requires --assist" in capsys.readouterr().err
    assert main(base + ["--max-proof-rounds", "3"]) == 2
    assert "require --target-derivative-proof-assist" in capsys.readouterr().err
    assist = ["--assist", "--assist-provider-config", str(config), "--target-derivative-proof-assist"]
    assert main(base + assist + ["--max-proof-rounds", "21"]) == 2
    assert "1..20" in capsys.readouterr().err
    assert main(base + assist + ["--proof-loop-wall-s", "5"]) == 2
    assert main(base + assist + ["--prove-target-derivative"]) == 2
    proof = tmp_path / "P.lean"
    proof.write_text("x")
    assert main(base + assist + ["--target-derivative-proof", str(proof)]) == 2
    assert not server.requests
    # a call cap below the round budget is warned about
    low = _provider_file(tmp_path, server.base_url, max_calls=2)
    from autoeif.cli import _proof_loop_options

    ns = SimpleNamespace(target_derivative_proof_assist=True, max_proof_rounds=6, proof_loop_wall_s=None,
                         prove_target_derivative=False, target_derivative_proof=None)
    from autoeif.execution_cli import _provider

    options = _proof_loop_options(ns, _provider(str(low), "deterministic-first"))
    assert options.max_rounds == 6 and "max_calls=2" in capsys.readouterr().err


def test_execute_cli_flag_conflicts(tmp_path, capsys, chat_server):
    from autoeif.cli import main

    server = chat_server(lambda request: (500, {}, 0))
    config = _provider_file(tmp_path, server.base_url)
    spec = str(Path(__file__).resolve().parents[1] / "examples/specs/quantile_estimating_equation.json")
    assert main(["execute", "--spec", spec, "--target-derivative-proof-assist"]) == 2          # deterministic-only
    assert main(["execute", "--spec", spec, "--mode", "deterministic-first", "--provider-config", str(config),
                 "--max-proof-rounds", "3"]) == 2
    assert main(["execute", "--spec", spec, "--mode", "deterministic-first", "--provider-config", str(config),
                 "--target-derivative-proof-assist", "--rewrite"]) == 2
    assert main(["execute", "--spec", spec, "--mode", "deterministic-first", "--provider-config", str(config),
                 "--target-derivative-proof-assist", "--max-proof-rounds", "0"]) == 2
    assert not server.requests


def test_execute_runs_the_loop_and_labels_the_result(tmp_path, monkeypatch, capsys, chat_server, certified_default):
    from autoeif.cli import main

    task = _task(QUANTILE)
    server = chat_server(lambda request: (200, _completion(_answer("  exact distinctive_good_proof_text\n", task)), 0))
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    monkeypatch.setattr(L, "_stderr_log", lambda m: None)
    monkeypatch.setattr(T, "check_proof", ScriptedCheck([_accepted()]))
    spec = Path(__file__).resolve().parents[1] / "examples/specs/quantile_estimating_equation.json"
    out = tmp_path / "ex"
    code = main(["execute", "--spec", str(spec), "--mode", "deterministic-first", "--provider-config",
                 str(_provider_file(tmp_path, server.base_url)), "--target-derivative-proof-assist",
                 "--max-proof-rounds", "3", "--out-dir", str(out)])
    streams = capsys.readouterr()
    record = json.loads(streams.out)
    assert code == 0 and record["status"] == "FORMALLY_VERIFIED"
    assert record["assisted"] is True and record["provenance"]["proof_body"] == "proposal"
    assert record["provider_calls"] == 1 and [a["stage"] for a in record["attempts"]][-1] == "target_derivative_proof_round_1"
    assert record["result"]["target_derivative_request"]["status"] == "OBTAINED"
    rows = [json.loads(line) for line in (out / "assist-records.jsonl").read_text().splitlines()]
    assert rows[0]["slot"] == "target_derivative_proof" and rows[0]["accepted"] is True
    assert KEY not in streams.out + streams.err


# ---------------------------------------------------------------------------
# real Lean, one kind: a `sorry`, a wrong proof, then a proof that passes
# ---------------------------------------------------------------------------
@lean_available
def test_real_lean_loop_sorry_wrong_then_a_passing_proof(tmp_path, monkeypatch, capsys, chat_server):
    from autoeif.cli import main

    task = _task(QUANTILE)
    wrong = ("  constructor\n  · simp\n  · intro g s hrep cM hcMpos hcbdd hcmeas hcsint hcszero\n"
             "    exact absurd hA0 (by simp)\n")
    good = (FIX / f"{QUANTILE}.region.lean").read_text(encoding="utf-8")        # a fixture, used inside TESTS only
    # The transport trims the whitespace at the start of a string field, so a region starts with a comment line
    # (the prompt's output contract), which keeps the indentation of the first real line.
    replies = iter([_completion(_answer("-- region\n" + SORRY_REGION, task)),
                    _completion(_answer("-- region\n" + wrong, task)),
                    _completion(_answer("-- region\n" + good, task))])
    server = chat_server(lambda request: (200, next(replies), 0))
    monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
    spec = Path(__file__).resolve().parents[1] / "examples/specs/quantile_estimating_equation.json"
    out = tmp_path / "out"
    code = main(["derive-report", "--spec", str(spec), "--out-dir", str(out), "--format", "json", "--assist",
                 "--assist-provider-config", str(_provider_file(tmp_path, server.base_url, wall_s=600)),
                 "--target-derivative-proof-assist", "--max-proof-rounds", "4", "--require-end-to-end"])
    streams = capsys.readouterr()
    assert code == 0, streams.err[-2000:]
    report = json.loads((out / "report.json").read_text())
    assert report["target_derivative_request"]["assist"]["rounds_used"] == 3
    assert report["proof_scope"]["functional_derivative_lean"] == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert report["provenance"]["proof_body"] == "proposal"
    second = server.requests[2]["body"]["messages"][-1]["content"]
    assert re.search(r"error at proof-region line \d+, column \d+", second), second[-3000:]
    assert KEY.encode() not in _all_bytes(out)
