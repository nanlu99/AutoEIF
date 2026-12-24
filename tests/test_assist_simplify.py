"""Simplify: ask for a shorter form of the kernel's certified candidate.

Every provider below is a transport double; no model is called. Except for the
Lean-backed test at the end, Lean is stood in for exactly as in
``test_assist_labels_records``: a checked result whose independent numerical
checks passed is given a FORMALLY_VERIFIED verdict with a COMPILED_DERIVATIVE
basis, which the unchanged ``execution._certified`` then reads. A result that
fails the numerical checks is never stood in for, so a wrong formula stays
uncertified. Nothing here changes the selection rule, the status or the exit.

To have a certified AutoEIF candidate with a strictly shorter equal form, the
stand-in kernel emits ``φ + Y - Y`` (the real kernel's φ, padded); the real
φ is then a shorter form of it.
"""
from __future__ import annotations

import json
from fractions import Fraction

import pytest

from autoeif import assist_records
from autoeif.execution import SIMPLIFY_PROMPT_VERSION, _node_count, _sha, candidate_task, execute
from autoeif.execution_cli import _execution_exit
from autoeif.ir import Add, Const, Mul, Obs, candidate_hash, raw_to_json
from autoeif.pipeline import Verdict, run
from autoeif.runtime_providers import ProviderReply
from autoeif.spec import ProblemSpec

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}


def _spec():
    return ProblemSpec.from_dict(MEAN)


class _Scope:
    def to_dict(self):
        return {"certification_basis": "COMPILED_DERIVATIVE", "tangent_connection": "STRUCTURAL"}


def _padded(node):
    return Add((node, Obs("Y"), Mul((Const(Fraction(-1)), Obs("Y")))))


def _stand_in(monkeypatch, *, certify_baseline=True, certify_proposals=True, pad=True, withhold=False):
    """Patch ``execution.run``: formal layer skipped, Lean stood in (see module doc)."""
    from autoeif import execution
    real_run = execution.run

    def forced(spec, **kwargs):
        options = {**kwargs, "skip_formal": True}
        proposal = "candidate_override" in kwargs
        if not proposal and pad and "proof_proposal" not in kwargs:
            kernel = real_run(spec, skip_formal=True)
            options["candidate_override"] = _padded(kernel.candidate_node)
        result = real_run(spec, **options)
        if withhold and not proposal:
            result.candidate_withheld = {"status": "WITHHELD", "reason_codes": ["SYNTHETIC_WITHHELD"]}
        if (certify_proposals if proposal else certify_baseline) and result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY:
            result.verdict, result.proof_scope = Verdict.FORMALLY_VERIFIED, _Scope()
        return result
    monkeypatch.setattr(execution, "run", forced)


class Provider:
    """Answers each prompt with ``respond(task, prompt)``; records every prompt."""

    def __init__(self, respond):
        self.respond = respond
        self.prompts = []

    @property
    def calls(self):
        return len(self.prompts)

    def request(self, prompt, **kwargs):
        self.prompts.append(prompt)
        reply = self.respond(json.loads(prompt.split("\n", 1)[1]), prompt)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return ProviderReply("test-double", "PROPOSAL_RETURNED", text, requested_model="unit-test-double")


def _kernel_node():
    return run(_spec(), skip_formal=True).candidate_node


def _shorter(task, prompt):
    return {"task_sha256": task["task_sha256"], "candidate_ir": json.loads(raw_to_json(_kernel_node()))}


def _wrong(task, prompt):
    return {"task_sha256": task["task_sha256"], "candidate_ir": json.loads(raw_to_json(Const(Fraction(7))))}


def _malformed(task, prompt):
    return "A shorter form is Y minus its mean."


def _other_task(task, prompt):
    return dict(_shorter(task, prompt), task_sha256="0" * 64)


def _same(task, prompt):
    return {"task_sha256": task["task_sha256"], "candidate_ir": task["candidate_ir"]}


def _run(tmp_path, respond, **options):
    provider = Provider(respond)
    answer = execute(_spec(), mode="deterministic-first", provider=provider, artifact_dir=tmp_path,
                     deterministic_proof_attempts=0, **options)
    return answer, provider


def test_certified_shorter_form_is_reported_second(tmp_path, monkeypatch):
    _stand_in(monkeypatch)
    plain, quiet = _run(tmp_path / "plain", _shorter)
    answer, provider = _run(tmp_path / "simplify", _shorter, simplify=True)
    record, before = answer.to_dict(), plain.to_dict()
    assert quiet.calls == 0 and "simplified" not in before
    # The kernel's certified φ stays the headline: result, status, exit and label.
    kernel_sha = before["result"]["candidate"]["sha256"]
    assert record["result"]["candidate"]["sha256"] == kernel_sha == answer.selected.candidate_sha
    assert record["status"] == before["status"] == "FORMALLY_VERIFIED"
    assert _execution_exit(record) == _execution_exit(before)
    assert answer.selected_stage == "deterministic"
    assert record["assisted"] is False and record["provenance"]["candidate"] == "kernel"
    # The shorter form, also certified, with its own hash.
    simplified = record["simplified"]
    shorter = simplified["shorter_form"]
    assert simplified["status"] == "SHORTER_FORM_CERTIFIED" and simplified["reason_code"] is None
    assert simplified["prompt_version"] == SIMPLIFY_PROMPT_VERSION == "runtime_simplify_v1"
    assert simplified["kernel"] == {"candidate_sha256": kernel_sha, "result_stage": "deterministic",
                                    "node_count": _node_count(_padded(_kernel_node()))}
    assert shorter["label"] == "shorter form, also certified"
    assert shorter["candidate_sha256"] == candidate_hash(_kernel_node()) != kernel_sha
    assert shorter["node_count"] == _node_count(_kernel_node()) < shorter["kernel_node_count"]
    assert shorter["certified"] is True and shorter["certification_basis"] == "COMPILED_DERIVATIVE"
    assert shorter["result_stage"] == "simplify_0" and simplified["attempt_stages"] == ["simplify_0"]
    assert shorter["provenance"] == {"problem": "user", "candidate": "proposal:simplify", "proof_body": "kernel"}
    assert shorter["assisted"] is True
    checked = next(row for row in record["attempts"] if row["stage"] == "simplify_0" and "result" in row)
    assert checked["result"]["candidate"]["sha256"] == shorter["candidate_sha256"]
    assert checked["result"]["compiled_derivative"]["sha256"] == record["result"]["compiled_derivative"]["sha256"]
    assert checked["simplify"] == {"node_count": shorter["node_count"], "kernel_node_count": shorter["kernel_node_count"],
                                   "shorter": True, "certified": True}
    # One request: the dedicated versioned prompt with the kernel's φ.
    assert provider.calls == simplified["provider_calls"] == record["provider_calls"] == 1
    prompt = provider.prompts[0]
    assert prompt.startswith("AutoEIF runtime_simplify_v1. ")
    task = json.loads(prompt.split("\n", 1)[1])
    assert task == candidate_task(answer.selected)
    assert candidate_hash(_padded(_kernel_node())) == kernel_sha
    # Assist record: one simplify row, accepted as the reported shorter form.
    rows = assist_records.execution_rows(record, problem_sha256=_sha({"p": 1}),
                                         proposer=assist_records.proposer_of(provider), commit="test")
    assert [(row["stage"], row["slot"], row["prompt_version"], row["accepted"], row["certified"])
            for row in rows] == [("simplify_0", "simplify", "runtime_simplify_v1", True, True)]


@pytest.mark.parametrize("respond,category", [
    (_wrong, "MODEL_INCORRECT"), (_malformed, "MODEL_MALFORMED"), (_other_task, "MODEL_BINDING_ERROR")],
    ids=["wrong_formula", "malformed", "different_task_hash"])
def test_uncertified_proposal_is_recorded_not_shown(tmp_path, monkeypatch, respond, category):
    _stand_in(monkeypatch)
    plain, _ = _run(tmp_path / "plain", respond)
    answer, provider = _run(tmp_path / "simplify", respond, simplify=True)
    record, before = answer.to_dict(), plain.to_dict()
    simplified = record["simplified"]
    assert simplified["status"] == "NO_SHORTER_FORM_CERTIFIED" and simplified["shorter_form"] is None
    # Budget: max_proposals (default 2) requests, each recorded as an attempt.
    assert provider.calls == simplified["provider_calls"] == 2
    assert simplified["attempt_stages"] == ["simplify_0", "simplify_1"]
    stages = [row["stage"] for row in record["attempts"]]
    assert stages.count("simplify_0") == stages.count("simplify_1") == 2
    assert record["attempts"][-1]["failure_category"] == category
    assert record["status"] == before["status"]
    assert record["result"]["candidate"]["sha256"] == before["result"]["candidate"]["sha256"]
    assert _execution_exit(record) == _execution_exit(before) == 0
    assert record["assisted"] is False
    rows = assist_records.execution_rows(record, problem_sha256=None, proposer={"provider": "x"}, commit="t")
    assert [(row["slot"], row["accepted"], row["certified"]) for row in rows] == [("simplify", False, False)] * 2


def test_certified_but_not_shorter_is_not_reported(tmp_path, monkeypatch):
    _stand_in(monkeypatch, pad=False)
    answer, provider = _run(tmp_path, _same, simplify=True, max_proposals=1)
    record = answer.to_dict()
    assert provider.calls == 1
    assert record["simplified"]["status"] == "NO_SHORTER_FORM_CERTIFIED"
    assert record["simplified"]["shorter_form"] is None
    checked = record["attempts"][-1]
    assert checked["simplify"]["certified"] is True and checked["simplify"]["shorter"] is False


def test_uncertified_baseline_is_not_simplified_and_ordinary_path_applies(tmp_path, monkeypatch):
    _stand_in(monkeypatch, certify_baseline=False, certify_proposals=False)
    answer, provider = _run(tmp_path, _same, simplify=True)
    record = answer.to_dict()
    assert record["simplified"]["status"] == "NOT_ELIGIBLE"
    assert record["simplified"]["reason_code"] == "BASELINE_NOT_CERTIFIED"
    assert record["simplified"]["provider_calls"] == 0
    assert provider.calls >= 1
    assert all(prompt.startswith("AutoEIF runtime_proposal_v1. ") for prompt in provider.prompts)
    assert not any(row["stage"].startswith("simplify_") for row in record["attempts"])
    assert record["status"] == "NUMERICALLY_VERIFIED_ONLY"


def test_withheld_baseline_is_never_put_into_a_prompt(tmp_path, monkeypatch):
    _stand_in(monkeypatch, withhold=True)

    def refuse(task, prompt):
        raise AssertionError("a withheld candidate reached a prompt")
    answer, provider = _run(tmp_path, refuse, simplify=True)
    simplified = answer.to_dict()["simplified"]
    assert provider.calls == 0
    assert (simplified["status"], simplified["reason_code"]) == ("NOT_ELIGIBLE", "CANDIDATE_WITHHELD")
    assert "candidate_ir" not in json.dumps(simplified)


def _mar_mean_run(tmp_path, monkeypatch, respond, **options):
    from autoeif import execution
    real_run = execution.run

    def forced(spec, **kwargs):
        result = real_run(spec, **{**kwargs, "skip_formal": True, "skip_continuous": True})
        if result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY:
            result.verdict, result.proof_scope = Verdict.FORMALLY_VERIFIED, _Scope()
        return result
    monkeypatch.setattr(execution, "run", forced)
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R", "covariate": "Z"},
        "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]}})
    provider = Provider(respond)
    answer = execute(spec, mode="deterministic-first", provider=provider, artifact_dir=tmp_path,
                     simplify=True, deterministic_proof_attempts=0, **options)
    return answer, provider


def test_nuisance_named_candidate_is_offered_through_the_registered_functions_task(tmp_path, monkeypatch):
    # The registered-functions format (task schema v2) makes a nuisance-named
    # φ eligible; the reply decodes against that task's registry only.
    answer, provider = _mar_mean_run(tmp_path, monkeypatch, _same, max_proposals=1)
    simplified = answer.to_dict()["simplified"]
    assert provider.calls == 1
    task = json.loads(provider.prompts[0].split("\n", 1)[1])
    assert task["schema"] == "autoeif_candidate_task_v2" and task["registered_functions"]
    assert simplified["status"] == "NO_SHORTER_FORM_CERTIFIED"
    checked = answer.attempts[-1]
    assert checked["simplify"]["certified"] is True and checked["simplify"]["shorter"] is False


def test_candidate_outside_the_proposal_format_is_not_eligible(tmp_path, monkeypatch):
    from autoeif import execution

    def outside(result):
        raise ValueError("EventCondExp is outside the raw replay vocabulary")
    monkeypatch.setattr(execution, "candidate_task", outside)
    _stand_in(monkeypatch)
    answer, provider = _run(tmp_path, _same, simplify=True)
    simplified = answer.to_dict()["simplified"]
    assert provider.calls == 0
    assert (simplified["status"], simplified["reason_code"]) == ("NOT_ELIGIBLE", "NO_CLOSED_RAW_REPLAY_ENCODING")
    assert "raw replay vocabulary" in simplified["reason"]


def test_budget_counts_against_max_proposals(tmp_path, monkeypatch):
    _stand_in(monkeypatch)
    one, provider = _run(tmp_path / "one", _wrong, simplify=True, max_proposals=1)
    assert provider.calls == 1 and one.simplified["attempt_stages"] == ["simplify_0"]
    none, provider = _run(tmp_path / "zero", _wrong, simplify=True, max_proposals=0)
    assert provider.calls == 0
    assert (none.simplified["status"], none.simplified["reason_code"]) == ("NOT_RUN", "PROPOSAL_BUDGET_ZERO")


def test_without_the_flag_nothing_is_asked_and_the_flag_needs_deterministic_first(tmp_path, monkeypatch):
    _stand_in(monkeypatch)
    answer, provider = _run(tmp_path / "off", _shorter)
    assert provider.calls == 0 and answer.simplified is None and "simplified" not in answer.to_dict()
    with pytest.raises(ValueError, match="deterministic-first"):
        execute(_spec(), artifact_dir=tmp_path / "only", simplify=True)
    with pytest.raises(ValueError, match="deterministic-first"):
        execute(_spec(), mode="candidate-proposal-track", provider=Provider(_same),
                artifact_dir=tmp_path / "track", simplify=True)
    with pytest.raises(ValueError, match="boolean"):
        execute(_spec(), mode="deterministic-first", provider=Provider(_same),
                artifact_dir=tmp_path / "type", simplify=1)


def test_cli_simplify_exit_unchanged_and_shorter_form_named_second(tmp_path, monkeypatch, capsys):
    from autoeif import execution_cli
    from autoeif.cli import main
    _stand_in(monkeypatch)
    monkeypatch.setattr(execution_cli, "_provider", lambda path, mode: Provider(_shorter))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    base = ["execute", "--spec", str(spec), "--mode", "deterministic-first", "--provider-config", "unused"]
    plain = main(base + ["--out-dir", str(tmp_path / "plain")])
    before = json.loads(capsys.readouterr().out)
    code = main(base + ["--simplify", "--out-dir", str(tmp_path / "simplify")])
    captured = capsys.readouterr()
    record = json.loads(captured.out)
    assert code == plain == 0
    assert "simplified" not in before
    assert record["result"]["candidate"]["sha256"] == before["result"]["candidate"]["sha256"]
    shorter = record["simplified"]["shorter_form"]
    assert f"shorter form, also certified: {shorter['candidate_sha256']}" in captured.err
    assert f"AutoEIF's candidate {record['result']['candidate']['sha256']}" in captured.err
    rows = assist_records.read(tmp_path / "simplify" / "assist-records.jsonl")
    assert [(row["slot"], row["accepted"]) for row in rows] == [("simplify", True)]
    # --simplify without deterministic-first is a usage error (2), before any run.
    only = main(["execute", "--spec", str(spec), "--simplify", "--out-dir", str(tmp_path / "only")])
    assert only == 2 and json.loads(capsys.readouterr().out)["status"] == "INVALID_INPUT"
    both = main(base + ["--simplify", "--rewrite", "--out-dir", str(tmp_path / "both")])
    assert both == 2 and "--rewrite" in json.loads(capsys.readouterr().out)["reason"]


def test_execute_request_carries_simplified_scalar_and_refuses_native(tmp_path, monkeypatch):
    from autoeif import request_execution as runtime
    _stand_in(monkeypatch)
    provider = Provider(_shorter)
    envelope = runtime.execute_request({"version": 1, "family": "scalar", "problem": MEAN}, tmp_path / "scalar",
                                       mode="deterministic-first", provider=provider, simplify=True)
    assert envelope["simplified"]["status"] == "SHORTER_FORM_CERTIFIED"
    assert envelope["simplified"] == envelope["result"]["simplified"]
    assert envelope["status"] == "FORMALLY_VERIFIED" and provider.calls == 1
    plain = runtime.execute_request({"version": 1, "family": "scalar", "problem": MEAN}, tmp_path / "plain",
                                    mode="deterministic-first", provider=Provider(_shorter))
    assert "simplified" not in plain and "simplified" not in plain["result"]
    with pytest.raises(ValueError, match="deterministic-first"):
        runtime.execute_request({"version": 1, "family": "scalar", "problem": MEAN}, tmp_path / "x", simplify=True)


def test_native_request_simplify_is_not_eligible_and_never_asked(tmp_path, monkeypatch):
    from test_request_execution import Provider as ProofProvider
    from test_request_execution import _checker, _gaussian

    from autoeif import request_execution as runtime
    _checker(monkeypatch, first="VERIFIED")
    provider = ProofProvider()
    envelope = runtime.execute_request(_gaussian(), tmp_path, mode="deterministic-first", provider=provider,
                                       simplify=True)
    assert envelope["simplified"]["status"] == "NOT_ELIGIBLE"
    assert envelope["simplified"]["reason_code"] == "NATIVE_CANDIDATE_INTERFACE_UNSUPPORTED"
    assert all("candidate_ir" not in task for task in provider.tasks)



def _derive_report(tmp_path, monkeypatch, name, respond, *extra):
    from autoeif import execution_cli
    from autoeif.cli import main
    monkeypatch.setattr(execution_cli, "_provider", lambda path, mode: Provider(respond))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    out = tmp_path / name
    code = main(["derive-report", "--spec", str(spec), "--out-dir", str(out), "--format", "json",
                 "--assist", "--assist-provider-config", "unused", *extra])
    return code, out


def test_derive_report_simplify_shows_the_shorter_form_second(tmp_path, monkeypatch, capsys):
    """derive-report --assist --simplify. Lean is stood in for by the
    certification predicate (as in test_assist_api_provider): a checked result
    whose numerical checks pass counts as certified; the report itself keeps
    the real (numerical) verdict, so the exit is 10 either way."""
    from autoeif import execution
    _stand_in(monkeypatch, certify_baseline=False, certify_proposals=False)
    monkeypatch.setattr(execution, "_certified", lambda result: result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY)
    plain_code, plain = _derive_report(tmp_path, monkeypatch, "plain", _shorter)
    code, out = _derive_report(tmp_path, monkeypatch, "simplify", _shorter, "--simplify")
    err = capsys.readouterr().err
    assert code == plain_code == 10
    before, report = (json.loads((d / "report.json").read_text()) for d in (plain, out))
    assert "simplified" not in before
    assert report["candidate"] == before["candidate"] and report["verdict"] == before["verdict"]
    form = report["simplified"]["shorter_form"]
    assert form["candidate_sha256"] == candidate_hash(_kernel_node()) != report["candidate"]["sha256"]
    md, plain_md = (out / "report.md").read_text(), (plain / "report.md").read_text()
    assert "Also certified: shorter form" not in plain_md
    head, _, tail = md.partition("## Also certified: shorter form (proposed)")
    assert tail and report["candidate"]["sha256"] not in tail.split("the result's candidate")[0]
    assert form["candidate_sha256"] in tail and "proposal:simplify" in tail
    assert f"shorter form, also certified: {form['candidate_sha256']}" in err
    record = json.loads((out / "assist-execution.json").read_text())
    assert record["simplified"]["status"] == "SHORTER_FORM_CERTIFIED"
    rows = assist_records.read(out / "assist-records.jsonl")
    assert [(row["slot"], row["accepted"]) for row in rows] == [("simplify", True)]


def test_derive_report_simplify_is_in_the_bundle_reports_too(tmp_path, monkeypatch, capsys):
    """With --bundle the bundle's report.md and report.json carry the Simplify record and
    the shorter-form section of the run without --bundle, and SHA256SUMS covers them."""
    import hashlib

    from autoeif import execution
    _stand_in(monkeypatch, certify_baseline=False, certify_proposals=False)
    monkeypatch.setattr(execution, "_certified", lambda result: result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY)
    plain_code, plain = _derive_report(tmp_path, monkeypatch, "plain", _shorter, "--simplify")
    code, bundled = _derive_report(tmp_path, monkeypatch, "bundled", _shorter, "--simplify", "--bundle")
    capsys.readouterr()
    assert code == plain_code == 10 and (bundled / "manifest.json").is_file()
    report = json.loads((bundled / "report.json").read_text())
    form = report["simplified"]["shorter_form"]
    assert form["candidate_sha256"] == candidate_hash(_kernel_node())
    assert report["simplified"] == json.loads((plain / "report.json").read_text())["simplified"]
    markdown = (bundled / "report.md").read_text()
    assert "## Also certified: shorter form (proposed)" in markdown and form["candidate_sha256"] in markdown
    assert markdown == (plain / "report.md").read_text()
    sums = dict(line.split("  ", 1)[::-1] for line in (bundled / "SHA256SUMS").read_text().splitlines() if line)
    for name in ("report.md", "report.json"):
        assert sums[name] == hashlib.sha256((bundled / name).read_bytes()).hexdigest()


def test_derive_report_simplify_requires_assist(tmp_path, capsys):
    from autoeif.cli import main
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    assert main(["derive-report", "--spec", str(spec), "--out-dir", str(tmp_path / "out"), "--simplify"]) == 2
    assert "require --assist" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()

# Real Lean (opt-in pinned gate) -------------------------------------------------

def _require_lean():
    import os

    from autoeif.formal.config import DEFAULT_CONFIG
    if os.environ.get("AUTOEIF_REQUIRE_LEAN") != "1":
        pytest.skip("opt-in: set AUTOEIF_REQUIRE_LEAN=1 (real Lean Simplify run)")
    assert DEFAULT_CONFIG.available()


@pytest.mark.formal_resource
def test_real_lean_simplify_records_and_never_changes_the_result(tmp_path):
    """The real kernel and Lean decide every Simplify proposal.

    The kernel's φ for the mean is already minimal; the certified-shorter
    path under real Lean is ``test_real_lean_certified_shorter_form``. This
    test checks,
    under real Lean, that (1) AutoEIF's own φ resubmitted is certified but
    not reported (not shorter), (2) a wrong φ′ is refuted and recorded only,
    (3) status, result and exit code equal the run without ``--simplify``.
    """
    _require_lean()
    plain = execute(_spec(), mode="deterministic-first", provider=Provider(_same), artifact_dir=tmp_path / "plain")
    before = plain.to_dict()
    assert before["status"] == "FORMALLY_VERIFIED", before["result"].get("formal_verification")
    answer, provider = None, None
    for name, respond in (("same", _same), ("wrong", _wrong)):
        provider = Provider(respond)
        answer = execute(_spec(), mode="deterministic-first", provider=provider, artifact_dir=tmp_path / name,
                         simplify=True, max_proposals=1)
        record = answer.to_dict()
        assert provider.calls == 1 and provider.prompts[0].startswith("AutoEIF runtime_simplify_v1. ")
        assert record["status"] == before["status"]
        assert record["result"]["candidate"]["sha256"] == before["result"]["candidate"]["sha256"]
        assert _execution_exit(record) == _execution_exit(before) == 0
        assert record["simplified"]["status"] == "NO_SHORTER_FORM_CERTIFIED"
        assert record["simplified"]["shorter_form"] is None
        checked = record["attempts"][-1]
        assert checked["stage"] == "simplify_0"
        if name == "same":
            assert checked["simplify"] == {"node_count": record["simplified"]["kernel"]["node_count"],
                                           "kernel_node_count": record["simplified"]["kernel"]["node_count"],
                                           "shorter": False, "certified": True}
            assert checked["result"]["formal_verification"]["status"] == "VERIFIED"
        else:
            assert checked["result"]["verdict"] == "NUMERICAL_VERIFICATION_FAILED"
            assert checked["simplify"]["certified"] is False


def _variance_spec():
    from pathlib import Path
    return ProblemSpec.from_dict(json.loads(
        (Path(__file__).resolve().parents[1] / "examples" / "specs" / "variance.json").read_text()))


@pytest.mark.formal_resource
def test_real_lean_certified_shorter_form(tmp_path):
    """Variance: the kernel's certified φ has 25 IR nodes. Two equal shorter forms:

    * ``(Y - E Y)^2 - E[(Y - E Y)^2]`` (18 nodes): equal in L2(P), but the
      generated theorem's proof fails (PROOF_FAILED). It is recorded only.
    * ``(Y - E Y)^2 - E[Y^2] + (E Y)^2`` (16 nodes): Lean certifies it. It is
      reported second, with its own hash and certificate; the kernel's φ, the
      status and the exit code stay those of the run without ``--simplify``.
    """
    from autoeif.formal.runner import STANDARD_AXIOMS
    from autoeif.ir import Expectation, Pow
    _require_lean()

    def neg(node):
        return Mul((Const(Fraction(-1)), node))
    y = Obs("Y")
    centered = Add((y, neg(Expectation(y))))
    unproved = Add((Pow(centered, 2), neg(Expectation(Pow(centered, 2)))))
    shorter = Add((Pow(centered, 2), neg(Expectation(Pow(y, 2))), Pow(Expectation(y), 2)))
    forms = iter((unproved, shorter))

    def respond(task, prompt):
        return {"task_sha256": task["task_sha256"], "candidate_ir": json.loads(raw_to_json(next(forms)))}
    spec = _variance_spec()
    plain = execute(spec, mode="deterministic-first", provider=Provider(_same), artifact_dir=tmp_path / "plain")
    before = plain.to_dict()
    provider = Provider(respond)
    answer = execute(spec, mode="deterministic-first", provider=provider, artifact_dir=tmp_path / "simplify",
                     simplify=True)
    record = answer.to_dict()
    assert before["status"] == record["status"] == "FORMALLY_VERIFIED"
    assert record["result"]["candidate"] == before["result"]["candidate"]
    assert _execution_exit(record) == _execution_exit(before) == 0
    assert record["assisted"] is before["assisted"] is False
    simplified = record["simplified"]
    assert simplified["status"] == "SHORTER_FORM_CERTIFIED" and provider.calls == 2
    assert simplified["attempt_stages"] == ["simplify_0", "simplify_1"]
    assert simplified["kernel"]["node_count"] == 25
    first = next(row for row in record["attempts"] if row["stage"] == "simplify_0" and "result" in row)
    assert first["simplify"] == {"node_count": 18, "kernel_node_count": 25, "shorter": True, "certified": False}
    assert first["result"]["formal_verification"]["status"] == "PROOF_FAILED"
    form = simplified["shorter_form"]
    assert form["result_stage"] == "simplify_1" and form["node_count"] == 16
    assert form["candidate_sha256"] == candidate_hash(shorter) != record["result"]["candidate"]["sha256"]
    checked = next(row for row in record["attempts"] if row["stage"] == "simplify_1" and "result" in row)
    formal = checked["result"]["formal_verification"]
    assert formal["status"] == "VERIFIED" and formal["type_checked"] and formal["contained"]
    assert formal["candidate_bound"] and formal["derivative_bound"] and set(formal["axioms"]) <= STANDARD_AXIOMS
    assert checked["result"]["compiled_derivative"]["sha256"] == record["result"]["compiled_derivative"]["sha256"]
    assert form["certificate"]["artifact_path"] == formal["artifact_path"]
    assert form["certificate"]["certificate_sha256"] == formal["certificate_sha256"]
    # Single candidate identity: the shorter form's displayed formula is its
    # own (the displayed formula comes from the override), never the kernel's.
    assert form["sympy"] == checked["result"]["candidate"]["sympy"]
    assert form["sympy"] != record["result"]["candidate"]["sympy"]
