"""uniform refusal record, top-level provenance label, assist record.

All three are labels and records only. They never change a verdict, a
selection or an exit code; unassisted reports stay byte-identical. Transport
doubles are not provider evaluations.
"""
from __future__ import annotations

import json
import multiprocessing
from pathlib import Path

import pytest

from autoeif import assist_provenance, assist_records, refusal
from autoeif.execution import _sha, candidate_task, execute
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}


def _spec():
    return ProblemSpec.from_dict(MEAN)


def _is_slug(code):
    return isinstance(code, str) and code and code == code.upper() and all(c.isalnum() or c == "_" for c in code)


# Refusal mapping, one case per source -----------------------------------

def test_spec_error_is_m1_spec_invalid():
    with pytest.raises(SpecError) as caught:
        ProblemSpec.from_dict({"estimand": {"kind": "no_such_estimand"},
                               "model": {"kind": "nonparametric", "observation": ["Y"]}}).validate()
    record = refusal.from_spec_error(caught.value)
    assert record["module"] == "M1" and record["reason_code"] == "SPEC_INVALID" and record["detail"]


def test_not_identified_from_a_real_adjudication(tmp_path):
    from test_adjudication import p_y1
    result = run(p_y1(), artifact_dir=tmp_path, skip_formal=True)
    assert result.verdict == Verdict.NOT_IDENTIFIED
    assert refusal.from_result(result)["module"] == "M1"
    assert refusal.from_result(result)["reason_code"] == "NOT_IDENTIFIED"


def test_witness_replay_failed_is_m1():
    record = refusal.from_report({"verdict": "WITNESS_REPLAY_FAILED", "error": "witness did not replay",
                                  "adjudication": {"structural_reason": "witness did not replay"}})
    assert record == {"module": "M1", "reason_code": "WITNESS_REPLAY_FAILED", "detail": "witness did not replay"}


def test_full_data_route_limitation_is_m1_from_a_real_run(tmp_path):
    from test_adjudication import NO_INDIVIDUAL_EFFECT, p_y1
    result = run(p_y1([NO_INDIVIDUAL_EFFECT]), artifact_dir=tmp_path, skip_formal=True)
    assert result.verdict == Verdict.DERIVATION_FAILED
    record = refusal.from_result(result)
    assert record["module"] == "M1" and record["reason_code"] == "FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED"
    assert "are not constructed, so no candidate is derived" in record["detail"]


def test_derivation_exception_is_m2_with_the_exception_type(tmp_path, monkeypatch):
    from autoeif import pipeline

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic derivation failure")
    monkeypatch.setattr(pipeline, "_build_and_derive", boom)
    result = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    assert result.verdict == Verdict.DERIVATION_FAILED
    assert refusal.from_result(result) == {"module": "M2", "reason_code": "DERIVATION_EXCEPTION_RUNTIMEERROR",
                                           "detail": "RuntimeError: synthetic derivation failure"}
    # The code is private: the serialised report is unchanged by it.
    assert "refusal" not in result.to_dict() and "refusal_code" not in json.dumps(result.to_dict())


@pytest.mark.parametrize("failing_call, code", [(1, "CANDIDATE_OUTSIDE_IR"), (2, "DERIVATIVE_OUTSIDE_IR")])
def test_constructs_outside_the_ir_are_m2_and_withheld_detail_is_redacted(tmp_path, monkeypatch, failing_call, code):
    from autoeif import pipeline
    from autoeif.ir import UnsupportedConstruct
    real = pipeline.from_sympy
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == failing_call:
            raise UnsupportedConstruct("SECRET_CANDIDATE_TERM")
        return real(*args, **kwargs)
    monkeypatch.setattr(pipeline, "from_sympy", flaky)
    result = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    assert result.verdict == Verdict.DERIVATION_FAILED and result.candidate_withheld
    record = refusal.from_result(result)
    assert record["module"] == "M2" and record["reason_code"] == code
    # Output gate: the withheld run's free text is never quoted.
    assert "SECRET_CANDIDATE_TERM" not in record["detail"]
    assert record["detail"].startswith("candidate withheld by the output gate")


def test_raw_replay_unsupported_is_m2():
    assert refusal.raw_replay_unsupported("Nuisance is outside the raw replay vocabulary") == {
        "module": "M2", "reason_code": "RAW_REPLAY_UNSUPPORTED",
        "detail": "Nuisance is outside the raw replay vocabulary"}


@pytest.mark.parametrize("report, expected", [
    ({"verdict": "REQUIRED_CHECKS_INCOMPLETE", "candidate_withheld": {"reason_codes": ["NUMERICAL_PASS", "TANGENT_NOT_CHECKED"]}},
     ("M3", "TANGENT_NOT_CHECKED")),
    ({"verdict": "CANDIDATE_NOT_EFFICIENT_FOR_MODEL", "warnings": ["not in the tangent space"]},
     ("M3", "CANDIDATE_NOT_EFFICIENT_FOR_MODEL")),
    ({"verdict": "FORMAL_VERIFICATION_UNSUPPORTED", "numerical_verification": {"status": "PASS"},
      "formal_unsupported_reason": "no encoded route"}, ("M4", "NO_PROOF_ROUTE")),
    ({"verdict": "NUMERICALLY_VERIFIED_ONLY", "numerical_verification": {"status": "PASS"},
      "formal_unsupported_reason": "no encoded route"}, ("M4", "NO_PROOF_ROUTE")),
    ({"verdict": "NUMERICALLY_VERIFIED_ONLY", "formal_verification": {"status": "UNAVAILABLE", "reason": "no lean"}},
     ("M4", "LEAN_UNAVAILABLE")),
    ({"verdict": "FORMAL_VERIFICATION_UNSUPPORTED", "numerical_verification": {"status": "ERROR", "reason": "x"}},
     ("M4", "NUMERICAL_ERROR")),
    ({"verdict": "FORMAL_VERIFICATION_UNSUPPORTED", "numerical_verification": {"status": "UNSUPPORTED"}},
     ("M4", "NUMERICAL_UNSUPPORTED")),
    ({"verdict": "FORMAL_VERIFICATION_UNSUPPORTED",
      "numerical_verification": {"status": "PASS", "incomplete_check": "WorkLimit"}}, ("M4", "NUMERICAL_INCOMPLETE_CHECK")),
    ({"verdict": "FORMAL_VERIFICATION_NOT_COMPLETED", "formal_not_completed_reason": "compile_timeout"},
     ("M4", "LEAN_NOT_COMPLETED_COMPILE_TIMEOUT")),
    ({"verdict": "FORMAL_PROOF_FAILED", "formal_verification": {"status": "PROOF_FAILED", "reason": "type mismatch"}},
     ("M4", "LEAN_PROOF_FAILED")),
    ({"verdict": "NUMERICAL_VERIFICATION_FAILED", "candidate_withheld": {"reason_codes": ["NUMERICAL_FAIL", "TANGENT_ERROR"]}},
     ("M4", "NUMERICAL_VERIFICATION_FAILED")),
    ({"verdict": "INCONSISTENT_VERIFICATION_RESULTS"}, ("M4", "INCONSISTENT_VERIFICATION_RESULTS")),
    ({"verdict": "REQUIRED_CHECKS_INCOMPLETE",
      "candidate_withheld": {"reason_codes": ["TARGET_CHECK_INCOMPLETE", "NUMERICAL_ERROR"]}},
     ("M5", "WITHHELD_TARGET_CHECK_INCOMPLETE_NUMERICAL_ERROR")),
    ({"verdict": "FORMALLY_VERIFIED", "proof_scope": {"certification_basis": "NONE"}},
     ("M5", "FORMAL_WITHOUT_CERTIFICATION_BASIS")),
    ({"verdict": "SOMETHING_NEW"}, ("M5", "UNCLASSIFIED_VERDICT_SOMETHING_NEW")),
])
def test_report_forms_map_to_one_record(report, expected):
    record = refusal.from_report(report)
    assert (record["module"], record["reason_code"]) == expected
    assert set(record) == {"module", "reason_code", "detail"} and _is_slug(record["reason_code"])
    assert len(record["detail"]) <= refusal.DETAIL_LIMIT


@pytest.mark.parametrize("basis", ["COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE"])
def test_a_certified_result_has_no_refusal(basis):
    assert refusal.from_report({"verdict": "FORMALLY_VERIFIED", "proof_scope": {"certification_basis": basis}}) is None


def test_withheld_detail_names_codes_only_and_detail_is_bounded():
    record = refusal.from_report({"verdict": "DERIVATION_FAILED", "error": "SECRET " * 200,
                                  "candidate_withheld": {"reason_codes": ["NUMERICAL_NOT_RUN"]}})
    assert record["detail"] == "candidate withheld by the output gate; reason codes: NUMERICAL_NOT_RUN"
    assert len(refusal.refusal("M4", "X", "y" * 1000)["detail"]) == refusal.DETAIL_LIMIT
    with pytest.raises(ValueError):
        refusal.refusal("M6", "X")


def test_skipped_formal_run_is_a_disabled_check(tmp_path):
    result = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    assert result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert refusal.from_result(result)["reason_code"] == "FORMAL_CHECKING_DISABLED"


@pytest.mark.parametrize("native, expected", [
    ({"status": "CONDITIONAL_CERTIFICATE"}, None),
    ({"status": "NUMERICALLY_VERIFIED_ONLY", "formal": {"status": "PROOF_FAILED"}}, ("M4", "FORMAL_PROOF_FAILED")),
    ({"status": "UNSUPPORTED", "reason": "family"}, ("M1", "NATIVE_REQUEST_UNSUPPORTED")),
    ({"status": "RESOURCE_LIMIT"}, ("M4", "RESOURCE_LIMIT")),
])
def test_native_statuses_map_to_one_record(native, expected):
    record = refusal.from_native(native)
    assert (record if record is None else (record["module"], record["reason_code"])) == expected


# Provenance ----------------------------------------------------------------

@pytest.mark.parametrize("stage, candidate, proof_body, assisted", [
    ("deterministic", "kernel", "kernel", False),
    ("deterministic_proof_1", "kernel", "deterministic_retry", False),
    ("runtime_0_candidate_ir", "proposal:candidate", "kernel", True),
    ("runtime_1_proof_body", "kernel", "proposal", True),
    ("runtime_proof_0", "kernel", "proposal", True),
    ("user_candidate", "user", "kernel", False),
    ("user_proof", "kernel", "user", False),
])
def test_provenance_of_each_stage_label(stage, candidate, proof_body, assisted):
    block = assist_provenance.block(stage, None)
    assert block == {"assisted": assisted, "refusal": None,
                     "provenance": {"problem": "user", "candidate": candidate, "proof_body": proof_body}}
    assert assist_provenance.block(stage, None, problem="translation")["assisted"] is True
    with pytest.raises(ValueError):
        assist_provenance.producers("runtime_0_something")


def test_deterministic_only_run_is_unassisted_and_carries_its_refusal(tmp_path):
    record = execute(_spec(), artifact_dir=tmp_path, skip_formal=True).to_dict()
    assert record["assisted"] is False
    assert record["provenance"] == {"problem": "user", "candidate": "kernel", "proof_body": "kernel"}
    assert record["refusal"]["module"] == "M4" and record["refusal"]["reason_code"] == "FORMAL_CHECKING_DISABLED"


class _Scope:
    def to_dict(self):
        return {"certification_basis": "COMPILED_DERIVATIVE", "tangent_connection": "STRUCTURAL"}


def _assisted_run(tmp_path, monkeypatch, *, certify, wrong=False):
    """Reach the provider candidate slot without Lean (formal layer skipped).

    ``certify`` stands in for a Lean certificate on the checked proposal: the
    unchanged ``_certified`` then reads a FORMALLY_VERIFIED verdict with a
    COMPILED_DERIVATIVE basis. Nothing here changes the selection rule.
    """
    from fractions import Fraction

    from autoeif import execution
    from autoeif.ir import Const, raw_to_json
    from autoeif.runtime_providers import ProviderReply
    real_run = execution.run

    def forced(spec, **kwargs):
        result = real_run(spec, **{**kwargs, "skip_formal": True})
        if certify and "candidate_override" in kwargs:
            result.verdict, result.proof_scope = Verdict.FORMALLY_VERIFIED, _Scope()
        return result
    monkeypatch.setattr(execution, "run", forced)

    class Provider:
        calls = 0

        def request(self, prompt, **kwargs):
            Provider.calls += 1
            task = json.loads(prompt.split("\n", 1)[1])
            candidate = (json.loads(raw_to_json(Const(Fraction(7)))) if wrong else task["candidate_ir"])
            self.proposal = {"task_sha256": task["task_sha256"], "candidate_ir": candidate}
            return ProviderReply("test-double", "PROPOSAL_RETURNED", json.dumps(self.proposal),
                                 requested_model="unit-test-double")
    provider = Provider()
    answer = execute(_spec(), mode="deterministic-first", provider=provider, artifact_dir=tmp_path,
                     deterministic_proof_attempts=0)
    return answer, provider


def test_accepted_proposal_is_labelled_assisted(tmp_path, monkeypatch):
    answer, provider = _assisted_run(tmp_path, monkeypatch, certify=True)
    record = answer.to_dict()
    assert record["status"] == "FORMALLY_VERIFIED" and provider.calls == 1
    assert answer.selected_stage == "runtime_0_candidate_ir"
    assert record["assisted"] is True and record["refusal"] is None
    assert record["provenance"] == {"problem": "user", "candidate": "proposal:candidate", "proof_body": "kernel"}


def test_rejected_proposal_leaves_the_kernel_result_unassisted(tmp_path, monkeypatch):
    answer, provider = _assisted_run(tmp_path, monkeypatch, certify=False, wrong=True)
    record = answer.to_dict()
    assert provider.calls == 1 and record["attempts"][-1]["result"]["verdict"] == "NUMERICAL_VERIFICATION_FAILED"
    assert record["status"] == "NUMERICALLY_VERIFIED_ONLY" and answer.selected_stage == "deterministic"
    assert record["assisted"] is False
    assert record["provenance"] == {"problem": "user", "candidate": "kernel", "proof_body": "kernel"}
    assert record["refusal"]["reason_code"] == "FORMAL_CHECKING_DISABLED"


def test_user_candidate_is_not_assistance(tmp_path, monkeypatch):
    from autoeif import execution
    real_run = execution.run

    def forced(spec, **kwargs):
        result = real_run(spec, **kwargs)
        if "candidate_override" in kwargs:
            result.verdict, result.proof_scope = Verdict.FORMALLY_VERIFIED, _Scope()
        return result
    monkeypatch.setattr(execution, "run", forced)
    base = run(_spec(), artifact_dir=tmp_path / "base", skip_formal=True)
    task = candidate_task(base)
    record = execute(_spec(), artifact_dir=tmp_path / "run", skip_formal=True,
                     candidate_proposal={"task_sha256": task["task_sha256"],
                                         "candidate_ir": task["candidate_ir"]}).to_dict()
    assert record["provenance"]["candidate"] == "user" and record["assisted"] is False


def test_request_envelopes_carry_the_same_block(tmp_path, monkeypatch):
    from test_request_execution import Provider, _checker, _gaussian

    from autoeif import request_execution as runtime

    scalar = runtime.execute_request({"version": 1, "family": "scalar", "problem": MEAN}, tmp_path / "s",
                                     skip_formal=True)
    assert assist_provenance.block_of(scalar) == assist_provenance.block_of(scalar["result"])
    assert scalar["assisted"] is False
    _checker(monkeypatch)
    baseline = runtime.execute_request(_gaussian(), tmp_path / "n0")
    assert baseline["assisted"] is False and baseline["provenance"]["proof_body"] == "kernel"
    assert baseline["refusal"]["module"] == "M4"
    _checker(monkeypatch)
    native = runtime.execute_request(_gaussian(), tmp_path / "n1", mode="deterministic-first", provider=Provider())
    assert native["status"] == "CONDITIONAL_CERTIFICATE"
    assert native["assisted"] is True and native["refusal"] is None
    assert native["provenance"] == {"problem": "user", "candidate": "kernel", "proof_body": "proposal"}
    rows = assist_records.execution_rows(native, problem_sha256=native["request_sha256"],
                                         proposer={"provider": "test-double"}, commit="test")
    assert [(row["slot"], row["accepted"], row["certified"]) for row in rows] == [("proof", True, True)]
    assert rows[0]["proposal_sha256"] == native["attempts"][-1]["proposal_sha256"]


# Unassisted reports stay byte-identical -----------------------------------------

def test_unassisted_report_is_returned_unchanged_and_assisted_one_is_labelled(tmp_path):
    from autoeif.report import to_json, to_markdown
    result = run(_spec(), artifact_dir=tmp_path, skip_formal=True)
    md, js = to_markdown(result), to_json(result)
    unassisted = execute(_spec(), artifact_dir=tmp_path / "x", skip_formal=True).to_dict()
    assert assist_provenance.label_report(md, js, assist_provenance.block_of(unassisted)) == (md, js)
    label = assist_provenance.block("runtime_0_candidate_ir", None)
    md2, js2 = assist_provenance.label_report(md, js, label)
    payload = json.loads(js2)
    assert {key: payload.pop(key) for key in assist_provenance.BLOCK_KEYS} == label
    assert json.dumps(payload, indent=2, sort_keys=True) == js
    assert md2.startswith("# AutoEIF verification report\n\n**Assisted result** (`assisted: true`).")
    assert md2.replace("\n".join(assist_provenance.markdown_lines(label)) + "\n", "", 1) == md


def test_derive_report_has_no_new_keys(tmp_path, capsys):
    from autoeif.cli import main
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    main(["derive-report", "--spec", str(spec), "--no-formal", "--out-dir", str(tmp_path / "out")])
    capsys.readouterr()
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert not set(assist_provenance.BLOCK_KEYS) & set(report)
    assert not (tmp_path / "out" / assist_records.DEFAULT_NAME).exists()


def test_bundle_manifest_carries_provenance_only_when_assisted(tmp_path):
    from autoeif.bundle import write_bundle
    result = run(_spec(), artifact_dir=tmp_path / "lean", skip_formal=True)
    write_bundle(result, tmp_path / "plain", spec_dict=MEAN, pdf=False)
    write_bundle(result, tmp_path / "unassisted", spec_dict=MEAN, pdf=False,
                 provenance=assist_provenance.block("deterministic", None))
    label = assist_provenance.block("runtime_0_candidate_ir", None)
    write_bundle(result, tmp_path / "assisted", spec_dict=MEAN, pdf=False, provenance=label)
    for name in ("report.md", "report.json"):
        assert (tmp_path / "plain" / name).read_bytes() == (tmp_path / "unassisted" / name).read_bytes()
    plain = json.loads((tmp_path / "plain" / "manifest.json").read_text())
    assert not set(assist_provenance.BLOCK_KEYS) & set(plain)
    assisted = json.loads((tmp_path / "assisted" / "manifest.json").read_text())
    assert {key: assisted[key] for key in assist_provenance.BLOCK_KEYS} == label
    assert json.loads((tmp_path / "assisted" / "report.json").read_text())["assisted"] is True
    sums = (tmp_path / "assisted" / "SHA256SUMS").read_text()
    import hashlib
    digest = hashlib.sha256((tmp_path / "assisted" / "report.json").read_bytes()).hexdigest()
    assert f"{digest}  report.json" in sums


# Assist record ---------------------------------------------------------------

@pytest.mark.parametrize("certify", [True, False], ids=["accepted", "rejected"])
def test_assist_rows_for_accepted_and_rejected_proposals(tmp_path, monkeypatch, certify):
    answer, provider = _assisted_run(tmp_path, monkeypatch, certify=certify, wrong=not certify)
    record = answer.to_dict()
    rows = assist_records.execution_rows(record, problem_sha256=_sha({"p": 1}),
                                         proposer=assist_records.proposer_of(provider), commit="test")
    assert len(rows) == 1
    row = rows[0]
    assert row["schema"] == assist_records.SCHEMA and row["slot"] == "candidate"
    assert row["stage"] == "runtime_0_candidate_ir" and row["prompt_version"] == "runtime_proposal_v1"
    assert row["proposal_sha256"] == _sha(provider.proposal)
    assert row["proposer"] == {"provider": "Provider", "requested_model": "unit-test-double",
                               "resolved_model": None}
    assert (row["module"], row["reason_code"]) == ("M4", "FORMAL_CHECKING_DISABLED")
    assert row["accepted"] is row["certified"] is certify
    assert row["final_verdict"] == record["status"]
    assert row["check_outcomes"]["verdict"] == ("FORMALLY_VERIFIED" if certify else "NUMERICAL_VERIFICATION_FAILED")
    assert row["check_outcomes"]["certification_basis"] == ("COMPILED_DERIVATIVE" if certify else "NONE")
    text = json.dumps(row)
    # Hashes only: no reply text, proposal, candidate IR or credential.
    assert json.dumps(provider.proposal["candidate_ir"])[:40] not in text
    assert '"op"' not in text and "final_text" not in text and '"candidate_ir"' not in text
    assert "api_key" not in text.lower() and "token" not in text.lower()


def test_no_rows_without_a_proposal_attempt(tmp_path):
    record = execute(_spec(), artifact_dir=tmp_path, skip_formal=True).to_dict()
    assert assist_records.execution_rows(record, problem_sha256=None, proposer={"provider": "x"}) == []
    assert assist_records.append(tmp_path / "a.jsonl", []) == 0
    assert not (tmp_path / "a.jsonl").exists()


def test_withheld_checked_result_stores_hashes_only():
    marker = "WITHHELD_FORMULA_TEXT"
    envelope = {"schema": "autoeif_execution_v1", "status": "REQUIRED_CHECKS_INCOMPLETE", "attempts": [
        {"stage": "deterministic", "result": {"verdict": "REQUIRED_CHECKS_INCOMPLETE",
                                              "candidate_withheld": {"reason_codes": ["NUMERICAL_ERROR"]}}},
        {"stage": "runtime_0_candidate_ir", "prompt_sha256": "p" * 64,
         "provider": {"status": "PROPOSAL_RETURNED", "final_text": json.dumps({"candidate_ir": marker}),
                      "requested_model": "m"}, "failure_category": "VERIFIER_INCOMPLETE",
         "failure_detail_code": "WITHHELD_NUMERICAL_ERROR"},
        {"stage": "runtime_0_candidate_ir", "result": {"verdict": "REQUIRED_CHECKS_INCOMPLETE", "error": marker,
                                                      "candidate_withheld": {"reason_codes": ["NUMERICAL_ERROR"]}},
         "failure_category": "VERIFIER_INCOMPLETE", "failure_detail_code": "WITHHELD_NUMERICAL_ERROR"}]}
    rows = assist_records.execution_rows(envelope, problem_sha256=None, proposer={"provider": "x"}, commit="t")
    assert len(rows) == 1 and marker not in json.dumps(rows)
    assert rows[0]["proposal_sha256"] == _sha({"candidate_ir": marker})
    assert (rows[0]["module"], rows[0]["reason_code"]) == ("M5", "WITHHELD_NUMERICAL_ERROR")


def _writer(path, tag, count):
    assist_records.append(path, ({"schema": assist_records.SCHEMA, "writer": tag, "i": i} for i in range(count)))


def test_append_only_and_two_concurrent_writers(tmp_path):
    path = tmp_path / "out" / assist_records.DEFAULT_NAME
    assert assist_records.append(path, [{"first": True}]) == 1
    context = multiprocessing.get_context("fork")
    workers = [context.Process(target=_writer, args=(path, tag, 200)) for tag in ("a", "b")]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
        assert worker.exitcode == 0
    rows = assist_records.read(path)
    assert rows[0] == {"first": True} and len(rows) == 401
    for tag in ("a", "b"):
        assert [row["i"] for row in rows if row.get("writer") == tag] == list(range(200))
    assert all(line.endswith("}") for line in Path(path).read_text().splitlines())


def test_cli_deterministic_execute_writes_no_assist_record(tmp_path, capsys):
    from autoeif.cli import main
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    assert main(["execute", "--spec", str(spec), "--no-formal", "--out-dir", str(tmp_path / "run")]) == 10
    record = json.loads(capsys.readouterr().out)
    assert record["assisted"] is False and record["provenance"]["candidate"] == "kernel"
    assert not (tmp_path / "run" / assist_records.DEFAULT_NAME).exists()


def test_cli_record_writer_failure_never_changes_the_outcome(tmp_path, capsys):
    from autoeif.execution_cli import _record_assist
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    _record_assist(str(blocker), lambda: [{"x": 1}])
    assert "assist record not written" in capsys.readouterr().err
    _record_assist(str(tmp_path / "ok"), lambda: [{"x": 1}])
    assert assist_records.read(tmp_path / "ok" / assist_records.DEFAULT_NAME) == [{"x": 1}]
