"""``autoeif interpret``: confirmation, status line, repair rounds, key file, ledger.

Providers are doubles (or a loopback chat-completions server); no network, no real key.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
from test_assist_api_provider import FakeChatServer, _completion

from autoeif import execution, execution_cli
from autoeif.cli import main
from autoeif.runtime_providers import ProviderNotRun, ProviderReply

KEY = "sk-SYNTHETIC-interpret-key-0123456789abcdefNEVERREAL"
MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "iid"}]}}
OTHER = {"estimand": {"kind": "variance", "of": "Y"},
         "model": {"kind": "nonparametric", "observation": ["Y"],
                   "structured_assumptions": [{"kind": "iid"}]}}
UNSTATED_IID = {"estimand": {"kind": "mean", "of": "Y"},
                "model": {"kind": "nonparametric", "observation": ["Y"]}}
SOURCE = "Observations are iid. Estimate the mean of Y."
GOOD = json.dumps({"status": "ok", "spec": MEAN})
BAD_FIELD = json.dumps({"status": "ok", "spec": {
    "estimand": {"kind": "mean", "coordinate": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]}}})
BAD_JSON = '{"status": "ok", "spec": {'


class Double:
    """A provider double: answers from a list and records every prompt."""

    config = types.SimpleNamespace(provider="test-double")

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def request(self, prompt, **kwargs):
        self.prompts.append(prompt)
        text = self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)]
        if isinstance(text, Exception):
            raise text
        return ProviderReply(f"id{len(self.prompts)}", "PROPOSAL_RETURNED", text, requested_model="double")


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run ``autoeif interpret`` against a provider double; returns (code, stdout record, stderr lines)."""
    real = execution.execute
    monkeypatch.setattr(execution, "execute",
                        lambda spec, **kw: real(spec, skip_formal=True, max_proposals=0, **kw))
    text = tmp_path / "question.txt"
    text.write_text(SOURCE)

    def go(capsys, provider, *flags, mode="deterministic-first", config="provider.json", source=None):
        monkeypatch.setattr(execution_cli, "_provider", lambda path, m, key_file=None: provider)
        if source is not None:
            text.write_text(source)
        argv = ["interpret", "--text", str(text), "--mode", mode, "--out-dir", str(tmp_path / "out"), *flags]
        if mode != "deterministic-only":
            argv += ["--provider-config", config]
        code = main(argv)
        streams = capsys.readouterr()
        record = json.loads(streams.out) if streams.out.strip() else None
        return code, record, streams.err.splitlines()
    return go


# The status line (exit 11 covers five states) ---------------------------------------------------

@pytest.mark.parametrize(("provider", "flags", "status", "code"), [
    (Double(GOOD), (), "UNVERIFIED_TRANSLATION", 11),
    (Double(json.dumps({"status": "needs_clarification", "questions": ["Which Y?"]})), (),
     "NEEDS_CLARIFICATION", 11),
    (Double(BAD_JSON), ("--max-repairs", "0"), "MALFORMED_TRANSLATION", 11),
    (Double(json.dumps({"status": "out_of_scope", "why": "no kind", "family": None})), (),
     "UNSUPPORTED_CAPABILITY", 11),
    (Double(json.dumps({"status": "ok", "spec": OTHER})), ("--confirmed-spec", "@mean"),
     "TRANSLATION_MISMATCH", 11),
    (Double(ProviderNotRun("provider_not_available")), (), "INFRASTRUCTURE_FAILURE", 14),
])
def test_the_status_name_is_the_first_stderr_line(run, capsys, tmp_path, provider, flags, status, code):
    if "@mean" in flags:
        (tmp_path / "mean.json").write_text(json.dumps(MEAN))
        flags = tuple(str(tmp_path / "mean.json") if f == "@mean" else f for f in flags)
    exit_code, record, err = run(capsys, provider, *flags)
    assert exit_code == code and record["status"] == status
    assert err[0] == f"status: {status} (exit {code})"
    assert err[1].startswith("  meaning: ") and err[2].startswith("  to do:   ")


def test_deterministic_only_has_the_status_line_too(run, capsys):
    code, record, err = run(capsys, None, mode="deterministic-only")
    assert code == 11 and record["status"] == "UNSUPPORTED_CAPABILITY"
    assert err[0] == "status: UNSUPPORTED_CAPABILITY (exit 11)"


def test_invalid_input_and_not_run_keep_their_exit_codes_and_say_the_status(run, capsys, tmp_path):
    code, record, err = run(capsys, Double(GOOD), "--confirmed-spec", str(tmp_path / "absent.json"))
    assert code == 2 and record["status"] == "INVALID_INPUT" and err[0] == "status: INVALID_INPUT (exit 2)"


def test_the_exit_codes_of_every_state_are_unchanged(run, capsys):
    """11 for the five translation states, 14 for infrastructure, the execution's own for a confirmed task."""
    assert run(capsys, Double(GOOD))[0] == 11
    assert run(capsys, Double(GOOD), "--yes", "--accept-semantic-risk")[0] == 10


# The confirmation contract ----------------------------------------------------------------------

def test_without_yes_the_reading_the_json_and_the_next_command_are_shown(run, capsys, tmp_path):
    code, record, err = run(capsys, Double(GOOD))
    text = "\n".join(err)
    assert code == 11 and "execution" not in record
    assert "This is the question AutoEIF will answer:" in text and "mean" in text.lower()
    assert "The typed specification (JSON) that this reading was generated from:" in text
    assert '"kind": "mean"' in text
    proposed = tmp_path / "out" / "interpret-proposed-spec.json"
    assert json.loads(proposed.read_text()) == MEAN
    [next_line] = [line for line in err if line.startswith("next: ")]
    assert "autoeif interpret --text" in next_line and "--yes --accept-semantic-risk" in next_line
    assert f"--confirmed-spec {proposed}" in text


def test_the_reading_goes_to_stderr_and_stdout_stays_one_json_record(run, capsys):
    code, record, err = run(capsys, Double(GOOD))
    assert record["status"] == "UNVERIFIED_TRANSLATION" and record["translation"]["spec"] == MEAN


def test_a_bare_yes_does_not_accept_unresolved_semantics(run, capsys):
    provider = Double(GOOD)
    code, record, err = run(capsys, provider, "--yes")
    assert code == 11 and record["status"] == "UNVERIFIED_TRANSLATION"
    assert record["confirmation"]["user_confirmation"] == {
        "accepted": False, "accept_semantic_risk": False, "method": "bare_yes_refused",
        "review_digest": record["confirmation"]["review_digest"]}
    assert any("--yes was not accepted" in line and "--accept-semantic-risk" in line for line in err)


def test_yes_with_accept_semantic_risk_executes_the_displayed_reading(run, capsys):
    provider = Double(GOOD)
    code, record, err = run(capsys, provider, "--yes", "--accept-semantic-risk")
    assert code == 10 and record["status"] == "TYPED_TASK_CONFIRMED"
    assert record["confirmation"]["user_confirmation"]["accepted"] is True
    assert record["confirmation"]["user_confirmation"]["method"] == "explicit_flags"
    assert err[0] == "status: TYPED_TASK_CONFIRMED (exit 10)"
    assert len(provider.prompts) == 1  # the translation; no proposal was asked (max_proposals 0 in this fixture)


def test_yes_cannot_override_a_contradiction(run, capsys):
    provider = Double(json.dumps({"status": "ok", "spec": UNSTATED_IID}))
    code, record, err = run(capsys, provider, "--yes", "--accept-semantic-risk")
    assert code == 11 and record["status"] == "UNVERIFIED_TRANSLATION" and "execution" not in record
    assert record["confirmation"]["user_confirmation"]["method"] == "blocked_mismatch"
    assert any("contradiction" in line for line in err)


def test_confirmed_spec_equality_is_the_other_confirmation(run, capsys, tmp_path):
    confirmed = tmp_path / "confirmed.json"
    confirmed.write_text(json.dumps(MEAN))
    code, record, _ = run(capsys, Double(GOOD), "--confirmed-spec", str(confirmed))
    assert code == 10 and record["status"] == "TYPED_TASK_CONFIRMED" and "confirmation" not in record
    confirmed.write_text(json.dumps(OTHER))
    code, record, err = run(capsys, Double(GOOD), "--confirmed-spec", str(confirmed))
    assert code == 11 and record["status"] == "TRANSLATION_MISMATCH"
    assert err[0] == "status: TRANSLATION_MISMATCH (exit 11)"


# Repair rounds ------------------------------------------------------------------------------------

def test_one_repair_round_by_default_is_asked_and_stated(run, capsys):
    provider = Double(BAD_FIELD, GOOD)
    code, record, err = run(capsys, provider, "--yes", "--accept-semantic-risk")
    assert code == 10 and len(provider.prompts) == 2
    repairs = record["translation_repairs"]
    assert repairs["used"] == 1 and repairs["max_repairs"] == 1 and len(repairs["attempts"]) == 2
    assert "'estimand.of' must be a non-empty string" in repairs["attempts"][0]["refusal"]
    assert repairs["attempts"][0]["provider"]["final_text"] == BAD_FIELD  # the refused attempt's receipt
    assert "provider" not in repairs["attempts"][1]  # the last attempt is the record's own `provider`
    follow_up = provider.prompts[1]
    assert provider.prompts[0] in follow_up and BAD_FIELD in follow_up and repairs["attempts"][0]["refusal"] in follow_up
    assert "translation repair rounds used: 1 (at most 1)" in err


def test_repairs_are_bounded_and_zero_disables_them(run, capsys):
    provider = Double(BAD_JSON)
    code, record, err = run(capsys, provider, "--max-repairs", "2")
    assert code == 11 and record["status"] == "MALFORMED_TRANSLATION" and len(provider.prompts) == 3
    assert record["translation_repairs"]["used"] == 2
    assert err[0] == "status: MALFORMED_TRANSLATION (exit 11)"
    assert any("parser refused the reply" in line for line in err)
    provider = Double(BAD_JSON, GOOD)
    code, record, _ = run(capsys, provider, "--max-repairs", "0")
    assert record["status"] == "MALFORMED_TRANSLATION" and len(provider.prompts) == 1
    assert record["translation_repairs"]["used"] == 0


def test_a_repair_that_cannot_be_asked_leaves_the_refusal_standing(run, capsys):
    provider = Double(BAD_JSON, ProviderNotRun("PROMPT_MUST_BE_NONEMPTY_AND_WITHIN_MAX_PROMPT_BYTES"))
    code, record, err = run(capsys, provider)
    assert code == 11 and record["status"] == "MALFORMED_TRANSLATION"
    assert "PROMPT_MUST_BE_NONEMPTY" in record["translation_repairs"]["stopped"]
    assert any("not answered" in line for line in err)


def test_a_valid_question_is_not_repaired(run, capsys):
    provider = Double(json.dumps({"status": "needs_clarification", "questions": ["Which Y?"]}), GOOD)
    code, record, err = run(capsys, provider)
    assert record["status"] == "NEEDS_CLARIFICATION" and len(provider.prompts) == 1
    assert "  - Which Y?" in err and record["translation_repairs"]["used"] == 0


def test_the_translation_prompt_is_the_default_version_and_an_older_one_stays_selectable(run, capsys):
    from autoeif import nl
    provider = Double(GOOD)
    run(capsys, provider)
    assert provider.prompts[0] == nl.translation_prompt(SOURCE, version=nl.DEFAULT_PROMPT_VERSION)
    provider = Double(GOOD)
    _, record, _ = run(capsys, provider, "--prompt-version", "v6")
    assert provider.prompts[0] == nl.translation_prompt(SOURCE, version="v6")
    assert record["translation_prompt_version"] == "v6"


def test_assist_records_name_every_attempt(run, capsys, tmp_path):
    run(capsys, Double(BAD_FIELD, GOOD), "--yes", "--accept-semantic-risk")
    rows = [json.loads(line) for line in (tmp_path / "out" / "assist-records.jsonl").read_text().splitlines()]
    translate = [row for row in rows if row["slot"] == "translate"]
    assert [row["stage"] for row in translate] == ["translate", "translate_repair_1"]
    assert [row["accepted"] for row in translate] == [False, True]
    assert translate[1]["prompt_version"] == "translation_repair_v1"
    assert translate[0]["check_outcomes"]["failure_detail_code"] == "TRANSLATION_REFUSED"


# The key file and the ledger, with the real provider -----------------------------------------------

def test_key_file_repairs_and_ledger_with_the_real_provider(monkeypatch, tmp_path, capsys):
    replies = [_completion(BAD_FIELD), _completion(GOOD)]
    server = FakeChatServer(lambda request: (200, replies[min(len(server.requests) - 1, 1)], 0))
    try:
        keyfile = tmp_path / "key"
        keyfile.write_text(KEY + "\n")
        ledger = tmp_path / "calls.jsonl"
        provider_file = tmp_path / "provider.json"
        provider_file.write_text(json.dumps({
            "config": {"provider": "openai_compatible_api", "requested_model": "served-model-1",
                       "api_base_url": server.base_url, "api_key_env": "AUTOEIF_UNSET_KEY_VARIABLE",
                       "max_calls": 4, "max_prompt_bytes": 262144, "max_output_tokens": 4000},
            "paths": {"scratch_root": str(tmp_path)}, "ledger": str(ledger)}))
        text = tmp_path / "question.txt"
        text.write_text(SOURCE)
        real = execution.execute
        monkeypatch.setattr(execution, "execute", lambda spec, **kw: real(spec, skip_formal=True, max_proposals=0, **kw))
        monkeypatch.delenv("AUTOEIF_UNSET_KEY_VARIABLE", raising=False)
        out = tmp_path / "out"
        code = main(["interpret", "--text", str(text), "--mode", "deterministic-first",
                     "--provider-config", str(provider_file), "--api-key-file", str(keyfile),
                     "--out-dir", str(out), "--output", str(tmp_path / "result.json"),
                     "--yes", "--accept-semantic-risk"])
        streams = capsys.readouterr()
        assert code == 10
        assert [row["kind"] for row in map(json.loads, ledger.read_text().splitlines())].count("attempt") == 2
        assert len(server.requests) == 2
        assert server.requests[0]["headers"]["Authorization"] == "Bearer " + KEY  # read inside the program
        record = json.loads((tmp_path / "result.json").read_text())
        assert record["translation_repairs"]["used"] == 1
        for path in [p for p in tmp_path.rglob("*") if p.is_file() and p != keyfile]:
            assert KEY.encode() not in path.read_bytes(), path
        assert KEY not in streams.out + streams.err
    finally:
        server.close()


def test_the_key_file_option_replaces_the_files_own_key_source(tmp_path):
    config = {"config": {"provider": "openai_compatible_api", "requested_model": "m",
                         "api_base_url": "https://api.example.com/v1", "api_key_env": "SOME_VARIABLE"},
              "paths": {"scratch_root": str(tmp_path)}, "ledger": str(tmp_path / "l.jsonl")}
    path = tmp_path / "provider.json"
    path.write_text(json.dumps(config))
    provider = execution_cli._provider(str(path), "deterministic-first", "/some/key")
    assert provider.config.api_key_file == "/some/key" and provider.config.api_key_env is None
    local = {**config, "config": {"provider": "local_llama", "requested_model": "Llama-local",
                                  "local_base_url": "http://127.0.0.1:8000/v1"}}
    path.write_text(json.dumps(local))
    with pytest.raises(ValueError, match="applies only to the openai_compatible_api and anthropic_messages_api providers"):
        execution_cli._provider(str(path), "deterministic-first", "/some/key")
    with pytest.raises(ValueError, match="deterministic-only does not accept"):
        execution_cli._provider(None, "deterministic-only", "/some/key")


def test_the_new_options_are_additive(capsys):
    from autoeif.cli import build_parser
    parser = build_parser()
    sub = next(a for a in parser._actions if a.dest == "command").choices["interpret"]
    options = {s for a in sub._actions for s in a.option_strings}
    assert {"--yes", "--accept-semantic-risk", "--api-key-file", "--max-repairs", "--prompt-version",
            "--confirmed-spec", "--text", "--mode", "--provider-config", "--out-dir", "--output"} <= options
    assert Path(__file__).exists()


# The repair request is sent with default settings -------------------------------------------------

def _real_provider_file(tmp_path, server, **config):
    path = tmp_path / "provider.json"
    path.write_text(json.dumps({
        "config": {"provider": "openai_compatible_api", "requested_model": "served-model-1",
                   "api_base_url": server.base_url, "api_key_env": "AUTOEIF_TEST_KEY_VARIABLE",
                   "max_calls": 4, "max_output_tokens": 4000, **config},
        "paths": {"scratch_root": str(tmp_path)}, "ledger": str(tmp_path / "calls.jsonl")}))
    return path


def test_a_repair_request_of_a_realistic_prompt_is_sent_with_default_settings(monkeypatch, tmp_path):
    """v6 is about 60 KB; with a 6 KB refused reply the repair request exceeds the 65536-byte default of
    a proposal request, and is still sent because a translation request has its own larger default."""
    from autoeif import nl
    from autoeif.runtime_providers import TRANSLATION_MAX_PROMPT_BYTES
    refused = '{"status": "ok", "spec": {"note": "' + "x" * 6000 + '"'  # a 6 KB reply cut mid-object
    replies = [_completion(refused), _completion(GOOD)]
    server = FakeChatServer(lambda request: (200, replies[min(len(server.requests) - 1, 1)], 0))
    try:
        monkeypatch.setenv("AUTOEIF_TEST_KEY_VARIABLE", KEY)
        provider = execution_cli._provider(str(_real_provider_file(tmp_path, server)), "deterministic-first")
        assert provider.config.max_prompt_bytes == 65536 and provider.translation_max_prompt_bytes == 262144 == \
            TRANSLATION_MAX_PROMPT_BYTES
        real = execution.execute
        monkeypatch.setattr(execution, "execute", lambda spec, **kw: real(spec, skip_formal=True, max_proposals=0, **kw))
        record = execution.translate_and_execute(SOURCE, provider=provider, mode="deterministic-first",
                                                 max_repairs=1, artifact_dir=tmp_path / "out")
    finally:
        server.close()
    assert record["status"] == "UNVERIFIED_TRANSLATION" and record["translation_repairs"]["used"] == 1
    assert len(server.requests) == 2
    sent = server.requests[1]["body"]["messages"][-1]["content"]
    assert 65536 < len(sent.encode()) < TRANSLATION_MAX_PROMPT_BYTES
    assert sent.count(nl.translation_prompt(SOURCE)) == 1  # the original request appears once
    assert "truncated" not in sent and record["translation_repairs"]["attempts"][0]["refusal"][:100] in sent
    # a proposal request keeps the 65536-byte default
    with pytest.raises(Exception, match="max_prompt_bytes"):
        provider.request("x" * 70000)


def test_a_provider_files_max_prompt_bytes_stays_authoritative_for_translation(monkeypatch, tmp_path):
    server = FakeChatServer(lambda request: (200, _completion(GOOD), 0))
    try:
        monkeypatch.setenv("AUTOEIF_TEST_KEY_VARIABLE", KEY)
        provider = execution_cli._provider(
            str(_real_provider_file(tmp_path, server, max_prompt_bytes=30000)), "deterministic-first")
        assert provider.translation_max_prompt_bytes is None
        record = execution.translate_and_execute(SOURCE, provider=provider, mode="deterministic-first")
    finally:
        server.close()
    assert record["status"] == "INFRASTRUCTURE_FAILURE" and "max_prompt_bytes" in record["reason"]
    assert server.requests == []


# An accepted reading is executed as parsed, for every typed field ----------------------------------

ATE = {"estimand": {"kind": "ate", "outcome": "Y", "treatment": "X", "covariate": "Z", "levels": [1, 0],
                    "treatment_levels": [0, 1]},
       "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"], "structured_assumptions": [{"kind": "iid"}]}}
ATE_SOURCE = "Observations are iid. Estimate the average treatment effect of X on Y, adjusting for Z."


def _with_levels(levels, support=None):
    estimand = {**ATE["estimand"], "levels": levels}
    if support is None:
        estimand.pop("treatment_levels")
    else:
        estimand["treatment_levels"] = support
    return {**ATE, "estimand": estimand}


def _shipped_specs():
    """Every shipped example specification (``_comment`` dropped) that the typed parser accepts."""
    from autoeif.spec import ProblemSpec

    rows = []
    for path in sorted((Path(__file__).resolve().parents[1] / "examples" / "specs").glob("*.json")):
        raw = {key: value for key, value in json.loads(path.read_text()).items() if key != "_comment"}
        try:
            ProblemSpec.from_dict(raw).validate()
        except Exception:  # noqa: BLE001 - only specs the parser accepts can be a reading
            continue
        rows.append(pytest.param(raw, id=path.stem))
    return rows


LEVEL_TYPES = [pytest.param(_with_levels([1, 0], [0, 1]), id="ate-binary-declared"),
               pytest.param(_with_levels([2, -1]), id="ate-integer-levels"),
               pytest.param(_with_levels(["1/2", "0"], ["0", "1/2"]), id="ate-rational-levels"),
               pytest.param(_with_levels([0, 1]), id="ate-reversed-contrast")]


def test_yes_with_accept_semantic_risk_runs_an_ate_reading(run, capsys):
    """The documented flow: an ATE description, read, accepted with --yes --accept-semantic-risk, and executed."""
    code, record, err = run(capsys, Double(json.dumps({"status": "ok", "spec": ATE})), "--yes",
                            "--accept-semantic-risk", source=ATE_SOURCE)
    assert record["status"] == "TYPED_TASK_CONFIRMED", record.get("reason")
    assert code == execution_cli._execution_exit(record["execution"]) == 10
    assert err[0] == "status: TYPED_TASK_CONFIRMED (exit 10)"


@pytest.mark.parametrize("spec_dict", LEVEL_TYPES + _shipped_specs())
@pytest.mark.parametrize("route", ["accepted", "confirmed_spec"])
def test_every_typed_field_reaches_the_execution_as_parsed(monkeypatch, spec_dict, route):
    """Both confirmations execute the parsed reading itself: no field is serialised and parsed back."""
    from autoeif.bundle import spec_record
    from autoeif.spec import ProblemSpec

    executed = []

    class Answer:
        problem = None

        def to_dict(self):
            return {"result": {"verdict": "NUMERICALLY_VERIFIED_ONLY"}}

    monkeypatch.setattr(execution, "execute", lambda spec, **kw: executed.append(spec) or Answer())
    options = ({"confirm": lambda spec, translation: (True, {"user_confirmation": {"accepted": True}})}
               if route == "accepted" else {"confirmed_spec": json.loads(json.dumps(spec_dict))})
    record = execution.translate_and_execute(SOURCE, provider=Double(json.dumps({"status": "ok", "spec": spec_dict})),
                                             mode="deterministic-first", **options)
    assert record["status"] == "TYPED_TASK_CONFIRMED", record.get("reason")
    [spec] = executed
    expected = ProblemSpec.from_dict(spec_dict)
    assert spec_record(spec, typed_stages=True) == spec_record(expected, typed_stages=True)
    for key in ("levels", "treatment_levels", "indicator_levels"):
        assert spec.estimand.params.get(key) == expected.estimand.params.get(key)


def test_a_declined_reading_is_not_executed(monkeypatch):
    monkeypatch.setattr(execution, "execute", lambda spec, **kw: pytest.fail("executed"))
    record = execution.translate_and_execute(
        SOURCE, provider=Double(json.dumps({"status": "ok", "spec": ATE})), mode="deterministic-first",
        confirm=lambda spec, translation: (False, {"user_confirmation": {"accepted": False}}))
    assert record["status"] == "UNVERIFIED_TRANSLATION" and "execution" not in record


# The rerun command, the assist label of a failed request, the key file of an Anthropic file, the help --------

def test_the_next_command_keeps_every_option_of_the_run(run, capsys, tmp_path):
    _, _, err = run(capsys, Double(GOOD), "--max-repairs", "2", "--prompt-version", "v6",
                    "--output", str(tmp_path / "r.json"))
    [next_line] = [line for line in err if line.startswith("next: ")]
    assert "--max-repairs 2" in next_line and "--prompt-version v6" in next_line
    assert f"--output {tmp_path / 'r.json'}" in next_line and next_line.endswith("--yes --accept-semantic-risk")


def test_a_request_that_got_no_reply_is_labelled_with_the_prompt_version_it_was_sent_with(run, capsys, tmp_path):
    from autoeif import nl
    from autoeif.assist_records import translation_rows

    class Failing(Double):
        def request(self, prompt, **kwargs):
            self.prompts.append(prompt)
            return ProviderReply("id1", "TRANSPORT_FAILED", "", requested_model="double", blocker="http_503")

    code, record, _ = run(capsys, Failing(), "--prompt-version", "v6")
    assert code == 14 and record["status"] == "INFRASTRUCTURE_FAILURE" and record["translation_prompt_version"] == "v6"
    rows = [json.loads(line) for line in (tmp_path / "out" / "assist-records.jsonl").read_text().splitlines()]
    assert [row["prompt_version"] for row in rows if row["slot"] == "translate"] == ["translation_v6"]
    code, record, _ = run(capsys, Double(ProviderNotRun("provider_not_available")), "--prompt-version", "v6")
    assert code == 14 and record["translation_prompt_version"] == "v6"
    # A record that names no version was sent with the default prompt.
    [row] = translation_rows({"status": "INFRASTRUCTURE_FAILURE", "provider": {}}, proposer={"provider": "x"},
                             problem_sha256=None)
    assert row["prompt_version"] == "translation_" + nl.DEFAULT_PROMPT_VERSION


def test_the_key_file_option_applies_to_both_api_provider_kinds(tmp_path):
    path = tmp_path / "provider.json"
    path.write_text(json.dumps({
        "config": {"provider": "anthropic_messages_api", "requested_model": "claude-sonnet-5-5",
                   "api_base_url": "https://api.anthropic.com/v1", "api_key_env": "SOME_VARIABLE"},
        "paths": {"scratch_root": str(tmp_path)}, "ledger": str(tmp_path / "l.jsonl")}))
    provider = execution_cli._provider(str(path), "deterministic-first", "/some/key")
    assert provider.config.api_key_file == "/some/key" and provider.config.api_key_env is None


def test_the_interpret_help_names_the_file_argument_every_provider_kind_and_the_prompt_versions(capsys):
    from autoeif import nl
    from autoeif.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["interpret", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "--text FILE" in text
    for kind in ("codex_subscription", "claude_subscription", "local_llama", "openai_compatible_api",
                 "anthropic_messages_api"):
        assert kind in text, kind
    assert f"{', '.join(nl.PROMPT_VERSIONS)}. {nl.DEFAULT_PROMPT_VERSION} is the current default" in text
