"""Bounded repair rounds and key files of the translation commands.

No network and no real key: translators are scripted callables, and the vendor SDK is a
stub module that records the key it was given.
"""
from __future__ import annotations

import json
import sys
import types

import pytest

from autoeif import cli, nl

KEY = "sk-SYNTHETIC-translate-key-0123456789abcdefNEVERREAL"
MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "iid"}]}}
SOURCE = "Observations are iid. Estimate the mean of Y."
GOOD = json.dumps({"status": "ok", "spec": MEAN})
BAD_JSON = '{"status": "ok", "spec": {"estimand": {"kind": "mean", "of": "Y"}'  # truncated
BAD_FIELD = json.dumps({"status": "ok", "spec": {
    "estimand": {"kind": "mean", "coordinate": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]}}})
BAD_FACTOR = json.dumps({"status": "ok", "spec": {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "factorized", "observation": ["Y"],
              "factors": [{"coordinate": "Y", "status": "unrestricted"}]}}})
BAD_DISCRETE = json.dumps({"status": "ok", "spec": {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"],
              "structured_assumptions": [{"kind": "discrete", "of": "Y"}]}}})


class Scripted:
    """A translator that answers from a list and records every prompt it was sent."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []
        self.__name__ = "scripted"

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)]


# The library: nl.translate ------------------------------------------------------------------

def test_a_valid_first_reply_costs_one_call_and_no_repair():
    translator = Scripted(GOOD)
    t = nl.translate(SOURCE, translator, max_repairs=1)
    assert t.ok and t.repair_rounds == 0 and t.repair_attempts == [] and len(translator.prompts) == 1


@pytest.mark.parametrize(("bad", "message"), [
    (BAD_JSON, "not JSON"),
    (BAD_FIELD, "'estimand.of' must be a non-empty string"),
    (BAD_FACTOR, "unknown fields in model.factors[0]"),
    (BAD_DISCRETE, "explicit discrete coordinate declarations are consumed only by an expression estimand"),
    ("not json at all", "not JSON"),
    (json.dumps({"status": "maybe"}), "unknown status"),
    (json.dumps({"status": "ok"}), "requires a 'spec' object"),
])
def test_one_repair_round_rescues_a_refused_reply(bad, message):
    translator = Scripted(bad, GOOD)
    t = nl.translate(SOURCE, translator, max_repairs=1)
    assert t.ok and t.repair_rounds == 1 and len(translator.prompts) == 2
    [attempt] = t.repair_attempts
    assert message in attempt["refusal"] and attempt["round"] == 0
    # the follow-up carries the original request, the refused reply and the exact message
    follow_up = translator.prompts[1]
    assert translator.prompts[0] in follow_up and bad in follow_up
    assert attempt["refusal"] in follow_up
    assert "THE PARSER'S REFUSAL (exact message)" in follow_up and "ONE JSON object" in follow_up
    # the accepted spec is the one the same parser reads
    assert nl.spec_from_translation(t).estimand.kind == "mean"


def test_the_repaired_reply_goes_through_the_same_parser():
    """A repair does not lower the bar: a second refusal at the limit is raised unchanged."""
    translator = Scripted(BAD_FIELD, BAD_DISCRETE)
    t = nl.translate(SOURCE, translator, max_repairs=1)  # the last reply's spec is checked by the caller
    with pytest.raises(nl.TranslationError, match="explicit discrete coordinate declarations"):
        nl.spec_from_translation(t)
    translator = Scripted(BAD_FIELD, BAD_JSON)
    with pytest.raises(nl.TranslationError, match="not JSON") as raised:
        nl.translate(SOURCE, translator, max_repairs=1)
    assert raised.value.repair_rounds == 1 and len(translator.prompts) == 2


def test_repairs_are_bounded_by_the_option():
    translator = Scripted(BAD_JSON)
    with pytest.raises(nl.TranslationError) as raised:
        nl.translate(SOURCE, translator, max_repairs=2)
    assert raised.value.repair_rounds == 2 and len(translator.prompts) == 3
    translator = Scripted(BAD_JSON)
    with pytest.raises(nl.TranslationError):
        nl.translate(SOURCE, translator, max_repairs=3)
    assert len(translator.prompts) == 4


def test_zero_repairs_is_the_single_request_of_before():
    translator = Scripted(BAD_JSON, GOOD)
    with pytest.raises(nl.TranslationError, match="not JSON") as raised:
        nl.translate(SOURCE, translator, max_repairs=0)
    assert len(translator.prompts) == 1 and raised.value.repair_rounds == 0
    assert nl.translate(SOURCE, Scripted(GOOD)).repair_rounds == 0  # the library default is 0


@pytest.mark.parametrize("value", [-1, 4, 1.5, "1", True])
def test_the_limit_is_zero_to_three(value):
    with pytest.raises(nl.TranslationError, match="max_repairs"):
        nl.translate(SOURCE, Scripted(GOOD), max_repairs=value)
    assert (nl.DEFAULT_MAX_REPAIRS, nl.MAX_REPAIRS_LIMIT) == (1, 3)


@pytest.mark.parametrize("reply", [
    json.dumps({"status": "needs_clarification", "questions": ["Which model?"]}),
    json.dumps({"status": "out_of_scope", "why": "no kind", "family": None}),
])
def test_a_valid_clarification_or_out_of_scope_reply_is_not_repaired(reply):
    translator = Scripted(reply, GOOD)
    t = nl.translate(SOURCE, translator, max_repairs=3)
    assert not t.ok and t.repair_rounds == 0 and len(translator.prompts) == 1


def test_an_endpoint_error_is_not_repaired():
    class Down(Scripted):
        def __call__(self, prompt):
            super().__call__(prompt)
            raise nl.TranslationError("the anthropic endpoint returned an error: Timeout")

    translator = Down(GOOD)
    with pytest.raises(nl.TranslationError, match="endpoint returned an error"):
        nl.translate(SOURCE, translator, max_repairs=3)
    assert len(translator.prompts) == 1


def test_a_long_refused_reply_is_cut_in_the_follow_up():
    huge = "x" * (nl._REPAIR_REPLY_CHARS + 500)
    follow_up = nl.repair_prompt("REQUEST", huge, "the refusal")
    assert "[... truncated: 500 more characters of the refused reply omitted]" in follow_up
    assert "x" * nl._REPAIR_REPLY_CHARS in follow_up and "x" * (nl._REPAIR_REPLY_CHARS + 1) not in follow_up
    assert follow_up.endswith("the refusal")
    assert nl.repair_prompt("REQUEST", "short", "m") == nl.repair_prompt("REQUEST", "short", "m")


# The commands: translate and derive-report --ask ---------------------------------------------

def _translator_factory(monkeypatch, translator, seen=None):
    def factory(provider, **kwargs):
        if seen is not None:
            seen.append(kwargs)
        return translator
    monkeypatch.setattr(nl, "make_translator", factory)


def test_cli_translate_repairs_once_by_default_and_states_it(monkeypatch, tmp_path, capsys):
    translator = Scripted(BAD_FIELD, GOOD)
    _translator_factory(monkeypatch, translator)
    output = tmp_path / "spec.json"
    code = cli.main(["translate", "--text", SOURCE, "--yes", "--accept-semantic-risk", "--out", str(output)])
    streams = capsys.readouterr()
    assert code == 0 and len(translator.prompts) == 2
    assert "translation repair rounds used: 1 (at most 1)" in streams.err
    record = json.loads(output.with_suffix(".semantic-audit.json").read_text())
    assert record["translation_repair_rounds"] == 1 and record["translation_max_repairs"] == 1
    assert "Repair rounds used: 1" in "\n".join(json.loads(output.read_text())["_comment"])


def test_cli_translate_without_repair_states_zero_in_the_record(monkeypatch, tmp_path, capsys):
    translator = Scripted(GOOD)
    _translator_factory(monkeypatch, translator)
    output = tmp_path / "spec.json"
    assert cli.main(["translate", "--text", SOURCE, "--yes", "--accept-semantic-risk", "--out", str(output)]) == 0
    capsys.readouterr()
    record = json.loads(output.with_suffix(".semantic-audit.json").read_text())
    assert record["translation_repair_rounds"] == 0
    assert "Repair rounds used" not in "\n".join(json.loads(output.read_text())["_comment"])


def test_cli_max_repairs_zero_disables_and_the_failure_is_loud(monkeypatch, tmp_path, capsys):
    translator = Scripted(BAD_JSON, GOOD)
    _translator_factory(monkeypatch, translator)
    code = cli.main(["translate", "--text", SOURCE, "--max-repairs", "0", "--yes", "--out", str(tmp_path / "s.json")])
    assert code == 2 and len(translator.prompts) == 1
    assert "translation failed" in capsys.readouterr().err


def test_cli_exhausted_repairs_report_the_rounds(monkeypatch, tmp_path, capsys):
    translator = Scripted(BAD_JSON)
    _translator_factory(monkeypatch, translator)
    code = cli.main(["translate", "--text", SOURCE, "--max-repairs", "2", "--yes", "--out", str(tmp_path / "s.json")])
    err = capsys.readouterr().err
    assert code == 2 and len(translator.prompts) == 3
    assert "translation repair rounds used: 2 (at most 2)" in err


def test_cli_rejects_more_than_three_repairs(capsys):
    with pytest.raises(SystemExit):
        cli.main(["translate", "--text", SOURCE, "--max-repairs", "4"])
    assert "invalid choice" in capsys.readouterr().err


def test_derive_report_ask_repairs_and_records_it(monkeypatch, tmp_path, capsys):
    translator = Scripted(BAD_DISCRETE, GOOD)
    _translator_factory(monkeypatch, translator)
    out = tmp_path / "out"
    code = cli.main(["derive-report", "--ask", SOURCE, "--yes", "--accept-semantic-risk",
                     "--no-formal", "--out-dir", str(out)])
    assert code in (10, 0) and len(translator.prompts) == 2
    record = json.loads((out / "semantic_audit.json").read_text())
    assert record["translation_repair_rounds"] == 1
    assert "translation repair rounds used: 1" in capsys.readouterr().err


# Key files --------------------------------------------------------------------------------------

def _stub_anthropic(monkeypatch, reply):
    seen = {"keys": [], "prompts": []}

    class Messages:
        def create(self, *, model, max_tokens, messages):
            seen["prompts"].append(messages[0]["content"])
            index = len(seen["prompts"]) - 1
            text = reply[min(index, len(reply) - 1)]
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=text)])

    class Anthropic:
        def __init__(self, api_key):
            seen["keys"].append(api_key)
            self.messages = Messages()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Anthropic))
    return seen


def _scan(root, capsys_text: str) -> None:
    assert KEY not in capsys_text
    for path in root.rglob("*"):
        if path.is_file():
            assert KEY.encode() not in path.read_bytes(), path


def test_translate_reads_the_key_file_inside_the_program_and_never_prints_it(monkeypatch, tmp_path, capsys):
    keyfile = tmp_path / "key"
    keyfile.write_text(KEY + "\n")
    seen = _stub_anthropic(monkeypatch, [BAD_JSON, GOOD])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = tmp_path / "out" / "spec.json"
    code = cli.main(["translate", "--text", SOURCE, "--api-key-file", str(keyfile), "--yes",
                     "--accept-semantic-risk", "--out", str(out)])
    streams = capsys.readouterr()
    assert code == 0 and seen["keys"] == [KEY, KEY]  # the key reached the SDK, once per request
    _scan(tmp_path / "out", streams.out + streams.err)
    assert str(keyfile) not in out.read_text() and KEY not in out.with_suffix(".semantic-audit.json").read_text()


def test_ask_accepts_a_key_file_too(monkeypatch, tmp_path, capsys):
    keyfile = tmp_path / "key"
    keyfile.write_text(KEY)
    seen = _stub_anthropic(monkeypatch, [GOOD])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = cli.main(["derive-report", "--ask", SOURCE, "--api-key-file", str(keyfile), "--yes",
                     "--accept-semantic-risk", "--no-formal", "--out-dir", str(tmp_path / "out")])
    streams = capsys.readouterr()
    assert code in (0, 10) and seen["keys"] == [KEY]
    _scan(tmp_path / "out", streams.out + streams.err)


@pytest.mark.parametrize("content", ["", "has space inside\n", "ünïcode\n"])
def test_an_unusable_key_file_is_refused_without_quoting_it(monkeypatch, tmp_path, capsys, content):
    keyfile = tmp_path / "key"
    keyfile.write_text(content)
    _stub_anthropic(monkeypatch, [GOOD])
    code = cli.main(["translate", "--text", SOURCE, "--api-key-file", str(keyfile), "--yes"])
    err = capsys.readouterr().err
    assert code == 2 and "could not be used" in err and "api_key_malformed" in err
    assert content.strip() == "" or content.strip() not in err


def test_a_missing_or_irregular_key_file_names_the_cause(monkeypatch, tmp_path, capsys):
    _stub_anthropic(monkeypatch, [GOOD])
    assert cli.main(["translate", "--text", SOURCE, "--api-key-file", str(tmp_path / "absent"), "--yes"]) == 2
    assert "api_key_file_unreadable" in capsys.readouterr().err
    assert cli.main(["translate", "--text", SOURCE, "--api-key-file", str(tmp_path), "--yes"]) == 2
    assert "api_key_file_not_regular" in capsys.readouterr().err


def test_a_key_and_a_key_file_together_are_refused(monkeypatch, tmp_path, capsys):
    keyfile = tmp_path / "key"
    keyfile.write_text(KEY)
    seen = _stub_anthropic(monkeypatch, [GOOD])
    code = cli.main(["translate", "--text", SOURCE, "--api-key-file", str(keyfile), "--api-key", "other", "--yes"])
    assert code == 2 and seen["keys"] == [] and "at most one of --api-key and --api-key-file" in capsys.readouterr().err


def test_the_missing_key_message_names_the_key_file_option(monkeypatch, capsys):
    _stub_anthropic(monkeypatch, [GOOD])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert cli.main(["translate", "--text", SOURCE, "--yes"]) == 2
    assert "--api-key-file PATH" in capsys.readouterr().err
