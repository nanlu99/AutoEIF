"""What the command line says: the exit-code tables of ``--help``, the option help, and the hints after a translation.

No network and no key: translations come from ``--response-file`` or a stub of the vendor SDK.
"""
from __future__ import annotations

import builtins
import json
import sys
import types

import pytest

from autoeif import cli, nl

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"], "structured_assumptions": [{"kind": "iid"}]}}
SOURCE = "Observations are iid. Estimate the mean of Y."


def _help(*argv: str, capsys) -> str:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([*argv, "--help"])
    return capsys.readouterr().out


# Exit-code tables ---------------------------------------------------------------------------------

def test_derive_report_help_lists_every_exit_code_the_command_can_return(capsys):
    text = _help("derive-report", capsys=capsys)
    assert "exit codes of derive-report and demo" in text
    from autoeif.formal.requirement import EXIT_LEAN_REQUIRED
    codes = (set(cli._EXIT.values()) | set(cli._EXIT_GUARDED.values()) | set(cli._EXIT_ADJUDICATED.values())
             | {cli._EXIT_PARTIAL_CERTIFICATE, cli._EXIT_MISSING_RESOURCE, cli._EXIT_FORMAL_NOT_COMPLETED,
                cli._EXIT_END_TO_END_REQUIRED, cli._EXIT_SCOPE_UNAVAILABLE, EXIT_LEAN_REQUIRED, 2, 3})
    listed = {int(line.split()[0]) for line in cli.DERIVE_REPORT_EXIT_CODES.splitlines()
              if line.startswith("  ") and line.split()[0].isdigit()}
    assert listed == codes
    for code in codes:
        assert f"\n  {code:<3} " in text, code


def test_the_top_level_help_says_where_the_exit_codes_are_and_has_no_markup(capsys):
    text = _help(capsys=capsys)
    assert "``" not in text and "exit codes: each command has its own" in text
    assert "autoeif derive-report --help" in text and "autoeif lean-assist --help" in text


def test_require_end_to_end_help_states_the_exit_without_the_flag(capsys):
    text = "".join(_help("derive-report", capsys=capsys).split())       # argparse wraps at spaces and hyphens
    assert "".join(("Without this flag such a run exits 0 when the candidate is certified relative to the compiled "
                    "derivative (12 only when the kernel-accepted artifact certifies nothing, certification_basis "
                    "NONE)").split()) in text
    assert "exits12,whichisdistinct" not in text


# Option help --------------------------------------------------------------------------------------

def test_translate_help_states_the_defaults_and_the_prompt_versions(capsys):
    text = " ".join(_help("translate", capsys=capsys).split())
    assert "anthropic (default)" in text and f"anthropic: {nl.PROVIDERS['anthropic'].default_model}" in text
    assert nl.PROVIDERS["anthropic"].default_model == "claude-sonnet-5-5"
    assert f"{', '.join(nl.PROMPT_VERSIONS)}. {nl.DEFAULT_PROMPT_VERSION} is the current default" in text
    assert (f"{', '.join(nl.RECORDED_PROMPT_VERSIONS)} are the recorded prompts of the evaluation, "
            "kept and sent byte for byte") in text
    assert "default openai" in text and "AUDIT_UNAVAILABLE" in text


def _subparsers(parser, path=("autoeif",)):
    """Every (command path, parser) of the CLI, nested subcommands included."""
    import argparse

    yield path, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            seen = set()
            for name, sub in action.choices.items():
                if id(sub) not in seen:
                    seen.add(id(sub))
                    yield from _subparsers(sub, (*path, name))


def test_every_option_of_every_command_has_help():
    import argparse

    missing = [f"{' '.join(path)} {'/'.join(action.option_strings) or action.dest}"
               for path, parser in _subparsers(cli.build_parser())
               for action in parser._actions
               if not isinstance(action, (argparse._HelpAction, argparse._SubParsersAction))
               and not (action.help or "").strip()]
    assert missing == []


def test_every_command_has_its_own_summary():
    import argparse

    top = cli.build_parser()
    action = next(a for a in top._actions if isinstance(a, argparse._SubParsersAction))
    summaries = {c.dest: c.help for c in action._choices_actions}
    assert all(text and text.strip() for text in summaries.values())
    assert summaries["solve"] != summaries["replay-solve"]
    assert len(set(summaries.values())) == len(summaries)


def test_option_help_has_no_cluster_or_first_person_wording(capsys):
    texts = []
    for path, _ in _subparsers(cli.build_parser()):
        if len(path) > 1:
            texts.append(" ".join(_help(*path[1:], capsys=capsys).split()))
    text = " ".join(texts)
    for phrase in ("compute node", "service of ours", "reviewing source and Spec", "repository's runner"):
        assert phrase not in text, phrase
    # one letter for the path score in every path-class statement
    assert "(1 + t s) dP" not in text and "(1 + t g) dP" in text


def test_explain_input_grammar_documents_the_structured_assumptions(capsys):
    assert cli.main(["explain-input", "--grammar"]) == 0
    out = capsys.readouterr().out
    assert "model.structured_assumptions" in out
    assert nl.structured_assumptions_reference(include_discrete=True) in out


def test_list_puts_a_long_name_on_its_own_line(capsys):
    from autoeif.spec import SUPPORTED_ESTIMANDS

    assert cli.main(["list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    for name, text in SUPPORTED_ESTIMANDS.items():
        row = next(i for i, line in enumerate(lines) if line.startswith(f"  {name} ") or line == f"  {name}")
        described = lines[row] if lines[row] != f"  {name}" else lines[row + 1]
        assert described.endswith(text)
        assert described.index(text) == 2 + cli._LIST_NAME_WIDTH + 1


# The translation hints ------------------------------------------------------------------------------

@pytest.fixture
def reply(tmp_path):
    path = tmp_path / "reply.json"
    path.write_text(json.dumps({"status": "ok", "spec": MEAN}))
    return path


def test_a_missing_response_file_is_a_usage_error_not_a_traceback(tmp_path, capsys):
    for argv in (["translate", "--text", SOURCE], ["derive-report", "--ask", SOURCE, "--no-formal",
                                                   "--out-dir", str(tmp_path / "out")]):
        code = cli.main([*argv, "--response-file", str(tmp_path / "absent.json")])
        err = capsys.readouterr().err
        assert code == 2 and f"error: --response-file {tmp_path / 'absent.json'}: No such file" in err


def test_without_a_terminal_the_hint_names_the_flags_that_accept_the_reading(monkeypatch, reply, capsys):
    def no_terminal(prompt=""):
        raise EOFError
    monkeypatch.setattr(builtins, "input", no_terminal)
    # The semantic audit is unresolved (no audit model): the risk question is asked first.
    assert cli.main(["translate", "--text", SOURCE, "--response-file", str(reply)]) == 3
    err = capsys.readouterr().err
    assert "no terminal to acknowledge the semantic risk on" in err and "--yes --accept-semantic-risk" in err
    # With --accept-semantic-risk the confirmation question is next.
    assert cli.main(["translate", "--text", SOURCE, "--response-file", str(reply), "--accept-semantic-risk"]) == 3
    err = capsys.readouterr().err
    [hint] = [line for line in err.splitlines() if line.startswith("no terminal to confirm on")]
    assert "--yes --accept-semantic-risk to accept it" in hint and "--out" not in hint


def test_the_next_step_after_translate_says_that_derive_report_confirms_again(tmp_path, reply, capsys):
    out = tmp_path / "spec.json"
    assert cli.main(["translate", "--text", SOURCE, "--response-file", str(reply), "--yes",
                     "--accept-semantic-risk", "--out", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert f"run: autoeif derive-report --spec {out}" in lines
    [note] = [line for line in lines if "confirms the reading again" in line]
    assert str(out.with_suffix(".semantic-audit.json")) in note and "--yes --accept-semantic-risk" in note


# The endpoint the egress notice names is the endpoint called ----------------------------------------

def _stub_anthropic(monkeypatch):
    seen: list = []

    class Messages:
        def create(self, *, model, max_tokens, messages):
            seen[-1]["model"] = model
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="{}")])

    class Anthropic:
        def __init__(self, **kwargs):
            seen.append(dict(kwargs))
            self.messages = Messages()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Anthropic))
    return seen


def test_the_anthropic_translator_calls_the_base_url_its_notice_names(monkeypatch):
    seen = _stub_anthropic(monkeypatch)
    notes: list = []
    url = "http://127.0.0.1:9/v1"
    nl.make_translator("anthropic", api_key="k", base_url=url, on_egress=notes.append)("prompt")
    assert seen[-1]["base_url"] == url and url in notes[-1]
    nl.make_translator("anthropic", api_key="k", on_egress=notes.append)("prompt")
    assert "base_url" not in seen[-1] and "the anthropic API" in notes[-1]
    assert seen[-1]["model"] == "claude-sonnet-5-5"


# A provider file with an unknown key ---------------------------------------------------------------

def test_assist_names_an_unknown_provider_file_key(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(MEAN))
    config = tmp_path / "provider.json"
    config.write_text(json.dumps({"config": {"provider": "local_llama", "requested_model": "Llama-local",
                                             "local_base_url": "http://127.0.0.1:8000/v1", "max_call": 3},
                                  "paths": {"scratch_root": str(tmp_path)}, "ledger": str(tmp_path / "l.jsonl")}))
    code = cli.main(["derive-report", "--spec", str(spec), "--no-formal", "--assist", "--assist-provider-config",
                     str(config), "--out-dir", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert code == 2 and "unknown key(s) in the provider file's config: max_call" in err
