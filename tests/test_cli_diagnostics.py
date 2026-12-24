"""What a user sees when something is wrong, and what the exit code says.

The command line says exactly what it established, and a wrong report about the
run is the same class of defect as a wrong answer. Four properties, none of which
changes a mathematical result:

    * printing the prompt — the documented route for a user with no API key —
      exits 0, so a script checking the status sees a success;
    * a specification that parses but fails a cross-field check prints
      ``error: ...`` like every other invalid input, not an internal traceback;
    * a public parameter given the wrong type is reported as that mistake, not by
      naming an internal serializer method;
    * the shipped examples resolve in an installed environment, and a missing
      *resource* is not reported as a bad *argument*.

The last is asserted here because its failure mode is invisible in a source
checkout, which is where tests usually run.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import sympy as sp

from autoeif import cli, pipeline
from autoeif.spec import ProblemSpec

MEAN = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}

#: Parses field by field, then fails the whole-specification check: the
#: estimand names a coordinate the model does not observe. This is the class of
#: error that must be reported, not escape as a traceback, because it can only
#: be decided once both halves are in hand.
CROSS_FIELD = {"estimand": {"kind": "covariance", "of": "Y", "other": "Q"},
               "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}}


# --------------------------------------------------------------- the prompt
def test_printing_the_prompt_is_a_success(capsys):
    """`--print-prompt` is the no-network route; it must not exit like a failure."""
    code = cli.main(["translate", "--text", "the mean of Y", "--print-prompt"])
    out = capsys.readouterr().out
    assert code == 0
    # It must have actually printed the thing, not merely exited politely.
    assert len(out) > 1000
    assert "JSON" in out


def test_printing_the_prompt_from_the_ask_route_is_also_a_success(capsys):
    """The same flag is reachable from `derive-report --ask`, by the same path."""
    code = cli.main(["derive-report", "--ask", "the mean of Y", "--print-prompt"])
    assert code == 0
    assert len(capsys.readouterr().out) > 1000


def test_a_missing_description_is_refused_in_words(capsys):
    """No --text and no --text-file is a usage error, not an exception."""
    code = cli.main(["translate", "--print-prompt"])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("error: ")
    assert "--text" in err
    assert "Traceback" not in err


# ------------------------------------------------------- cross-field errors
def test_a_cross_field_error_is_refused_like_every_other_bad_spec(capsys, tmp_path):
    """The whole-specification check reaches the user the same way as the rest."""
    spec_file = tmp_path / "bad.json"
    spec_file.write_text(json.dumps(CROSS_FIELD), encoding="utf-8")
    code = cli.main(["derive-report", "--spec", str(spec_file),
                     "--no-formal", "--out-dir", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert code == 2, "a cross-field error must not exit like a crash"
    assert "error: " in err
    assert "absent from model.observation" in err, "keep the useful message"
    assert "Traceback" not in err


def test_a_valid_spec_still_runs(tmp_path):
    """Validating the whole specification up front must not refuse a valid specification."""
    spec_file = tmp_path / "ok.json"
    spec_file.write_text(json.dumps(MEAN), encoding="utf-8")
    code = cli.main(["derive-report", "--spec", str(spec_file),
                     "--no-formal", "--out-dir", str(tmp_path / "out")])
    assert code not in (1, 2), f"a well-formed specification was refused ({code})"
    assert (tmp_path / "out" / "report.json").is_file()


# ------------------------------------------------------- candidate_override
def test_candidate_override_refuses_a_sympy_expression_by_name():
    """A public parameter names the mistake, not an internal attribute."""
    spec = ProblemSpec.from_dict(MEAN)
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(TypeError) as excinfo:
            pipeline.run(spec, artifact_dir=Path(d), skip_formal=True,
                         candidate_override=sp.Symbol("Y_star") - sp.Symbol("m"))
    msg = str(excinfo.value)
    assert "candidate_override" in msg
    assert "IRNode" in msg
    assert "from_sympy" in msg, "say how to convert, not only that it is wrong"
    assert "serialize" not in msg, "the message names the mistake, not an internal method"


def test_candidate_override_still_accepts_an_ir_node():
    """Mutation testing passes IR nodes; the guard must not break that."""
    spec = ProblemSpec.from_dict(MEAN)
    with tempfile.TemporaryDirectory() as d:
        derived = pipeline.run(spec, artifact_dir=Path(d), skip_formal=True)
        injected = pipeline.run(spec, artifact_dir=Path(d), skip_formal=True,
                                candidate_override=derived.candidate_node)
    assert injected.candidate_sha == derived.candidate_sha


# ------------------------------------------------------------ the shipped examples
def test_the_shipped_examples_are_findable():
    """Whatever the layout, `demo` must find the specs it advertises.

    In a checkout this passes through the fallback branch; in an installed
    wheel it passes through the package resource. The defect it guards is only
    visible in the second, which is why the assertion is on the contract
    (a container and some names) rather than on a path.
    """
    container, names = cli._example_specs()
    assert container is not None, (
        "no example specifications found as a package resource or in a "
        "checkout; an installed wheel needs the examples/specs force-include"
    )
    assert "variance" in names, f"expected the documented example; got {names}"


def test_a_missing_example_and_missing_examples_are_different_failures(
        monkeypatch, capsys, tmp_path):
    """A bad argument and an absent resource must not share an exit code."""
    # A name that does not exist, with the specs present: a usage error.
    code = cli.main(["demo", "--example", "no-such-example", "--no-formal",
                     "--out-dir", str(tmp_path / "a")])
    assert code == 2
    assert "no example named" in capsys.readouterr().err

    # The specs absent altogether: a packaging fault, reported as one.
    monkeypatch.setattr(cli, "_example_specs", lambda: (None, []))
    code = cli.main(["demo", "--example", "variance", "--no-formal",
                     "--out-dir", str(tmp_path / "b")])
    err = capsys.readouterr().err
    assert code == cli._EXIT_MISSING_RESOURCE
    assert code != 2, "a missing resource must not look like a bad argument"
    assert "not available" in err


# ------------------------------------------------------------ unknown --kind
@pytest.mark.parametrize("argv", [
    ["explain-input", "--kind", "no_such_kind"],
    ["translate", "--text", "the mean of Y", "--print-prompt", "--kind", "no_such_kind"],
])
def test_an_unknown_kind_is_a_usage_error_not_a_traceback(argv, capsys):
    code = cli.main(argv)
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("error: unknown estimand kind 'no_such_kind'")
    assert "Traceback" not in err


def test_the_top_level_help_states_the_execute_exit_mapping(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "execute and execute-request (scalar family) exit with the derive-report code" in out
    assert "docs/public-interface.md, section 5" in out


# ------------------------------------------------------------ exit 15: Lean not found
def test_lean_not_found_names_the_no_formal_form_of_the_same_command(monkeypatch, capsys):
    from autoeif.formal.requirement import EXIT_LEAN_REQUIRED, LeanNotFoundError

    def no_lean(args):
        raise LeanNotFoundError("AutoEIF requires Lean")

    monkeypatch.setattr(cli, "_cmd_derive_report", no_lean)
    code = cli.main(["derive-report", "--spec", "my spec.json"])
    err = capsys.readouterr().err
    assert code == EXIT_LEAN_REQUIRED
    assert err.startswith("error: AutoEIF requires Lean")
    assert "next: to run without Lean (numerical checks only, no certificate): " \
           "autoeif derive-report --spec 'my spec.json' --no-formal" in err
