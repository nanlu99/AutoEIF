"""Typed problem spec: optional top-level ``spec_version`` (absent means 1)."""
from __future__ import annotations

import json

import pytest

from autoeif import cli
from autoeif.bundle import spec_record
from autoeif.spec import SPEC_VERSION, ProblemSpec, SpecError

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def test_current_spec_version():
    assert SPEC_VERSION == 1


def test_spec_without_version_is_version_one_and_unchanged():
    plain = ProblemSpec.from_dict(MEAN_SPEC)
    stated = ProblemSpec.from_dict({"spec_version": 1, **MEAN_SPEC})
    assert plain == stated
    # The field is checked, never stored: the record (and every hash built on
    # it) is the same with and without it.
    assert spec_record(plain) == spec_record(stated)
    assert "spec_version" not in json.dumps(spec_record(stated))


@pytest.mark.parametrize("bad", [2, 0, "1", 1.0, True, None])
def test_spec_with_another_version_is_refused(bad):
    with pytest.raises(SpecError, match="unsupported spec_version"):
        ProblemSpec.from_dict({"spec_version": bad, **MEAN_SPEC})


def test_cli_refuses_an_unknown_spec_version_as_invalid_input(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"spec_version": 2, **MEAN_SPEC}))
    code = cli.main(["derive-report", "--spec", str(spec), "--no-formal",
                     "--out-dir", str(tmp_path / "out")])
    assert code == 2
    assert "unsupported spec_version 2" in capsys.readouterr().err
