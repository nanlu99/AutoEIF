"""``--max-proposals`` states, and enforces, the range its runtime accepts.

``execute`` runs :func:`autoeif.execution.execute` (0..4 proposals) and
``execute-request`` runs :func:`autoeif.request_execution.execute_request` (0..2).
The help text names the range and the parser refuses a value outside it as a usage
error before any input is read. No network.
"""
from __future__ import annotations

import pytest

from autoeif.cli import main

LIMITS = {"execute": (["--spec", "spec.json"], 4), "execute-request": (["--request", "req.json"], 2)}


@pytest.mark.parametrize("command", sorted(LIMITS))
def test_the_help_names_the_runtime_range(command, capsys):
    with pytest.raises(SystemExit):
        main([command, "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert f"provider proposals, 0..{LIMITS[command][1]} (default 2)" in text


@pytest.mark.parametrize("command", sorted(LIMITS))
def test_a_value_outside_the_range_is_a_usage_error(command, capsys):
    args, limit = LIMITS[command]
    for bad in (str(limit + 1), "-1", "two"):
        with pytest.raises(SystemExit) as exc:
            main([command, *args, "--max-proposals", bad])
        assert exc.value.code == 2
        assert f"expected an integer in 0..{limit}" in capsys.readouterr().err
