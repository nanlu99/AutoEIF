"""Pinned lexical-context regressions; real binding checks run separately."""
from dataclasses import replace
from hashlib import sha256

import pytest

from autoeif.formal import prelude_pin as pp
from autoeif.formal.runner import (
    _statement_open_lines,
    bare_open_lines,
    strip_comments_and_literals,
)


def _source(prefix=""):
    with pp.recording() as record:
        block = pp.inline_prelude("FiniteReferenceGradient.lean",
                                  "strip_imports_and_axiom_prints")
    source = (prefix + "import Mathlib\nopen MeasureTheory\nopen scoped ENNReal\n"
              + block + "\nnamespace AutoEIF.Generated\n"
              "open AsymptoticStatistics.Core\n"
              "theorem context_fixture : True := by trivial\nend AutoEIF.Generated\n")
    return source, pp.pin_source(source, record)


@pytest.mark.parametrize("prefix", ["", "-- π λ Ω are UTF-8 byte-offset controls\n"])
def test_pinned_internal_opens_do_not_leak_into_global_statement_context(prefix):
    source, pins = _source(prefix)
    original_sha = sha256(source.encode()).hexdigest()
    assert pp.prelude_violation(source, pins) is None
    unfiltered = bare_open_lines(strip_comments_and_literals(source))
    assert any("AutoEIF.CondExpPath" in line for line in unfiltered)
    assert _statement_open_lines(source, pins) == [
        "open MeasureTheory", "open scoped ENNReal", "open AsymptoticStatistics.Core"]
    assert sha256(source.encode()).hexdigest() == original_sha
    # The reference still contains the exact repository namespaces and opens.
    reference = pp.reference_source(pins)
    assert "namespace AutoEIF.FiniteReferenceGradient" in reference
    assert "open AutoEIF.CondExpPath AutoEIF.CondExpFixedWeight" in reference


def test_no_pin_behavior_remains_exactly_unchanged():
    source, _ = _source()
    assert _statement_open_lines(source) == bare_open_lines(strip_comments_and_literals(source))


def test_f04_states_its_kernel_namespace_outside_pinned_libraries():
    from test_prelude_pinning_lean import _art

    artifact = _art("F04")
    opens = _statement_open_lines(artifact.source, artifact.prelude_pins)
    assert "open ProbabilityTheory" in opens
    assert "Kernel" in artifact.expected_type


@pytest.mark.parametrize("mutation", ["offset", "length", "block", "file"])
def test_bad_or_drifted_pins_cannot_hide_context(mutation):
    source, pins = _source("-- Unicode π\n")
    pin = pins[0]
    changes = {"offset": {"offset": pin.offset + 1},
               "length": {"length": pin.length - 1},
               "block": {"block_sha256": "0" * 64},
               "file": {"file_sha256": "0" * 64}}
    with pytest.raises(ValueError):
        _statement_open_lines(source, (replace(pin, **changes[mutation]),))


def test_multiple_pins_keep_external_opens_and_scoped_command_exclusion():
    with pp.recording() as record:
        left = pp.inline_prelude("FiniteReferenceCells.lean", "strip_imports_and_axiom_prints")
        right = pp.inline_prelude("FiniteReferenceGradient.lean", "strip_imports_and_axiom_prints")
    source = ("import Mathlib\nopen MeasureTheory\n" + left
              + "\nopen scoped ENNReal\n" + right
              + "\nopen AsymptoticStatistics.Core\n"
              + "open Fake in theorem unused : True := trivial\n")
    pins = pp.pin_source(source, record)
    assert len(pins) == 2
    assert _statement_open_lines(source, pins) == [
        "open MeasureTheory", "open scoped ENNReal", "open AsymptoticStatistics.Core"]
