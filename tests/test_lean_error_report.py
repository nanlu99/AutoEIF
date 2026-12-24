"""What Lean said, shown for a certificate it rejected.

Lean writes its diagnostics to standard output, so the runner's ``stderr`` is empty
for a failed compile. The report shows the first lines of the output (paths removed),
the class of the messages and one line of advice per class; ``report.json`` carries
``lean_error_summary`` and the bundle holds ``lean_output.txt``.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

from autoeif.formal import lean_errors as E
from autoeif.formal.runner import LeanResult
from autoeif.report import lean_error_summary, to_json, to_markdown  # noqa: F401

PATH = "/srv/work/user/run-123/AutoEIFCertificate_058d925e806b.lean"

TYPE_MISMATCH = (
    f"{PATH}:258:55: error: Application type mismatch: The argument\n  Q\nhas type\n  Ω → ℝ\n"
    "but is expected to have type\n  Measure Ω\nin the application\n  PsiDeriv.psiMean f Q\n"
    f"{PATH}:272:9: error: unsolved goals\nP : Measure Ω\n⊢ False\n")
HEARTBEAT = (f"{PATH}:571:4: error: (deterministic) timeout at `whnf`, maximum number of "
             "heartbeats (200000) has been reached\nUse `set_option maxHeartbeats <num>`.\n")
UNKNOWN = (f"{PATH}:12:3: error: unknown identifier 'hden'\n"
           f"{PATH}:30:1: error: unknown constant 'AutoEIF.Generated.candidate_form'\n")
UNSOLVED = f"{PATH}:90:2: error: unsolved goals\ncase h\n⊢ a = b\n"
OTHER = f"{PATH}:5:1: error: failed to synthesize\n  Foo\n"


def test_paths_are_removed_and_the_first_twelve_lines_kept():
    long = PATH + ":1:1: error: type mismatch\n" + "".join(f"line {i}\n" for i in range(40))
    s = E.error_summary(long)
    assert len(s["first_lines"]) == 12 and s["lines_omitted"] == 29
    assert s["first_lines"][0] == "AutoEIFCertificate_058d925e806b.lean:1:1: error: type mismatch"
    assert "/srv/work" not in json.dumps(s)


def test_each_class_is_recognised_with_one_line_of_advice():
    for text, code in ((TYPE_MISMATCH, "TYPE_MISMATCH"), (HEARTBEAT, "HEARTBEAT_LIMIT"),
                       (UNKNOWN, "UNKNOWN_IDENTIFIER"), (UNSOLVED, "UNSOLVED_GOALS")):
        s = E.error_summary(text)
        assert s["first_error_class"] == code, code
        assert code in [c["class"] for c in s["classes"]]
        assert all("\n" not in c["advice"] and c["advice"] for c in s["classes"])


def test_classes_are_counted_in_order_of_first_appearance_and_unrecognised_ones_are_said():
    s = E.error_summary(TYPE_MISMATCH + OTHER)
    assert [(c["class"], c["count"]) for c in s["classes"]] == [("TYPE_MISMATCH", 1), ("UNSOLVED_GOALS", 1)]
    assert s["error_count"] == 3 and s["unrecognised_count"] == 1
    assert E.error_summary(OTHER)["first_error_class"] == "UNRECOGNISED"
    assert E.error_summary(UNKNOWN)["classes"][0]["count"] == 2


def test_no_error_message_no_summary():
    assert E.error_summary("") is None
    assert E.error_summary("warning only\n") is None
    assert E.error_summary(f"{PATH}:1:1: warning: unused variable\n") is None


def test_markdown_section():
    lines = E.markdown_lines(E.error_summary(HEARTBEAT))
    assert lines[0] == "## Lean errors (first lines)"
    assert any("HEARTBEAT_LIMIT" in ln for ln in lines)
    assert E.markdown_lines(None) == []


def test_the_runner_record_fills_stderr_tail_from_standard_output_only_for_a_failed_proof():
    failed = LeanResult(status="PROOF_FAILED", stdout=HEARTBEAT, stderr="")
    assert "maximum number of heartbeats" in failed.to_dict()["stderr_tail"]
    assert "/srv/work" not in failed.to_dict()["stderr_tail"]
    assert LeanResult(status="PROOF_FAILED", stdout=HEARTBEAT, stderr="boom").to_dict()["stderr_tail"] == "boom"
    assert LeanResult(status="VERIFIED", stdout="'x' depends on axioms").to_dict()["stderr_tail"] == ""
    assert LeanResult(status="UNAVAILABLE", stdout=HEARTBEAT).to_dict()["stderr_tail"] == ""


def _result(status="PROOF_FAILED", stdout=TYPE_MISMATCH, withheld=None):
    return SimpleNamespace(formal=SimpleNamespace(status=status, stdout=stdout),
                           candidate_withheld=withheld)


def test_the_report_summary_exists_only_for_a_failed_proof_that_is_not_withheld():
    assert lean_error_summary(_result())["first_error_class"] == "TYPE_MISMATCH"
    assert lean_error_summary(_result(status="VERIFIED")) is None
    assert lean_error_summary(_result(withheld={"reason": "x"})) is None
    assert lean_error_summary(SimpleNamespace(formal=None, candidate_withheld=None)) is None
