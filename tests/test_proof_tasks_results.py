"""The shipped results of the four fixed proof tasks (experiments/proof_tasks/) are self-consistent.

No Lean is needed: the test re-hashes the shipped files and compares them with the recorded checker output. It does
not run the checker (see the README of that directory for the command).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

DIR = Path(__file__).resolve().parent.parent / "experiments" / "proof_tasks"
TASKS = ["D01", "E01", "A09", "A16"]

pytestmark = pytest.mark.skipif(not DIR.exists(), reason="fixed task results not shipped")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("task", TASKS)
def test_checker_output_describes_shipped_files(task):
    d = DIR / task
    chk = json.loads((d / "check.json").read_text(encoding="utf-8"))
    assert chk["accepted"] is True and chk["stage"] == "accepted"
    assert chk["proof_sha256"] == _sha(d / "Proof.lean")
    assert _sha(d / "Statement.lean") in (d / "statement.sha256").read_text(encoding="utf-8")
    assert chk["axioms"] == ["propext", "Classical.choice", "Quot.sound"]
    expected = "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL" if task == "A16" else "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert chk["scope"] == expected
    assert (d / "spec.json").exists()


def test_proof_differs_from_the_frozen_statement():
    for task in TASKS:
        d = DIR / task
        stmt = (d / "Statement.lean").read_text(encoding="utf-8")
        proof = (d / "Proof.lean").read_text(encoding="utf-8")
        assert stmt != proof


def test_results_table_and_readme_are_what_collect_results_writes():
    """`collect_results.py --check` is clean: the committed README.md and results.csv are its output."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("proof_tasks_collect_results", DIR / "collect_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--check"]) == 0
