"""The LLM-written end-to-end statements and proofs (experiments/proof_end_to_end).

The static checker runs on every case (fast, no Lean). One small case is compiled
when the pinned Lean toolchain is available. The directory is part of the git
repository, not of the source distribution; without it the module is skipped.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_llm_example", REPO / "scripts" / "check_llm_example.py")
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)

pytestmark = pytest.mark.skipif(not checker.EXAMPLES.is_dir(),
                                reason="experiments/ is not part of the source distribution")
CASES = checker.case_dirs() if checker.EXAMPLES.is_dir() else []

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def test_all_fifteen_cases_are_packaged():
    names = {c.name.split("_")[0] for c in CASES}
    assert names == {"A15", "B01", "C01", "C02", "D02", "D03", "E02", "E03", "E04", "E06",
                     "E08", "F02", "F03", "F04", "F05"}


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_static_check(case):
    assert checker.check_manifest(case) == []
    proofs = checker.proof_files(case)
    assert proofs, "every example packages at least one verified proof"
    for proof in proofs:
        assert checker.check_proof_static(case / "Statement.lean", proof) == [], proof.name
    assert (case / "CASE.md").is_file()


def test_every_proof_prints_its_axioms():
    for case in CASES:
        for proof in checker.proof_files(case):
            assert "#print axioms" in proof.read_text(encoding="utf-8"), proof


def test_checker_rejects_a_tampered_proof(tmp_path):
    case = next(c for c in CASES if c.name.startswith("D03"))
    proof = case / "Proof.sonnet.lean"
    lines = proof.read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("theorem "))
    lines[i] = lines[i] + " -- tampered"          # comment-only edits are still byte changes
    lines.insert(i, "axiom cheat : False")
    bad = tmp_path / "Proof.lean"
    bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert checker.check_proof_static(case / "Statement.lean", bad)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_no_sanitisation_artifacts(case):
    for f in [case / "Statement.lean"] + checker.proof_files(case):
        assert checker.check_hygiene(f) == [], f.name


def test_hygiene_scanner_flags_artifacts(tmp_path):
    bad = tmp_path / "x.lean"
    bad.write_text("-- see /home/alice/notes\n-- <REDACTED>\n-- TO" + "DO tidy\n", encoding="utf-8")
    assert len(checker.check_hygiene(bad)) == 3


def test_verification_record_matches_shipped_files():
    assert checker.check_verification_record() == []


def test_verification_record_detects_a_changed_file(tmp_path, monkeypatch):
    import shutil
    ex = tmp_path / "proof_end_to_end"
    shutil.copytree(checker.EXAMPLES, ex)
    monkeypatch.setattr(checker, "EXAMPLES", ex)
    victim = ex / "A15_score_span_mean" / "Proof.sonnet.lean"
    victim.write_text(victim.read_text(encoding="utf-8") + "\n-- edited\n", encoding="utf-8")
    assert any("A15_score_span_mean sonnet" in e for e in checker.check_verification_record())


def test_axiom_parser():
    out = ("'a' depends on axioms: [propext, Classical.choice,\n Quot.sound]\n"
           "'b' depends on axioms: [propext, sorryAx]\n")
    sets = checker.parse_axiom_sets(out)
    assert sets[0] == checker.STANDARD_AXIOMS and "sorryAx" in sets[1]


@lean_available
def test_d03_compiles():
    case = next(c for c in CASES if c.name.startswith("D03"))
    assert checker.compile_proof(case / "Proof.sonnet.lean") == []
