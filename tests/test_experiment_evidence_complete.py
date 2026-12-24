"""Shipped evidence of the proof-task and module-replacement experiments is complete and self-consistent.

Archived proof runs of the four fixed tasks (`experiments/proof_tasks/runs/`), the controls of arm C3 through the candidate
interface (`experiments/module_replacement/c3/controls/`) and the finish reasons of the truncated DeepSeek replies. Counts and shapes only:
the tests re-hash files and read records, they run no Lean, no model and no kernel. The directory is
part of the git repository, not of the source distribution; without it the module is skipped.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXED = ROOT / "experiments" / "proof_tasks"
RUNS = FIXED / "runs"
MR = ROOT / "experiments" / "module_replacement"
CONTROLS = MR / "c3" / "controls"

pytestmark = pytest.mark.skipif(not (ROOT / "experiments").is_dir(),
                                reason="experiments/ is not part of the source distribution")
TASKS = ["D01", "E01", "A09", "A16"]
CASES_C3 = ["A15_score_span_mean", "A16_factorized_known_propensity", "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F04_infinite_discounted"]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rows(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------------- archived proof runs
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("sub", ["rep1", "rep2", "feasibility-bridged"])
def test_archived_run_check_json_describes_its_proof(task, sub):
    d = RUNS / task / sub
    chk = json.loads((d / "check.json").read_text(encoding="utf-8"))
    assert chk["accepted"] is True and chk["stage"] == "accepted" and chk["lean_status"] == "VERIFIED"
    assert chk["proof_sha256"] == _sha(d / "Proof.lean")
    assert chk["axioms"] == ["propext", "Classical.choice", "Quot.sound"]
    assert chk["scope"] == ("PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL" if task == "A16" else "PROVED_BOUNDED_SCORE_PATH_CLASS")


def test_eight_proofs_and_twelve_check_records_are_shipped():
    proofs = sorted(p.relative_to(RUNS).as_posix() for p in RUNS.glob("*/rep[12]/Proof.lean"))
    assert proofs == sorted(f"{t}/rep{k}/Proof.lean" for t in TASKS for k in (1, 2))
    checks = sorted(RUNS.glob("*/*/check.json"))
    assert len(checks) == 12
    assert all(json.loads(p.read_text(encoding="utf-8"))["accepted"] is True for p in checks)
    assert len({_sha(p) for p in RUNS.glob("*/rep[12]/Proof.lean")}) == 8
    for t in TASKS:
        for k in (1, 2):
            assert (RUNS / t / f"rep{k}" / "LOG.md").stat().st_size > 0
        assert (RUNS / t / "feasibility" / "checker" / "check.sh").is_file()
    assert len(list(RUNS.glob("*/feasibility/**/LOG.md"))) == 7  # D01, E01, A09, and A16 (three provers and the assembly)


def test_runs_csv_and_the_results_table_agree_with_the_files():
    m = _load("collect_runs", RUNS / "collect_runs.py")
    rows = m.build()
    assert len(rows) == 12 and all(r["accepted"] == "yes" and r["stage"] == "accepted" for r in rows)
    assert m.main(["--check"]) == 0
    runs = _rows(RUNS / "runs.csv")
    assert sorted(r["run"] for r in runs) == sorted(f"{t}-{s}" for t in TASKS for s in ("rep1", "rep2", "feasibility-bridged"))
    for r in runs:
        assert (RUNS / r["proof_file"]).is_file()
        if r["kind"] == "interface run":
            assert r["official_check_jobs"] == "1" and r["submitted_result"].startswith("accepted")


def test_archived_proofs_sit_on_the_emitted_statement():
    m = _load("collect_runs", RUNS / "collect_runs.py")
    for t in TASKS:
        stmt = RUNS / t / "Statement.lean"
        assert _sha(stmt) in (RUNS / t / "statement.sha256").read_text(encoding="utf-8")
        same = stmt.read_bytes() == (FIXED / t / "Statement.lean").read_bytes()
        diff = (RUNS / "statement-diffs" / f"{t}.diff").read_text(encoding="utf-8")
        assert diff == m.statement_diff(t) and (diff == "") == same
        emitted = (FIXED / t / "Statement.lean").read_text(encoding="utf-8").splitlines()[0]
        for k in (1, 2):  # a proof file starts with the emitted frozen statement text
            assert (RUNS / t / f"rep{k}" / "Proof.lean").read_text(encoding="utf-8").splitlines()[0] == emitted
        assert (RUNS / t / "rep1" / "Proof.lean").read_bytes() == (FIXED / t / "Proof.lean").read_bytes()


def test_runs_readme_states_the_checker_scope():
    text = (RUNS / "README.md").read_text(encoding="utf-8")
    assert "all 12 proofs are accepted" in text
    assert "Claude Sonnet agents" in text
    assert "rejects" not in text
    assert "runs/README.md" in (FIXED / "README.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------- C3 controls
EXPECTED = {
    "A15_score_span_mean": ("certified", "lean", "certified"),
    "A16_factorized_known_propensity": ("certified", "tangent", "tangent"),
    "F02_finite_h2_mdp": ("certified", "tangent", "tangent"),
    "F03_finite_h3_mdp": ("certified", "tangent", "tangent"),
    "F04_infinite_discounted": ("certified", "lean", "lean"),
}


@pytest.mark.parametrize("case", CASES_C3)
def test_c3_control_record(case):
    rec = json.loads((CONTROLS / f"{case}.lean.json").read_text(encoding="utf-8"))
    pos, neg, negh = EXPECTED[case]
    assert rec["case"] == case and rec["lean"] is True
    assert rec["positive"]["outcome"] == pos == "certified" and rec["positive"]["result"]["certified"] is True
    if rec["path"] == "P":
        assert rec["positive"]["result"]["candidate_sha"] == rec["kernel_phi_sha"]
    assert rec["negative"]["outcome"] == neg and rec["negative_h_alone"]["outcome"] == negh
    if rec["path"] == "B":
        assert rec["positive_own_node"]["outcome"] == "certified"
    text = (CONTROLS / f"{case}.lean.json").read_text(encoding="utf-8")
    assert not re.search(r'"/|/n/|/home|[A-Za-z]:\\\\', text)


def test_c3_controls_are_five_of_five_with_relative_artifact_paths():
    assert sorted(p.name for p in CONTROLS.glob("*.lean.json")) == sorted(f"{c}.lean.json" for c in CASES_C3)
    assert len(list((CONTROLS / "artifacts").rglob("*.lean"))) == 12 and len(list((CONTROLS / "artifacts").rglob("*.phases.json"))) == 12
    m = _load("c3_controls_table", CONTROLS / "controls_table.py")
    assert m.main(["--check"]) == 0
    rows = _rows(CONTROLS / "controls_summary.csv")
    pos = [r for r in rows if r["control"] == "positive"]
    assert len(pos) == 5 and all(r["outcome"] == "certified" for r in pos)
    assert [r["same_candidate_as_kernel"] for r in pos] == ["True", "True", "", "", ""]
    assert sum(r["outcome"] == "certified" for r in rows if r["control"] == "negative") == 0
    assert [r["case"] for r in rows if r["control"] == "negative_h_alone" and r["outcome"] == "certified"] == ["A15_score_span_mean"]
    assert "C3-CASES.md" in (CONTROLS / "README.md").read_text(encoding="utf-8")
    assert "c3/controls/README.md" in (MR / "results" / "C3-CASES.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------ DeepSeek finish reasons
def test_deepseek_truncated_slots_are_19_of_170_and_10_of_25():
    m = _load("deepseek_finish_reasons", MR / "analysis" / "deepseek_finish_reasons.py")
    c2, c3 = m.summarize(m.read("C2")), m.summarize(m.read("C3"))
    assert (c2["records"], c2["length"], c2["stop"]) == (170, 19, 151)
    assert (c3["records"], c3["length"], c3["stop"]) == (25, 10, 15)
    for s in (c2, c3):
        assert s["truncated_at_cap"] == s["length"] and s["truncated_with_visible_content"] == 1
        assert s["table_truncated"] == s["length"] == s["length_and_table_truncated"]
    assert m.main([]) == 0


def test_deepseek_records_match_the_data_tables():
    for arm, name, key in (("C2", "C2_slots.csv", "reply_status"), ("C3", "C3_attempts.csv", "stage")):
        rows = _rows(MR / "data" / f"deepseek_finish_reasons_{arm}.csv")
        assert all(r["finish_reason"] in ("stop", "length") for r in rows)
        assert all(int(r["total_tokens"]) == int(r["input_tokens"]) + int(r["output_tokens"]) for r in rows)
        assert all(int(r["output_tokens"]) == 32000 for r in rows if r["finish_reason"] == "length")
        assert len({r["slot_id"] for r in rows}) == len(rows)
        table = _rows(MR / "data" / name)
        n_trunc = sum(1 for r in table if (r.get("tag") == "deepseek-chat-A" or r.get("model", "").startswith("DeepSeek")) and r[key] == "truncated")
        assert n_trunc == sum(r["finish_reason"] == "length" for r in rows)
    text = (MR / "README.md").read_text(encoding="utf-8")
    assert "19 of the 170 C2 records and 10 of the 25 C3 records" in text
