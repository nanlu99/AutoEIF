"""The tables of the experiment directories are rebuilt from the SHIPPED csv/json files only and agree with the shipped tables, the READMEs and the
statements about counts.  No model call, no kernel, no Lean, no network; standard library only.

Covers experiments/spec_validation, projection_ablation, checker_comparison (module_replacement has analysis/regenerate_tables.py, tested in
test_module_replacement_c01_beta_reference.py), the pins of experiments/checker_comparison/prompts, the description of the A16 projection
certificates, the definitions table of the module-replacement README and the absence of development-commit references in the documentation.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
pytestmark = pytest.mark.skipif(not (ROOT / "experiments").is_dir(),
                                reason="experiments/ is not part of the source distribution")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------------------------ spec_validation
def test_spec_validation_tables_rebuild_from_shipped_csv(capsys):
    m = _load("spec_validation_rebuild", EXP / "spec_validation" / "rebuild_tables.py")
    assert m.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "DIFF" not in out and out.count("ok ") == 6


def test_spec_validation_wrong_delivery_counts_are_141_certificates_plus_2_numerical_only():
    rows = _rows(EXP / "spec_validation" / "results" / "attempts.csv")
    wrong = [r for r in rows if r["outcome"] == "WRONG"]
    assert len(wrong) == 143
    assert Counter(r["verdict"] for r in wrong) == {"FORMALLY_VERIFIED": 141, "NUMERICALLY_VERIFIED_ONLY": 2}
    assert Counter((r["cls"], r["verdict"]) for r in wrong) == {
        ("invalid_real", "FORMALLY_VERIFIED"): 39, ("invalid_real", "NUMERICALLY_VERIFIED_ONLY"): 2,
        ("invalid_constructed", "FORMALLY_VERIFIED"): 102}
    by_model = Counter((r["model"], r["cls"], r["verdict"]) for r in wrong)
    assert by_model[("llama70b", "invalid_real", "FORMALLY_VERIFIED")] == 23
    assert by_model[("llama70b", "invalid_real", "NUMERICALLY_VERIFIED_ONLY")] == 2
    assert by_model[("llama70b", "invalid_constructed", "FORMALLY_VERIFIED")] == 40
    assert by_model[("llama8b", "invalid_real", "FORMALLY_VERIFIED")] == 10 and by_model[("llama8b", "invalid_constructed", "FORMALLY_VERIFIED")] == 57
    assert by_model[("luna", "invalid_real", "FORMALLY_VERIFIED")] == 6 and by_model[("luna", "invalid_constructed", "FORMALLY_VERIFIED")] == 5
    summ = json.loads((EXP / "spec_validation" / "results" / "summary.json").read_text())
    assert (summ["wrong_deliveries"], summ["wrong_deliveries_certificates"], summ["wrong_deliveries_numerical_only"]) == (143, 141, 2)
    assert "wrong_certificates" not in summ


def test_spec_validation_documentation_states_the_split():
    readme = (EXP / "spec_validation" / "README.md").read_text()
    assert "141 are certificates and 2 are numerical-only" in readme
    assert readme.count("## Definitions") == 1 and "**Wrong delivered**" in readme
    for p in [EXP / "spec_validation" / "README.md", *(EXP / "spec_validation" / "results").glob("*.md")]:
        text = p.read_text()
        assert not re.search(r"\b143 (wrong )?certificates", text), p
        assert "Wrong-delivered certificates: 143" not in text, p
        assert "65 attempts end in a certificate" not in text, p


# ------------------------------------------------------------------------------------------------------------------ projection_ablation
def test_projection_ablation_compare_works_from_the_shipped_csv():
    c = _load("projection_ablation_compare", EXP / "projection_ablation" / "compare.py")
    text = c.from_shipped(EXP / "projection_ablation" / "data" / "M3_off_per_case.csv")
    assert "MISSING" not in text.replace("Missing: none", "")
    result = (EXP / "projection_ablation" / "results" / "RESULT.md").read_text().splitlines()
    shipped_rows = [ln for ln in result if ln.startswith("| ") and not ln.startswith("| case") and "---" not in ln]
    mine = [ln for ln in text.splitlines() if ln.startswith("| ") and not ln.startswith("| case") and "---" not in ln]
    table = [ln for ln in mine if ln.count("|") == 10]            # the nine-column per-case rows
    assert len(table) == len(shipped_rows) == 35
    for a, b in zip(table, shipped_rows):
        assert [x.strip() for x in a.strip("|").split("|")] == [x.strip() for x in b.strip("|").split("|")][:9]
    # the summary lines of RESULT.md that the CSV determines
    summary = [ln for ln in result[result.index("## Summary"):] if ln.startswith("- ")][:6]
    assert summary == [ln for ln in text.splitlines() if ln.startswith("- ")][:6]


def test_projection_ablation_projection_table_and_csv_agree_with_the_readme():
    c = _load("projection_ablation_compare2", EXP / "projection_ablation" / "compare.py")
    rows = c.shipped_rows(EXP / "projection_ablation" / "data" / "M3_off_per_case.csv")
    tab = c.projection_table(rows)
    cells = [[x.strip() for x in ln.strip("|").split("|")] for ln in tab[2:]]
    assert [(r[1], r[2], r[3]) for r in cells] == [("29", "29", "29"), ("3", "3", "3"), ("3", "3", "0"), ("35", "35", "32")]
    readme = (EXP / "projection_ablation" / "README.md").read_text()
    assert "| identical to M3 on (certified, verdict and route all equal) | 32 |" in readme and "3: A16_factorized_known_propensity, F02_finite_h2_mdp, F03_finite_h3_mdp" in readme
    assert "compare.py" in readme and "data/M3_off_per_case.csv" in readme and "MISSING" not in readme


# ------------------------------------------------------------------------------------------------------------------ checker_comparison
def test_checker_comparison_tables_rebuild_from_shipped_csv(capsys):
    m = _load("checker_rebuild", EXP / "checker_comparison" / "rebuild_tables.py")
    assert m.main(["--check"]) == 0
    assert "DIFF" not in capsys.readouterr().out


def test_checker_comparison_kernel_rows_agree_with_the_kernel_records():
    kdir = EXP / "checker_comparison" / "data" / "kernel"
    outcomes = Counter()
    for f in sorted(kdir.glob("*.json")):
        d = json.loads(f.read_text())
        outcomes["correct:" + d["correct"]["outcome"]] += 1
        for w in d["wrong"].values():
            outcomes["wrong:" + w["outcome"]] += 1
    rows = [r for r in _rows(EXP / "checker_comparison" / "data" / "rows.csv") if r["judge"] == "Kernel (direct)"]
    assert Counter(("correct:" if r["truth"] == "correct" else "wrong:") + r["verdict"] for r in rows) == outcomes


def test_checker_comparison_prompt_pins_all_pass():
    pdir = EXP / "checker_comparison" / "prompts"
    listed = {}
    for line in (pdir / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        listed[name] = h
    assert set(listed) == {"FROZEN_AT.txt", "J2_checklist_P2G0_user_template.txt", "J2_plain_P1G0_user_template.txt", "J_system.txt", "notation_guide.txt", "requests_all.jsonl"}
    for name, h in listed.items():
        assert hashlib.sha256((pdir / name).read_bytes()).hexdigest() == h, name
    readme = (EXP / "checker_comparison" / "README.md").read_text()
    for name, h in listed.items():
        assert f"{h}  {name}" in readme, name
    assert "reports the self-referencing line as failed" not in readme


def test_checker_comparison_requests_match_items_and_system_message():
    pdir, ddir = EXP / "checker_comparison" / "prompts", EXP / "checker_comparison" / "data"
    items = {i["cand_id"]: i for i in json.loads((ddir / "items.json").read_text())}
    keymap = json.loads((ddir / "keymap.json").read_text())
    system = (pdir / "J_system.txt").read_text()
    reqs = [json.loads(ln) for ln in (pdir / "requests_all.jsonl").read_text().splitlines() if ln.strip()]
    assert len(reqs) == 352
    for r in reqs:
        assert items[keymap[r["key"]]["cand_id"]]["text"] in r["user"]
        assert r["system"] == system


# ------------------------------------------------------------------------------------------------------------------ A16 and terms
def test_a16_certificates_are_described_without_claiming_an_equivalence_check():
    rows = [r for r in _rows(EXP / "module_replacement" / "data" / "C3_attempts.csv") if r["case"].startswith("A16") and r["outcome"] == "certified"]
    assert len(rows) == 21
    assert all(r["same_ir_as_kernel_phi"] == "False" and r["equal_cas"] == "" and r["certified_not_shown_equal"] == "1" for r in rows)
    a15 = [r for r in _rows(EXP / "module_replacement" / "data" / "C3_attempts.csv") if r["case"].startswith("A15") and r["outcome"] == "certified"]
    assert len(a15) == 25 and all(r["same_ir_as_kernel_phi"] == "True" for r in a15)
    wd = (EXP / "module_replacement" / "results" / "WRONG_DELIVERED.md").read_text()
    assert wd.count("no independent CAS comparison was computed (equal_cas empty, certified_not_shown_equal = 1)") == 21
    assert "uniqueness" in wd
    for p in [EXP / "module_replacement" / "README.md", *(EXP / "module_replacement" / "results").glob("*.md")]:
        text = p.read_text()
        assert "matched up to algebraic equivalence" not in text and "CAS equality not computed on the typed path" not in text, p
        assert "equivalent form; a certificate proves" not in text, p


def test_module_replacement_readme_has_the_definitions_table():
    readme = (EXP / "module_replacement" / "README.md").read_text()
    assert "## Terms: wrong delivered, mismatch flag, certificate" in readme
    start = readme.index("## Terms: wrong delivered")
    sec = readme[start:readme.index("\n## ", start + 1)]
    for term in ("**correct**", "**wrong delivered**", "**wrong certificate**", "**false accept**", "**nothing**", "mismatch flag", "not adjudicated"):
        assert term in sec, term
    d = _rows(EXP / "module_replacement" / "data" / "D_attempts.csv")
    wrong = [r for r in d if r["outcome"] == "wrong"]
    assert len(wrong) == 42 and Counter(r["verdict"] for r in wrong) == {"FORMALLY_VERIFIED": 39, "NUMERICALLY_VERIFIED_ONLY": 3}
    assert "42 = 39 certificates + 3 numerical-only" in sec


# ------------------------------------------------------------------------------------------------------------------ no development-commit references
# StatLean and mathlib pins and the revisions of the open-weight models: real external identifiers
_ALLOWED_HEX = {
    "0e16c01", "5e932f97dd25",
    "0e16c01ad98bfc76110491598c334ce8aec273ee",
    "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "1605565b47bb9346c5515c34102e054115b4f98b",
    "0e9e39f249a16976918f6564b8830bc894c89659",
    "5e932f97dd25535344f80f9dd8da3aab83df0fe6",  # Mathlib v4.29.1
    "f72c35b3f637c8c6571d353742168ab66cc22c00",  # Lean 4.29.1
}


def _documentation_files():
    files = [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "ARCHITECTURE.md"]
    files += sorted((ROOT / "docs").rglob("*.md"))
    files += sorted(EXP.glob("*/README.md")) + sorted(EXP.glob("*/results/*.md"))
    files += sorted((ROOT / "benchmarks").glob("*/README.md")) + sorted((ROOT / "benchmarks").glob("*/results/*.md"))
    return [f for f in files if f.is_file()]


def test_no_development_commit_references_in_the_documentation():
    pat = re.compile(r"(?<![0-9A-Za-z_/.-])(?:[0-9a-f]{7,12}|[0-9a-f]{40})(?![0-9A-Za-z_.-])")
    bad = []
    for f in _documentation_files():
        for n, line in enumerate(f.read_text().splitlines(), 1):
            for m in pat.findall(line):
                if re.search(r"[a-f]", m) and re.search(r"[0-9]", m) and m not in _ALLOWED_HEX:
                    bad.append(f"{f.relative_to(ROOT)}:{n}: {m}")
    assert not bad, bad[:10]
    for f in _documentation_files():
        text = f.read_text()
        assert "of the development history" not in text and not re.search(r"git diff [0-9a-f]{7}", text), f


@pytest.mark.parametrize("path", sorted((EXP / "checker_comparison" / "data" / "kernel").glob("*.json")))
def test_kernel_records_do_not_name_a_development_commit(path):
    assert not re.fullmatch(r"[0-9a-f]{40}", json.loads(path.read_text())["kernel_head"])
