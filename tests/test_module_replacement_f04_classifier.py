"""F04 replies of arm C3: the classifier reproduces the verbatim / equivalence counts from the shipped replies (sympy only)."""
from __future__ import annotations

import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_LEAK = "|".join(["/n/", "net" + "scratch", "holy" + "labs", "gm" + "ail", "jun" + "weil"])   # cluster paths, personal data
C3 = ROOT / "experiments" / "module_replacement" / "c3"
pytestmark = pytest.mark.skipif(not (ROOT / "experiments").is_dir(),
                                reason="experiments/ is not part of the source distribution")


def _mod():
    spec = importlib.util.spec_from_file_location("classify_f04", C3 / "classify_f04.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_counts_from_the_shipped_replies(tmp_path):
    m = _mod()
    rows, counts = m.main(["--out-dir", str(tmp_path)])
    c = dict(counts)
    assert c["replies, all seven models"] == 35 and c["replies, five stronger models"] == 25
    assert c["certified, all seven models"] == 0
    assert c["stronger models: Lean failed (lean stage)"] == 24 and c["stronger models: could not be decoded"] == 1
    assert c["stronger models: verbatim copy of h"] == 15
    assert c["stronger models: equal to the system's phi (verbatim or not)"] == 22
    assert c["stronger models: shown not equivalent"] == 0
    assert c["h equals the system's phi after the substitutions (1 = yes)"] == 1
    assert (tmp_path / "F04_verdicts.csv").read_text() == (C3 / "f04_replies" / "F04_verdicts.csv").read_text()
    assert len(rows) == 35


def test_shipped_verdict_file_matches_attempts_csv():
    with (C3 / "f04_replies" / "F04_verdicts.csv").open(newline="") as f:
        v = list(csv.DictReader(f))
    with (C3.parent / "data" / "C3_attempts.csv").open(newline="") as f:
        att = {(r["model"], int(r["rep"]) % 100): r for r in csv.DictReader(f) if r["case"] == "F04_infinite_discounted"}
    for r in v:
        a = att[(r["model"], int(r["rep"]))]
        assert (r["lean_outcome"], r["lean_stage"], r["lean_verdict"]) == (a["outcome"], a["stage"], a["verdict"])


def test_rules_on_synthetic_replies():
    m = _mod()
    h = m.h_string()
    ref_text = json.loads(m.REF.read_text())["candidate_sympy"]
    ref, _ = m.interpret(ref_text)
    cl = lambda phi: m.classify(phi, h, ref_text, ref)  # noqa: E731
    assert cl(" ".join(h.split()))["klass"] == "VERBATIM_H"
    assert cl(None)["reason"] == "NO_PHI_EXTRACTED"
    assert cl("R_star +")["reason"].startswith("SYMPY_PARSE_ERROR")
    wrong = cl("(R_star - Expectation(R, A_star, S_star))*d_e(S_star, A_star)/f_S_A(S_star, A_star)")
    assert wrong["klass"] == "OTHER" and wrong["reason"].startswith("NOT_EQUIVALENT")
    centred = cl(f"({h}) - Expectation((2*R - 2*Expectation(R, A, S) - Expectation(v(S_next), A, S) + v(S_next))*d_e(S, A)/(2*f_S_A(S, A)))")
    assert centred["klass"] == "EQUIVALENT_TO_PHI" and centred["reason"] == "algebra+tower"
    opaque = cl(f"({h}) + Expectation(R*d_e(S, A))")
    assert opaque["reason"].startswith("NOT_DECIDABLE")


def test_reply_files_have_no_cluster_paths():
    for p in (C3 / "f04_replies").iterdir():
        assert not re.search(_LEAK, p.read_text(encoding="utf-8")), p.name
