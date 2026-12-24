"""The archived C2 controls reproduce the counts stated in experiments/module_replacement/c2/controls/README.md (reads only the archived CSV/JSONL files; no kernel, no Lean)."""
from __future__ import annotations

import gzip
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_LEAK = "|".join(["/n/", "net" + "scratch", "holy" + "labs", "gm" + "ail", "jun" + "weil"])   # cluster paths, personal data
CONTROLS = ROOT / "experiments" / "module_replacement" / "c2" / "controls"
pytestmark = pytest.mark.skipif(not (ROOT / "experiments").is_dir(),
                                reason="experiments/ is not part of the source distribution")


def _table():
    spec = importlib.util.spec_from_file_location("c2_controls_table", CONTROLS / "controls_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summary(prefix=""):
    t = _table()
    return t.summarize(t.read(CONTROLS / f"{prefix}controls_results.csv"), t.read(CONTROLS / f"{prefix}centring_fallback.csv"),
                       t.read(CONTROLS / f"{prefix}positive_control.csv"))


def test_original_incorrect_derivative_controls_107_35_62_4():
    s = _summary()
    for mode in ("default", "e2e"):
        m = s["modes"][mode]
        assert m["by_family"] == {"catalogued_incorrect": 107, "earlier_incorrect_answer": 35, "alteration": 62, "additional": 4}
        assert m["total"] == 208
        assert m["certified"] == 0
        assert m["positive_verdict_delivered"] == 0
        assert m["flagged_by_no_stage"] == 0


def test_original_centring_fallback_9_of_32():
    c = _summary()["centring"]
    assert (c["assessed"], c["pass"], c["fail"]) == (32, 9, 23)


def test_original_positive_control_passes_on_every_included_case():
    p = _summary()["positive_control"]
    assert p["cases"] == 33          # 32 corpus cases + C01
    assert p["cases_with_a_non_passing_record"] == []


def test_csv_agrees_with_the_raw_run_records():
    t = _table()
    rows = {(r["key"], r["mode"]): r for r in t.read(CONTROLS / "controls_results.csv")}
    with gzip.open(CONTROLS / "raw_runs.jsonl.gz", "rt", encoding="utf-8") as f:
        raw = {(d["key"], d["mode"]): d for d in map(json.loads, f)}
    assert len(rows) == 570 and len(raw) >= len(rows)
    for k, r in rows.items():
        assert raw[k]["verdict"] == r["verdict"]
        assert (r["certified"] == "yes") == (bool(raw[k].get("certified")) and raw[k]["verdict"] == "FORMALLY_VERIFIED")


def test_table_script_reads_only_the_archive():
    src = (CONTROLS / "controls_table.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(autoeif|sympy|experiments)", src, re.M)


def _archive_files():
    """Every shipped file under the controls directory; directories and bytecode caches are skipped."""
    files = sorted(p for p in CONTROLS.rglob("*")
                   if p.is_file() and "__pycache__" not in p.relative_to(CONTROLS).parts)
    assert files, CONTROLS
    return files


def test_archive_has_no_cluster_paths_or_personal_names():
    for p in _archive_files():
        text = (gzip.open(p, "rt", encoding="utf-8").read() if p.suffix == ".gz" else p.read_text(encoding="utf-8"))
        assert not re.search(_LEAK, text), p.name


def test_reexecution_on_the_release_tree_has_the_same_counts():
    s = _summary("rerun_")
    for mode in ("default", "e2e"):
        m = s["modes"][mode]
        assert m["by_family"] == {"catalogued_incorrect": 107, "earlier_incorrect_answer": 35, "alteration": 62, "additional": 4}
        assert (m["total"], m["certified"], m["positive_verdict_delivered"]) == (208, 0, 0)
    assert (s["centring"]["pass"], s["centring"]["fail"]) == (9, 23)
    assert s["positive_control"]["cases"] == 32 and s["positive_control"]["cases_with_a_non_passing_record"] == []


def test_reexecution_uses_the_original_labels_and_injections():
    t = _table()
    a = {(r["key"], r["mode"]): r for r in t.read(CONTROLS / "controls_results.csv")}
    b = {(r["key"], r["mode"]): r for r in t.read(CONTROLS / "rerun_controls_results.csv")}
    assert set(a) == set(b)
    for k in a:
        assert a[k]["label"] == b[k]["label"] and a[k]["counted_in_208"] == b[k]["counted_in_208"]
