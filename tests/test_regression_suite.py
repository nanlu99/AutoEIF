"""The shipped matrix and sampling regression suite.

The suite has 16 supported matrix-target cases, 16 supported sampling-design
cases and 8 additional cases (invalid inputs, unsupported model restrictions,
computational limits); all 40 give the expected outcomes. These checks read only
the files under benchmarks/regression_suite/: the case list, the
per-case execution records and the results file built from them. No candidate is
executed here; the README of that directory describes how to re-run the suite.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import pytest

SUITE = Path(__file__).resolve().parents[1] / "benchmarks/regression_suite"
CASES_FILE = SUITE / "cases/cases.json"
RESULTS = SUITE / "results"
HARNESS = SUITE / "runner/test_registered_cases.py"
NODE = "benchmarks/regression_suite/runner/test_registered_cases.py::test_frozen_variant"

EXPECTED_SPLIT = {"matrix": 16, "sampling": 16, "boundary": 8}
CASE_LIST_SHA256 = "c74aaf6c09179dd8790c78069c4836504c49d8ac587258d44e9490233380d5e2"
ALL_IDS = [f"M2F{i:02d}" for i in range(1, 21)] + [f"S2F{i:02d}" for i in range(1, 21)]


def _collector():
    spec = importlib.util.spec_from_file_location("regression_suite_collect", SUITE / "runner/collect_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def registration():
    return json.loads(CASES_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def shipped():
    return json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))


def test_case_list_is_the_pinned_file(registration):
    assert hashlib.sha256(CASES_FILE.read_bytes()).hexdigest() == CASE_LIST_SHA256
    assert registration["protocol"] == "M2-S2-FROZEN-01"
    assert registration["seed"] == 2026101602 and registration["random_draws"] == 0


def test_case_count_and_family_split(registration):
    collector = _collector()
    cases = registration["cases"]
    assert [c["id"] for c in cases] == ALL_IDS and len(cases) == 40
    assert dict(Counter(collector.group_of(c) for c in cases)) == EXPECTED_SPLIT
    assert Counter(c["category"] for c in cases) == {
        "supported": 32, "specifically_invalid": 3, "valid_but_deferred": 3,
        "engineering_resource": 2}
    assert registration["denominator"]["total"] == 40


def test_results_file_is_rebuilt_from_the_shipped_case_records(shipped):
    recomputed = _collector().summarise(RESULTS / "cases", shipped["execution"])
    assert shipped == recomputed
    assert [c["id"] for c in shipped["cases"]] == ALL_IDS


def test_results_by_family_cover_the_split_with_no_missing_record(shipped):
    for family, size in EXPECTED_SPLIT.items():
        assert shipped["summary"][family] == {
            "cases": size, "PASS": size, "FAIL": 0, "NO_RECORD": 0}, family
    assert shipped["summary"]["total"] == {"cases": 40, "PASS": 40, "FAIL": 0, "NO_RECORD": 0}
    for case in shipped["cases"]:
        assert case["outcome"] == "PASS" and case["pytest_exit"] == 0, case["id"]
        assert case["junit"] == {"tests": 1, "failures": 0, "errors": 0, "skipped": 0}
        assert case["mutations_unexpectedly_accepted"] == 0


def test_boundary_cases_show_the_registered_status_or_exception(registration, shipped):
    by_id = {c["id"]: c for c in shipped["cases"]}
    for case in registration["cases"]:
        if case["category"] == "supported":
            continue
        observed = by_id[case["id"]]["observed"]
        if "expected_status" in case:
            assert observed["status"] == case["expected_status"], case["id"]
        else:
            assert observed["exception"] == case["expected_exception"], case["id"]
        assert case["expected_reason"] in observed["reason"], case["id"]


def test_every_journal_carries_the_case_list_pin_and_the_shipped_harness(registration):
    harness_sha256 = hashlib.sha256(HARNESS.read_bytes()).hexdigest()
    for case in registration["cases"]:
        path = RESULTS / "cases" / case["id"] / "journal" / case["id"] / "first-results.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            events = [json.loads(line) for line in stream]
        assert events[0]["event"] == "start" and events[0]["case"] == case
        assert events[0]["seed"] == 2026101602
        assert events[0]["manifest_sha256"] == CASE_LIST_SHA256
        assert events[0]["harness_sha256"] == harness_sha256, case["id"]
        identity = {e["variable"]: e["observed"] for e in events if e["event"] == "packet_identity"}
        assert identity == {"manifest_sha256": CASE_LIST_SHA256, "harness_sha256": harness_sha256}
        assert events[-1]["event"] == "complete"


def test_case_records_name_the_shipped_runner(registration):
    classname = NODE.split("::")[0].removesuffix(".py").replace("/", ".")
    trees = set()
    for case in registration["cases"]:
        record = RESULTS / "cases" / case["id"]
        source = dict(line.split("=", 1) for line in (record / "source.txt").read_text(encoding="utf-8").splitlines())
        assert source["case_id"] == case["id"]
        assert source["node"] == f"{NODE}[{case['id']}]"
        assert re.fullmatch(r"[0-9a-f]{40}", source["src_tree"]) and re.fullmatch(r"[0-9a-f]{40}", source["runner_tree"])
        assert f'classname="{classname}"' in (record / "junit.xml").read_text(encoding="utf-8")
        trees.add((source["src_tree"], source["runner_tree"]))
    assert len(trees) == 1, "the 40 cases ran on different trees"
    controls = (RESULTS / "controls/junit.xml").read_text(encoding="utf-8")
    assert controls.count(f'classname="{classname}"') == 4


@pytest.mark.skipif(not (SUITE.parents[1] / ".git").exists() or shutil.which("git") is None,
                    reason="needs a git checkout")
def test_recorded_runner_tree_is_the_shipped_runner():
    spec = importlib.util.spec_from_file_location("regression_suite_tree_id", SUITE / "runner/tree_id.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = (RESULTS / "cases/M2F01/source.txt").read_text(encoding="utf-8")
    recorded = re.search(r"^runner_tree=(\S+)$", source, re.M).group(1)
    assert module.tree_id(SUITE.parents[1], "benchmarks/regression_suite/runner") == recorded


def test_controls_were_executed():
    xml = (RESULTS / "controls/junit.xml").read_text(encoding="utf-8")
    assert 'tests="4"' in xml and 'failures="0"' in xml and 'errors="0"' in xml


def test_shipped_text_has_no_cluster_or_personal_markers():
    forbidden = re.compile("|".join(["/n/", "/scratch/", "netscratch", "holy" + "labs", "jun" + "weil", "@" + "gmail", r"harvard\.edu"]), re.I)
    for path in SUITE.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        text = (gzip.open(path, "rt", encoding="utf-8").read() if path.suffix == ".gz"
                else path.read_text(encoding="utf-8"))
        assert not forbidden.search(text), path
