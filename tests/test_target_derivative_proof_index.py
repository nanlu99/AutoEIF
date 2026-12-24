"""The shipped index of the automatic target-derivative proofs (results/target_derivative_proofs/) is consistent.

No Lean is needed: the test re-hashes the archived certificates and the specification files and checks the index
against the archived raw outputs. It does not re-run any proof.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "results" / "target_derivative_proofs"
INDEX = DIR / "index.json"

CASES_15 = ["A02_mean", "A03_second_moment", "A04_third_moment", "A05_variance", "A06_covariance", "A07_ratio_of_means",
            "A08_cdf_at_point", "A10_mar_mean", "A11_potential_outcome_mean", "A12_ate", "A13_iterated_mean",
            "B02_frangakis_mar_mean", "B03_frangakis_mar_mean_typed", "B07_reference_population_mean_discrete", "F01_bandit_h1"]

pytestmark = pytest.mark.skipif(not INDEX.exists(), reason="index not shipped")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def index() -> dict:
    return json.loads(INDEX.read_text(encoding="utf-8"))


def test_sixteen_rows_in_index_and_csv(index):
    assert sorted(index["cases"]) == sorted(["A01_constant", *CASES_15])
    assert index["n_cases"] == 16
    with (DIR / "per_case.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["case"] for r in rows] == ["A01_constant", *CASES_15]


def test_status_values(index):
    for case, rec in index["cases"].items():
        assert rec["verdict"] == "FORMALLY_VERIFIED", case
        assert rec["exit_code"] == 0, case
        assert rec["status"] == "PASS", case
        assert rec["axioms"] == ["propext", "Classical.choice", "Quot.sound"], case
        assert rec["axiom_audit"] == "PASS", case
        if case == "A01_constant":
            assert rec["functional_derivative_lean"] == "PROVED_DECLARED_MODEL"
            assert rec["route"] == "constant_functional_full_tangent"
        else:
            assert rec["functional_derivative_lean"] == "PROVED_BOUNDED_SCORE_PATH_CLASS", case
            assert rec["route"] == "expression_target_derivative_full_tangent", case
            assert rec["statement_bound"] is True, case
            assert rec["target_derivative_request_status"] == "OBTAINED", case


def test_file_hashes(index):
    for case, rec in index["cases"].items():
        spec = ROOT / rec["spec_file"]
        assert _sha(spec) == rec["spec_sha256"], case
        cert = ROOT / rec["certificate_file"]
        assert _sha(cert) == rec["certificate_sha256"] == rec["certificate_sha256_in_manifest"], case
        assert rec["theorem"] in {f"AutoEIF.Generated.{n}" for n in ("autoeif_certificate", "autoeif_source_certificate")}
        short = rec["theorem"].rsplit(".", 1)[1]
        assert rec["print_axioms_targets"].count(short) >= 1, case
        assert short in cert.read_text(encoding="utf-8"), case
        assert rec["type_witness_theorem"] == rec["theorem"] + "_binds_declared_statement", case
        raw = DIR / "raw" / case
        manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["candidate_sha256"] == rec["candidate_sha256"], case
        assert (raw / "axioms.txt").read_text().strip() == "propext, Classical.choice, Quot.sound", case


def test_fourteen_distinct_specs_among_the_fifteen(index):
    hashes = [index["cases"][c]["spec_sha256"] for c in CASES_15]
    assert len(hashes) == 15 and len(set(hashes)) == 14 == index["n_distinct_specs_among_the_15"]
    assert index["cases_sharing_a_specification"] == [["A10_mar_mean", "B03_frangakis_mar_mean_typed"]]
    # the constant target is not one of the fifteen and its spec differs from all of them
    assert index["cases"]["A01_constant"]["spec_sha256"] not in hashes


def test_index_is_what_the_collector_writes(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("collect_index", DIR / "collect_index.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    records = [mod.case_record(c) for c in mod.ALL_CASES]
    shipped = json.loads(INDEX.read_text(encoding="utf-8"))["cases"]
    assert {r["case"]: r for r in records} == shipped
