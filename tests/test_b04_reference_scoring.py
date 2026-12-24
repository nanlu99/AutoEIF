"""B04 has a reference EIF but is scored on its route, not on a formula match.

``2[f - psi]`` (Luedtke, Carone and van der Laan 2015, p. 876) is transcribed in
the manifest, while the row's verdict is whether the derivation route is
admissible in the model (the point-mass path leaves it), so the correct answer is
a refusal. The shard in ``results/evidence/b04-reference-eif-01`` is the row
re-executed on the tree that declares the reference.
"""
from __future__ import annotations

import json
from pathlib import Path

from benchmarks.literature_eif.harness.schema import Manifest

REPO = Path(__file__).resolve().parents[1]
CASE_ID = "B04_average_density_value"


def test_b04_declares_its_reference_and_is_scored_on_its_route():
    row = Manifest.load(REPO / "benchmarks/literature_eif/manifest.yaml").by_id(CASE_ID)

    assert row.has_reference_eif and row.reference_eif.centered
    assert row.reference_eif.machine_readable == "REFERENCE"
    assert row.is_negative
    assert row.scoring == "route_outside_coverage"


def test_b04_re_executed_row_is_a_correct_refusal_on_a_clean_tree():
    shard = json.loads((REPO / "results/evidence/b04-reference-eif-01" / f"{CASE_ID}.json").read_text())
    baseline_name = (REPO / "benchmarks/literature_eif/results/BASELINE").read_text().strip()
    baseline = json.loads((REPO / "benchmarks/literature_eif/results" / baseline_name).read_text())

    assert shard["lane"] == "ordinary" and shard["_shard_provenance"]["dirty"] is False
    assert shard["severity"] == "PASS_CORRECT_REFUSAL"
    assert shard["severity"] == baseline["results"][CASE_ID]["severity"]
