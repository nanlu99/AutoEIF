"""The coverage table may not claim more than its artifacts record.

``docs/coverage.md`` tells a reader what the package covers, by mathematical family.
A table like that is worth exactly as much as the guarantee that nobody can
quietly improve a cell, so every claim it makes is re-checked here against the
artifact it came from, and the committed file is compared byte for byte with
what the generator produces now.

The failure messages name the family and the claim, because a table that
breaks is useless unless it says which row lied.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

coverage_table = pytest.importorskip("coverage_table")
from coverage_table import (  # noqa: E402
    COMPACT_CHAR_LIMIT,
    FAMILIES,
    FORMAL_LANE,
    OUT,
    PROJECTION_RUN,
    build,
    formal_row_path,
    phrase,
)


@pytest.fixture(scope="module")
def rows():
    _page, rows = build()
    return rows


@pytest.fixture(scope="module")
def cells(rows):
    return {fam.name: (fam, ev, phrase(fam, ev)) for fam, ev in rows}


# --------------------------------------------------------------- the claims
def test_typed_input_claims_match_the_grammar(cells):
    """A family called typed must have every kind it names accepted."""
    from autoeif import spec

    for name, (fam, ev, text) in cells.items():
        claims_typed = "typed input" in text and "no typed input" not in text
        assert claims_typed == ev.typed_input, f"{name}: wording and evidence disagree"
        if not claims_typed:
            continue
        if fam.typed_kinds:
            missing = [k for k in fam.typed_kinds if k not in spec.SUPPORTED_ESTIMANDS]
            assert not missing, (
                f"{name}: claims a typed input route, but the grammar does not "
                f"accept {missing}"
            )
        else:
            want = "score_span" if "score span" in name else "factorized"
            assert want in spec.SUPPORTED_MODELS, (
                f"{name}: claims a typed input route via model kind {want!r}, "
                f"which the grammar does not accept"
            )


def test_dsl_only_families_are_never_called_fully_supported(cells):
    for name, (_fam, ev, text) in cells.items():
        if ev.typed_input:
            continue
        assert "no typed input" in text, f"{name}: DSL-only family omits that caveat"
        assert not text.startswith("Supported with a Lean certificate"), (
            f"{name}: a route reachable only through the untyped DSL is called "
            f"supported with a Lean certificate"
        )


def test_numerical_claims_match_a_recorded_passing_check(cells):
    for name, (_fam, ev, text) in cells.items():
        if text.startswith(("Numerically verified only", "Supported with a Lean certificate")):
            assert ev.num_pass and not ev.num_fail, (
                f"{name}: claims a passing numerical check, but the artifacts "
                f"record pass={ev.num_pass} fail={ev.num_fail}"
            )
        if text.startswith("Numerically verified in part"):
            assert ev.num_pass and ev.num_fail, (
                f"{name}: claims a partial numerical result without both a pass "
                f"and a failure on record"
            )
        if text.startswith("Structurally supported"):
            assert not ev.num_pass, (
                f"{name}: understates itself, but a passing check is on record"
            )


def test_formal_claims_match_a_recorded_certificate(cells):
    snapshot = json.loads((REPO / "results" / "snapshot" / "results_snapshot.json").read_text())
    by_label = {c["label"]: c for c in snapshot["cases"]}
    for name, (fam, ev, text) in cells.items():
        if "Lean certificate" not in text:
            continue
        if not fam.snapshot_labels:
            # no snapshot row: the formal lane of the corpus must hold a bound
            # certificate for every case, or the cell may not say so
            assert "corpus cases; the DSL/MDP entry" not in text, (
                f"{name}: partial coverage must not be worded as full")
            for bid in fam.corpus_ids:
                rec = json.loads(formal_row_path(bid).read_text())
                assert rec["formal_status"] == "FORMALLY_VERIFIED", (
                    f"{name}: claims a Lean certificate, but corpus case {bid} "
                    f"records formal status {rec['formal_status']!r}")
                ev_rec = rec["formal"]
                assert ev_rec.get("bound_certificate") or ev_rec.get("template_certificate"), (
                    f"{name}: {bid} has a kernel pass without a bound certificate")
                assert ev_rec["lean"]["status"] == "VERIFIED", (name, bid)
            assert ev.formal == "VERIFIED", f"{name}: wording and evidence disagree"
            continue
        for label in fam.snapshot_labels:
            status = by_label[label]["formal"]["status"]
            assert status == "VERIFIED", (
                f"{name}: claims a Lean certificate, but evaluated case "
                f"{label!r} records formal status {status!r}"
            )
        assert ev.formal == "VERIFIED", f"{name}: wording and evidence disagree"


def test_compact_claims_match_the_recorded_expression_size(cells):
    for name, (_fam, ev, text) in cells.items():
        if "compact form" in text:
            assert 0 < ev.max_chars <= COMPACT_CHAR_LIMIT, (
                f"{name}: claims a compact form, but the largest recorded "
                f"expression is {ev.max_chars} characters against a limit of "
                f"{COMPACT_CHAR_LIMIT}"
            )
        if "refolding incomplete" in text:
            assert ev.max_chars > COMPACT_CHAR_LIMIT, (
                f"{name}: reports refolding incomplete, but the largest "
                f"recorded expression is only {ev.max_chars} characters"
            )


def test_refusal_families_claim_no_influence_function(cells):
    for name, (fam, _ev, text) in cells.items():
        if not fam.expects_refusal:
            continue
        assert "no influence function is claimed" in text, (
            f"{name}: a family whose correct answer is a refusal must say so"
        )


def test_every_family_resolves_its_names(rows):
    """A mistyped label or benchmark id must fail the build, not vanish."""
    assert len(rows) == len(FAMILIES)
    for fam, ev in rows:
        assert ev.sources, f"{fam.name}: no artifact contributed any status"


# ------------------------------------------------------- the committed file
def test_committed_table_is_what_the_generator_produces():
    page, _rows = build()
    assert OUT.exists(), f"{OUT} is missing; run scripts/coverage_table.py"
    committed = OUT.read_text(encoding="utf-8")
    assert committed == page, (
        "docs/coverage.md differs from what scripts/coverage_table.py "
        "produces now. The table is generated, never edited: re-run the "
        "generator and commit its output."
    )


def test_generator_runs_as_a_script():
    r = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "coverage_table.py")],
        capture_output=True, text=True,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"},
        cwd=str(REPO),
    )
    assert r.returncode == 0, f"generator failed:\n{r.stdout}\n{r.stderr}"


# ----------------------------------------------- the formal lane of the corpus
def _formal_rows():
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(FORMAL_LANE.glob("*.json"))}
    rows.update({p.stem: json.loads(p.read_text())
                 for p in sorted(PROJECTION_RUN.glob("*.json"))})
    return rows


def test_lifted_wording_matches_the_record_of_how_lean_was_reached(cells):
    """A DSL or MDP entry that reached Lean only through the lift says so."""
    rows = _formal_rows()
    for name, (fam, ev, text) in cells.items():
        lifted = {b for b in fam.corpus_ids
                  if (rows.get(b, {}).get("formal") or {}).get("lifted_from_dsl")}
        says_lift = "semantic lift" in text
        assert says_lift == bool(ev.formal_lifted), f"{name}: wording and evidence disagree"
        if says_lift:
            assert set(ev.formal_lifted) == lifted & set(fam.corpus_ids), name
            # the lifted spec is a typed spec of a kind this family names, and
            # the grammar accepts it
            from autoeif import spec

            for bid in ev.formal_lifted:
                d = rows[bid]["formal"]["lifted_from_dsl"]["spec"]
                assert d["estimand"]["kind"] in fam.typed_kinds, (name, bid)
                spec.ProblemSpec.from_dict(d).validate()


def test_a16_projected_run_is_a_formal_lane_measurement_of_the_default_pipeline():
    """The projected (default-pipeline) formal-lane row for A16_factorized_known_propensity."""
    path = PROJECTION_RUN / "A16_factorized_known_propensity.json"
    r = json.loads(path.read_text())
    assert r["benchmark_id"] == "A16_factorized_known_propensity"
    assert r["lane"] == "formal"
    assert r["_shard_provenance"]["dirty"] is False
    assert r["autoeif_verdict"] == "FORMALLY_VERIFIED"
    assert r["autoeif_route"] == "retained_chain_projection_geometry"
    assert r["formal_status"] == "FORMALLY_VERIFIED"
    assert r["formal"]["bound_certificate"]
    assert "THE REPORTED EIF IS A PROJECTION" in " ".join(r["warnings"])
    assert r["severity"] == "PASS_REFERENCE_MATCH"


def test_formal_lane_rows_are_clean_measurements_of_one_lane():
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(FORMAL_LANE.glob("*.json"))}
    assert rows, "the formal-lane fixture is empty"
    commits = set()
    for bid, r in rows.items():
        assert r["benchmark_id"] == bid
        assert r["lane"] == "formal", bid
        # ``dirty`` is recorded but not required to be false: the commit is
        # what ties every row to one measured source.
        commits.add(r["_shard_provenance"]["commit"])
    assert len(commits) == 1, f"formal-lane rows come from several trees: {commits}"


def test_template_only_certificates_are_named_as_such(cells):
    """A certificate stated against the estimand template, not against the
    compiled derivative, may not be worded as the stronger kind."""
    rows = _formal_rows()
    for name, (fam, ev, text) in cells.items():
        template_only = {
            b for b in fam.corpus_ids if b in rows
            and rows[b]["formal"].get("template_certificate")
            and not rows[b]["formal"].get("bound_certificate")}
        said = "relative to the estimand template" in text
        assert said == bool(template_only), f"{name}: wording and evidence disagree"
        assert set(ev.formal_template_only) == template_only, name
