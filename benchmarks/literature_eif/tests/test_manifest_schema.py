"""The manifest is the corpus's contract; these tests are how it stays one.

Most of what makes this benchmark trustworthy is *declarative* — a citation
that names a theorem, a centering flag, a refusal expectation — and declarative
things rot silently. Each test below pins one property that, if it drifted,
would let the corpus quietly start measuring something weaker than it claims.
"""
from __future__ import annotations

import pathlib
import sys

import pytest
import yaml

HERE = pathlib.Path(__file__).resolve()
BENCH = HERE.parents[1]
REPO = HERE.parents[3]
for _p in (str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.literature_eif.harness.schema import (  # noqa: E402
    SYMBOLIC_FEATURES,
    Manifest,
    ManifestError,
)
from benchmarks.literature_eif.harness.status import (  # noqa: E402
    SCORING_FOR_BEHAVIOR,
    EntrySurface,
    ExpectedBehavior,
    ScoringMode,
)

pytestmark = pytest.mark.literature_eif

MANIFEST = BENCH / "manifest.yaml"
FRAGMENT_DIR = BENCH / "manifest.d"


def _fragments():
    return sorted(FRAGMENT_DIR.glob("*.yaml"))


@pytest.fixture(scope="module")
def manifest() -> Manifest:
    if not MANIFEST.is_file():
        pytest.skip("manifest.yaml not built; run --build-manifest")
    return Manifest.load(MANIFEST)


@pytest.mark.literature_eif_fast
def test_every_fragment_parses():
    """A fragment that does not parse must fail here, not mid-run."""
    assert _fragments(), "no manifest fragments found"
    for frag in _fragments():
        data = yaml.safe_load(frag.read_text(encoding="utf-8")) or {}
        Manifest.parse({"version": 1, "description": frag.name,
                        "benchmarks": data.get("benchmarks") or []})


@pytest.mark.literature_eif_fast
def test_manifest_matches_its_fragments(manifest: Manifest):
    """``manifest.yaml`` is generated; a stale one would mislead every reader.

    Editing a fragment without rebuilding is the easy mistake, and it makes the
    committed corpus disagree with the corpus that actually runs.
    """
    from_fragments = []
    for frag in _fragments():
        data = yaml.safe_load(frag.read_text(encoding="utf-8")) or {}
        from_fragments.extend(data.get("benchmarks") or [])
    assert sorted(r["benchmark_id"] for r in from_fragments) == \
        sorted(r.benchmark_id for r in manifest.rows), (
            "manifest.yaml is out of date — re-run "
            "scripts/run_literature_eif_benchmarks.py --build-manifest"
        )


@pytest.mark.literature_eif_fast
def test_benchmark_ids_are_unique_and_well_formed(manifest: Manifest):
    ids = [r.benchmark_id for r in manifest.rows]
    assert len(ids) == len(set(ids))
    for row in manifest.rows:
        assert row.family in "ABCDEF"


@pytest.mark.literature_eif_fast
def test_positive_cases_have_a_reference_formula(manifest: Manifest):
    """A positive case with no published formula is measuring its own opinion."""
    for row in manifest.rows:
        if row.expected_behavior in (ExpectedBehavior.DERIVE_AND_MATCH,
                                     ExpectedBehavior.DERIVE_BUT_REQUIRE_ASSUMPTION):
            assert row.reference_eif is not None, row.benchmark_id


@pytest.mark.literature_eif_fast
def test_negative_cases_state_a_refusal_expectation(manifest: Manifest):
    """"AutoEIF should refuse" is not a criterion until you say refuse *how*.

    Without this, any exception at all — an import error, a typo — would score
    as a correct refusal, and the family that matters most would be the easiest
    to pass by accident.
    """
    for row in manifest.rows:
        if not row.is_negative:
            continue
        assert row.notes or row.proof_scope, (
            f"{row.benchmark_id}: negative case must document what a correct "
            f"refusal looks like"
        )
        # A negative case MAY carry a published formula, and the most
        # dangerous ones do. In the Luedtke-Carone-van der Laan counterexamples
        # an efficient influence function exists and is known; what is invalid
        # is the point-mass Gateaux ROUTE to it. Forbidding a reference here
        # would have forced those rows to discard the very formula a reader
        # needs in order to see that the right answer was reached by a wrong
        # argument. What a negative row must not do is be SCORED against that
        # formula, and the runner does not: `_score_negative` looks only at
        # behaviour.


@pytest.mark.literature_eif_fast
def test_citations_name_a_location(manifest: Manifest):
    """"See the paper" is not a citation for a formula declared correct."""
    for row in manifest.rows:
        assert row.source_citation.location.strip(), row.benchmark_id
        assert row.source_citation.bibkey.strip(), row.benchmark_id
        if row.reference_eif is not None:
            loc = row.reference_eif.citation.location
            assert loc.strip(), f"{row.benchmark_id}: reference_eif needs a location"


@pytest.mark.literature_eif_fast
def test_verification_flags_are_explicit(manifest: Manifest):
    """``ATTRIBUTED_UNVERIFIED`` is allowed; silently upgrading it is not."""
    allowed = {"VERIFIED_PRIMARY", "ATTRIBUTED_UNVERIFIED"}
    for row in manifest.rows:
        assert row.source_citation.verification in allowed, row.benchmark_id
        if row.reference_eif is not None:
            assert row.reference_eif.citation.verification in allowed, row.benchmark_id


@pytest.mark.literature_eif_fast
def test_symbolic_features_come_from_the_controlled_vocabulary(manifest: Manifest):
    """The feature list is what "structurally distinct" is measured against.

    Letting a case invent a feature name would make the coverage claim in the
    report unfalsifiable.
    """
    for row in manifest.rows:
        unknown = set(row.symbolic_features) - SYMBOLIC_FEATURES
        assert not unknown, f"{row.benchmark_id}: {sorted(unknown)}"


@pytest.mark.literature_eif_fast
def test_unsupported_cases_say_why(manifest: Manifest):
    for row in manifest.rows:
        if row.entry_surface == EntrySurface.NONE:
            assert row.notes.strip(), (
                f"{row.benchmark_id}: 'no public surface expresses this' is a "
                f"finding and must carry its reason"
            )


@pytest.mark.literature_eif_fast
def test_case_modules_import_and_agree_with_the_manifest(manifest: Manifest):
    """Catches the commonest authoring slip: a renamed id or a typo'd module."""
    import importlib

    for row in manifest.rows:
        mod = importlib.import_module(row.case_module)
        case_def = getattr(mod, "CASE", None)
        assert case_def is not None, f"{row.case_module} defines no CASE"
        assert case_def.benchmark_id == row.benchmark_id
        assert case_def.surface == row.entry_surface, (
            f"{row.benchmark_id}: manifest says {row.entry_surface.value}, "
            f"module says {case_def.surface.value}"
        )


@pytest.mark.literature_eif_fast
def test_declared_autoeif_input_exists(manifest: Manifest):
    for row in manifest.rows:
        if row.entry_surface != EntrySurface.TYPED_SPEC:
            continue
        assert (REPO / row.autoeif_input_file).is_file(), (
            f"{row.benchmark_id}: {row.autoeif_input_file} not found"
        )


#: The four parameters with no regular EIF: the only rows without a reference EIF.
NON_REGULAR = {"B05_optimal_rule_value_exceptional", "B06_max_of_two_means_exceptional",
               "E05_lmtp_threshold_negative", "E07_dose_response_point_negative"}


@pytest.mark.literature_eif_fast
def test_thirty_six_rows_have_a_reference_eif_and_the_four_non_regular_have_none(
        manifest: Manifest):
    """"Has a reference EIF" is its own axis, separate from how a row is scored."""
    assert len(manifest.rows) == 40
    with_ref = {r.benchmark_id for r in manifest.rows if r.has_reference_eif}
    without = {r.benchmark_id for r in manifest.rows if not r.has_reference_eif}
    assert len(with_ref) == 36
    assert without == NON_REGULAR
    # A16 (restricted-tangent positive case) and B04 (reference 2(f - psi), scored
    # on its route, not on matching) both carry their reference.
    assert {"A16_factorized_known_propensity", "B04_average_density_value"} <= with_ref
    for row in manifest.rows:
        if row.benchmark_id in NON_REGULAR:
            assert row.expected_behavior is ExpectedBehavior.REFUSE_NOT_PATHWISE_DIFFERENTIABLE


@pytest.mark.literature_eif_fast
def test_scoring_mode_is_declared_and_compatible_with_expected_behavior(
        manifest: Manifest):
    raw = {}
    for frag in _fragments():
        for r in (yaml.safe_load(frag.read_text(encoding="utf-8")) or {}).get("benchmarks") or []:
            raw[r["benchmark_id"]] = r
    for row in manifest.rows:
        assert raw[row.benchmark_id].get("scoring"), (
            f"{row.benchmark_id}: scoring is declared explicitly in the manifest")
        assert ScoringMode(row.scoring) in SCORING_FOR_BEHAVIOR[row.expected_behavior]
    by = {r.benchmark_id: r for r in manifest.rows}
    # A16 is a positive, formula-matched case; B04 has a reference EIF but is
    # scored on its route (no admissible route / certificate), not on a match.
    assert by["A16_factorized_known_propensity"].scoring == "formula_match"
    assert by["A16_factorized_known_propensity"].expected_behavior is \
        ExpectedBehavior.DERIVE_AND_MATCH
    assert by["B04_average_density_value"].scoring == "route_outside_coverage"
    assert by["B05_optimal_rule_value_exceptional"].scoring == "refusal_expected"


def test_schema_rejects_an_incompatible_scoring_mode():
    row = {
        "benchmark_id": "A97_bogus", "short_name": "x", "source_type": "textbook",
        "source_citation": {"bibkey": "k", "text": "t", "location": "l"},
        "source_location": "l", "observed_data": "O", "statistical_model": "m",
        "estimand": "e", "expected_behavior": "REFUSE_NOT_PATHWISE_DIFFERENTIABLE",
        "scoring": "formula_match", "difficulty": "easy", "entry_surface": "none",
        "autoeif_input_file": "x.json", "case_module": "m",
    }
    with pytest.raises(ManifestError, match="not compatible"):
        Manifest.parse({"version": 1, "benchmarks": [row]})


def test_schema_rejects_a_reference_eif_on_a_non_regular_row():
    row = {
        "benchmark_id": "A96_bogus", "short_name": "x", "source_type": "textbook",
        "source_citation": {"bibkey": "k", "text": "t", "location": "l"},
        "source_location": "l", "observed_data": "O", "statistical_model": "m",
        "estimand": "e", "expected_behavior": "REFUSE_NOT_PATHWISE_DIFFERENTIABLE",
        "reference_eif": {"latex": "x", "centered": True,
                          "citation": {"bibkey": "k", "text": "t", "location": "l"}},
        "difficulty": "easy", "entry_surface": "none",
        "autoeif_input_file": "x.json", "case_module": "m",
    }
    with pytest.raises(ManifestError, match="no regular EIF"):
        Manifest.parse({"version": 1, "benchmarks": [row]})


def test_schema_rejects_a_positive_case_with_no_reference():
    """The guard itself is tested, so it cannot be silently weakened."""
    with pytest.raises(ManifestError, match="requires a reference_eif"):
        Manifest.parse({
            "version": 1,
            "benchmarks": [{
                "benchmark_id": "A99_bogus", "short_name": "x",
                "source_type": "textbook",
                "source_citation": {"bibkey": "k", "text": "t", "location": "l"},
                "source_location": "l", "observed_data": "O",
                "statistical_model": "m", "estimand": "e",
                "expected_behavior": "DERIVE_AND_MATCH",
                "difficulty": "easy", "entry_surface": "none",
                "autoeif_input_file": "x.json", "case_module": "m",
            }],
        })


def test_schema_rejects_an_invented_symbolic_feature():
    with pytest.raises(ManifestError, match="unknown symbolic_features"):
        Manifest.parse({
            "version": 1,
            "benchmarks": [{
                "benchmark_id": "A98_bogus", "short_name": "x",
                "source_type": "textbook",
                "source_citation": {"bibkey": "k", "text": "t", "location": "l"},
                "source_location": "l", "observed_data": "O",
                "statistical_model": "m", "estimand": "e",
                "expected_behavior": "REFUSE_NOT_PATHWISE_DIFFERENTIABLE",
                "symbolic_features": ["magic_beans"],
                "difficulty": "easy", "entry_surface": "none",
                "autoeif_input_file": "x.json", "case_module": "m",
            }],
        })


@pytest.mark.literature_eif_fast
def test_every_citation_key_resolves_to_a_bibtex_entry():
    """A formula whose source key does not resolve cannot be traced.

    Families author separate ``refs_<X>.bib`` files, so the easy omission is a
    new family that cites keys it never defined. The report would then print
    "??" where a citation belongs, which is precisely the state this corpus
    exists to avoid.
    """
    import importlib.util

    spec_path = REPO / "scripts" / "merge_benchmark_bib.py"
    spec = importlib.util.spec_from_file_location("_merge_bib", spec_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sources = sorted((BENCH / "").glob("refs_*.bib"))
    sources += sorted((REPO / "benchmarks" / "rl").glob("refs_*.bib"))
    merged, problems = mod.collect(sources)
    missing = [k for k in mod.cited_keys() if k not in merged]
    assert not missing, (
        f"citation keys with no BibTeX entry: {missing}. Add them to the "
        f"owning family's refs_<X>.bib."
    )
    assert not problems, problems
