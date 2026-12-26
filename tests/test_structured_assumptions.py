"""Optional structured assumptions and deterministic flags.

* A spec with no ``model.structured_assumptions`` must serialise and hash
  byte-identically to a spec without the field: the 40-case corpus and every
  certificate binding depend on those hashes. The values below pin the hashes
  of every ``examples/specs/*.json`` and every corpus spec JSON.
  The record hash covers the complete model declarations. Raw input and
  assumption hashes are pinned values. For score-span models the generator is
  checked separately and the pinned record hash covers the record without it;
  an incomplete record must not transfer as a complete source-model binding.
* The closed vocabulary parses, and every inconsistency the parser can see is
  refused, each with a control that is accepted.
* The consistency flags catch dropped i.i.d. and swapped arm
  levels on the CACHED Llama/Haiku replies -- no network, no
  model -- and never change the spec.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from autoeif import nl
from autoeif.assumption_checks import consistency_flags
from autoeif.assumptions import IDENTIFICATION, MODEL, group_by_kind
from autoeif.bundle import spec_record
from autoeif.spec import STRUCTURED_ASSUMPTION_KINDS, ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "tests/fixtures/baseline_inputs/walkthrough_cache" / "llm_translation.json"

#: path -> (raw file dump, bundle spec_record dump, assumption list), each a
#: sha256 (see the module docstring).
BASE_HASHES = {
    "benchmarks/literature_eif/specs/json/cox_score_root_log.json": ("906f7bb01c2f94c4598e832d3392a257ade19257ccc675e3a6d10acf874d78d7",
        "291d4f6e81ac7adc76b48e6b4711887267ca3b0e3f1c6401ff9040a08dad1b70",
        "308d7b00b9431e173441e4b68eb8237ab5d49c76ac7d6e058410e6ff6a5f7596"),
    "benchmarks/literature_eif/specs/json/third_moment.json": ("f4944e9f361ab133d5370935538a348008886e00e4c35166d990c18e4dda5add",
        "ad22e525fbeb204bba4a1971d96718ee6de13442d0bad2c3522430f0a8805c61",
        "4c59cd45e9d28d756aeb29ecc3daed810a23c24ab66be7d4020293ef7b220625"),
    # ate_aipw, potential_outcome_mean and mar_mean_aipw declare their binary support
    # (`estimand.treatment_levels` / `indicator_levels`, so the exact numerical laws live
    # on {0, 1}; tests/test_declared_support.py). All three hashes of each cover the
    # declared support (the file, the record, and the assumption list); the derived
    # candidate does not.
    "examples/specs/ate_aipw.json": ("25c3f8e6b2893e1a5d11b2da4d94ff372b02a2ff99e828b2f59cb54df5080d19",
        "c2e6c53ac484361d65ec7beffcee6edae550bc0ef604d21446949b717a444041",
        "7cea957b81b34d2eed56ce4bbfb8c9ad8b7baee9f3fae126d5dcaf4c01a2965d"),
    "examples/specs/cdf_at_point.json": ("12b394d6ddb3f29a1e0c9c805214aeb84c52f26fc4d1e084c829214ac1254c20",
        "b5271c3ee6a52eaebc439a36a38d7f1cececfeb8a339424b8db298376916e030",
        "ff881f90a6759b516bc7c2d98cd78a0fb5c84cdea49e01e7ab654bc634f15e2c"),
    "examples/specs/constant_functional.json": ("c0ec0fc6d3916776c72880f4d5e1d986c071fcec19db4cdd4a4719e789fca078",
        "9521d057b63f1a59a470a84cab0f8ef124f2564af17556bf4e8b51582fcef330",
        "ff881f90a6759b516bc7c2d98cd78a0fb5c84cdea49e01e7ab654bc634f15e2c"),
    "examples/specs/covariance.json": ("69f4f0d231872429792f1d65bdb44426d8c0eddb724b23aa9868f375e70465d0",
        "69f4f0d231872429792f1d65bdb44426d8c0eddb724b23aa9868f375e70465d0",
        "ff881f90a6759b516bc7c2d98cd78a0fb5c84cdea49e01e7ab654bc634f15e2c"),
    # The raw dump includes the file's _comment; the record and assumption hashes
    # do not (_comment is part of neither).
    "examples/specs/factorized_known_propensity.json": ("1bb573ef6e32e00e89abb05d18d9e31e6f73733205a8973b5448217957eacd9e",
        # The record retains the actual factor declarations.
        "ad6468346052ac29eaa219722885ec695a33f6b39966eeaa08abec44e9e5a632",
        "e40d80abb8445489068e8e934d27a14155dc04e33de623cf1524286ba8bcd23f"),
    "examples/specs/fixed_reference_selected_mean_discrete.json": ("fee0e124f50005c00b72a27f92d81e7d44a5a5c22924ff86369ce7d0a692c431",
        "009b29271718d09b00812c21fc19d23a3f8503df735ffd8e44262f6d3d690fcc",
        "b3b23bcb8b18e77977013f5a7b1090ff649c34ddf06bc7140d098b7893fe69c7"),
    "examples/specs/iterated_mean.json": ("63b55e234fd68d0504d2e55ebec6bc20b2979eb630b9bb8c2bce6e8ad10d1bb9",
        "74adae3bd66a7775777546e7463eb4749f2f460db1c514c34909089c621a6537",
        "ff881f90a6759b516bc7c2d98cd78a0fb5c84cdea49e01e7ab654bc634f15e2c"),
    # The file has a _comment, so raw != record.
    "examples/specs/mar_mean_aipw.json": ("fc395ae17a631f0a7637af583a12b1589c53e07b27f2d60ad26c45d5e5cd0f66",
        "2d0c842873449eedeb5b7598177b60a02e6ca28633910eca48eedf6a2cb58754",
        "d712e038ca7a4d8915ea6dbe46c1592f2c81171df6bd12291889cd5e319020ce"),
    "examples/specs/nonparametric_mean.json": ("d923cbaa567f9f4283c3afdd892dba0c1b6e0c6903b0cf3e6d696b6cbf2e5a16",
        "d923cbaa567f9f4283c3afdd892dba0c1b6e0c6903b0cf3e6d696b6cbf2e5a16",
        "14cd4a45b347651017165adbf8fa1cf53027a81115765a70990e8ec8f669056c"),
    "examples/specs/ols_projection_slope.json": ("31ef32f21a14e226e5d3bd7b7d82ea7330427ee831391884c038b9e71d13c5ea",
        "5b33a0d49d8e7266e08c4edd6b904ecc3db6e44aa0ab88f3a69d04226d5ad208",
        "8fc0341731d561f515074a7de8d77258b0c3e6e93ec12d251d38258349fd79cf"),
    "examples/specs/polynomial_third_central_moment.json": ("66e946170a293f7a735abc78ecc38795b150aa0fc62ba86b09fd487b4a552232",
        "af6679dde42afb6e86732c651040b5134f4f3258a8ef7ccad7cf59b2aee47624",
        "ff881f90a6759b516bc7c2d98cd78a0fb5c84cdea49e01e7ab654bc634f15e2c"),
    "examples/specs/potential_outcome_mean.json": ("0c4c2d91697557b274f17b04ea378af9126142d5171742cf20c875dc11aa7595",
        "e5b27b20555a93e4c6290c9453a7a03c88ea06bd6395a66745a8d2d8abb0c8a6",
        "353b1941854d520a9cc6708ccc22c6a0cb33fd558499aec86a563ea46c8c2d8a"),
    "examples/specs/quantile_estimating_equation.json": ("9da4769d7db64623702180296cd94fee9d1aea49ec89d2851e0795c1a1cd236d",
        "0ff70315b100bfb6b6e7eeff5bb02024b79fdeb7d0273d0515c0780ba4b7b3da",
        "7b0c7f1d21a0e44ba5ede9b1405a14a53713aebfc93dcffec12c83f5f7828411"),
    "examples/specs/ratio_of_means.json": ("d475fa843a1d070a872c84a9a3dda68a6d93f0442192039111d84cf8d412c77e",
        "b3b014808799b8769feeb111a17b3eafa694defb013342aa345c1b070a0f2ecc",
        "9b2e1152da5f10035e7cfb824220501ad0030378eac1c09488bca1fb7410c35d"),
    "examples/specs/restricted_score_span_mean.json": ("88ecfabf00caedbd2604d3fbe3dbf3c909a92390357ecf6d8e4f40b3788ecb26",
        "b2926485e3707b94104078cc3075df4fd380b429573821d82af9d5df1bb25c98",
        "33e048df8f89962155d1650d9071d2cbbcb7486ffbaeaaac0dfd1c0cd02fefde"),
    "examples/specs/second_moment.json": ("2ada464b83772fee6ffe9be80ce54a610e778a24dbb46cf3b6ac6b2592ef474f",
        "2ada464b83772fee6ffe9be80ce54a610e778a24dbb46cf3b6ac6b2592ef474f",
        "ff881f90a6759b516bc7c2d98cd78a0fb5c84cdea49e01e7ab654bc634f15e2c"),
    "examples/specs/slope_through_origin_estimating_equation.json": ("2b40cdc85a960ad8a05f20fea8799a39583dfe46839f72c37d586d7baffb61d1",
        "65b38a61d85dc0112c41dc70a5c255a7986606ca715dc03ba6a33554ab28b4b5",
        "79f6a7236d6943210ba67340c3a3022fbbd387c8de7369286a24181171a20e80"),
    "examples/specs/variance.json": ("80b6a1ac1ade3dc74083eed5debc4bb18a82811a1d2697848c353f646b5f5021",
        "80b6a1ac1ade3dc74083eed5debc4bb18a82811a1d2697848c353f646b5f5021",
        "ff881f90a6759b516bc7c2d98cd78a0fb5c84cdea49e01e7ab654bc634f15e2c"),
    "examples/specs/wald_late_ratio.json": ("0ae82854272b463d3b12ec114265e5724de5fcfa74262042f57e952a56dbe1ca",
        "2b30ff8c718ac09f9e73e518e6675a71f0463ba468055007e2c4ff182b2de879",
        "8963c4ce36cd2ba5d867fc064167d648101db973925e4ecec5d4eb044fa662b7"),
}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _dump(d) -> str:
    # bundle.write_bundle's serialisation of spec.json.
    return json.dumps(d, indent=2, sort_keys=True)


def _assert_preserved_source_record(spec, record, pinned_hash):
    """Keep every pinned field/hash and require the tangent field.

    An incomplete source record cannot transfer as a complete model binding.
    Only the score-span generator is removed when comparing the pinned
    projection; its value and full replay are checked separately.
    """
    pinned = copy.deepcopy(record)
    if spec.model.kind == "score_span":
        expected = json.loads(json.dumps(dict(spec.model.generator)))
        assert record["model"]["generator"] == expected
        assert ProblemSpec.from_dict(record) == spec
        assert _sha(_dump(record)) != pinned_hash
        del pinned["model"]["generator"]
    else:
        assert "generator" not in record["model"]
    assert _sha(_dump(pinned)) == pinned_hash


# ---------------------------------------------------------------------------
# Hash identity: absent structured assumptions change nothing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("path", sorted(BASE_HASHES))
def test_specs_without_structured_assumptions_hash_as_on_the_base_commit(path):
    raw = json.loads((REPO / path).read_text(encoding="utf-8"))
    spec = ProblemSpec.from_dict(raw)
    spec.validate()
    want_raw, want_record, want_assumptions = BASE_HASHES[path]
    assert spec.model.structured_assumptions == ()
    assert _sha(_dump(raw)) == want_raw
    _assert_preserved_source_record(spec, spec_record(spec), want_record)
    assumptions = (list(spec.model.assumptions)
                   + [a.describe() for a in spec.model.structured_assumptions]
                   + list(spec.estimand.assumptions()))
    assert _sha(json.dumps(assumptions)) == want_assumptions


def test_the_recorded_set_covers_every_example_and_corpus_spec_file():
    files = {str(p.relative_to(REPO)) for p in
             list((REPO / "examples" / "specs").glob("*.json"))
             + list((REPO / "benchmarks" / "literature_eif" / "specs" / "json")
                    .glob("*.json"))}
    assert files <= set(BASE_HASHES), sorted(files - set(BASE_HASHES))


def test_declared_structured_assumptions_do_enter_the_record_and_its_hash():
    """The control: the guard above would pass vacuously if structured
    assumptions never reached the serialisation at all."""
    raw = json.loads((REPO / "examples/specs/ate_aipw.json").read_text())
    plain = ProblemSpec.from_dict(raw)
    raw["model"]["structured_assumptions"] = [{"kind": "iid"}]
    typed = ProblemSpec.from_dict(raw)
    assert spec_record(typed)["model"]["structured_assumptions"] == [{"kind": "iid"}]
    assert "structured_assumptions" not in spec_record(plain)["model"]
    assert _sha(_dump(spec_record(typed))) != _sha(_dump(spec_record(plain)))
    assert typed != plain


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------
OBS = ["Y", "X", "Z", "R"]

EXAMPLES = {
    "iid": {"kind": "iid"},
    "discrete": {"kind": "discrete", "of": "X"},
    "positivity": {"kind": "positivity", "treatment": "X", "given": ["Z"],
                   "levels": [1, 0]},
    "unconfoundedness": {"kind": "unconfoundedness", "treatment": "X",
                         "outcome": "Y", "given": ["Z"]},
    "consistency": {"kind": "consistency", "treatment": "X", "outcome": "Y"},
    "known_component": {"kind": "known_component", "of": "X", "given": ["Z"]},
    "conditional_independence": {"kind": "conditional_independence",
                                 "left": ["R"], "right": ["Y"], "given": ["Z"]},
    "missing_at_random": {"kind": "missing_at_random", "indicator": "R",
                          "outcome": "Y", "given": ["Z"]},
    "other": {"kind": "other", "text": "Y is bounded."},
}

FACTORS = [{"of": "Z", "status": "unrestricted"},
           {"of": "X", "given": ["Z"], "status": "known"},
           {"of": "R", "given": ["Z", "X"], "status": "unrestricted"},
           {"of": "Y", "given": ["Z", "X", "R"], "status": "unrestricted"}]

#: A structured conditional independence must be IMPLIED by the declared
#: factor parent sets (or it is refused). The full chain above implies none;
#: this DAG -- Y depends on Z only -- implies the example's R ⊥ Y | Z.
CI_FACTORS = [{"of": "Z", "status": "unrestricted"},
              {"of": "X", "given": ["Z"], "status": "known"},
              {"of": "R", "given": ["Z", "X"], "status": "unrestricted"},
              {"of": "Y", "given": ["Z"], "status": "unrestricted"}]


def _model(entries, kind="factorized", factors=None, **extra):
    m = {"kind": kind, "observation": ["Z", "X", "R", "Y"],
         "structured_assumptions": entries, **extra}
    if kind == "factorized":
        m["factors"] = copy.deepcopy(factors or FACTORS)
    return {"estimand": {"kind": "mean", "of": "Y"}, "model": m}


def test_the_examples_cover_the_whole_vocabulary():
    assert set(EXAMPLES) == set(STRUCTURED_ASSUMPTION_KINDS)


@pytest.mark.parametrize("kind", sorted(EXAMPLES))
def test_every_kind_parses_describes_and_round_trips(kind):
    def example_input(entry):
        if kind == "conditional_independence":
            return _model([entry], factors=CI_FACTORS, conditional_independence="declared")
        if kind != "discrete":
            return _model([entry])
        data = _model([entry], kind="nonparametric")
        data["estimand"] = {
            "kind": "expression",
            "program": {
                "version": 1, "definitions": {},
                "body": {"op": "expectation", "law": "P", "over": ["Y"],
                         "body": {"op": "coord", "name": "Y"}},
            },
        }
        return data

    spec = ProblemSpec.from_dict(example_input(EXAMPLES[kind]))
    spec.validate()
    (sa,) = spec.model.structured_assumptions
    assert sa.kind == kind and sa.describe()
    assert sa.to_dict() == EXAMPLES[kind]
    again = ProblemSpec.from_dict(example_input(sa.to_dict()))
    assert again.model.structured_assumptions == (sa,)


def test_free_text_assumptions_parse_exactly_as_before():
    d = _model([], assumptions=["No unmeasured confounding given Z."])
    del d["model"]["structured_assumptions"]
    spec = ProblemSpec.from_dict(d)
    assert spec.model.assumptions == ("No unmeasured confounding given Z.",)
    assert spec.model.structured_assumptions == ()
    d["model"]["assumptions"] = [{"kind": "iid"}]   # structured entries do NOT go here
    with pytest.raises(SpecError, match="entries must be strings"):
        ProblemSpec.from_dict(d)


@pytest.mark.parametrize("entry, match", [
    ({"kind": "exchangeability_ish"}, "kind must be one of"),
    ({"kind": "iid", "of": "Y"}, "unknown fields"),
    ({"kind": "consistency", "treatment": "X"}, "requires 'outcome'"),
    ({"kind": "unconfoundedness", "treatment": "A", "outcome": "Y"},
     "not among model.observation"),
    ({"kind": "positivity", "treatment": "X", "given": ["W"]},
     "not among model.observation"),
    ({"kind": "unconfoundedness", "treatment": "X", "outcome": "Y",
      "given": ["X"]}, "both as"),
    ({"kind": "conditional_independence", "left": ["R"], "right": []},
     "at least one"),
    ({"kind": "positivity", "treatment": "X", "levels": [0.5]}, "float"),
    ({"kind": "other", "text": "The candidate is the efficient influence function."},
     "assumes its own conclusion"),
])
def test_malformed_entries_are_refused(entry, match):
    ProblemSpec.from_dict(_model([{"kind": "iid"}]))   # accepted control
    with pytest.raises(SpecError, match=match):
        ProblemSpec.from_dict(_model([entry]))


def test_a_duplicate_entry_is_refused():
    with pytest.raises(SpecError, match="repeats"):
        ProblemSpec.from_dict(_model([{"kind": "iid"}, {"kind": "iid"}]))


def test_a_known_component_must_match_a_known_factor_of_the_model():
    entry = EXAMPLES["known_component"]
    ProblemSpec.from_dict(_model([entry])).validate()       # control: known
    unrestricted = copy.deepcopy(FACTORS)
    unrestricted[1]["status"] = "unrestricted"
    with pytest.raises(SpecError, match="declares it 'unrestricted'"):
        ProblemSpec.from_dict(_model([entry], factors=unrestricted))
    with pytest.raises(SpecError, match="does not contain"):
        ProblemSpec.from_dict(_model([{"kind": "known_component", "of": "X"}]))
    with pytest.raises(SpecError, match="leaves it unrestricted"):
        ProblemSpec.from_dict(_model([entry], kind="nonparametric"))


def test_an_observed_conditional_independence_contradicts_a_nonparametric_model():
    entry = EXAMPLES["conditional_independence"]
    ProblemSpec.from_dict(_model([entry], factors=CI_FACTORS,
                                 conditional_independence="declared"))  # control: implied
    # the full chain implies no conditional independence, so the entry would
    # be accepted and then ignored by the tangent space; it is refused.
    with pytest.raises(SpecError, match="does not imply"):
        ProblemSpec.from_dict(_model([entry]))
    ProblemSpec.from_dict(_model([EXAMPLES["unconfoundedness"]],
                                 kind="nonparametric"))       # counterfactual: fine
    with pytest.raises(SpecError, match="locally nonparametric"):
        ProblemSpec.from_dict(_model([entry], kind="nonparametric"))


# ---------------------------------------------------------------------------
# Report grouping: identification assumptions are not regularity
# ---------------------------------------------------------------------------
def test_typed_identification_assumptions_are_grouped_as_identification():
    from types import SimpleNamespace

    from autoeif.report import _typed_assumptions

    spec = ProblemSpec.from_dict(_model([EXAMPLES["unconfoundedness"],
                                         EXAMPLES["consistency"],
                                         EXAMPLES["iid"]], kind="nonparametric"))
    texts = [a.describe() for a in spec.model.structured_assumptions]
    result = SimpleNamespace(spec=spec, assumptions=tuple(texts) + ("Y is bounded.",))
    groups = {k: ts for k, _, ts in group_by_kind(_typed_assumptions(result))}
    assert groups[IDENTIFICATION] == texts[:2]
    assert groups[MODEL] == texts[2:]
    # The same sentences as bare strings: the free-text keyword rules file them as IDENTIFICATION too.
    bare = {k: ts for k, _, ts in group_by_kind(list(texts[:2]))}
    assert bare == {IDENTIFICATION: texts[:2]}


def test_the_report_files_a_structured_assumption_by_its_declared_kind(tmp_path):
    from autoeif.pipeline import run
    from autoeif.report import to_markdown

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y", "X"],
                  "structured_assumptions": [
                      {"kind": "iid"},
                      {"kind": "consistency", "treatment": "X", "outcome": "Y"}]}})
    spec.validate()
    md = to_markdown(run(spec, artifact_dir=tmp_path, skip_formal=True))
    block = md.split("Identification assumption", 1)[1].split("**", 2)[1]
    assert "Consistency: Y = Y(X)." in block
    assert "i.i.d." in md


# ---------------------------------------------------------------------------
# Consistency flags, on the cached translations (no network)
# ---------------------------------------------------------------------------
def _cached():
    data = json.loads(CACHE.read_text(encoding="utf-8"))
    out = []
    for key, block in data.items():
        if key == "_comment":
            continue
        for i, rec in enumerate(block["records"]):
            text = rec.get("description") or block["description"]
            out.append((f"{key}-{i}", text, rec["raw_reply"]))
    return out


CACHED = _cached()


def _codes(spec, text=None):
    return [f.code for f in consistency_flags(spec, text)]


def test_the_cache_has_both_descriptions():
    assert len(CACHED) == 8
    assert any("i.i.d." in text for _, text, _ in CACHED)
    assert any("i.i.d." not in text for _, text, _ in CACHED)


@pytest.mark.parametrize("name, text, raw", CACHED, ids=[c[0] for c in CACHED])
def test_every_cached_reply_is_flagged_for_the_dropped_iid(name, text, raw):
    """The finding: every cached reply drops i.i.d., even when stated."""
    spec = nl.spec_from_translation(nl.parse_response(raw, source_text=text))
    flags = consistency_flags(spec, text)
    iid = [f for f in flags if f.code == "missing_iid"]
    assert len(iid) == 1
    assert ("description states" in iid[0].message) == ("i.i.d." in text)
    # The replies kept the identification assumptions and the right levels:
    # nothing else is flagged, so the flags are not noise.
    assert [f.code for f in flags] == ["missing_iid"]


def test_a_recorded_iid_clears_the_flag():
    _, text, raw = next(c for c in CACHED if "i.i.d." in c[1])
    d = nl.parse_response(raw).spec_dict
    d["model"]["structured_assumptions"] = [{"kind": "iid"}]
    assert "missing_iid" not in _codes(ProblemSpec.from_dict(d), text)
    d = nl.parse_response(raw).spec_dict
    d["model"]["assumptions"].append("Observations are i.i.d. draws from P.")
    assert "missing_iid" not in _codes(ProblemSpec.from_dict(d), text)


@pytest.mark.parametrize("name, text, raw", CACHED, ids=[c[0] for c in CACHED])
def test_swapped_levels_in_a_cached_reply_are_flagged(name, text, raw):
    d = nl.parse_response(raw).spec_dict
    d["estimand"]["levels"] = [0, 1]
    swapped = ProblemSpec.from_dict(d)
    swapped.validate()                     # the parser alone accepts it
    assert "swapped_levels" in _codes(swapped, text)
    # Without the source text there is nothing to contradict.
    assert "swapped_levels" not in _codes(swapped)


@pytest.mark.parametrize("text, levels, flagged", [
    ("the effect of X=1 versus X=0 on Y", [1, 0], False),
    ("the effect of X=1 versus X=0 on Y", [0, 1], True),
    ("compare treated (X = 2) with control (X = 1)", [1, 2], True),
    ("compare treated (X = 2) with control (X = 1)", [2, 1], False),
    ("the contrast E[Y(1) - Y(0)]", [0, 1], True),
    ("here 0 = treated and 1 = control", [1, 0], True),
    ("the average treatment effect of X on Y", [0, 1], False),   # nothing stated
])
def test_level_order_is_read_from_the_text(text, levels, flagged):
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "ate", "outcome": "Y", "treatment": "X",
                     "covariate": "Z", "levels": levels},
        "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}})
    assert ("swapped_levels" in _codes(spec, text)) is flagged


def test_a_stated_identification_assumption_that_was_dropped_is_flagged():
    _, text, raw = CACHED[0]
    d = nl.parse_response(raw).spec_dict
    d["model"]["assumptions"] = []
    codes = _codes(ProblemSpec.from_dict(d), text)
    assert {"missing_unconfoundedness", "missing_positivity",
            "missing_consistency"} <= set(codes)
    d["model"]["structured_assumptions"] = [
        EXAMPLES["unconfoundedness"], EXAMPLES["consistency"],
        {"kind": "positivity", "treatment": "X", "given": ["Z"]}]
    codes = _codes(ProblemSpec.from_dict(d), text)
    assert not {c for c in codes if c.startswith("missing_") and c != "missing_iid"}


def test_a_structured_assumption_about_another_treatment_is_flagged():
    d = nl.parse_response(CACHED[0][2]).spec_dict
    d["model"]["observation"].append("W")
    d["model"]["structured_assumptions"] = [
        {"kind": "consistency", "treatment": "W", "outcome": "Y"}]
    assert "role_mismatch" in _codes(ProblemSpec.from_dict(d))
    d["model"]["structured_assumptions"] = [EXAMPLES["consistency"]]
    assert "role_mismatch" not in _codes(ProblemSpec.from_dict(d))


# ---------------------------------------------------------------------------
# The confirmation display shows them, and changes nothing
# ---------------------------------------------------------------------------
def test_the_echo_shows_structured_assumptions_and_flags_before_confirming():
    name, text, raw = next(c for c in CACHED if "i.i.d." in c[1])
    t = nl.parse_response(raw, source_text=text)
    before = copy.deepcopy(t.spec_dict)
    spec = nl.spec_from_translation(t)
    shown = nl.echo(spec, text)
    assert "CHECK BEFORE CONFIRMING" in shown and "missing_iid" in shown
    assert t.spec_dict == before                      # nothing auto-corrected
    d = copy.deepcopy(before)
    d["model"]["structured_assumptions"] = [{"kind": "iid"},
                                            EXAMPLES["consistency"]]
    shown = nl.echo(ProblemSpec.from_dict(d), text)
    assert "Structured assumptions" in shown
    assert f"[{IDENTIFICATION}] Consistency: Y = Y(X)." in shown
    assert "missing_iid" not in shown


def test_the_cli_confirmation_prints_the_flags(capsys):
    from autoeif.cli import _confirm

    _, text, raw = next(c for c in CACHED if "i.i.d." in c[1])
    spec = nl.spec_from_translation(nl.parse_response(raw))
    # The source-fidelity gate supersedes warning-only acceptance: the
    # positively stated iid assumption was dropped, so --yes must refuse it.
    assert not _confirm(spec, text, "cached", assume_yes=True)
    out = capsys.readouterr().out
    assert "missing_iid" in out and "description states" in out
    assert "MISMATCH" in out
