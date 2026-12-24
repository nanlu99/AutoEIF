"""A ``discrete`` declaration next to a measure-agnostic named estimand is dropped
with a warning; it is refused for every other named kind (discreteness load-bearing)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

from autoeif.bundle import spec_record
from autoeif.pipeline import _source_spec_sha256
from autoeif.spec import DISCRETE_IGNORED_KINDS, ProblemSpec, SpecError

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "examples" / "specs"


def _load(name):
    return json.loads((SPECS / name).read_text())


def _with_discrete(d, *coords):
    d = copy.deepcopy(d)
    d["model"]["structured_assumptions"] = [{"kind": "discrete", "of": c} for c in coords]
    return d


WHITELISTED = [("ate_aipw.json", ("X",)), ("mar_mean_aipw.json", None),
               ("potential_outcome_mean.json", None)]


def _coords_for(d, given):
    if given:
        return given
    est = d["estimand"]
    return (est.get("treatment") or est.get("indicator"),)


@pytest.mark.parametrize("name,given", WHITELISTED)
def test_whitelisted_kind_accepts_warns_and_drops(name, given):
    base = _load(name)
    assert base["estimand"]["kind"] in DISCRETE_IGNORED_KINDS
    coord = _coords_for(base, given)[0]
    spec = ProblemSpec.from_dict(_with_discrete(base, coord))
    spec.validate()
    assert spec.model.discrete_coordinates == ()
    assert spec.model.structured_assumptions == ()
    assert spec.ignored_declarations == (
        f"structured assumption discrete({coord}) has no effect for estimand kind "
        f"{base['estimand']['kind']} and was ignored",)


@pytest.mark.parametrize("name,given", WHITELISTED)
def test_dropped_declaration_cannot_change_any_hash(name, given):
    base = _load(name)
    coord = _coords_for(base, given)[0]
    plain = ProblemSpec.from_dict(base)
    plain.validate()
    dropped = ProblemSpec.from_dict(_with_discrete(base, coord))
    dropped.validate()
    assert spec_record(plain) == spec_record(dropped)
    assert spec_record(plain, typed_stages=True) == spec_record(dropped, typed_stages=True)
    assert (_source_spec_sha256(spec_record(plain))
            == _source_spec_sha256(spec_record(dropped)))
    assert plain == dropped            # the warning is not part of identity
    assert plain.ignored_declarations == ()


def test_other_structured_assumptions_are_kept():
    base = _load("ate_aipw.json")
    d = copy.deepcopy(base)
    d["model"]["structured_assumptions"] = [{"kind": "discrete", "of": "X"}, {"kind": "iid"}]
    spec = ProblemSpec.from_dict(d)
    assert [a.kind for a in spec.model.structured_assumptions] == ["iid"]
    assert len(spec.ignored_declarations) == 1


def test_warning_reaches_the_pipeline_result():
    from autoeif.pipeline import PipelineResult, Verdict

    base = _load("ate_aipw.json")
    spec = ProblemSpec.from_dict(_with_discrete(base, "X"))
    res = PipelineResult(spec=spec, verdict=Verdict.NUMERICALLY_VERIFIED_ONLY)
    assert any("discrete(X) has no effect for estimand kind ate" in w for w in res.warnings)
    assert PipelineResult(spec=ProblemSpec.from_dict(base),
                          verdict=Verdict.NUMERICALLY_VERIFIED_ONLY).warnings == []


def test_fixed_reference_selected_mean_stays_strict():
    d = _with_discrete(_load("fixed_reference_selected_mean_discrete.json"), "X")
    spec = ProblemSpec.from_dict(d)
    assert spec.ignored_declarations == ()
    with pytest.raises(SpecError, match="consumed only by an expression estimand"):
        spec.validate()


def test_discounted_policy_value_stays_strict():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_discounted_policy_value import _d

    d = _d()
    d["model"]["structured_assumptions"] = [{"kind": "discrete", "of": "A"}]
    spec = ProblemSpec.from_dict(d)
    with pytest.raises(SpecError, match="consumed only by an expression estimand"):
        spec.validate()


def test_non_whitelisted_kind_stays_strict():
    d = _with_discrete(_load("iterated_mean.json"), "Z")
    spec = ProblemSpec.from_dict(d)
    with pytest.raises(SpecError, match="consumed only by an expression estimand"):
        spec.validate()


@pytest.mark.parametrize("kind", ["fixed_reference_selected_mean", "optimal_rule_value",
                                  "modified_treatment_policy_mean", "discounted_policy_value"])
def test_excluded_kinds_are_not_whitelisted(kind):
    assert kind not in DISCRETE_IGNORED_KINDS


def _cox(*coords):
    return {"estimand": {"kind": "cox_ph_score_operator", "time": "T", "event": "D",
                         "covariate": "Z"},
            "model": {"kind": "cox_proportional_hazards", "observation": ["T", "D", "Z"],
                      "structured_assumptions": [{"kind": "discrete", "of": c} for c in coords]}}


def test_cox_discrete_event_is_dropped_but_discrete_time_is_refused():
    spec = ProblemSpec.from_dict(_cox("D"))
    spec.validate()
    assert spec.model.discrete_coordinates == () and len(spec.ignored_declarations) == 1
    for coords in (("T",), ("D", "T")):
        spec = ProblemSpec.from_dict(_cox(*coords))
        assert spec.ignored_declarations == ()
        with pytest.raises(SpecError, match="consumed only by an expression estimand"):
            spec.validate()
