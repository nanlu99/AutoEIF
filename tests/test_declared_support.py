"""A declared finite support for the treatment / response indicator (binary treatment).

The ATE reference problem of the literature corpus has a BINARY treatment; were that left undeclared,
the kernel's exact numerical laws would give X three levels {0, 1, 2}, and a
correct answer that writes P(X=0 | Z) as 1 - pi1(Z) (or X for 1{X=1}) holds only on
{0, 1} and is refuted at X = 2. ``estimand.treatment_levels`` (``potential_outcome_mean``,
``ate``) and ``estimand.indicator_levels`` (``mar_mean``) declare the support, and the
discrete numerical layer builds its laws on it.

No Lean: every run here skips the formal layer or replaces the Lean call.
"""
from __future__ import annotations

import copy
import json
from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp

from autoeif.assumptions import MODEL, normalise
from autoeif.bundle import spec_record
from autoeif.formal.runner import LeanResult
from autoeif.ir import from_sympy
from autoeif.numeric import default_laws
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

SPECS = Path(__file__).resolve().parents[1] / "examples" / "specs"


def _load(name, *, declared=True):
    data = json.loads((SPECS / f"{name}.json").read_text(encoding="utf-8"))
    if not declared:
        for key in ("treatment_levels", "indicator_levels"):
            data["estimand"].pop(key, None)
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    return spec


def _support(spec, coordinate):
    """Per law, the set of values the coordinate takes."""
    i = spec.model.observation.index(coordinate)
    return [{pt[i] for pt in law.support} for law in default_laws(spec)]


# ---------------------------------------------------------------------------
# The three example specs declare their binary support
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name, coordinate", [
    ("ate_aipw", "X"), ("potential_outcome_mean", "X"), ("mar_mean_aipw", "R")])
def test_the_numerical_laws_put_mass_only_on_the_declared_levels(name, coordinate):
    declared = _support(_load(name), coordinate)
    assert declared and all(levels == {Fraction(0), Fraction(1)} for levels in declared)
    # control: the same spec without the declaration keeps the three-level laws
    undeclared = _support(_load(name, declared=False), coordinate)
    assert all(levels == {Fraction(0), Fraction(1), Fraction(2)} for levels in undeclared)


def test_only_the_declared_coordinate_is_narrowed():
    spec = _load("ate_aipw")
    for coordinate in ("Y", "Z"):
        assert all(levels == {Fraction(0), Fraction(1), Fraction(2)}
                   for levels in _support(spec, coordinate))


# ---------------------------------------------------------------------------
# The correct 1 - pi1 form of the reference EIF is not refuted
# ---------------------------------------------------------------------------
Y, X, Z = (sp.Symbol(n, real=True) for n in ("Y_star", "X_star", "Z_star"))
PSI1, PSI0 = sp.Symbol("psi_1", real=True), sp.Symbol("psi_0", real=True)
M1, M0, PI1, PI0 = (sp.Function(n) for n in ("m1", "m0", "pi1", "pi0"))


def _ate_forms():
    delta = sp.KroneckerDelta
    centring = M1(Z) - M0(Z) - (PSI1 - PSI0)
    return {
        # AutoEIF's own arrangement: a separate pi0 and indicators
        "pi0": (delta(1, X) / PI1(Z) * (Y - M1(Z)) - delta(0, X) / PI0(Z) * (Y - M0(Z))
                + centring),
        # P(X=0 | Z) written as 1 - pi1(Z), indicators kept
        "complement": (delta(1, X) / PI1(Z) * (Y - M1(Z))
                       - delta(0, X) / (1 - PI1(Z)) * (Y - M0(Z)) + centring),
        # the textbook form: X for 1{X=1}, (1 - X) for 1{X=0}, and 1 - pi1(Z)
        "textbook": (X / PI1(Z) * (Y - M1(Z)) - (1 - X) / (1 - PI1(Z)) * (Y - M0(Z))
                     + centring),
    }


def _check(spec, expression, tmp_path, *, nuisances, params):
    node = from_sympy(expression, nuisance_names=set(nuisances), param_names=set(params))
    return run(spec, skip_formal=True, candidate_override=node, artifact_dir=tmp_path)


@pytest.mark.parametrize("form", ["pi0", "complement", "textbook"])
def test_the_reference_eif_in_any_binary_arrangement_passes_the_declared_spec(form, tmp_path):
    result = _check(_load("ate_aipw"), _ate_forms()[form], tmp_path,
                    nuisances={"m1", "m0", "pi1", "pi0"}, params={"psi_1", "psi_0"})
    assert result.numerical.status == "PASS", result.numerical.failures
    assert result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY


@pytest.mark.parametrize("form", ["complement", "textbook"])
def test_the_same_forms_are_refuted_without_the_declaration(form, tmp_path):
    """The control: removing the declaration reproduces the refutation at X = 2."""
    result = _check(_load("ate_aipw", declared=False), _ate_forms()[form], tmp_path,
                    nuisances={"m1", "m0", "pi1", "pi0"}, params={"psi_1", "psi_0"})
    assert result.numerical.status == "FAIL"
    assert result.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED


def test_a_wrong_candidate_is_still_refuted_on_the_declared_spec(tmp_path):
    """Narrowing the support must not weaken the test: a wrong sign, and a wrong
    complement (pi1 where 1 - pi1 belongs), fail on the binary laws too."""
    right = _ate_forms()["complement"]
    delta = sp.KroneckerDelta
    wrong = (delta(1, X) / PI1(Z) * (Y - M1(Z)) - delta(0, X) / PI1(Z) * (Y - M0(Z))
             + M1(Z) - M0(Z) - (PSI1 - PSI0))
    for expression in (-right, wrong):
        result = _check(_load("ate_aipw"), expression, tmp_path,
                        nuisances={"m1", "m0", "pi1", "pi0"}, params={"psi_1", "psi_0"})
        assert result.numerical.status == "FAIL"


@pytest.mark.parametrize("name, expression, nuisances, params", [
    ("potential_outcome_mean",
     X / PI1(Z) * (Y - M1(Z)) + M1(Z) - PSI1, {"m1", "pi1"}, {"psi_1"}),
    ("mar_mean_aipw",
     sp.Symbol("R_star", real=True) / sp.Function("pi")(Z)
     * (Y - sp.Function("mu1")(Z)) + sp.Function("mu1")(Z) - sp.Symbol("psi_plug", real=True),
     {"mu1", "pi"}, {"psi_plug"}),
], ids=["potential_outcome_mean", "mar_mean"])
def test_the_indicator_written_as_the_raw_coordinate_passes_only_with_the_declaration(
        name, expression, nuisances, params, tmp_path):
    ok = _check(_load(name), expression, tmp_path / "declared",
                nuisances=nuisances, params=params)
    assert ok.numerical.status == "PASS", ok.numerical.failures
    bad = _check(_load(name, declared=False), expression, tmp_path / "undeclared",
                 nuisances=nuisances, params=params)
    assert bad.numerical.status == "FAIL"


@pytest.mark.parametrize("name", ["ate_aipw", "potential_outcome_mean", "mar_mean_aipw"])
def test_the_derived_candidate_is_the_same_with_and_without_the_declaration(name, tmp_path):
    """The declaration changes what is TESTED, not what is derived: same candidate hash."""
    with_ = run(_load(name), skip_formal=True, artifact_dir=tmp_path / "a")
    without = run(_load(name, declared=False), skip_formal=True, artifact_dir=tmp_path / "b")
    assert with_.candidate_sha == without.candidate_sha
    assert with_.verdict == without.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert with_.numerical.status == without.numerical.status == "PASS"


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------
def _ate(**extra):
    return {"estimand": {"kind": "ate", "outcome": "Y", "treatment": "X", "covariate": "Z",
                         "levels": [1, 0], **extra},
            "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}


def test_a_support_wider_than_binary_is_a_valid_declaration():
    spec = ProblemSpec.from_dict(_ate(treatment_levels=[0, 1, 2]))
    spec.validate()
    assert spec.estimand.declared_support == {"X": (Fraction(0), Fraction(1), Fraction(2))}
    assert _support(spec, "X")[0] == {Fraction(0), Fraction(1), Fraction(2)}


@pytest.mark.parametrize("levels, message", [
    ([1], "must contain every level"),          # the control level is missing
    ([0, 2], "must contain every level"),       # the treated level is missing
    ([0, 1, 1], "repeats a level"),
    ([], "non-empty list"),
    ("01", "non-empty list"),
    ([0, 0.5], "exact rational"),
])
def test_a_support_that_loses_an_arm_or_is_malformed_is_refused(levels, message):
    with pytest.raises(SpecError, match=message):
        ProblemSpec.from_dict(_ate(treatment_levels=levels))


def test_the_potential_outcome_mean_support_must_contain_its_level():
    base = {"estimand": {"kind": "potential_outcome_mean", "outcome": "Y", "treatment": "X",
                         "covariate": "Z", "level": 1, "treatment_levels": [0, 1]},
            "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}
    ProblemSpec.from_dict(base).validate()
    base["estimand"]["treatment_levels"] = [0, 2]
    with pytest.raises(SpecError, match="must contain every level"):
        ProblemSpec.from_dict(base)


def test_the_mar_indicator_support_must_contain_one():
    base = {"estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R",
                         "covariate": "Z", "indicator_levels": [0, 1]},
            "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]}}
    ProblemSpec.from_dict(base).validate()
    base["estimand"]["indicator_levels"] = [0, 2]
    with pytest.raises(SpecError, match="must contain every level"):
        ProblemSpec.from_dict(base)


@pytest.mark.parametrize("estimand, field", [
    ({"kind": "mean", "of": "Y", "treatment_levels": [0, 1]}, "treatment_levels"),
    ({"kind": "ate", "outcome": "Y", "treatment": "X", "covariate": "Z",
      "indicator_levels": [0, 1]}, "indicator_levels"),
    ({"kind": "mar_mean", "outcome": "Y", "indicator": "R", "covariate": "Z",
      "treatment_levels": [0, 1]}, "treatment_levels"),
], ids=["mean", "ate-with-indicator_levels", "mar_mean-with-treatment_levels"])
def test_a_support_on_a_kind_that_does_not_read_it_is_refused_not_ignored(estimand, field):
    with pytest.raises(SpecError, match=f"'estimand.{field}' belongs to"):
        ProblemSpec.from_dict({"estimand": estimand, "model": {
            "kind": "nonparametric", "observation": ["Y", "X", "Z", "R"]}})


def test_the_declared_coordinate_must_be_observed():
    bad = _ate(treatment_levels=[0, 1])
    bad["model"]["observation"] = ["Y", "Z", "W"]
    with pytest.raises(SpecError, match="absent from"):
        ProblemSpec.from_dict(bad).validate()


# ---------------------------------------------------------------------------
# A spec without the declaration is unchanged
# ---------------------------------------------------------------------------
def test_an_undeclared_spec_has_no_support_assumption_and_no_new_param():
    spec = ProblemSpec.from_dict(_ate())
    assert spec.estimand.declared_support == {}
    assert "treatment_levels" not in spec.estimand.params
    assert spec.estimand.assumptions() == ()
    record = spec_record(spec)
    assert "treatment_levels" not in record["estimand"]


def test_the_declaration_is_stated_in_the_report_as_a_model_assumption():
    spec = ProblemSpec.from_dict(_ate(treatment_levels=[0, 1]))
    (text,) = spec.estimand.assumptions()
    assert text.startswith("Declared support: X ∈ {0, 1} (estimand.treatment_levels)")
    assert [a.kind for a in normalise([text])] == [MODEL]
    # what a theorem assumes depends on the certificate, so the specification says nothing of it
    assert text.endswith("A declaration about the model; AutoEIF does not check it.")


@pytest.mark.parametrize("name, core", [("ate_aipw", "hypothesis `hcompl`"),
                                        ("mar_mean_aipw", "a theorem, not a hypothesis")])
def test_the_report_states_the_binary_support_of_the_certificate_it_has(name, core, tmp_path, monkeypatch):
    """The core certificates use the declared support and say how. The end-to-end theorem
    has no hypothesis about it, so its report must not name one."""
    sources = []

    def stub(source, theorem, path, **kwargs):
        sources.append(source)
        return LeanResult(status="UNAVAILABLE", theorem=theorem, reason="stub: Lean not invoked")

    monkeypatch.setattr("autoeif.pipeline.check_artifact", stub)
    monkeypatch.setattr("autoeif.formal.requirement.require_lean", lambda config: None)
    result = run(_load(name), artifact_dir=tmp_path / "core", skip_continuous=True)
    (line,) = [a for a in result.assumptions if "Binary support" in a]
    assert core in line
    joined = run(_load(name), artifact_dir=tmp_path / "joined", skip_continuous=True, prove_target_derivative=True)
    assert joined.route == "expression_target_derivative_full_tangent"
    assert not any("Binary support" in a for a in joined.assumptions)
    assert "hcompl" not in sources[-1] and "coordTrt_binary" not in sources[-1]


def test_the_pipeline_report_carries_the_declared_support(tmp_path):
    result = run(_load("ate_aipw"), skip_formal=True, artifact_dir=tmp_path)
    assert any(a.startswith("Declared support: X ∈ {0, 1}") for a in result.assumptions)
    undeclared = run(_load("ate_aipw", declared=False), skip_formal=True,
                     artifact_dir=tmp_path / "u")
    assert not any("Declared support" in a for a in undeclared.assumptions)


def test_spec_record_writes_the_support_as_exact_json_levels():
    spec = ProblemSpec.from_dict(_ate(treatment_levels=[0, "1", "3/2"]))
    record = spec_record(spec)
    assert record["estimand"]["treatment_levels"] == [0, 1, "3/2"]
    # the record's declared support re-parses to the same support
    again = copy.deepcopy(record)
    again["estimand"]["levels"] = [1, 0]
    assert ProblemSpec.from_dict(again).estimand.params["treatment_levels"] == \
        spec.estimand.params["treatment_levels"]
