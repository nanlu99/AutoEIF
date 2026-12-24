"""Identification adjudication with exact, replayed witnesses.

Every control here is synthetic; none comes from a benchmark corpus. The
expected values are computed in the test from the mathematics of each example
(Manski bounds, point-mass witnesses on one observed fibre), never read back
from the adjudicator.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from fractions import Fraction as F
from pathlib import Path

import pytest
from test_structured_assumptions import BASE_HASHES, _assert_preserved_source_record

from autoeif import (
    RV,
    DSLModelDeclaration,
    DSLReproduction,
    DSLVariable,
    E,
    Estimand,
    cli,
    derive,
    derive_report,
)
from autoeif import adjudication as adj
from autoeif.adjudication import (
    ASSUMED_IN_PROSE,
    EXIT_CODES,
    IDENTIFIED,
    NOT_DECIDED,
    NOT_IDENTIFIED,
    OBSERVED_DATA_TARGET,
    PROSE_IDENTIFICATION,
    REGULAR_CANDIDATE_PROCEEDS,
    WITNESS_REPLAY_FAILED,
    AdjudicatedRefusal,
    adjudicate,
    candidate_route_limitation,
    expression_open_conditions,
    identified_set,
    replay_witness,
    witness_digest,
)
from autoeif.bundle import spec_record
from autoeif.dsl_report import model_record
from autoeif.exact_lp import INFEASIBLE, OPTIMAL, UNBOUNDED, maximize
from autoeif.full_data import parse_full_data
from autoeif.ir import Const
from autoeif.nonregular_target import NonregularTargetError, model_sha256
from autoeif.pipeline import Verdict, _source_spec_sha256, run
from autoeif.spec import ProblemSpec, SpecError
from autoeif.symbols import reset_registry

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# synthetic declarations
# ---------------------------------------------------------------------------
def coord(name):
    return {"op": "coord", "name": name}


def const(value):
    return {"op": "const", "value": str(value)}


def mean(name):
    return {"op": "expectation", "law": "P", "over": [name], "body": coord(name)}


def expectation(body, over):
    return {"op": "expectation", "law": "P", "over": list(over), "body": body}


#: Consistency: Y = A * Y1 + (1 - A) * Y0.
CONSISTENT_Y = {"op": "add", "args": [
    {"op": "mul", "args": [coord("A"), coord("Y1")]},
    {"op": "mul", "args": [{"op": "sub", "args": [const(1), coord("A")]}, coord("Y0")]}]}


def potential_outcomes(restrictions=()):
    """Binary A, Y0, Y1 observed as (A, Y) through consistency only."""
    return {"coordinates": ["A", "Y0", "Y1"],
            "support": {"A": [0, 1], "Y0": [0, 1], "Y1": [0, 1]},
            "restrictions": list(restrictions),
            "observation": {"kind": "coarsening", "support": {"A": [0, 1], "Y": [0, 1]},
                            "map": {"A": coord("A"), "Y": CONSISTENT_Y}}}


def consistency_table():
    return [{"full": {"A": a, "Y0": y0, "Y1": y1},
             "observed": {"A": a, "Y": a * y1 + (1 - a) * y0}}
            for a in (0, 1) for y0 in (0, 1) for y1 in (0, 1)]


#: Missing data: R = 1 reveals Y; R = 0 is recorded as the level -1.
REVEALED_Y = {"op": "add", "args": [{"op": "mul", "args": [coord("R"), coord("Y")]},
                                    {"op": "sub", "args": [coord("R"), const(1)]}]}


def missing_outcome(restrictions=()):
    return {"coordinates": ["R", "Y"], "support": {"R": [0, 1], "Y": [0, 1]},
            "restrictions": list(restrictions),
            "observation": {"kind": "coarsening", "support": {"R": [0, 1], "Yobs": [-1, 0, 1]},
                            "map": {"R": coord("R"), "Yobs": REVEALED_Y}}}


def identity_map():
    return {"coordinates": ["A", "Y"], "support": {"A": [0, 1], "Y": [0, 1]},
            "observation": {"kind": "coarsening", "support": {"A": [0, 1], "Y": [0, 1]},
                            "map": {"A": coord("A"), "Y": coord("Y")}}}


def misclassified(stay):
    """Y observed through a symmetric misclassification kernel P(S = Y) = stay."""
    keep, flip = str(F(stay)), str(1 - F(stay))
    return {"coordinates": ["Y"], "support": {"Y": [0, 1]},
            "observation": {"kind": "kernel", "support": {"S": [0, 1]}, "table": [
                {"full": {"Y": 0}, "observed": [{"cell": {"S": 0}, "prob": keep},
                                                {"cell": {"S": 1}, "prob": flip}]},
                {"full": {"Y": 1}, "observed": [{"cell": {"S": 0}, "prob": flip},
                                                {"cell": {"S": 1}, "prob": keep}]}]}}


def spec_dict(full_data, observation, body):
    return {"estimand": {"kind": "expression",
                         "program": {"version": 1, "definitions": {}, "body": body}},
            "model": {"kind": "nonparametric", "observation": list(observation),
                      "full_data": full_data}}


def load(data):
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    return spec


def p_y1(restrictions=()):
    """P(Y(1) = 1) = E[Y1] for binary Y1."""
    return load(spec_dict(potential_outcomes(restrictions), ("A", "Y"), mean("Y1")))


def mnar(restrictions=()):
    return load(spec_dict(missing_outcome(restrictions), ("R", "Yobs"), mean("Y")))


NO_INDIVIDUAL_EFFECT = {"kind": "linear", "relation": "==", "rhs": 0, "terms": [
    {"cell": {"Y0": 0, "Y1": 1}, "coefficient": 1},
    {"cell": {"Y0": 1, "Y1": 0}, "coefficient": 1}]}
KNOWN_CONDITIONAL = {"kind": "known_conditional", "of": ["Y1"], "given": ["A"],
                     "table": [{"given": {"A": 0}, "cell": {"Y1": 1}, "prob": "1/2"}]}
KNOWN_A = {"kind": "known_marginal", "of": ["A"],
           "table": [{"cell": {"A": 0}, "prob": "1/2"}, {"cell": {"A": 1}, "prob": "1/2"}]}
MAR = {"kind": "missing_at_random", "indicator": "R", "outcome": "Y"}
POSITIVITY = {"kind": "linear", "relation": ">=", "rhs": "1/10",
              "terms": [{"cell": {"R": 1}, "coefficient": 1}]}


@dataclass(frozen=True)
class _ObservedLaw:
    coords: tuple
    support: tuple
    probs: tuple


@pytest.fixture
def clean_registry():
    reset_registry()
    yield
    reset_registry()


# ---------------------------------------------------------------------------
# the exact LP
# ---------------------------------------------------------------------------
def test_exact_lp_returns_exact_rational_vertices_and_statuses():
    res = maximize([F(1), F(1)], le=[([F(1), F(2)], F(4)), ([F(3), F(1)], F(6))])
    assert res.status == OPTIMAL
    assert res.x == (F(8, 5), F(6, 5)) and res.value == F(14, 5)
    assert maximize([F(1), F(0)], eq=[([F(1), F(1)], F(1))],
                    le=[([F(1), F(1)], F(1, 2))]).status == INFEASIBLE
    assert maximize([F(1), F(0)], le=[([F(1), F(-1)], F(1))]).status == UNBOUNDED
    redundant = maximize([F(1), F(0)], eq=[([F(1), F(1)], F(1)), ([F(2), F(2)], F(2))])
    assert redundant.status == OPTIMAL
    assert redundant.x == (F(1), F(0)) and redundant.value == 1


# ---------------------------------------------------------------------------
# positive controls: refusals with replaying two-law witnesses
# ---------------------------------------------------------------------------
def test_potential_outcome_probability_under_consistency_alone_is_not_identified():
    spec = p_y1()
    record = adjudicate(spec)
    assert record.verdict == NOT_IDENTIFIED and record.identification == NOT_IDENTIFIED
    assert record.search_complete is True and record.certified is False
    assert record.mechanism == "OBSERVATIONALLY_EQUIVALENT_LAWS"
    witness = record.witness
    # max E_p1[Y1] - E_p2[Y1] is 1: Y(1) is unobserved when A = 0.
    assert witness["search"]["lp_value"] == "1"
    assert witness["target_values"] == {"p1": "1", "p2": "0"}
    (p1,), (p2,) = witness["laws"]["p1"], witness["laws"]["p2"]
    assert p1["mass"] == p2["mass"] == "1"
    a, y0, y1 = p1["cell"]
    assert (a, y1) == ("0", "1") and p2["cell"] == ["0", y0, "0"]
    assert witness["observed_law"] == [{"cell": ["0", y0], "mass": "1"}]
    assert record.controls["replay"]["ok"] is True
    assert replay_witness(spec, record).ok
    assert record.witness_sha256 == witness_digest(record.request_sha256, record.witness)
    assert record.request_sha256 == _source_spec_sha256(spec_record(spec))
    assert record.target_sha256 == _sha_compact(spec_record(spec)["estimand"])
    assert record.model_sha256 == _sha_compact(spec_record(spec)["model"])


def _sha_compact(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def test_the_same_refusal_from_an_explicit_coarsening_table():
    full = potential_outcomes()
    full["observation"] = {"kind": "coarsening", "support": {"A": [0, 1], "Y": [0, 1]},
                           "table": consistency_table()}
    record = adjudicate(load(spec_dict(full, ("A", "Y"), mean("Y1"))))
    assert record.verdict == NOT_IDENTIFIED
    assert record.witness["target_values"] == {"p1": "1", "p2": "0"}


def test_mnar_mean_is_not_identified():
    spec = mnar()
    record = adjudicate(spec)
    assert record.verdict == NOT_IDENTIFIED
    # The unique optimum: all mass unobserved, Y = 1 against Y = 0.
    assert record.witness["laws"] == {"p1": [{"cell": ["0", "1"], "mass": "1"}],
                                      "p2": [{"cell": ["0", "0"], "mass": "1"}]}
    assert record.witness["observed_law"] == [{"cell": ["0", "-1"], "mass": "1"}]
    assert replay_witness(spec, record).ok


def test_mar_without_positivity_is_refused_with_a_witness_inside_the_mar_model():
    # Point masses with P(R = 1) = 0 satisfy R ⟂ Y exactly: declaring MAR alone
    # does not identify E[Y]. Exact bilinear membership is checked on replay.
    spec = mnar([MAR])
    record = adjudicate(spec)
    assert record.verdict == NOT_IDENTIFIED
    assert record.witness["search"]["relaxation"] is True
    assert record.controls["replay"]["checks"]["laws_in_model"] is True
    assert record.witness["laws"]["p1"] == [{"cell": ["0", "1"], "mass": "1"}]


def test_mar_with_declared_positivity_defeats_every_relaxation_witness_and_proceeds():
    record = adjudicate(mnar([MAR, POSITIVITY]))
    assert record.verdict == REGULAR_CANDIDATE_PROCEEDS
    assert record.identification == NOT_DECIDED and record.search_complete is False
    assert record.witness == {}
    assert record.open_conditions[0]["kind"] == "identification_undecided"
    assert record.open_conditions[0]["discharged"] is False
    assert record.controls["search"]["relaxation"] is True


def test_an_uninformative_kernel_is_refused_and_an_invertible_one_identified():
    refused = adjudicate(load(spec_dict(misclassified("1/2"), ("S",), mean("Y"))))
    assert refused.verdict == NOT_IDENTIFIED
    assert refused.witness["laws"] == {"p1": [{"cell": ["1"], "mass": "1"}],
                                       "p2": [{"cell": ["0"], "mass": "1"}]}
    assert refused.witness["observed_law"] == [{"cell": ["0"], "mass": "1/2"},
                                               {"cell": ["1"], "mass": "1/2"}]
    identified = adjudicate(load(spec_dict(misclassified("3/4"), ("S",), mean("Y"))))
    assert identified.verdict == REGULAR_CANDIDATE_PROCEEDS
    assert identified.identification == IDENTIFIED
    assert identified.controls["search"]["lp_value"] == "0"


def test_linear_fractional_targets_are_decided_through_their_denominator():
    def conditional(level):
        indicator = coord("A") if level == 1 else {"op": "sub", "args": [const(1), coord("A")]}
        return {"op": "div", "args": [
            expectation({"op": "mul", "args": [coord("Y1"), indicator]}, ("A", "Y1")),
            expectation(indicator, ("A",))]}

    treated = adjudicate(load(spec_dict(potential_outcomes(), ("A", "Y"), conditional(1))))
    assert treated.verdict == REGULAR_CANDIDATE_PROCEEDS
    assert treated.identification == IDENTIFIED and treated.search_complete is True
    kinds = [c["kind"] for c in treated.open_conditions]
    assert "positivity" in kinds              # P(A = 1) vanishes on part of M
    assert any(c["kind"] == "nonzero_denominator" and "E_P[A; over A]" in c["statement"]
               for c in treated.open_conditions)
    untreated_spec = load(spec_dict(potential_outcomes(), ("A", "Y"), conditional(0)))
    untreated = adjudicate(untreated_spec)
    assert untreated.verdict == NOT_IDENTIFIED
    assert untreated.witness["target_values"] == {"p1": "1", "p2": "0"}
    assert replay_witness(untreated_spec, untreated).ok


# ---------------------------------------------------------------------------
# negative controls: these proceed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("restriction", [NO_INDIVIDUAL_EFFECT, KNOWN_CONDITIONAL],
                         ids=["no-individual-effect", "known-conditional"])
def test_a_linear_restriction_that_identifies_the_target_proceeds(restriction, tmp_path):
    spec = p_y1([restriction])
    record = adjudicate(spec)
    assert record.verdict == REGULAR_CANDIDATE_PROCEEDS
    assert record.identification == IDENTIFIED and record.search_complete is True
    assert record.witness == {} and record.witness_sha256 == ""
    assert record.controls["search"]["lp_value"] == "0"
    # Adjudication does not construct the observed-data identifying functional of a
    # restricted full-data model; the run says so instead of deriving anything.
    result = run(spec, artifact_dir=tmp_path, skip_formal=True)
    assert result.verdict == Verdict.DERIVATION_FAILED
    assert "are not constructed, so no candidate is derived" in result.error
    assert result.adjudication["verdict"] == REGULAR_CANDIDATE_PROCEEDS
    assert result.candidate_sympy is None


def test_identity_map_is_identified_for_any_target():
    spec = load(spec_dict(identity_map(), ("A", "Y"), mean("Y")))
    record = adjudicate(spec)
    assert record.verdict == REGULAR_CANDIDATE_PROCEEDS and record.identification == IDENTIFIED
    assert spec.model.full_data.is_identity() and spec.model.full_data.is_injective()
    assert candidate_route_limitation(record, spec.model.full_data) == ""
    squared = {"op": "pow", "base": mean("Y"), "power": 2}
    assert adjudicate(load(spec_dict(identity_map(), ("A", "Y"), squared))).identification \
        == IDENTIFIED
    table = identity_map()
    table["observation"] = {"kind": "coarsening", "support": {"A": [0, 1], "Y": [0, 1]},
                            "table": [{"full": {"A": a, "Y": y}, "observed": {"A": a, "Y": y}}
                                      for a in (0, 1) for y in (0, 1)]}
    assert load(spec_dict(table, ("A", "Y"), mean("Y"))).model.full_data.is_identity()


def test_no_witness_found_never_refuses():
    # E[Y1]^2 is not identified here either, but it is not linear: no decision.
    squared = {"op": "pow", "base": mean("Y1"), "power": 2}
    record = adjudicate(load(spec_dict(potential_outcomes(), ("A", "Y"), squared)))
    assert record.verdict == REGULAR_CANDIDATE_PROCEEDS
    assert record.identification == NOT_DECIDED and record.search_complete is False
    assert record.open_conditions[0]["kind"] == "identification_undecided"


def test_a_support_beyond_the_lp_limit_is_not_decided_and_not_refused():
    names = [f"X{i}" for i in range(7)]                      # 128 cells > 64
    full = {"coordinates": names, "support": {n: [0, 1] for n in names},
            "observation": {"kind": "coarsening", "support": {"S": [0, 1]},
                            "map": {"S": coord("X0")}}}
    record = adjudicate(load(spec_dict(full, ("S",), mean("X6"))))
    assert record.verdict == REGULAR_CANDIDATE_PROCEEDS
    assert record.identification == NOT_DECIDED
    assert "resource limit" in record.structural_reason


# ---------------------------------------------------------------------------
# specifications without full_data are unchanged
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("path", sorted(BASE_HASHES))
def test_specs_without_full_data_keep_their_base_bytes_and_proceed(path):
    raw = json.loads((REPO / path).read_text(encoding="utf-8"))
    spec = ProblemSpec.from_dict(raw)
    spec.validate()
    assert spec.model.full_data is None
    record = spec_record(spec)
    assert "full_data" not in record["model"]
    # Preserve the pinned fields/hash and require the tangent data;
    # never transfer an incomplete record as a complete source binding.
    _assert_preserved_source_record(spec, record, BASE_HASHES[path][1])
    adjudication = adjudicate(spec)
    assert adjudication.verdict == REGULAR_CANDIDATE_PROCEEDS
    assert adjudication.witness == {} and adjudication.certified is False
    assert candidate_route_limitation(adjudication, spec.model.full_data) == ""
    assert adjudication.request_sha256 == _source_spec_sha256(record)


@pytest.mark.parametrize("name", ["ate_aipw", "potential_outcome_mean", "mar_mean_aipw"])
def test_identification_kinds_without_full_data_proceed_with_the_prose_open_condition(name):
    spec = load(json.loads((REPO / "examples" / "specs" / f"{name}.json").read_text()))
    record = adjudicate(spec)
    assert record.verdict == REGULAR_CANDIDATE_PROCEEDS
    assert record.identification == ASSUMED_IN_PROSE and record.search_complete is False
    first = record.open_conditions[0]
    assert first["kind"] == "identification" and first["statement"] == PROSE_IDENTIFICATION
    assert first["discharged"] is False and first["assumptions"]


def test_an_observed_data_target_needs_no_identification():
    spec = load(json.loads((REPO / "examples/specs/nonparametric_mean.json").read_text()))
    record = adjudicate(spec)
    assert record.identification == OBSERVED_DATA_TARGET and record.search_complete is True
    assert record.open_conditions == ()


def test_dsl_model_records_without_full_data_are_unchanged():
    model = DSLModelDeclaration((DSLVariable("Y", True),), "Unrestricted joint law")
    expected = {k: v for k, v in asdict(model).items() if k != "full_data"}
    assert model_record(model) == expected
    assert model_sha256(model) == hashlib.sha256(
        json.dumps(expected, sort_keys=True, default=str).encode()).hexdigest()


def test_a_declared_full_data_model_enters_and_round_trips_through_the_record():
    spec = p_y1([KNOWN_CONDITIONAL])
    record = spec_record(spec)
    assert record["model"]["full_data"] == spec.model.full_data.to_dict()
    again = ProblemSpec.from_dict(record)
    again.validate()
    assert spec_record(again) == record
    assert adjudicate(p_y1()).request_sha256 != adjudicate(spec).request_sha256


def test_adjudicated_exit_codes_are_a_separate_band():
    assert EXIT_CODES == {NOT_IDENTIFIED: 40, WITNESS_REPLAY_FAILED: 44}
    assert cli._EXIT_ADJUDICATED == {Verdict.NOT_IDENTIFIED: 40,
                                     Verdict.WITNESS_REPLAY_FAILED: 44}
    taken = set(cli._EXIT.values()) | {2, 3, 12, 13, 14, 23, 31}
    assert not taken & set(EXIT_CODES.values())


# ---------------------------------------------------------------------------
# malformed observation mechanisms: SpecError, exit 2
# ---------------------------------------------------------------------------
def _with(mutate, full=None, observation=("A", "Y"), body=None):
    full = potential_outcomes() if full is None else full
    mutate(full)
    return spec_dict(full, observation, body or mean("Y1"))


def _set_table(rows):
    def mutate(full):
        full["observation"] = {"kind": "coarsening", "support": {"A": [0, 1], "Y": [0, 1]},
                               "table": rows}
    return mutate


def _set_map_y(expression):
    def mutate(full):
        full["observation"]["map"]["Y"] = expression
    return mutate


def _first_kernel_row(row):
    def mutate(full):
        full["observation"]["table"][0]["observed"] = row
    return mutate


MALFORMED = {
    "non-total-table": (_with(_set_table(consistency_table()[:-1])), "is not total"),
    "multi-valued-table": (_with(_set_table(consistency_table() + [
        {"full": {"A": 0, "Y0": 0, "Y1": 0}, "observed": {"A": 0, "Y": 1}}])), "multi-valued"),
    "non-total-map": (_with(_set_map_y({"op": "div", "args": [coord("Y1"), coord("A")]})),
                      "not total"),
    "image-outside-support": (_with(_set_map_y({"op": "add", "args": [coord("A"),
                                                                      coord("Y1")]})),
                              "outside the observed support"),
    "kernel-row-sum": (_with(_first_kernel_row([{"cell": {"S": 0}, "prob": "3/4"},
                                                {"cell": {"S": 1}, "prob": "1/2"}]),
                             full=misclassified("3/4"), observation=("S",), body=mean("Y")),
                       "sums to 5/4, not 1"),
    "kernel-negative": (_with(_first_kernel_row([{"cell": {"S": 0}, "prob": "-1/4"},
                                                 {"cell": {"S": 1}, "prob": "5/4"}]),
                              full=misclassified("3/4"), observation=("S",), body=mean("Y")),
                        "is negative"),
    "map-reads-undeclared-coordinate": (_with(_set_map_y(coord("Z"))),
                                        "undeclared full-data coordinate"),
    "support-names-undeclared-coordinate": (
        _with(lambda full: full["support"].update({"Z": [0, 1]})), "undeclared coordinate"),
    "observed-support-not-the-observation": (
        _with(lambda full: full["observation"]["support"].pop("Y")),
        "must declare exactly the coordinates"),
    "restriction-reads-undeclared-coordinate": (
        _with(lambda full: full["restrictions"].append(
            {"kind": "known_marginal", "of": ["Z"], "table": [{"cell": {"Z": 0}, "prob": 1}]})),
        "undeclared coordinate"),
    "restriction-level-outside-support": (
        _with(lambda full: full["restrictions"].append(
            {"kind": "known_marginal", "of": ["A"], "table": [{"cell": {"A": 2}, "prob": 1}]})),
        "outside the declared support"),
    "empty-model": (
        _with(lambda full: full["restrictions"].extend([
            {"kind": "known_marginal", "of": ["A"], "table": [{"cell": {"A": 0}, "prob": 1}]},
            {"kind": "linear", "relation": "<=", "rhs": "1/2",
             "terms": [{"cell": {"A": 0}, "coefficient": 1}]}])),
        "admit no probability law"),
    "target-reads-undeclared-coordinate": (_with(lambda full: None, body=mean("Z")),
                                           "over the full-data coordinates"),
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_a_malformed_declaration_is_a_spec_error_and_exit_2(case, tmp_path, capsys):
    data, match = MALFORMED[case]
    with pytest.raises(SpecError, match=match):
        load(data)
    code = cli.main(["derive-report", "--spec-json", json.dumps(data), "--no-formal",
                     "--out-dir", str(tmp_path / "out")])
    assert code == 2
    err = capsys.readouterr().err
    assert "error:" in err and "Traceback" not in err


def test_a_named_estimand_cannot_read_a_full_data_model():
    data = spec_dict(potential_outcomes(), ("A", "Y"), mean("Y1"))
    data["estimand"] = {"kind": "mean", "of": "Y"}
    with pytest.raises(SpecError, match="requires an 'expression' estimand"):
        load(data)


# ---------------------------------------------------------------------------
# mutation controls: the replay must reject every tampered witness
# ---------------------------------------------------------------------------
def _replay(spec, record, mutate, *, rebind=True):
    rec = record.to_dict()
    mutate(rec)
    if rebind:
        rec["witness_sha256"] = witness_digest(rec["request_sha256"], rec["witness"])
    return replay_witness(spec, rec)


def _law(rec, name, rows):
    rec["witness"]["laws"][name] = rows


def test_every_witness_mutation_is_rejected_by_replay():
    spec = p_y1()
    record = adjudicate(spec)
    assert replay_witness(spec, record).ok
    y0 = record.witness["laws"]["p1"][0]["cell"][1]

    def check(mutate, failed, **kwargs):
        result = _replay(spec, record, mutate, **kwargs)
        assert not result.ok, failed
        assert result.checks[failed] is False, (failed, result.checks)

    # mass moved across fibres: K p1 != K p2
    check(lambda rec: _law(rec, "p1", [{"cell": ["1", "1", "1"], "mass": "1"}]),
          "same_observed_law")
    # equalised target values
    check(lambda rec: _law(rec, "p1", copy.deepcopy(rec["witness"]["laws"]["p2"])),
          "target_values_differ")
    # negative mass (the observed law is unchanged)
    check(lambda rec: _law(rec, "p1", [{"cell": ["0", y0, "1"], "mass": "2"},
                                       {"cell": ["0", y0, "0"], "mass": "-1"}]),
          "masses_nonnegative")
    # total mass different from 1
    check(lambda rec: _law(rec, "p1", [{"cell": ["0", y0, "1"], "mass": "1/2"}]),
          "masses_sum_to_one")
    # a perturbed cell outside the declared support
    check(lambda rec: _law(rec, "p1", [{"cell": ["0", y0, "2"], "mass": "1"}]), "cells_valid")
    # a recorded target value that the evaluator does not reproduce
    check(lambda rec: rec["witness"]["target_values"].update(p1="2"),
          "target_values_recomputed")
    # a recorded observed law that K p1 does not reproduce
    check(lambda rec: rec["witness"].update(observed_law=[{"cell": ["1", "1"], "mass": "1"}]),
          "observed_law_matches_record")
    # any edit without re-binding the witness digest
    check(lambda rec: rec["witness"]["search"].update(lp_value="2"), "witness_binding",
          rebind=False)
    # the witness re-bound under another request's hash
    other = adjudicate(p_y1([KNOWN_A]))
    check(lambda rec: rec.update(request_sha256=other.request_sha256), "request_binding")
    # an untouched witness replayed against another request
    assert replay_witness(p_y1([KNOWN_A]), record).checks["request_binding"] is False


def test_a_law_outside_the_declared_model_is_rejected():
    spec = p_y1([KNOWN_A])                     # P(A = 0) = P(A = 1) = 1/2
    record = adjudicate(spec)
    assert record.verdict == NOT_IDENTIFIED and replay_witness(spec, record).ok

    def unrestricted_pair(rec):
        # A genuine witness for the UNRESTRICTED model, but P(A = 0) = 1 here.
        rec["witness"]["laws"] = {"p1": [{"cell": ["0", "0", "1"], "mass": "1"}],
                                  "p2": [{"cell": ["0", "0", "0"], "mass": "1"}]}
        rec["witness"]["observed_law"] = [{"cell": ["0", "0"], "mass": "1"}]
        rec["witness"]["target_values"] = {"p1": "1", "p2": "0"}

    result = _replay(spec, record, unrestricted_pair)
    assert not result.ok
    assert result.checks["laws_in_model"] is False
    assert result.checks["same_observed_law"] and result.checks["target_values_differ"]


def test_replay_evaluates_the_target_never_the_lp_coefficients(monkeypatch):
    spec = p_y1()
    record = adjudicate(spec)
    monkeypatch.setattr(adj._ProgramTarget, "coefficients",
                        lambda self: pytest.fail("replay read the LP coefficients"))
    assert replay_witness(spec, record).ok


# ---------------------------------------------------------------------------
# fail-closed: a witness that does not replay
# ---------------------------------------------------------------------------
def test_a_witness_that_does_not_replay_fails_closed(monkeypatch, tmp_path, capsys):
    spec = p_y1()
    cells = len(spec.model.full_data.cells)
    law = tuple(F(int(i == 0)) for i in range(cells))
    monkeypatch.setattr(adj, "_decide", lambda problem: adj._Decision(
        NOT_IDENTIFIED, True, "fabricated control: equal target values", (law, law)))
    record = adjudicate(spec)
    assert record.verdict == WITNESS_REPLAY_FAILED
    assert record.controls["replay"]["ok"] is False
    assert record.controls["replay"]["checks"]["target_values_differ"] is False
    result = run(spec, artifact_dir=tmp_path / "run", skip_formal=True)
    assert result.verdict == Verdict.WITNESS_REPLAY_FAILED
    assert result.candidate_sympy is None and "fail-closed" in result.error
    data = spec_dict(potential_outcomes(), ("A", "Y"), mean("Y1"))
    code = cli.main(["derive-report", "--spec-json", json.dumps(data), "--no-formal",
                     "--format", "json", "--out-dir", str(tmp_path / "out")])
    assert code == 44
    assert "Traceback" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# hooks
# ---------------------------------------------------------------------------
def test_a_refusal_is_decided_before_any_candidate(monkeypatch, tmp_path):
    from autoeif import pipeline

    monkeypatch.setattr(pipeline, "_run_checked",
                        lambda *args, **kwargs: pytest.fail("a candidate route ran"))
    result = pipeline.run(p_y1(), artifact_dir=tmp_path, skip_formal=True,
                          candidate_override=Const(F(0)))
    assert result.verdict == Verdict.NOT_IDENTIFIED
    assert result.adjudication["verdict"] == NOT_IDENTIFIED
    assert result.to_dict()["adjudication"]["witness_sha256"] == \
        result.adjudication["witness_sha256"]


def test_cli_exits_40_with_the_replayed_record(tmp_path, capsys):
    out = tmp_path / "out"
    data = spec_dict(potential_outcomes(), ("A", "Y"), mean("Y1"))
    code = cli.main(["derive-report", "--spec-json", json.dumps(data), "--no-formal",
                     "--format", "json", "--out-dir", str(out)])
    captured = capsys.readouterr()
    assert code == 40
    payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert json.loads(captured.out) == payload
    assert payload["verdict"] == "NOT_IDENTIFIED"
    assert payload["adjudication"]["verdict"] == "NOT_IDENTIFIED"
    assert payload["adjudication"]["controls"]["replay"]["ok"] is True
    assert payload["candidate"]["sympy"] is None
    assert payload["numerical_verification"] is None
    assert payload["formal_verification"] is None
    assert "NOT_IDENTIFIED" in captured.err and "Traceback" not in captured.err
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert "Identification adjudication" in markdown and "PASSED" in markdown


def test_public_request_reports_not_identified_and_replays(tmp_path, capsys):
    from autoeif import system_request as public

    request = {"version": 1, "family": "scalar",
               "problem": spec_dict(potential_outcomes(), ("A", "Y"), mean("Y1"))}
    report = public.solve_request(request, tmp_path / "solve", skip_formal=True)
    assert report["status"] == "NOT_IDENTIFIED"
    assert report["evidence"]["adjudication"]["verdict"] == NOT_IDENTIFIED
    assert "target values" in report["reason"]
    again = public.replay_request(report, tmp_path / "replay", skip_formal=True)
    assert again["evidence"] == report["evidence"]
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    assert cli.main(["solve", "--request", str(path), "--no-formal",
                     "--out-dir", str(tmp_path / "cli")]) == 40
    capsys.readouterr()


def _dsl_model():
    full = parse_full_data(potential_outcomes(), ("A", "Y"))
    return DSLModelDeclaration((DSLVariable("A", False), DSLVariable("Y", False)),
                               "Potential outcomes observed through consistency only",
                               full_data=full)


def test_dsl_derive_raises_an_adjudicated_refusal(clean_registry):
    model = _dsl_model()
    RV("A", continuous=False)
    RV("Y0", continuous=False)
    target = Estimand(E(RV("Y1", continuous=False)))
    with pytest.raises(AdjudicatedRefusal) as info:
        derive(target, model=model)
    assert isinstance(info.value, NonregularTargetError)
    record = info.value.record
    assert record.verdict == NOT_IDENTIFIED
    assert record.witness["target_values"] == {"p1": "1", "p2": "0"}
    assert replay_witness(target, record, model=model).ok


def test_dsl_report_records_the_refusal_before_lowering(clean_registry):
    def build():
        RV("A", continuous=False)
        RV("Y0", continuous=False)
        return Estimand(E(RV("Y1", continuous=False)))

    report = derive_report(build, model=_dsl_model(),
                           reproduction=DSLReproduction(("python", "input.py"), "."))
    payload = report.to_dict()
    assert payload["outcome"] == "ADJUDICATED_REFUSAL"
    assert payload["adjudication"]["verdict"] == NOT_IDENTIFIED
    assert payload["lowered_target"] is None and payload["candidate"] is None
    assert payload["error"] is None
    assert "Identification adjudication" in report.to_markdown()


def test_a_dsl_full_data_model_must_match_its_observation():
    full = parse_full_data(potential_outcomes(), ("A", "Y"))
    with pytest.raises(ValueError, match="observation coordinates"):
        DSLModelDeclaration((DSLVariable("A", False), DSLVariable("Z", False)), "m",
                            full_data=full)
    with pytest.raises(ValueError, match="continuous=False"):
        DSLModelDeclaration((DSLVariable("A", False), DSLVariable("Y", True)), "m",
                            full_data=full)


# ---------------------------------------------------------------------------
# sharp identified set
# ---------------------------------------------------------------------------
def test_sharp_identified_set_matches_manski_bounds():
    q = {(0, 0): F(1, 5), (0, 1): F(1, 10), (1, 0): F(3, 10), (1, 1): F(2, 5)}
    observed = _ObservedLaw(("A", "Y"), tuple(q), tuple(q.values()))
    bounds = identified_set(p_y1(), observed)
    # Manski (1990), computed here without any LP: Y(1) = Y when A = 1 and is
    # unrestricted in {0, 1} when A = 0.
    p_untreated = q[(0, 0)] + q[(0, 1)]
    lower, upper = q[(1, 1)], q[(1, 1)] + p_untreated
    assert (bounds.lower, bounds.upper) == (lower, upper) == (F(2, 5), F(7, 10))
    assert bounds.upper - bounds.lower == p_untreated
    assert bounds.sharp is True
    full = p_y1().model.full_data
    for law in (bounds.lower_law, bounds.upper_law):
        assert not full.membership_failures(law)
        assert full.observe(law) == {(F(a), F(y)): m for (a, y), m in q.items()}
    point = identified_set(p_y1([KNOWN_CONDITIONAL]), observed)
    assert point.lower == point.upper == q[(1, 1)] + F(1, 2) * p_untreated


# ---------------------------------------------------------------------------
# open conditions
# ---------------------------------------------------------------------------
def test_denominator_conditions_are_classified_from_the_expression_alone():
    import sympy as sp

    x, z, w = sp.symbols("x z w", real=True)
    f_X = sp.Function("f_X")
    expr = (w / sp.Integral(z * f_X(z), (z, -sp.oo, sp.oo)) + 1 / f_X(x)
            + sp.sqrt(x) + 1 / sp.sqrt(x))
    conditions = expression_open_conditions(expr, origin="unit")
    kinds = {c["statement"]: c["kind"] for c in conditions}
    assert kinds["f_X(x) > 0"] == "positivity"
    assert kinds["x > 0"] == "positivity"
    assert kinds["x >= 0 (fractional power)"] == "domain"
    # A denominator that merely CONTAINS a density (E[Z]) need only be nonzero.
    assert [k for s, k in kinds.items() if s.startswith("Integral(")] == ["nonzero_denominator"]
    assert all(c["discharged"] is False and c["origin"] == "unit" for c in conditions)


def test_a_run_without_full_data_records_its_denominators_without_changing_anything_else(tmp_path):
    spec = load(json.loads((REPO / "examples/specs/ratio_of_means.json").read_text()))
    result = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert result.candidate_sympy is not None
    assert result.adjudication["verdict"] == REGULAR_CANDIDATE_PROCEEDS
    assert result.adjudication["identification"] == OBSERVED_DATA_TARGET
    assert any(c["kind"] in ("nonzero_denominator", "positivity")
               for c in result.open_conditions)
    payload = result.to_dict()
    assert payload["open_conditions"] == result.open_conditions
    assert not any(str(a).startswith("{") for a in payload["assumptions"])
