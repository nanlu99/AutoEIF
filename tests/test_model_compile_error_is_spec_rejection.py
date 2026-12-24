"""A model-written factorisation the compiler refuses is a rejected spec, not a crash.

A typed spec a model wrote (``autoeif translate``, ``derive-report --ask``)
can declare a ``factorized`` model whose
factors the model compiler refuses.  A refused factorisation is a ``SpecError`` at
``ProblemSpec.validate`` for every estimand kind (three shapes below), not a raw
``ModelCompileError`` from the numerical layer.

It is an invalid specification, so it takes the repo's existing spec-rejection
path: ``SpecError`` at ``validate`` (and so at ``run``, which validates first),
the CLI's ``error: ...`` with exit 2, and the refusal record ``M1`` /
``SPEC_INVALID``. Nothing is derived, certified or written. Only
``ModelCompileError`` is caught, and only around the tangent compilation.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from autoeif import cli
from autoeif import refusal as refusals
from autoeif.model_compiler import ModelCompileError
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]


def _f(of, given=None, status="unrestricted", **kw):
    rec = {"of": of, "status": status, **kw}
    if given is not None:
        rec["given"] = given
    return rec


def _spec(factors, estimand=None, observation=("X", "A", "Y"), **model):
    return {
        "estimand": estimand or {"kind": "mean", "of": "Y"},
        "model": {"kind": "factorized", "observation": list(observation),
                  "factors": factors, **model},
    }


POTENTIAL_OUTCOME = {"kind": "potential_outcome_mean", "outcome": "Y",
                     "treatment": "A", "covariate": "L", "level": 1}

#: One reproducer per distinct shape of ModelCompileError a model writes.
SHAPES = {
    # The same factor repeated, none for A or L.
    "coverage_repeated_factor": _spec(
        [_f("Y", ["L", "A"], "known"), _f("Y", ["L", "A"]), _f("Y", ["L", "A"])],
        POTENTIAL_OUTCOME, observation=("L", "A", "Y")),
    "coverage_missing_coordinate": _spec(
        [_f("X", []), _f("Y", ["X"])]),
    # Omitted `given` reads as a strict subset (the second variant also carries
    # structured_assumptions).
    "subset_conditioning_undeclared": _spec(
        [_f("X"), _f("A", None, "known"), _f("Y")],
        assumptions=["E_P[Y^2] < infinity"]),
    "subset_conditioning_with_structured_assumptions": _spec(
        [_f("X"), _f("A", ["X"], "known"), _f("Y")],
        assumptions=["The n observations are i.i.d. draws from P."],
        structured_assumptions=[{"kind": "iid"},
                                {"kind": "known_component", "of": "A", "given": ["X"]}]),
    # Further shapes the same compiler refuses the same way.
    "factor_conditions_on_later_coordinate": _spec(
        [_f("X", ["A"]), _f("A", ["X"], "known"), _f("Y", ["X", "A"])]),
    "parametric_factor_without_generators": _spec(
        [_f("X", []), _f("A", ["X"], "parametric"), _f("Y", ["X", "A"])]),
    "generators_on_a_non_parametric_factor": _spec(
        [_f("X", []), _f("A", ["X"], "known",
                          generators=[{"name": "g", "monomial": {"X": 1}}]),
         _f("Y", ["X", "A"])]),
}


def _parse(d):
    return ProblemSpec.from_dict(copy.deepcopy(d))


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_reproducer_parses_but_the_compiler_refuses_it(shape):
    # The premise: the field-level parser admits it, the compiler does not.
    spec = _parse(SHAPES[shape])
    with pytest.raises(ModelCompileError):
        spec.model.tangent


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_validate_and_run_reject_it_as_a_spec_error(shape, tmp_path):
    spec = _parse(SHAPES[shape])
    with pytest.raises(SpecError, match=r"^model\.factors: ") as v:
        spec.validate()
    assert not isinstance(v.value, ModelCompileError)
    with pytest.raises(SpecError) as r:
        run(spec, skip_formal=True, artifact_dir=tmp_path / "artifacts")
    assert not isinstance(r.value, ModelCompileError)
    # Rejected before derivation: nothing was written.
    assert not (tmp_path / "artifacts").exists() or not any((tmp_path / "artifacts").iterdir())
    # The existing spec-rejection record, with the compiler's reason as detail.
    record = refusals.from_spec_error(r.value)
    assert (record["module"], record["reason_code"]) == ("M1", "SPEC_INVALID")
    assert "model.factors" in record["detail"]


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_cli_prints_an_ordinary_error_and_exits_2(shape, tmp_path, capsys):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(SHAPES[shape]), encoding="utf-8")
    out = tmp_path / "out"
    code = cli.main(["derive-report", "--spec", str(spec_file), "--no-formal",
                     "--out-dir", str(out)])
    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("error: model.factors: ")
    assert "Traceback" not in err
    assert not out.exists() or not any(out.iterdir())


def test_a_translation_with_such_a_spec_is_rejected_at_the_boundary():
    from autoeif.nl import Translation, TranslationError, spec_from_translation

    t = Translation(status="ok", spec_dict=copy.deepcopy(
        SHAPES["subset_conditioning_undeclared"]), questions=(), notes=(),
        translator="test", family=None, why="")
    with pytest.raises(TranslationError, match="not valid"):
        spec_from_translation(t)


def test_a_correct_model_written_spec_runs_as_before(tmp_path):
    # The same three shapes, written correctly: a full chain, and a DAG with the
    # independence declared. Both still validate and run.
    chain = _spec([_f("X", []), _f("A", ["X"], "known"), _f("Y", ["X", "A"])])
    dag = _spec([_f("X", []), _f("A", [], "known"), _f("Y", ["X", "A"])],
                conditional_independence="declared")
    for data in (chain, dag):
        spec = _parse(data)
        spec.validate()
        res = run(spec, skip_formal=True, artifact_dir=tmp_path / "a")
        assert res.verdict == "NUMERICALLY_VERIFIED_ONLY"
    example = ProblemSpec.from_dict(json.loads(
        (REPO / "examples/specs/factorized_known_propensity.json").read_text()))
    example.validate()


def test_expression_estimand_keeps_its_own_message():
    program = {"version": 1, "definitions": {},
               "body": {"op": "expectation", "law": "P", "over": ["A", "X"],
                        "body": {"op": "mul", "args": [
                            {"op": "coord", "name": "A"}, {"op": "coord", "name": "X"}]}}}
    spec = _parse(_spec([_f("X"), _f("A", None, "known")], {"kind": "expression",
                                                              "program": program},
                        observation=("X", "A")))
    with pytest.raises(SpecError, match=r"^expression model: "):
        spec.validate()
