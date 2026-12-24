"""Production no-refold path: authorized ATE and primitive compositions."""
from fractions import Fraction as F
from itertools import product

import pytest

import autoeif
from autoeif import pipeline
from autoeif.ir import Const, Mul, candidate_hash, raw_from_json
from autoeif.numeric import DiscreteLaw, eval_ir, law_scalars, psi_evaluator
from autoeif.spec import ProblemSpec


def coord(name):
    return {"op": "coord", "name": name}


def expectation(body, over, law="P"):
    return {"op": "expectation", "body": body, "over": over, "law": law}


def specification(body, *, laws=None):
    program = {"version": 1, "definitions": {}, "body": body}
    if laws is not None:
        program["laws"] = laws
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name} for name in ("X", "A", "Y")]]}})


def ate():
    # The walkthrough functional E_X[m_P(1,X)-m_P(0,X)], written in the
    # existing primitive grammar. No ATE-specific production adapter/names.
    conditional = {"op": "conditional_expectation", "law": "P",
                   "body": coord("Y"), "given": ["A", "X"]}
    arms = {f"Q{arm}": {"kind": "fixed_finite", "coordinates": ["A"],
                       "support": [[arm]], "weights": [1]} for arm in (0, 1)}
    contrast = {"op": "sub", "args": [expectation(conditional, ["A"], "Q1"),
                                         expectation(conditional, ["A"], "Q0")]}
    return specification(expectation(contrast, ["X"]), laws=arms)


def conditional_square():
    conditional = {"op": "conditional_expectation", "law": "P",
                   "body": coord("Y"), "given": ["X"]}
    return specification(expectation({"op": "pow", "base": conditional, "power": 2}, ["X"]))


def finite_laws():
    support = tuple(tuple(map(F, row)) for row in product((0, 1), (0, 1), (0, 3)))
    return [DiscreteLaw(("X", "A", "Y"), support, tuple(F(w, 20) for w in weights))
            for weights in ((1, 2, 3, 4, 5, 2, 1, 2), (2, 1, 2, 5, 4, 3, 2, 1))]


def forbid_cosmetic_calls(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("no-refold production route called cosmetic naming/refolding")
    for name in ("_refold", "_recognise_expectations", "_recognise_expectations_peeling",
                 "_name_expectation_atoms"):
        monkeypatch.setattr(autoeif, name, forbidden)
    monkeypatch.setattr(pipeline, "Nuisance", forbidden)


@pytest.mark.parametrize("build", [ate, conditional_square], ids=["walkthrough-ate", "conditional-square"])
def test_raw_production_without_cosmetic_names_matches_compact_and_independent_target(
        build, monkeypatch, tmp_path):
    spec, laws = build(), finite_laws()
    compact = pipeline.run(spec, laws=laws, artifact_dir=tmp_path / "compact",
                           skip_formal=True, skip_continuous=True)
    assert compact.numerical is not None and compact.numerical.status == "PASS", compact.to_dict()
    if build is ate:
        # The default route preserves unsupported compact density/scope
        # structure through its explicit raw fallback, so the positive
        # semantic control holds rather than a numerical error.
        assert compact.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
        assert compact.raw_candidate_replay and compact.representation_fallback
    forbid_cosmetic_calls(monkeypatch)
    raw = pipeline.run(spec, refold=False, laws=laws, artifact_dir=tmp_path / "raw",
                       skip_formal=False, skip_continuous=True)
    assert raw.numerical is not None, raw.to_dict()
    assert raw.numerical.status == "PASS", raw.to_dict()
    assert raw.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert raw.formal is None and "raw" in raw.route_unsupported_reason.lower()
    checked = raw.to_dict()["candidate"]
    assert checked["representation"] == "raw"
    replay = raw_from_json(checked["raw_replay"])
    assert candidate_hash(replay) == raw.candidate_sha
    for law in laws:
        for row in law.support:
            observation = dict(zip(law.coords, row))
            assert eval_ir(replay, observation, law) == eval_ir(compact.candidate_node, observation, law)
    assert raw.contract_binding["candidate_is_derived"]
    assert raw.derivative_sha == raw.candidate_sha
    if build is ate:
        assert psi_evaluator(spec)(laws[0]) == F(3, 7)


def test_raw_production_sign_mutant_is_numerical_failure_not_unsupported(tmp_path):
    spec, laws = conditional_square(), finite_laws()
    good = pipeline.run(spec, refold=False, laws=laws, artifact_dir=tmp_path / "good",
                        skip_formal=True, skip_continuous=True)
    assert good.numerical is not None and good.numerical.status == "PASS", good.to_dict()
    mutant = Mul((Const(F(-1)), good.candidate_node))
    bad = pipeline.run(spec, refold=False, laws=laws, candidate_override=mutant,
                       artifact_dir=tmp_path / "bad", skip_formal=True, skip_continuous=True)
    assert bad.numerical is not None and bad.numerical.status == "FAIL", bad.to_dict()
    assert bad.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
    assert not bad.contract_binding["candidate_is_derived"]


def test_raw_route_declines_named_mean_adapter_honestly(tmp_path):
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                 "model": {"kind": "nonparametric", "observation": ["Y"]}})
    result = pipeline.run(spec, refold=False, artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical is None and result.formal is None
    assert "expression" in result.error.lower() and "raw" in result.error.lower()


@pytest.mark.parametrize("mean_power", [1, 2], ids=["irrational-root", "rational-root"])
def test_raw_root_composition_reuses_implicit_path_without_cosmetic_passes(
        mean_power, monkeypatch, tmp_path):
    from autoeif import implicit, target_implicit

    mean = expectation(coord("Y"), ["Y"])
    root = {"op": "root", "parameter": "theta", "law": "P", "bracket": [0, 4],
            "equation": {"op": "sub", "args": [
                {"op": "pow", "base": {"op": "parameter", "name": "theta"}, "power": 2},
                {"op": "pow", "base": mean, "power": mean_power}]}}
    spec = specification({"op": "add", "args": [
        {"op": "pow", "base": root, "power": 3},
        {"op": "pow", "base": mean, "power": 2}]})
    laws = finite_laws()
    laws.append(DiscreteLaw(laws[0].coords, laws[0].support,
                            tuple(F(w, 20) for w in (1, 2, 3, 4, 4, 1, 1, 4))))
    compact = pipeline.run(spec, laws=laws, skip_formal=True, skip_continuous=True,
                           artifact_dir=tmp_path / "compact-root")
    assert compact.numerical is not None and compact.numerical.status == "PASS", compact.to_dict()
    forbid_cosmetic_calls(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("implicit raw path called refolding/compaction")
    monkeypatch.setattr(implicit, "refold", forbidden)
    monkeypatch.setattr(target_implicit, "_compact", forbidden)
    raw = pipeline.run(spec, refold=False, laws=laws, skip_formal=False,
                       skip_continuous=True, artifact_dir=tmp_path / "raw-root")
    assert raw.numerical is not None and raw.numerical.status == "PASS", raw.to_dict()
    assert raw.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert raw.formal is None and "raw" in raw.route_unsupported_reason
    assert raw.dependency_contract["root_stages"]
    replay = raw_from_json(raw.to_dict()["candidate"]["raw_replay"])
    for law in laws:
        params = law_scalars(spec, law, psi_evaluator(spec)(law))
        for row in law.support:
            obs = dict(zip(law.coords, row))
            left = eval_ir(replay, obs, law, params)
            right = eval_ir(compact.candidate_node, obs, law, params)
            assert abs(left - right) < F(1, 10**12)
