"""Canonical identity and artifact binding on independent public examples.

No fixture is drawn from a benchmark corpus; formal receipts below are
explicit synthetic controls for bundle bookkeeping, never kernel evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from fractions import Fraction

import pytest

from autoeif.bundle import spec_record, write_bundle
from autoeif.execution import TRACK_MODE, candidate_task, execute
from autoeif.formal.runner import LeanResult
from autoeif.formal.scope import ProofScope
from autoeif.ir import (
    Add,
    Const,
    Expectation,
    Mul,
    Nuisance,
    Obs,
    Pow,
    RawBound,
    RawIntegral,
    ScalarParam,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    raw_from_json,
    raw_to_json,
)
from autoeif.pipeline import run
from autoeif.runtime_providers import ProviderReply
from autoeif.spec import ProblemSpec


def _examples():
    return (
        {"estimand": {"kind": "mean", "of": "temperature"},
         "model": {"kind": "nonparametric", "observation": ["temperature", "dose"]}},
        {"estimand": {"kind": "covariance", "of": "pressure", "other": "volume"},
         "model": {"kind": "nonparametric", "observation": ["pressure", "volume", "site"]}},
    )


def _nodes():
    return (
        Add((Obs("temperature"), Mul((Const(-1), Expectation(Obs("temperature")))))),
        RawIntegral("redraw", "dose", "counting",
                    Add((RawBound("redraw", "dose"), Obs("stratum"))),
                    finite_domain=(Fraction(-2), Fraction(1), Fraction(5))),
    )


@pytest.mark.parametrize("node", _nodes())
@pytest.mark.parametrize("version", [1, 2])
def test_replay_bytes_and_hashes_match_across_fresh_processes(node, version):
    payload = raw_to_json(node, version=version)
    script = """
import json, sys
from autoeif.ir import candidate_hash, raw_from_json, raw_to_json
node = raw_from_json(sys.stdin.read())
print(json.dumps([raw_to_json(node, version=int(sys.argv[1])), candidate_hash(node)]))
"""
    results = []
    for seed in ("19", "941"):
        proc = subprocess.run([sys.executable, "-c", script, str(version)], input=payload,
                              text=True, capture_output=True, timeout=900,
                              env={**os.environ, "PYTHONHASHSEED": seed})
        assert proc.returncode == 0, proc.stderr
        results.append(json.loads(proc.stdout))
    assert results[0] == results[1] == [payload, candidate_hash(node)]


@pytest.mark.parametrize("node", _nodes())
@pytest.mark.parametrize("version", [1, 2])
def test_tampered_replay_content_bytes_and_hash_are_rejected(node, version):
    payload = json.loads(raw_to_json(node, version=version))
    bad_hash = dict(payload, sha256="0" * 64)
    with pytest.raises(ValueError, match="hash"):
        raw_from_json(json.dumps(bad_hash))
    changed = copy.deepcopy(payload)
    # A valid, different mathematical tree must not inherit the binding.
    changed["node"] = {"op": "const", "value": "37"}
    with pytest.raises(ValueError, match="hash"):
        raw_from_json(json.dumps(changed))
    with pytest.raises(ValueError, match="duplicate"):
        raw_from_json(raw_to_json(node, version=version).replace('"sha256":', '"sha256":"bad","sha256":', 1))
    assert raw_to_json(raw_from_json(json.dumps(payload)), version=version) == raw_to_json(node, version=version)


def test_bundle_source_equivalence_preserves_defaults_comments_and_tuple_parameters(tmp_path):
    source = {"estimand": {"kind": "iterated_mean", "of": "temperature", "given": ["dose", "site"]},
              "model": {"observation": ["temperature", "dose", "site"]},
              "_comment": "An equivalent public declaration, not executable code"}
    result = run(ProblemSpec.from_dict(source), skip_formal=True)
    explicit = copy.deepcopy(source)
    explicit["model"].update(kind="nonparametric", assumptions=[])
    write_bundle(result, tmp_path / "same", spec_dict=explicit, pdf=False)
    assert json.loads((tmp_path / "same" / "spec.json").read_text()) == explicit


@pytest.mark.parametrize("name", ["", "f (obs x)", "a b", "x) (param y", "a\n", "a\u2003b", "a\u200bb", "a\x00b", 1])
@pytest.mark.parametrize("constructor", [Obs, Nuisance, ScalarParam])
def test_names_cannot_inject_canonical_structure(constructor, name):
    with pytest.raises(UnsupportedConstruct, match="IR name"):
        constructor(name)


@pytest.mark.parametrize("name", ["λ", "température"])
def test_safe_unicode_names_serialize_as_their_utf8_bytes(name):
    import sympy as sp

    for constructor, tag in ((Obs, "obs"), (ScalarParam, "param"), (Nuisance, "nuisance")):
        node = constructor(name)
        expected = f"({tag} {name})"
        assert node.serialize() == expected
        assert candidate_hash(node) == hashlib.sha256(expected.encode("utf-8")).hexdigest()
    assert from_sympy(sp.Symbol(name + "_star")) == Obs(name)


@pytest.mark.parametrize("name", ["λ", "température", "safe.atom"])
@pytest.mark.parametrize("constructor", [Obs, ScalarParam])
@pytest.mark.parametrize("version", [1, 2])
def test_raw_encoder_refuses_full_ir_names_outside_its_decoder_vocabulary(name, constructor, version):
    with pytest.raises(ValueError, match="raw replay identifiers require the ASCII vocabulary"):
        raw_to_json(constructor(name), version=version)


@pytest.mark.parametrize("name", ["λ", "température"])
def test_raw_lexical_names_stay_inside_the_existing_replay_vocabulary(name):
    with pytest.raises(UnsupportedConstruct, match="raw names require ASCII"):
        RawBound(name, "coordinate")
    with pytest.raises(UnsupportedConstruct, match="raw names require ASCII"):
        RawIntegral("binder", name, "counting", Const(1))


@pytest.mark.parametrize("binder,coordinate", [("a b", "c"), ("a", "b c")])
def test_raw_binder_and_coordinate_cannot_share_delimiters(binder, coordinate):
    with pytest.raises(UnsupportedConstruct, match="IR name"):
        RawBound(binder, coordinate)
    with pytest.raises(UnsupportedConstruct, match="IR name"):
        RawIntegral(binder, coordinate, "counting", Const(1))


@pytest.mark.parametrize("exponent", ["2", True, Fraction(1, 2), 2.0])
def test_power_type_cannot_alias_an_integer_encoding(exponent):
    with pytest.raises(UnsupportedConstruct, match="integer exponent"):
        Pow(Obs("temperature"), exponent)


def test_valid_names_preserve_encoding_and_meaningful_mutations_change_hashes():
    pointwise = Nuisance("regression", (Obs("dose"), Obs("stratum")))
    assert pointwise.serialize() == "(nuisance regression (obs dose) (obs stratum))"
    assert candidate_hash(pointwise) != candidate_hash(Nuisance("regression", (Obs("stratum"), Obs("dose"))))
    assert candidate_hash(pointwise) != candidate_hash(Nuisance("other", pointwise.args))
    base = Add((Obs("temperature"), ScalarParam("offset")))
    assert candidate_hash(base) == candidate_hash(Add(tuple(reversed(base.args))))
    assert candidate_hash(base) != candidate_hash(Add((Obs("temperature"), ScalarParam("shift"))))
    import sympy as sp

    with pytest.raises(UnsupportedConstruct, match="IR name"):
        from_sympy(sp.Symbol("malformed name_star"))


@pytest.mark.parametrize("source", _examples())
def test_score_span_source_records_retain_tangent_and_reject_mutations(source):
    source = copy.deepcopy(source)
    coords = source["model"]["observation"]
    source["model"].update(kind="score_span", generator={"of": coords[:2]})
    spec = ProblemSpec.from_dict(source)
    record = spec_record(spec)
    restored = ProblemSpec.from_dict(record)
    restored.validate()
    assert restored == spec
    assert record["model"]["generator"] == {"of": coords[:2]}
    changed = copy.deepcopy(source)
    changed["model"]["generator"] = {"of": coords[-1]}
    assert spec_record(ProblemSpec.from_dict(changed)) != record
    baseline = run(spec, skip_formal=True)
    task = candidate_task(baseline)
    assert task["source_spec"]["model"]["generator"] == record["model"]["generator"]
    modified_task = candidate_task(run(ProblemSpec.from_dict(changed), skip_formal=True))
    assert task["source_spec_sha256"] != modified_task["source_spec_sha256"]
    assert task["task_sha256"] != modified_task["task_sha256"]


@pytest.mark.parametrize("source", _examples())
def test_source_record_guard_retains_every_pinned_field_and_requires_the_generator(source):
    from test_structured_assumptions import _assert_preserved_source_record, _dump, _sha

    source = copy.deepcopy(source)
    source["model"].update(kind="score_span", generator={"of": source["model"]["observation"][:2]})
    spec = ProblemSpec.from_dict(source)
    record = spec_record(spec)
    pinned = copy.deepcopy(record)
    del pinned["model"]["generator"]
    pinned_hash = _sha(_dump(pinned))
    _assert_preserved_source_record(spec, record, pinned_hash)
    for mutation in ("missing_generator", "wrong_generator", "pinned_field"):
        changed = copy.deepcopy(record)
        if mutation == "missing_generator":
            del changed["model"]["generator"]
        elif mutation == "wrong_generator":
            changed["model"]["generator"]["of"] = source["model"]["observation"][-1]
        else:
            changed["model"]["assumptions"] = ["changed pinned field"]
        with pytest.raises((AssertionError, KeyError)):
            _assert_preserved_source_record(spec, changed, pinned_hash)


@pytest.mark.parametrize("source", _examples())
def test_bundle_accepts_same_source_and_refuses_changed_source_before_writes(source, tmp_path):
    result = run(ProblemSpec.from_dict(source), artifact_dir=tmp_path / "derive", skip_formal=True)
    manifest = write_bundle(result, tmp_path / "good", spec_dict=source, pdf=False)
    assert manifest.candidate_sha256 == result.candidate_sha
    changed = copy.deepcopy(source)
    changed["model"]["assumptions"] = ["a different declared model assumption"]
    with pytest.raises(ValueError, match="source does not match"):
        write_bundle(result, tmp_path / "bad", spec_dict=changed, pdf=False)
    assert not (tmp_path / "bad").exists()
    assert json.loads((tmp_path / "good" / "spec.json").read_text()) == source


@pytest.mark.parametrize("source", _examples())
@pytest.mark.parametrize("field,value", [
    ("candidate_node", Const(37)), ("candidate_ir", "(const 37/1)"), ("candidate_sha", "0" * 64),
    ("derivative_node", Const(37)), ("derivative_ir", "(const 37/1)"), ("derivative_sha", "0" * 64),
])
def test_bundle_rejects_changed_retained_ir_fields(source, field, value, tmp_path):
    result = run(ProblemSpec.from_dict(source), skip_formal=True)
    assert result.candidate_node is not None and result.derivative_node is not None
    setattr(result, field, value)
    with pytest.raises(ValueError, match="bindings do not match the retained IR"):
        write_bundle(result, tmp_path / "bad", pdf=False)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("source", _examples())
@pytest.mark.parametrize("mutation", [b"\n-- changed after checking\n", b"\r\n"])
def test_bundle_rejects_changed_certificate_bytes(source, mutation, tmp_path):
    result = run(ProblemSpec.from_dict(source), skip_formal=True)
    cert = tmp_path / "synthetic.lean"
    original = b"-- SYNTHETIC receipt bookkeeping control; never Lean evidence\n"
    cert.write_bytes(original)
    result.formal = LeanResult(status="PROOF_FAILED", artifact_path=str(cert),
                               certificate_sha=hashlib.sha256(original).hexdigest())
    result.proof_scope = ProofScope()
    cert.write_bytes(original + mutation)
    with pytest.raises(ValueError, match="certificate bytes"):
        write_bundle(result, tmp_path / "bad", pdf=False)
    assert not (tmp_path / "bad").exists()
    cert.write_bytes(original)
    manifest = write_bundle(result, tmp_path / "good", pdf=False)
    assert (tmp_path / "good" / "certificate.lean").read_bytes() == original
    assert manifest.certificate_sha256 == hashlib.sha256(original).hexdigest()


@pytest.mark.parametrize("source", _examples())
@pytest.mark.parametrize("wrong", [False, True])
def test_identity_reproduction_is_explicit_and_proposals_are_rechecked(source, wrong, tmp_path):
    spec = ProblemSpec.from_dict(source)
    baseline = run(spec, skip_formal=True)
    proposed = Const(37) if wrong else baseline.candidate_node

    class TransportDouble:
        def request(self, prompt, **kwargs):
            task = json.loads(prompt.split("\n", 1)[1])
            assert "candidate_ir" not in task
            return ProviderReply("synthetic-no-model-call", "PROPOSAL_RETURNED", json.dumps({
                "task_sha256": task["task_sha256"], "candidate_ir": json.loads(raw_to_json(proposed))}))

    answer = execute(spec, mode=TRACK_MODE, provider=TransportDouble(), artifact_dir=tmp_path, skip_formal=True)
    track = answer.to_dict()["candidate_proposal_track"]
    assert track["proposal_status"] == "CHECKED"
    assert track["incremental_outcome"] == ("NOT_ESTABLISHED" if wrong else "IDENTITY_REPRODUCTION")
    assert track["reproduced_deterministic_candidate"] is (not wrong)
    assert track["alternative_verified_candidate"] is False
    assert track["checked_verdict"] == ("NUMERICAL_VERIFICATION_FAILED" if wrong else "NUMERICALLY_VERIFIED_ONLY")
    assert answer.selected.candidate_sha == baseline.candidate_sha
    assert track["production_acceptance"] is False and track["selected"] is False
