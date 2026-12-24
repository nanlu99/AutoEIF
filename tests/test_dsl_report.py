"""Actual DSL inputs, immutable weak claims, identity and failure contracts."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import sympy as sp

import autoeif
from autoeif import RV, DSLReport, E, Estimand, Nuisance, derive_report
from autoeif import DSLModelDeclaration as Model
from autoeif import DSLReproduction as Reproduction
from autoeif import DSLVariable as V
from autoeif.symbols import all_nuisance_atoms, all_rvs, reset_registry


@pytest.fixture(autouse=True)
def clean():
    reset_registry()
    yield
    reset_registry()


REPRO = Reproduction(("python", "input.py"), ".")


def mean():
    y = RV("Y", continuous=True)
    return Estimand(E(y))


def example(name, observation):
    case = importlib.import_module("benchmarks.literature_eif.specs." + name).CASE
    return derive_report(lambda: case.build().estimand,
                         model=Model(observation, "Unrestricted joint law"), reproduction=REPRO)


def test_actual_b01_keeps_fixed_measure_semantic_target_and_identity():
    report = example("B01_reference_population_mean", (V("X", True), V("R", False), V("Y", True)))
    p = report.to_dict()
    assert p["outcome"] == "DERIVED_UNVERIFIED", p["error"]
    fixed = next(c for c in p["conditions"] if c["origin"] == "fixed_measure_provenance")
    assert fixed["target_expression"]["text"] == "p_0(X)"
    assert fixed["target_expression"]["sympy_srepr"] == sp.srepr(sp.Function("p_0")(sp.Symbol("X", real=True)))
    assert fixed["kind"] == "justification_gap"
    assert fixed["discharged"] is False
    assert "p_0" in p["candidate"]["text"]
    assert p["identities"]["conditions_sha256"]
    assert p["identities"]["compiled_derivative_sha256"]
    assert p["eif_claim"] == "CONDITIONAL_ON_UNDISCHARGED_ASSUMPTIONS"


def test_actual_b06_capture_does_not_drop_cached_derivative_conditions():
    report = example("B06_max_of_two_means_exceptional", (V("R", False), V("Y", True)))
    p = report.to_dict()
    assert p["outcome"] == "DERIVED_UNVERIFIED", p["error"]
    assert "Y_star" in p["candidate"]["text"]
    assert {"max_min_rule", "extremum_domain"} <= {c["origin"] for c in p["conditions"]}
    assert all(not c["discharged"] for c in p["conditions"])
    markdown = report.to_markdown()
    assert "finite and real" in markdown and "unique branch" in markdown
    assert "not a certified EIF" in markdown


def test_actual_e07_preserves_singular_candidate_without_nonregularity_overclaim():
    report = example("E07_dose_response_point_negative", (V("Y", True), V("A", True), V("L", False)))
    p = report.to_dict()
    assert p["outcome"] == "DERIVED_UNVERIFIED", p["error"]
    assert p["regularity"]["status"] == "SINGULAR_TERM_SURVIVES"
    assert p["eif_claim"] == "NOT_AN_L2_FUNCTION"
    assert "DiracDelta" in p["candidate"]["text"]
    assert not p["certified_eif"]
    assert "does not by itself prove" in report.to_markdown()


def test_mean_control_and_supplied_success_prose_never_certify():
    report = derive_report(mean, model=Model((V("Y", True),), "CERTIFIED EIF", ("Lean proved it",)),
                           reproduction=REPRO)
    p = report.to_dict()
    assert p["outcome"] == "DERIVED_UNVERIFIED"
    assert p["eif_claim"] == "NO_OBSTRUCTION_FOUND"
    assert p["conditions"] == []
    assert p["formal_status"] == p["numerical_status"] == "NOT_ATTEMPTED"
    assert p["proof_scope"]["candidate_representation"] == "UNVERIFIED"
    assert p["proof_scope"]["candidate_membership"] == "UNVERIFIED"
    assert not p["proof_scope"]["lean_typechecked"]
    assert not p["proof_scope"]["certified_eif_relative_to_compiled_derivative"]
    assert not p["certified_eif"]
    with pytest.raises(TypeError):
        derive_report(mean, model=Model((V("Y", True),), "joint"), reproduction=REPRO, certified_eif=True)
    with pytest.raises(TypeError):
        DSLReport({"certified_eif": True})
    p["certified_eif"] = True
    p["candidate"]["text"] = "fake"
    assert not report.to_dict()["certified_eif"]
    assert report.to_dict()["candidate"]["text"] != "fake"


@pytest.mark.parametrize("observation", [(V("Y", False),), (V("X", True),)])
def test_model_domain_or_variable_mismatch_is_typed_failure(observation):
    report = derive_report(mean, model=Model(observation, "joint"), reproduction=REPRO)
    p = report.to_dict()
    assert p["outcome"] == "FAILED"
    assert p["error"]["stage"] == "model_validation"
    assert p["candidate"] is None
    assert p["input"]["actual_observation"] == [{"name": "Y", "continuous": True}]


def test_construction_failure_is_exportable_and_never_statistical_refusal(tmp_path):
    def broken():
        RV("Y")
        raise ValueError("could not construct target")
    report = derive_report(broken, model=Model((V("Y", True),), "joint"), reproduction=REPRO)
    p = report.to_dict()
    assert p["outcome"] == "FAILED"
    assert p["error"]["stage"] == "input_construction"
    assert p["error"]["exception_type"] == "builtins.ValueError"
    assert p["candidate"] is None and p["compiled_derivative"] is None
    assert p["formal_status"] == "NOT_ATTEMPTED"
    folder = report.write_bundle(tmp_path / "failure")
    assert json.loads((folder / "report.json").read_text())["outcome"] == "FAILED"
    assert "could not construct target" in (folder / "report.md").read_text()


def test_known_unsupported_differentiation_is_a_failure_record():
    def build():
        from autoeif._pipeline.compiler import lower
        y = RV("Y")
        moving = lower(E(y))
        return Estimand(sp.Eq(moving, 0, evaluate=False))
    p = derive_report(build, model=Model((V("Y", True),), "joint"), reproduction=REPRO).to_dict()
    assert p["outcome"] == "FAILED"
    assert p["error"]["stage"] == "functional_differentiation"
    assert p["candidate"] is None


def test_caller_registry_and_nuisance_objects_are_restored_on_success_and_failure():
    x = RV("X")
    mu = Nuisance("mu", E(x))
    before = autoeif.derive(Estimand(mu())).raw
    original_registry = dict(all_nuisance_atoms())
    for declared in ((V("Y", True),), (V("Y", False),)):
        derive_report(mean, model=Model(declared, "joint"), reproduction=REPRO)
        assert all_rvs() == (x.symbol(),)
        assert dict(all_nuisance_atoms()) == original_registry
        assert autoeif.derive(Estimand(mu())).raw == before


def test_replay_identity_changes_for_actual_target_and_model_changes():
    model = Model((V("Y", True),), "joint")
    a = derive_report(mean, model=model, reproduction=REPRO)
    b = derive_report(mean, model=model, reproduction=REPRO)
    assert a.compare_replay(b)["same_recorded_objects"]
    def doubled():
        return Estimand(2 * RV("Y").symbol())
    c = derive_report(doubled, model=model, reproduction=REPRO)
    assert "input_sha256" in a.compare_replay(c)["changed_identities"]
    assert "candidate_sha256" in a.compare_replay(c)["changed_identities"]
    d = derive_report(mean, model=Model((V("Y", True),), "restricted model (not enforced)"), reproduction=REPRO)
    assert "declared_model_sha256" in a.compare_replay(d)["changed_identities"]
    assert not a.compare_replay(d)["certified_eif"]


def test_metadata_never_executes_and_bundle_copies_only_explicit_source(tmp_path):
    source = tmp_path / "user.py"
    source.write_text("# explicit source snapshot\n")
    marker = tmp_path / "should_not_exist"
    r = Reproduction(("touch", str(marker)), str(tmp_path), source)
    report = derive_report(mean, model=Model((V("Y", True),), "joint"), reproduction=r)
    assert not marker.exists()
    destination = report.write_bundle(tmp_path / "bundle")
    assert (destination / "input.py").read_bytes() == source.read_bytes()
    manifest = json.loads((destination / "manifest.json").read_text())
    import hashlib
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        report.write_bundle(destination)


def test_fresh_process_example_replays_input_candidate_and_condition_identities(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    reports = []
    for name in ("first", "second"):
        dest = tmp_path / name
        p = subprocess.run([sys.executable, str(root / "examples/python/dsl_report_scalar_maximum.py"),
                            "--output", str(dest)], env=env, cwd=root, capture_output=True,
                           text=True, timeout=30)
        assert p.returncode == 0, p.stdout + p.stderr
        reports.append(json.loads((dest / "report.json").read_text()))
    assert reports[0]["identities"] == reports[1]["identities"]
    assert reports[0]["formal_status"] == "NOT_ATTEMPTED"


def test_actual_unknown_delta_modality_remains_undecided():
    def build():
        y = RV("Y")
        mu = Nuisance("mu", E(y))
        z = sp.Symbol("z", real=True)  # fixed symbol; not a declared random coordinate
        return Estimand(mu() * sp.DiracDelta(z - sp.Symbol("c", real=True)))
    p = derive_report(build, model=Model((V("Y", True),), "joint"), reproduction=REPRO).to_dict()
    assert p["outcome"] == "DERIVED_UNVERIFIED", p["error"]
    assert p["regularity"]["status"] == "UNRESOLVED"
    assert p["eif_claim"] == "UNDECIDED"
    assert not p["certified_eif"]


def test_semantic_condition_mutation_changes_identity_without_promoting_claim():
    # Both inputs have the same model and integration pattern, but integrate
    # against different known reference measures. Their conditions must bind
    # those distinct weights, not only share a checker's name.
    from autoeif import provenance

    def build(weight_name):
        x, r, y = RV("X"), RV("R", continuous=False), RV("Y")
        mu = Nuisance("mu", E(y | (sp.Eq(r.symbol(), 1), x.symbol())))
        # Being fixed is a declaration, not a property of a SymPy spelling.
        weight = autoeif.Fixed(weight_name)(x.symbol()) / autoeif.Density(x).at(x.symbol())
        return Estimand(E(weight * mu(x.symbol()), over=[x]))
    model = Model((V("X", True), V("R", False), V("Y", True)), "joint; external reference")
    with provenance.mode(provenance.FORMAL):
        a = derive_report(lambda: build("p_0"), model=model, reproduction=REPRO)
        b = derive_report(lambda: build("q_0"), model=model, reproduction=REPRO)
    assert a.to_dict()["outcome"] == b.to_dict()["outcome"] == "DERIVED_UNVERIFIED"
    for report, name in ((a, "p_0"), (b, "q_0")):
        payload = report.to_dict()
        conditions = [c for c in payload["conditions"]
                      if c["origin"] == "fixed_measure_provenance"]
        assert len(conditions) == 1
        condition = conditions[0]
        assert condition["kind"] == "justification_gap"
        assert condition["discharged"] is False
        assert condition["target_expression"]["sympy_srepr"] == sp.srepr(
            sp.Function(name)(sp.Symbol("X", real=True)))
        assert payload["eif_claim"] == "CONDITIONAL_ON_UNDISCHARGED_ASSUMPTIONS"
        assert payload["formal_status"] == payload["numerical_status"] == "NOT_ATTEMPTED"
    changed = a.compare_replay(b)
    assert "conditions_sha256" in changed["changed_identities"]
    assert not changed["certified_eif"]


def test_undeclared_reference_weight_is_not_a_fixed_declaration_in_formal_mode():
    """The fixed-object identity test must not rely on permissive fallthrough."""
    from autoeif import provenance

    def build():
        x, r, y = RV("X"), RV("R", continuous=False), RV("Y")
        mu = Nuisance("mu", E(y | (sp.Eq(r.symbol(), 1), x.symbol())))
        weight = sp.Function("p_0")(x.symbol()) / autoeif.Density(x).at(x.symbol())
        return Estimand(E(weight * mu(x.symbol()), over=[x]))

    model = Model((V("X", True), V("R", False), V("Y", True)), "joint; external reference")
    with provenance.mode(provenance.FORMAL):
        payload = derive_report(build, model=model, reproduction=REPRO).to_dict()
    assert payload["outcome"] == "FAILED"
    assert payload["error"]["exception_type"] == "autoeif.provenance.UndeclaredProvenance"
    assert payload["candidate"] is None
    assert not payload["certified_eif"]
    assert payload["formal_status"] == payload["numerical_status"] == "NOT_ATTEMPTED"
