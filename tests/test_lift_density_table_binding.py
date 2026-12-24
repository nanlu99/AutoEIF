"""The density-table digest is bound in corpus-lane fixed-reference certificates.

The DSL -> typed lift for B01/B07 passes
``density_table_sha256``; without it the generated Lean would carry
``def densityTableSha : String := ""`` and the audit equation
``densityTableSha = ""`` would be satisfied vacuously. The lift RECOMPUTES the
sealed-table digest from the derivation's own bindings; an empty or mismatched
digest is refused. No Lean toolchain is needed (source generation only).
"""
from __future__ import annotations

import copy
import importlib
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_route_fixed_reference import honest_candidate  # noqa: E402

from autoeif import derive  # noqa: E402
from autoeif.density_binding import seal  # noqa: E402
from autoeif.formal.routes import (  # noqa: E402
    fixed_reference_provenance_binding,
    select_route,
)
from autoeif.lift import (  # noqa: E402
    DslLift,
    LiftRefused,
    check_density_table_binding,
    density_table_digest,
    lift_dsl_estimand,
)
from autoeif.symbols import reset_registry  # noqa: E402

HEX64 = re.compile(r"^[0-9a-f]{64}$")
CASES = {"B01_reference_population_mean": "lebesgue",
         "B07_reference_population_mean_discrete": "counting"}


def _derived(stem):
    reset_registry()
    case = importlib.import_module(f"benchmarks.literature_eif.specs.{stem}").CASE
    bundle = case.build()
    result = derive(bundle.estimand)
    return bundle, dict(result.density_bindings)


@pytest.fixture(scope="module")
def lifted():
    out = {}
    for stem in CASES:
        bundle, bindings = _derived(stem)
        out[stem] = (lift_dsl_estimand(bundle.estimand, density_bindings=bindings),
                     bindings)
    return out


@pytest.mark.parametrize("stem,measure", CASES.items())
def test_lift_binds_the_recomputed_table_digest(lifted, stem, measure):
    lift, bindings = lifted[stem]
    digest = lift.spec_dict["estimand"]["density_table_sha256"]
    assert HEX64.match(digest)
    assert digest == seal(bindings)["table_sha256"] == density_table_digest(bindings)
    assert lift.spec_dict["estimand"]["reference_measure"] == measure
    assert check_density_table_binding(lift, bindings) == digest
    assert lift.spec().estimand.params["density_table_sha256"] == digest


@pytest.mark.parametrize("stem", CASES)
def test_generated_lean_carries_the_digest_not_the_empty_string(lifted, stem):
    lift, _bindings = lifted[stem]
    digest = lift.spec_dict["estimand"]["density_table_sha256"]
    spec = lift.spec()
    artifact = select_route(spec, honest_candidate()).generate(spec, honest_candidate())
    assert f'def densityTableSha : String := "{digest}"' in artifact.source
    assert 'def densityTableSha : String := ""' not in artifact.source
    assert f'densityTableSha = "{digest}"' in artifact.candidate_binding
    assert 'densityTableSha = ""' not in fixed_reference_provenance_binding(spec)


def test_b01_and_b07_digests_differ(lifted):
    a = lifted["B01_reference_population_mean"][0].spec_dict["estimand"]
    b = lifted["B07_reference_population_mean_discrete"][0].spec_dict["estimand"]
    assert a["density_table_sha256"] != b["density_table_sha256"]


@pytest.mark.parametrize("stem", CASES)
def test_empty_digest_is_refused(lifted, stem):
    lift, bindings = lifted[stem]
    for empty in ("", None):
        spec_dict = copy.deepcopy(lift.spec_dict)
        spec_dict["estimand"]["density_table_sha256"] = empty
        bad = DslLift(**{**lift.__dict__, "spec_dict": spec_dict})
        with pytest.raises(LiftRefused, match="empty|binds no"):
            check_density_table_binding(bad, bindings)
    spec_dict = copy.deepcopy(lift.spec_dict)
    del spec_dict["estimand"]["density_table_sha256"]
    with pytest.raises(LiftRefused, match="binds no"):
        check_density_table_binding(DslLift(**{**lift.__dict__, "spec_dict": spec_dict}),
                                    bindings)


@pytest.mark.parametrize("stem", CASES)
def test_mismatched_digest_is_refused(lifted, stem):
    lift, bindings = lifted[stem]
    spec_dict = copy.deepcopy(lift.spec_dict)
    spec_dict["estimand"]["density_table_sha256"] = "0" * 64
    bad = DslLift(**{**lift.__dict__, "spec_dict": spec_dict})
    with pytest.raises(LiftRefused, match="differs"):
        check_density_table_binding(bad, bindings)


def test_a_digest_of_another_cases_table_is_refused(lifted):
    lift_a, _ = lifted["B01_reference_population_mean"]
    _, bindings_b = lifted["B07_reference_population_mean_discrete"]
    with pytest.raises(LiftRefused, match="differs"):
        check_density_table_binding(lift_a, bindings_b)


def test_no_bindings_to_recompute_from_is_refused(lifted):
    lift, _ = lifted["B01_reference_population_mean"]
    with pytest.raises(LiftRefused, match="no density bindings"):
        check_density_table_binding(lift, {})


def test_malformed_digest_never_reaches_the_certificate():
    from autoeif.spec import ProblemSpec, SpecError

    estimand = {"kind": "fixed_reference_selected_mean", "outcome": "Y",
                "indicator": "R", "covariate": "X", "density_table_sha256": ""}
    with pytest.raises(SpecError, match="SHA-256"):
        ProblemSpec.from_dict({"estimand": estimand, "model": {
            "kind": "nonparametric", "observation": ["X", "R", "Y"]}})


def test_lift_without_bindings_invents_no_digest():
    bundle, _ = _derived("B01_reference_population_mean")
    lift = lift_dsl_estimand(bundle.estimand)
    assert "density_table_sha256" not in lift.spec_dict["estimand"]
    with pytest.raises(LiftRefused, match="binds no"):
        check_density_table_binding(lift, {"x": object()})


def test_other_kinds_bind_no_table():
    from test_lift import _problem

    reset_registry()
    lift = lift_dsl_estimand(_problem())
    assert lift.kind == "mar_mean"
    assert check_density_table_binding(lift, {}) == ""
