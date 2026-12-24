"""The benchmark's continuous layer respects the estimand's declared root bracket.

A09's typed spec declares the quantile's bracket [-2, 2]; the production
verifier treats a law whose root is not interior to it as outside the
estimand's identification region. The benchmark's gamma(3) law has its
1/3-quantile at about 2.037, so the harness must record it as skipped rather
than count it as evidence. No Lean, no derivation.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from run_literature_eif_benchmarks import load_manifest  # noqa: E402

from benchmarks.literature_eif.harness.runner import (  # noqa: E402
    _continuous_numeric_layer,
    _declared_parameter_domain,
    load_case,
)


def _case(prefix):
    row = next(r for r in load_manifest().rows if r.benchmark_id.startswith(prefix))
    return load_case(row)


def test_the_quantile_spec_declares_its_root_bracket():
    assert _declared_parameter_domain(_case("A09_"), ROOT) == (-2.0, 2.0)


def test_an_explicit_estimand_declares_no_root_bracket():
    assert _declared_parameter_domain(_case("A02_"), ROOT) is None


@pytest.fixture(scope="module")
def a09_plan():
    return _case("A09_").resolved_numeric()


def test_a_law_outside_the_declared_bracket_is_skipped_not_counted(a09_plan):
    report = _continuous_numeric_layer(a09_plan, None, (-2.0, 2.0))
    assert report["skipped_laws"] == ["gamma(3)"]
    gamma = next(e for e in report["laws"] if e["law"] == "gamma(3)")
    assert "not interior to the declared parameter bracket" in gamma["skipped"]
    assert "reference_derivative" not in gamma
    evaluated = [e for e in report["laws"] if "skipped" not in e]
    assert {e["law"] for e in evaluated} == {"uniform(-1,1)", "normal(0,1)", "logistic(0.5,0.7)"}
    assert report["reference_selfcheck"] == "PASS"


def test_without_a_declared_domain_nothing_is_skipped(a09_plan):
    report = _continuous_numeric_layer(a09_plan, None)
    assert "skipped_laws" not in report
    assert all("skipped" not in e for e in report["laws"])
