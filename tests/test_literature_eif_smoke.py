"""The literature benchmark's every-push smoke subset.

The full corpus is expensive and lives outside ``testpaths``; it runs separately
or by path. What belongs in CI is only the
part that catches a *broken benchmark* quickly:

* the manifest still parses and every case module still imports;
* the numerical oracle still rejects a wrong influence function.

Deliberately absent: any assertion that AutoEIF passes a benchmark case; the
corpus is measured by scripts/run_literature_eif_benchmarks.py, not by CI.
"""
from __future__ import annotations

import pathlib
import sys
from fractions import Fraction

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks" / "literature_eif"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

pytestmark = pytest.mark.literature_eif_fast

pytest.importorskip("yaml", reason="PyYAML is needed to read the manifest")


def _manifest():
    from benchmarks.literature_eif.harness.schema import Manifest

    path = BENCH / "manifest.yaml"
    if not path.is_file():
        pytest.skip("benchmarks/literature_eif/manifest.yaml not found")
    return Manifest.load(path)


def test_manifest_parses():
    assert _manifest().rows, "the corpus is empty"


def test_every_case_module_imports():
    """The commonest authoring slip, caught in seconds."""
    import importlib

    for row in _manifest().rows:
        mod = importlib.import_module(row.case_module)
        case_def = getattr(mod, "CASE", None)
        assert case_def is not None, f"{row.case_module} defines no CASE"
        assert case_def.benchmark_id == row.benchmark_id


def test_the_oracle_still_rejects_a_wrong_influence_function():
    """If this ever passes a wrong formula, every green row becomes meaningless."""
    from benchmarks.literature_eif.harness import dgp

    law = dgp.random_laws(["Y"], {"Y": [0, 1, 2]}, n_laws=1, seed=3)[0]
    psi = lambda L: L.expect(lambda o: o["Y"])
    mean = psi(law)

    right = dgp.von_mises_point_mass(psi, law, lambda o: o["Y"] - mean)
    assert right["converging"] and right["final_error"] == 0.0

    wrong = dgp.von_mises_point_mass(psi, law,
                                     lambda o: 2 * (o["Y"] - mean) + Fraction(1, 7))
    assert not wrong["converging"]
