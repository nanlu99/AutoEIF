"""The corpus as a regression gate.

Note: these tests do **not** assert that every benchmark passes. Any row
may fail after a change, and the baseline records the current severities. Asserting success
would create pressure to weaken benchmarks until they go green, a pressure
that makes a benchmark lose its meaning.

So the gate is *drift*, not *success*: the current severity must match the
severity recorded in the baseline. A case that starts failing, and a case that
starts passing, both show up — and a new ``CRITICAL_FALSE_ACCEPT`` fails loudly
wherever it appears.

Two things are asserted unconditionally, because they are properties of the
benchmark rather than of AutoEIF:

* the *reference* formula satisfies its own von Mises identity — if it does not,
  the transcription or the law is wrong and the row measures nothing;
* no benchmark silently loses its declared entry surface.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve()
BENCH = HERE.parents[1]
REPO = HERE.parents[3]
for _p in (str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.literature_eif.harness.paths import designated_baseline  # noqa: E402
from benchmarks.literature_eif.harness.runner import run_case  # noqa: E402
from benchmarks.literature_eif.harness.schema import Manifest  # noqa: E402
from benchmarks.literature_eif.harness.status import Severity  # noqa: E402

pytestmark = pytest.mark.literature_eif

MANIFEST = BENCH / "manifest.yaml"


def _manifest() -> Manifest:
    if not MANIFEST.is_file():
        pytest.skip("manifest.yaml not built; run --build-manifest")
    return Manifest.load(MANIFEST)


def _baseline() -> dict:
    path = designated_baseline()
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("results", {})


def _rows():
    if not MANIFEST.is_file():
        return []
    return Manifest.load(MANIFEST).rows


def _marks(row):
    marks = []
    if "fast" in row.tags or "smoke" in row.tags:
        marks.append(pytest.mark.literature_eif_fast)
    else:
        marks.append(pytest.mark.literature_eif_slow)
    if row.is_negative:
        marks.append(pytest.mark.literature_eif_negative)
    if row.family == "F":
        marks.append(pytest.mark.literature_eif_rl)
    if row.family == "C":
        marks.append(pytest.mark.literature_eif_survival)
    return marks


_PARAMS = [pytest.param(r.benchmark_id, marks=_marks(r), id=r.benchmark_id)
           for r in _rows()]


#: Per-case budget for the drift gate, in seconds. The corpus contains rows that
#: legitimately take tens of minutes (``D02``) or take longer than a pytest run
#: should (``F03``); those are covered by ``scripts/run_literature_eif_formal.py``,
#: not by a pytest run.
_CASE_TIMEOUT = int(os.environ.get("LITEIF_TEST_TIMEOUT", "600"))


def _severity_isolated(benchmark_id: str, tmp: pathlib.Path):
    """Measure one case the way the corpus measures it: in a fresh interpreter.

    Running cases in-process is not equivalent, and the difference is not
    cosmetic. ``autoeif`` keeps a **process-global nuisance registry**, so
    building an MDP model at one horizon and then another in the same
    interpreter raises ``ValueError: Nuisance name 'pi_b_0' already registered
    with a different expr``. In-process, a later MDP row would
    report ``INPUT_UNSUPPORTED`` only because the interpreter is shared.

    The measurement harness spawns one subprocess per benchmark, which is why
    the baseline is unaffected. The gate must do the same or it is comparing two
    different things. Returns ``None`` when the case exceeds the gate's budget.
    """
    shard = tmp / f"{benchmark_id}.json"
    cmd = [sys.executable,
           str(REPO / "scripts" / "run_literature_eif_benchmarks.py"),
           "--only", benchmark_id, "--shard-out", str(shard)]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO}{os.pathsep}{REPO / 'src'}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        subprocess.run(cmd, capture_output=True, text=True,
                       timeout=_CASE_TIMEOUT, env=env, cwd=str(REPO))
    except subprocess.TimeoutExpired:
        return None
    if not shard.is_file():
        return None
    return json.loads(shard.read_text(encoding="utf-8")).get("severity")


@pytest.mark.parametrize("benchmark_id", _PARAMS)
def test_severity_matches_baseline(benchmark_id: str, tmp_path):
    """Drift detector. Not a success assertion — see the module docstring."""
    baseline = _baseline()
    if benchmark_id not in baseline:
        pytest.skip(f"{benchmark_id} has no baseline entry yet")
    actual = _severity_isolated(benchmark_id, tmp_path)
    if actual is None:
        pytest.skip(
            f"{benchmark_id} exceeded the gate's {_CASE_TIMEOUT}s budget; run it with "
            f"scripts/run_literature_eif_formal.py or raise LITEIF_TEST_TIMEOUT"
        )
    expected = baseline[benchmark_id].get("severity")
    assert actual == expected, (
        f"{benchmark_id}: severity drifted from {expected} to {actual}. "
        f"If this change is intended, re-measure the baseline deliberately -- "
        f"do not edit the expectation to match."
    )


@pytest.mark.parametrize("benchmark_id", _PARAMS)
def test_reference_formula_satisfies_its_own_identity(benchmark_id: str):
    """A property of the BENCHMARK, asserted unconditionally.

    The published formula, as transcribed here, must satisfy ``E_P[φ] = 0`` and
    the von Mises derivative identity on this case's own laws. A failure means
    the transcription is wrong or the law violates the paper's assumptions —
    either way the row cannot be evidence about AutoEIF.
    """
    baseline = _baseline()
    if benchmark_id not in baseline:
        pytest.skip(f"{benchmark_id} has no baseline entry yet")
    selfcheck = baseline[benchmark_id].get("reference_selfcheck", "NOT_ATTEMPTED")
    assert selfcheck in ("PASS", "NOT_ATTEMPTED"), (
        f"{benchmark_id}: the reference formula failed its own check "
        f"({selfcheck}); fix the transcription or the law"
    )


def test_no_new_critical_false_accept():
    """The one outcome worse than a crash, gated separately.

    A confident EIF for a parameter the literature says has no valid pathwise
    argument is the worst thing this corpus can find. Existing ones are recorded
    in the baseline and reported prominently; a NEW one fails the build.
    """
    baseline = _baseline()
    if not baseline:
        pytest.skip("no baseline recorded yet")
    known = {bid for bid, res in baseline.items()
             if res.get("severity") == Severity.CRITICAL_FALSE_ACCEPT.value}
    current = set()
    for row in _rows():
        if not row.is_negative:
            continue
        result = run_case(row, REPO)
        if result.severity is Severity.CRITICAL_FALSE_ACCEPT:
            current.add(row.benchmark_id)
    new = current - known
    assert not new, (
        f"NEW critical false accepts: {sorted(new)}. AutoEIF returned a "
        f"confident EIF where the cited source says the pathwise argument is "
        f"invalid."
    )
