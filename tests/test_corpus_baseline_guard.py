"""The literature corpus may not silently get worse.

``benchmarks/literature_eif/results/BASELINE`` names the frozen measurement of
the whole corpus. Every case in a newer full run must score at least as well as
it did there, on the severity scale the harness itself defines
(``SEVERITY_ORDER``, best first). Improvements pass. A downgrade fails, naming
the case and both severities. Re-freezing to a new baseline is allowed only
together with a written entry in ``benchmarks/literature_eif/results/BASELINE_CHANGES.md``
that names the new file and says why each accepted downgrade is acceptable.

What counts as the current run
------------------------------
The merged results file for the commit under test, ``results/baseline_<sha12>.json``
where ``<sha12>`` is the current HEAD, or the file named by ``AEIF_CORPUS_RUN``.
When neither exists the test is SKIPPED with a message: a missing measurement
is visible, never a pass. The guard is therefore a developer gate: it compares
only after a full corpus run (``scripts/run_literature_eif_benchmarks.py``) of
the commit under test.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "literature_eif" / "results"

# the harness defines the scale; import it rather than restate it
try:
    import sys
    sys.path.insert(0, str(REPO))
    from benchmarks.literature_eif.harness.status import SEVERITY_ORDER, Severity
except Exception as exc:  # pragma: no cover
    pytest.skip(f"harness not importable: {exc}", allow_module_level=True)

RANK = {s.value: i for i, s in enumerate(SEVERITY_ORDER)}
# "pass" tiers are interchangeable for the guard: A->B on a still-passing case
# is recorded elsewhere, it is not a regression of the corpus
PASS_TIER = {Severity.PASS_REFERENCE_MATCH.value, Severity.PASS_EQUIVALENT_FORM.value,
             Severity.PASS_CORRECT_REFUSAL.value}


def _rank(sev: str) -> int:
    return 0 if sev in PASS_TIER else RANK.get(sev, len(RANK))


def _head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return ""


def _tree(commit: str, path: str) -> str:
    """The git object id of ``path`` at ``commit`` -- identical ids mean the
    code under that path is byte-for-byte the same."""
    try:
        return subprocess.run(["git", "rev-parse", f"{commit}:{path}"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def _same_code(commit: str) -> bool:
    head = _head()
    return bool(head) and all(_tree(commit, d) and _tree(commit, d) == _tree(head, d)
                              for d in ("src", "benchmarks"))


def _current_run() -> Path | None:
    """The merged run for the code under test.

    ``AEIF_CORPUS_RUN`` wins. Otherwise the file stamped with HEAD's commit.
    Otherwise the newest merged file whose recorded commit has the same ``src``
    and ``benchmarks`` trees as HEAD: documentation commits after a measurement
    do not change what was measured, and the guard should not skip because of
    them. A file measured on different code is never accepted as current.
    """
    env = os.environ.get("AEIF_CORPUS_RUN")
    if env:
        return Path(env)
    sha = _head()[:12]
    cand = RESULTS / f"baseline_{sha}.json" if sha else None
    if cand and cand.is_file():
        return cand
    newest = None
    for f in sorted(RESULTS.glob("baseline_*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            prov = json.loads(f.read_text()).get("_provenance", {}).get("source", {})
        except Exception:
            continue
        commit = prov.get("commit") or ""
        if commit and not prov.get("dirty") and _same_code(commit):
            newest = f
            break
    return newest


def _results(path: Path) -> dict:
    d = json.loads(path.read_text())
    rows = d.get("results", d)
    return {k: v for k, v in rows.items() if isinstance(v, dict)}


def test_the_baseline_pointer_names_an_existing_file():
    name = (RESULTS / "BASELINE").read_text().strip()
    assert (RESULTS / name).is_file(), f"BASELINE names {name}, which does not exist"


def test_no_case_scores_worse_than_the_frozen_baseline():
    current = _current_run()
    if current is None or not current.is_file():
        pytest.skip("no merged corpus run for this commit "
                    "(results/baseline_<HEAD sha12>.json or $AEIF_CORPUS_RUN); "
                    "run scripts/run_literature_eif_benchmarks.py --all then --merge")
    base_name = (RESULTS / "BASELINE").read_text().strip()
    base = _results(RESULTS / base_name)
    now = _results(current)
    if current.name == base_name:
        pytest.skip("the current run IS the baseline")
    missing = sorted(set(base) - set(now))
    assert not missing, f"cases measured in the baseline but absent now: {missing}"
    worse = []
    for cid, b in sorted(base.items()):
        was, is_ = b.get("severity"), now[cid].get("severity")
        if _rank(is_) > _rank(was):
            worse.append(f"{cid}: {was} -> {is_}")
    assert not worse, ("corpus regression against " + base_name + ":\n  "
                       + "\n  ".join(worse)
                       + "\nFix the engine, or re-freeze with a justified entry in "
                         "benchmarks/literature_eif/results/BASELINE_CHANGES.md")


def test_refreezing_requires_a_written_justification():
    name = (RESULTS / "BASELINE").read_text().strip()
    changes = RESULTS / "BASELINE_CHANGES.md"
    if name == "baseline_735cc50a978c.json":
        return  # the original freeze has no earlier baseline to justify
    assert changes.is_file(), "BASELINE was moved without benchmarks/literature_eif/results/BASELINE_CHANGES.md"
    assert name in changes.read_text(), (
        f"BASELINE_CHANGES.md does not mention {name}; say what moved and why")
