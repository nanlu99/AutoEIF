"""Source-bound L1 conditional Bayes helper; not a MAR derivative certificate.

Run explicitly with REQUIRE_LEAN=1 with the pinned Lean environment. The
dependency is freshly compiled into scratch, never a shared AutoEIF olean.
Missing companion source deliberately reaches Lean's actual import failure.
The separate audit process checks elaborated axiom dependencies, not source
text or the compiler transcript. No claim about all QMD paths is made.

A satisfiable unbounded L1 example is p(n)=2^(-n-1), g(n)=n on the naturals:
mass=1 and E|g|=1, although g has no finite global bound. The score
1{n=0}-1/2 is bounded and mean-zero. This analytic example motivates the
contract; a finite numerical truncation is not presented as its proof.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from hashlib import sha256
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir

from autoeif.formal import containment
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, parse_axioms

_REPO = Path(__file__).resolve().parents[1]
_THEOREM = "AutoEIF.CondExpIntegrablePath.condExp_affinePath_of_integrable"
_WITNESS = "AutoEIF.CondExpIntegrablePathContract.exact_contract"

_CONTRACT = r"""import AutoEIF.CondExpIntegrablePath

open MeasureTheory
open scoped ENNReal
open AutoEIF.CondExpPath

namespace AutoEIF.CondExpIntegrablePathContract

variable {Ω : Type*} {m₀ : MeasurableSpace Ω}

-- Independent proposition: in particular there is no bounded-g premise.
theorem exact_contract {m : MeasurableSpace Ω} (hm : m ≤ m₀)
    (P : Measure[m₀] Ω) [IsProbabilityMeasure P] {g s : Ω → ℝ}
    {M : ℝ} (hM : 0 < M) (hs : Measurable[m₀] s)
    (hsb : ∀ ω, |s ω| ≤ M) (hg : Integrable g P)
    {t : ℝ} (ht : |t| < 1 / M) :
    (affinePath P s t)[g | m] =ᵐ[affinePath P s t]
      fun ω => ((P[g | m]) ω + t * (P[fun ω => g ω * s ω | m]) ω)
        / (1 + t * (P[s | m]) ω) := by
  exact AutoEIF.CondExpIntegrablePath.condExp_affinePath_of_integrable
    hm P hM hs hsb hg ht

end AutoEIF.CondExpIntegrablePathContract
"""

_AUDIT = f"""import IntegrablePathContract

#print axioms {_THEOREM}
#print axioms {_WITNESS}
"""


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _save(root: Path, report: dict) -> None:
    (root / "receipt.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.fixture
def retained_scratch(tmp_path, request):
    """Compile locally; optionally retain only the explicitly enumerated evidence."""
    root = tmp_path.resolve()
    _save(root, {"phase": "SETUP", "complete": False, "stages": {}})
    configured = artifact_dir(__file__)
    if configured:
        destination = Path(configured)
        assert destination.is_absolute() and ".." not in destination.parts
        assert destination != Path("/") and destination.parent.is_dir()
        for path in (destination, *destination.parents):
            assert not path.is_symlink(), f"symlinked retention path: {path}"
        destination.mkdir()  # Exclusive: an old receipt must never be overwritten.

        def retain():
            files = ["receipt.json", "AutoEIF/CondExpPath.lean",
                     "AutoEIF/CondExpIntegrablePath.lean", "IntegrablePathContract.lean",
                     "IntegrablePathAudit.lean"]
            files += [f"{stage}.{stream}.txt"
                      for stage in ("dependency", "companion", "contract", "audit")
                      for stream in ("stdout", "stderr")]
            retention = {"status": "COPYING", "scratch": str(root), "files": {}}
            manifest = destination / "retention.json"
            manifest.write_text(json.dumps(retention, indent=2) + "\n", encoding="utf-8")
            for relative in files:
                source = root / relative
                assert not source.is_symlink(), f"symlinked evidence source: {source}"
                if not source.is_file():
                    continue
                target = destination / relative
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
                retention["files"][relative] = _digest(target)
            retention["status"] = "RETAINED"
            manifest.write_text(json.dumps(retention, indent=2) + "\n", encoding="utf-8")

        # Pytest reports retention errors in addition to the original Lean failure.
        request.addfinalizer(retain)
    return root


def _compile(root, source, *, label, timeout, lean_path, boundary, report):
    """All source, output and diagnostic writes stay in this node-local root."""
    output = source.with_suffix(".olean")
    command = [str(DEFAULT_CONFIG.lean_exe), "-o", str(output),
               str(source.relative_to(root))]
    environment = {**os.environ, "LEAN_PATH": lean_path}
    if boundary.available:
        command, environment = containment.wrap(
            command, workdir=root, env=environment, containment=boundary)
    record = {
        "source": str(source.relative_to(root)), "source_sha256": _digest(source),
        "timeout_seconds": timeout, "status": "RUNNING",
    }
    report["phase"] = label
    report["stages"][label] = record
    _save(root, report)
    started = time.monotonic()
    try:
        result = subprocess.run(
            command, cwd=root, env=environment, capture_output=True, text=True,
            timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        for stream in ("stdout", "stderr"):
            value = getattr(error, stream) or ""
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            (root / f"{label}.{stream}.txt").write_text(value, encoding="utf-8")
        record.update(status="TIMEOUT", elapsed_seconds=time.monotonic() - started)
        _save(root, report)
        raise
    except OSError as error:
        record.update(status="EXECUTION_ERROR", error=str(error),
                      elapsed_seconds=time.monotonic() - started)
        _save(root, report)
        raise
    for stream in ("stdout", "stderr"):
        (root / f"{label}.{stream}.txt").write_text(
            getattr(result, stream), encoding="utf-8")
    record.update(
        status="COMPILED" if result.returncode == 0 else "COMPILE_FAILED",
        returncode=result.returncode, elapsed_seconds=time.monotonic() - started,
        olean_sha256=_digest(output) if output.is_file() else None,
    )
    _save(root, report)
    assert result.returncode == 0, (
        f"{label}: Lean exit {result.returncode}; artifacts: {root}\n"
        f"{result.stdout}\n{result.stderr}")
    assert output.is_file(), f"{label}: Lean produced no fresh olean"
    return result


@pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                    reason="explicit REQUIRE_LEAN=1 frozen helper acceptance only")
@pytest.mark.slow
def test_real_lean_condexp_affine_path_integrable_contract(retained_scratch):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 requires pinned Lean dependencies"
    root = retained_scratch
    package = root / "AutoEIF"
    package.mkdir()
    dependency_source = _REPO / "lean" / "proofs" / "CondExpPath.lean"
    companion_source = _REPO / "lean" / "proofs" / "CondExpIntegrablePath.lean"
    dependency = package / "CondExpPath.lean"
    dependency.write_bytes(dependency_source.read_bytes())
    companion = package / "CondExpIntegrablePath.lean"
    if companion_source.is_file():
        companion.write_bytes(companion_source.read_bytes())
    witness = root / "IntegrablePathContract.lean"
    witness.write_text(_CONTRACT, encoding="utf-8")
    audit = root / "IntegrablePathAudit.lean"
    audit.write_text(_AUDIT, encoding="utf-8")
    external_path = DEFAULT_CONFIG.lean_path()
    lean_path = str(root) + os.pathsep + external_path
    boundary = containment.probe(containment.lean_ro_paths(
        DEFAULT_CONFIG.lean_exe, external_path))
    report = {
        "scope": "L1_CONDITIONAL_BAYES_HELPER_ONLY", "complete": False,
        "phase": "ENVIRONMENT",
        "theorem": _THEOREM, "witness": _WITNESS,
        "dependency_source_sha256": _digest(dependency),
        "companion_source_sha256": _digest(companion) if companion.is_file() else None,
        "witness_source_sha256": _digest(witness), "audit_source_sha256": _digest(audit),
        "lean_executable": str(DEFAULT_CONFIG.lean_exe), "lean_path": lean_path,
        "contained": boundary.available, "containment": boundary.mechanism,
        "containment_reason": boundary.reason,
        "compiled_external_dependencies_authenticated": False, "stages": {},
    }
    _save(root, report)
    assert boundary.available or boundary.allowed_uncontained, (
        f"Lean containment unavailable: {boundary.reason}; no implicit opt-out")
    # Never accept an externally cached companion when its frozen source is absent.
    for entry in DEFAULT_CONFIG.lean_path_entries():
        cached = entry / "AutoEIF" / "CondExpIntegrablePath.olean"
        assert not cached.exists(), f"unexpected external companion cache: {cached}"
    options = {"lean_path": lean_path, "boundary": boundary, "report": report}
    _compile(root, dependency, label="dependency", timeout=1200, **options)
    if companion.is_file():
        _compile(root, companion, label="companion", timeout=900, **options)
    # A missing companion module is reported by Lean's own importer; no Python
    # import, guessed API, xfail or availability skip stands in for that failure.
    _compile(root, witness, label="contract", timeout=300, **options)
    assert companion.is_file(), "an accepted helper must have frozen companion source"
    audited = _compile(root, audit, label="audit", timeout=300, **options)
    transcript = audited.stdout + "\n" + audited.stderr
    report["axioms"] = {}
    for theorem in (_THEOREM, _WITNESS):
        axioms = parse_axioms(transcript, theorem)
        report["axioms"][theorem] = axioms
        _save(root, report)
        assert axioms is not None, f"missing or ambiguous elaborated axiom audit: {theorem}"
        assert set(axioms) <= STANDARD_AXIOMS, (theorem, axioms)
    report["complete"] = True
    report["phase"] = "COMPLETE"
    _save(root, report)
