"""The wheel must carry the files the runtime READS.

Four things in this repository are neither documentation nor development
scripts: `lean/proofs` is inlined into every generated certificate,
`lean/statlean_ext` (the StatLean complement) is inlined into certificates that
import it, `lean/audit` holds the driver that reads axioms from the kernel, and
`scripts/verify_bundle.sh` is copied into every bundle `write_bundle` writes,
which then records `bash verify_bundle.sh .` as THE command to re-check it. All
four are reached through `importlib.resources`, with a checkout path as the
fallback.

The fallback is why this file exists. In a source tree the checkout path always
resolves, so a MISSING force-include in `pyproject.toml` is invisible to every
ordinary test: the code finds the file anyway. It only shows up once somebody
installs the wheel — and the audit driver's absence does not surface as
"driver missing", it surfaces as a REJECTED certificate, because a runner that
cannot audit must fail closed. A packaging omission therefore presents as a
proof failure, which is the most misleading form it could take. The verifier's
absence would be quieter still if `write_bundle` fell back to recording `bash
lean/scripts/run_lean.sh …`, a path in the repository and not in the bundle: the
bundle would look complete while telling its reader to run a file it had never
shipped.

So these tests build the installed layout by hand — copy the package, apply the
force-include mapping, and put the copy somewhere the checkout fallback cannot
reach — and check the resource is found there. The negative control does the
same WITHOUT the mapping and requires it to be absent; without that control the
tests would pass on a wheel that ships nothing, by quietly finding the checkout.

They deliberately do not run `hatchling`. The build backend is not installed in
the test environment, and a test that skips when it is missing would protect
nothing in exactly the environment that runs it.

What a simulation cannot show is that the real wheel works. That is
`tests/test_bundle.py::test_a_wheel_install_writes_a_bundle_that_re_verifies`,
which builds the wheel, installs it, generates a bundle with the installed
package, and re-verifies it — and which lives there because it needs Lean, and
`tests/test_bundle.py` runs in the Lean-gated part of the suite while
this file does not. The two are complements: this one runs everywhere and pins
the mapping; that one runs where Lean is and pins the outcome.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = REPO / "pyproject.toml"

#: Resource name -> (checkout source, wheel destination, a file that must be
#: inside it — or `None` when the mapping is file-to-file and the source IS
#: that file).
#:
#: Keyed by the name the PACKAGE uses, so if someone renames the resource
#: constant in the code without touching `pyproject.toml`, this disagrees.
RESOURCES = {
    "lean_proofs": ("lean/proofs", "autoeif/formal/lean_proofs", "PsiDeriv.lean"),
    "lean_statlean_ext": ("lean/statlean_ext", "autoeif/formal/lean_statlean_ext",
                          "StatLean/AsymptoticStatistics/Efficiency/TangentSpaceClosure.lean"),
    "lean_audit": ("lean/audit", "autoeif/formal/lean_audit", "AuditDriver.lean"),
    "bundle_scripts": ("scripts/verify_bundle.sh",
                       "autoeif/bundle_scripts/verify_bundle.sh", None),
}


def _force_include() -> dict:
    """The `[tool.hatch.build.targets.wheel.force-include]` table.

    Parsed with a regex rather than `tomllib`: the project supports Python 3.10,
    where `tomllib` does not exist, and a test that silently skips on the
    minimum supported version is not a test. The table is a flat block of
    `"src" = "dst"` lines, which a regex can read.
    """
    text = PYPROJECT.read_text(encoding="utf-8")
    m = re.search(
        r"^\[tool\.hatch\.build\.targets\.wheel\.force-include\]\s*$(.*?)(?=^\[|\Z)",
        text, re.M | re.S)
    assert m, "pyproject.toml has no wheel force-include table at all"
    return dict(re.findall(r'^\s*"([^"]+)"\s*=\s*"([^"]+)"\s*$', m.group(1), re.M))


@pytest.mark.parametrize("resource", sorted(RESOURCES))
def test_pyproject_ships_the_resource(resource: str) -> None:
    src, dest, member = RESOURCES[resource]
    mapping = _force_include()
    assert mapping.get(src) == dest, (
        f"pyproject.toml does not copy {src!r} into the wheel at {dest!r}; "
        f"the runtime reads it as a package resource, so an installed AutoEIF "
        f"would not find it. Current mapping: {mapping}")
    source = REPO / src if member is None else REPO / src / member
    assert source.is_file(), (
        f"{source} is missing from the checkout, so the force-include would "
        f"ship nothing")


def _sdist_include() -> list:
    """The `[tool.hatch.build.targets.sdist] include` list, as written."""
    text = PYPROJECT.read_text(encoding="utf-8")
    m = re.search(
        r"^\[tool\.hatch\.build\.targets\.sdist\]\s*$(.*?)(?=^\[|\Z)",
        text, re.M | re.S)
    assert m, "pyproject.toml has no sdist target at all"
    body = re.search(r"include\s*=\s*\[(.*?)\]", m.group(1), re.S)
    assert body, "the sdist target declares no `include` list"
    return re.findall(r'"([^"]+)"', body.group(1))


@pytest.mark.parametrize("resource", sorted(RESOURCES))
def test_the_sdist_carries_what_the_wheel_force_includes(resource: str) -> None:
    """A wheel built FROM the sdist must find the same files.

    `pip install <sdist>` and `pip install <repo>` take different paths: the
    first unpacks the sdist and then builds a wheel inside it. A force-include
    source that the sdist does not carry therefore produces a *different wheel*
    depending on which path was taken — and the broken one is the path a user
    who installs from PyPI takes. Every force-included source must therefore be
    in the sdist include list.
    """
    src = RESOURCES[resource][0]
    top = src.split("/")[0]
    # The patterns are anchored to the repository root ("/lean", not "lean").
    included = [pattern.removeprefix("/") for pattern in _sdist_include()]
    assert top in included or src in included, (
        f"the wheel force-includes {src!r}, but the sdist ships {included} and "
        f"neither {top!r} nor {src!r} is among them; a wheel built from the "
        f"sdist would silently omit this resource")


def _installed_layout(tmp_path: Path, *, apply_force_include: bool) -> Path:
    """A site-packages tree, with the checkout fallback out of reach.

    `_checkout_driver` and `_checkout_proofs` resolve `parents[3]/lean/...`,
    and `_checkout_verifier` resolves `parents[2]/scripts/verify_bundle.sh`.
    Installing at `<tmp>/site/autoeif/...` puts those at `<tmp>/lean` and
    `<tmp>/scripts`, neither of which exists — so anything found here was found
    as a RESOURCE.
    """
    site = tmp_path / "site"
    shutil.copytree(REPO / "src" / "autoeif", site / "autoeif")
    if apply_force_include:
        for src, dest in _force_include().items():
            target = site / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            # hatchling's force-include takes a directory or a single file, and
            # one of ours is a single file.
            if (REPO / src).is_dir():
                shutil.copytree(REPO / src, target, dirs_exist_ok=True)
            else:
                shutil.copy2(REPO / src, target)
    for stray in ("lean", "scripts"):
        assert not (tmp_path / stray).exists(), (
            f"the checkout fallback <tmp>/{stray} must not resolve")
    return site


_PROBE = textwrap.dedent("""
    from autoeif.formal.runner import audit_driver_source, _checkout_driver
    from autoeif.formal.functional_codegen import proof_source, _checkout_proofs
    from autoeif.bundle import verifier_source, _checkout_verifier
    assert not _checkout_driver().exists(), "checkout driver leaked into the probe"
    assert not _checkout_proofs().exists(), "checkout proofs leaked into the probe"
    assert not _checkout_verifier().exists(), "checkout verifier leaked into the probe"
    driver = audit_driver_source()
    print("DRIVER", "none" if driver is None else len(driver))
    try:
        print("PROOF", len(proof_source("PsiDeriv.lean")))
    except FileNotFoundError:
        print("PROOF none")
    try:
        print("VERIFIER", len(verifier_source()))
    except FileNotFoundError:
        print("VERIFIER none")
    from autoeif.formal.statlean_ext import ext_source, _checkout_root
    assert not _checkout_root().exists(), "checkout statlean_ext leaked into the probe"
    ext = ext_source("StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure")
    print("EXT", "none" if ext is None else len(ext))
""")


def _probe(site: Path) -> str:
    run = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True, text=True, cwd=str(site),
        env={"PYTHONPATH": str(site), "PATH": "/usr/bin:/bin",
             "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert run.returncode == 0, run.stderr
    return run.stdout


def test_installed_layout_finds_every_resource(tmp_path: Path) -> None:
    out = _probe(_installed_layout(tmp_path, apply_force_include=True))
    assert "DRIVER none" not in out, (
        "an installed AutoEIF could not read the audit driver. It would then "
        "fail closed and REJECT every certificate, correct ones included, "
        f"while blaming the proof. Probe said: {out!r}")
    assert "PROOF none" not in out, f"installed layout cannot read proofs: {out!r}"
    assert "VERIFIER none" not in out, (
        "an installed AutoEIF could not read `verify_bundle.sh`, so every "
        "bundle it wrote would be missing the one script its own REPRODUCE.md "
        f"tells the reader to run. Probe said: {out!r}")
    assert "EXT none" not in out, (
        "an installed AutoEIF could not read the StatLean complement, so a route "
        f"that inlines it (C02) would decline as if unsupported. Probe said: {out!r}")


def test_the_probe_would_notice_an_unshipped_resource(tmp_path: Path) -> None:
    """Negative control: without the mapping, nothing must be found.

    If this ever passes-as-found, the test above is being satisfied by the
    checkout rather than by the wheel layout, and proves nothing.
    """
    out = _probe(_installed_layout(tmp_path, apply_force_include=False))
    assert "DRIVER none" in out, (
        f"the driver was located with NO force-include applied, so the "
        f"positive test is not measuring packaging: {out!r}")
    assert "PROOF none" in out, f"proofs located with no force-include: {out!r}"
    assert "VERIFIER none" in out, (
        f"the verifier was located with NO force-include applied, so the "
        f"positive test is not measuring packaging either: {out!r}")
    assert "EXT none" in out, (
        f"the StatLean complement was located with NO force-include applied: {out!r}")
