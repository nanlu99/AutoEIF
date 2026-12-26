"""The proof bundle must be self-contained and independently re-checkable.

A verdict nobody else can reproduce is not evidence. These tests assert that a
bundle carries the input, the canonical candidate, the certificate, the axioms,
the reports, a full version manifest, and a literal re-check command — and that
every recorded hash matches the bytes actually written.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from autoeif.bundle import write_bundle
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.scope import SCOPE_CONTRACT_VERSION
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def _run(tmp_path, spec_dict=MEAN_SPEC, skip_formal=False):
    s = ProblemSpec.from_dict(spec_dict)
    s.validate()
    return run(s, artifact_dir=tmp_path / "lean", skip_formal=skip_formal)


@lean_available
def test_bundle_contains_every_required_file(tmp_path):
    r = _run(tmp_path)
    assert r.verdict == Verdict.FORMALLY_VERIFIED
    write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)

    for name in ("spec.json", "canonical_ir.txt", "candidate.json",
                 "certificate.lean", "axioms.txt", "report.md", "report.json",
                 "manifest.json", "REPRODUCE.md", "SHA256SUMS",
                 "verify_bundle.sh",
                 # Without the driver, `verify_bundle.sh` has no way to read the
                 # axioms from the kernel and exits 3 rather than believing what
                 # the certificate printed about itself. So this file is not an
                 # extra: a bundle missing it cannot be checked at all.
                 "AuditDriver.lean"):
        assert (tmp_path / "bundle" / name).is_file(), f"missing {name}"


@lean_available
def test_bundle_manifest_records_every_version_and_hash(tmp_path):
    r = _run(tmp_path)
    m = write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)

    assert m.verdict == Verdict.FORMALLY_VERIFIED
    assert m.statlean_rev and m.lean_toolchain and m.mathlib_rev
    assert m.candidate_sha256 == r.candidate_sha
    assert m.certificate_sha256 == r.formal.certificate_sha
    assert m.axioms == ["propext", "Classical.choice", "Quot.sound"]
    # The recorded command must be runnable from the bundle, not from a
    # checkout the reader may not have.
    assert m.verification_command == "bash verify_bundle.sh ."
    # AutoEIF's own commit matters: the proof depends on the generator too.
    assert m.autoeif_commit and m.autoeif_commit != ""


@lean_available
def test_bundle_hashes_match_the_bytes_on_disk(tmp_path):
    """A bundle edited after the fact must not re-verify."""
    r = _run(tmp_path)
    m = write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    root = tmp_path / "bundle"

    for name, recorded in m.files.items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        assert actual == recorded, f"{name} hash mismatch"

    # Tamper, and the mismatch must be detectable.
    cert = root / "certificate.lean"
    cert.write_text(cert.read_text() + "\n-- tampered\n")
    tampered = hashlib.sha256(cert.read_bytes()).hexdigest()
    assert tampered != m.files["certificate.lean"]


@lean_available
def test_reproduce_md_states_the_claim_and_the_command(tmp_path):
    r = _run(tmp_path)
    m = write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    text = (tmp_path / "bundle" / "REPRODUCE.md").read_text()

    assert m.candidate_sha256 in text
    assert m.certificate_sha256 in text
    assert m.statlean_rev in text
    assert m.lean_toolchain in text
    assert "sorryAx" in text          # the reader is told what would invalidate it
    assert "bash verify_bundle.sh ." in text
    # It must also say what the verdict does NOT mean.
    assert "does **not** mean" in text


def test_bundle_for_an_unverified_result_does_not_claim_a_proof(tmp_path):
    """No certificate ⟹ no certificate files, and REPRODUCE.md says so."""
    r = _run(tmp_path, skip_formal=True)
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    m = write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)

    assert not (tmp_path / "bundle" / "certificate.lean").exists()
    assert m.certificate_sha256 == ""
    assert m.axioms == []
    text = (tmp_path / "bundle" / "REPRODUCE.md").read_text()
    assert "No formal proof" in text
    assert "FORMALLY_VERIFIED" not in text.split("## What is claimed")[1].split("##")[0]


# --- portability: the bundle must work away from this checkout -----------
#
# The claim a bundle makes is not "we checked this" but "you can check it".
# That claim fails silently the moment the bundle references something only a
# person with an AutoEIF checkout has — a script under `lean/scripts`, a
# locally-built module, a path into the repository. These tests are the guard
# on it, and the reproduction script is exercised for real in
# `test_the_real_verifier_runs_the_real_driver_against_a_real_bundle` and
# `test_a_wheel_install_writes_a_bundle_that_re_verifies`.

@lean_available
def test_the_certificate_imports_nothing_from_the_checkout(tmp_path):
    """Every import must resolve against the pinned StatLean, nothing else.

    `AutoEIF.PsiDeriv` is the lemma set the linear routes depend on. It is
    *inlined* into the certificate precisely so the file travels; if it were
    ever imported instead, the bundle would only re-check on a machine that has
    this repository, which is the failure mode being designed out.
    """
    r = _run(tmp_path)
    write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    src = (tmp_path / "bundle" / "certificate.lean").read_text()

    imports = [ln.split()[1] for ln in src.splitlines()
               if ln.startswith("import ")]
    assert imports, "a certificate with no imports is not using StatLean at all"
    for module in imports:
        assert module.startswith(("StatLean.", "Mathlib.")), (
            f"certificate imports {module!r}, which is not a pinned external "
            f"module; a bundle may not depend on an AutoEIF checkout"
        )
    assert "import AutoEIF" not in src


@lean_available
def test_sha256sums_covers_the_bundle_and_is_checkable_by_sha256sum(tmp_path):
    """`sha256sum -c` must pass on an untouched bundle and fail on a touched one.

    Recorded in the ordinary tool's own format so integrity needs no JSON
    parser, no Python, and no trust in AutoEIF's own code.
    """
    import subprocess

    r = _run(tmp_path)
    m = write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    root = tmp_path / "bundle"

    listed = dict(
        reversed(line.split("  ", 1))
        for line in (root / "SHA256SUMS").read_text().splitlines() if line
    )
    assert set(listed) == set(m.files), "SHA256SUMS and the manifest disagree"
    # The ordinary tool: `sha256sum` on Linux, `shasum` on macOS.
    tool = ["sha256sum"] if shutil.which("sha256sum") else ["shasum", "-a", "256"]

    ok = subprocess.run([*tool, "-c", "SHA256SUMS"],
                        cwd=root, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr

    (root / "certificate.lean").write_text("-- tampered\n")
    bad = subprocess.run([*tool, "-c", "SHA256SUMS"],
                         cwd=root, capture_output=True, text=True)
    assert bad.returncode != 0, "a tampered bundle passed its own integrity check"


@lean_available
def test_the_manifest_names_the_theorem_so_the_axiom_audit_is_unambiguous(tmp_path):
    """A certificate prints axioms more than once. Say which line is the result.

    The linear routes inline the `AutoEIF.PsiDeriv` prelude, and the prelude
    audits its own lemmas — so `#print axioms` appears several times and the
    FIRST occurrence belongs to a lemma. A re-checker that read that line would
    report a lemma's axiom list as the certificate's: a clean-looking audit of
    the wrong statement, which is the failure mode this project is built
    around. Recording the theorem name removes the guess.
    """
    r = _run(tmp_path)
    m = write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)

    assert m.theorem, "the manifest must name the theorem it is a manifest for"
    assert m.theorem == r.formal.theorem
    src = (tmp_path / "bundle" / "certificate.lean").read_text()
    printed = [ln for ln in src.splitlines() if ln.startswith("#print axioms")]
    assert printed, "the certificate audits no axioms at all"
    short = m.theorem.rsplit(".", 1)[-1]
    assert any(short in ln for ln in printed), (
        f"no `#print axioms` for the headline theorem {m.theorem}; the bundle "
        f"names a theorem whose axioms are never reported"
    )


@lean_available
def test_the_shipped_verifier_reads_the_manifest_it_ships_with(tmp_path):
    """The bundled script must parse the bundled manifest.

    `verify_bundle.sh` reads the manifest with `sed`, deliberately, so that a
    reader needs only the tool doing the actual checking. That makes the
    manifest's *formatting* part of the contract, and this is where it is
    pinned: run the script far enough to print the claim, and require it to
    have recovered the real values.
    """
    import subprocess

    r = _run(tmp_path)
    m = write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    root = tmp_path / "bundle"

    # No Lean on PATH and no pinned bin => exits 3 (prerequisites missing),
    # after having printed everything it read from the manifest.
    env = {"PATH": "/usr/bin:/bin", "AUTOEIF_LEAN_BIN": "/nonexistent"}
    out = subprocess.run(["bash", "verify_bundle.sh", "."], cwd=root,
                         capture_output=True, text=True, env=env)
    assert out.returncode == 3, out.stdout + out.stderr
    assert m.statlean_rev in out.stdout
    assert m.lean_toolchain in out.stdout
    assert m.verdict in out.stdout
    assert "PREREQUISITES MISSING" in out.stdout
    # A missing toolchain is a failure, never a pass. Asserted on the
    # VERDICT, not on the token: the manifest's own reported dimensions
    # legitimately contain `axiom_audit=PASS` and
    # `symbolic_derivative_numeric_check=PASS`, and banning the substring
    # anywhere in stdout would flag the bundle for describing itself.
    assert "PASS:" not in out.stdout, "the verifier announced a pass"
    assert "FAILED" in out.stdout or "PREREQUISITES MISSING" in out.stdout
    # …and the reported block must say it is reported, so a human skimming for
    # "PASS" cannot mistake a claim for a check.
    assert "REPORTED by manifest.json" in out.stdout


def test_a_bundle_without_a_certificate_tells_the_verifier_there_is_nothing(tmp_path):
    """No certificate ⟹ exit 4 and an explicit "this is not a proof"."""
    import subprocess

    r = _run(tmp_path, skip_formal=True)
    write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    root = tmp_path / "bundle"

    out = subprocess.run(["bash", "verify_bundle.sh", "."], cwd=root,
                         capture_output=True, text=True)
    assert out.returncode == 4, out.stdout + out.stderr
    assert "NO CERTIFICATE" in out.stdout
    assert "never a proof" in out.stdout


def test_bundle_spec_round_trips(tmp_path):
    r = _run(tmp_path, skip_formal=True)
    write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    written = json.loads((tmp_path / "bundle" / "spec.json").read_text())
    assert ProblemSpec.from_dict(written).estimand.kind == "mean"


# ===========================================================================
# The portable verifier, exercised against synthetic Lean transcripts
# ===========================================================================
#
# `verify_bundle.sh` is the artifact a third party runs, so its own defects are
# defects in the only check that does not trust AutoEIF. Two are pinned here:
#
#   * Lean WRAPS a long `#print axioms` list across lines. The verifier
#     reassembles the record before comparing it with the allow-list: three
#     standard names fit on one line; a fourth — exactly the forbidden case —
#     wraps onto the continuation line and must still be compared. Shown
#     below: an audit without reassembly would PASS an artifact resting on
#     `Lean.ofReduceBool`.
#   * `grep -F "'$THEOREM'" | head -1` chose between two records claiming the
#     headline name. An ambiguous transcript is no answer, not a coin flip.
#
# Testing this needs a `lean`, but not a real one: the script discovers the
# binary through `AUTOEIF_LEAN_BIN`, so a shell stub that prints a fixture
# transcript exercises the real reassembly, the real allow-list and the real
# gates with no toolchain. The honest control matters as much as the attack — a
# fix that rejected wrapped *clean* certificates would be a different bug — so
# the wrapped three-axiom case is asserted to still pass.

VERIFIER = Path(__file__).resolve().parents[1] / "scripts" / "verify_bundle.sh"
AUDIT_DRIVER = (Path(__file__).resolve().parents[1]
                / "lean" / "audit" / "AuditDriver.lean")

#: A wrapped record, copied in shape from Lean's real output on
#: `AutoEIF.Contrast.isEfficientInfluenceFunction_linear_combination`.
WRAPPED_CLEAN = """'AutoEIF.Generated.autoeif_certificate' depends on axioms: [propext,
  Classical.choice, Quot.sound]
'AutoEIF.Generated.autoeif_certificate_binds_declared_statement' depends on axioms: [propext,
  Classical.choice, Quot.sound]
"""

#: The same shape with a fourth, forbidden axiom pushed onto the continuation
#: line — where a real one would land, because that is what makes the list long.
WRAPPED_FORBIDDEN = """'AutoEIF.Generated.autoeif_certificate' depends on axioms: [propext,
  Classical.choice, Quot.sound, Lean.ofReduceBool]
'AutoEIF.Generated.autoeif_certificate_binds_declared_statement' depends on axioms: [propext,
  Classical.choice, Quot.sound]
"""

UNWRAPPED_CLEAN = (
    "'AutoEIF.Generated.autoeif_certificate' depends on axioms: "
    "[propext, Classical.choice, Quot.sound]\n"
    "'AutoEIF.Generated.autoeif_certificate_binds_declared_statement' depends "
    "on axioms: [propext, Classical.choice, Quot.sound]\n"
)

#: Lean's other sentence: a declaration that rests on nothing. An empty list,
#: not a missing record.
NO_AXIOMS_AT_ALL = (
    "'AutoEIF.Generated.autoeif_certificate' does not depend on any axioms\n"
    "'AutoEIF.Generated.autoeif_certificate_binds_declared_statement' does not "
    "depend on any axioms\n"
)

#: Two records claiming the headline name.
AMBIGUOUS = UNWRAPPED_CLEAN + (
    "'AutoEIF.Generated.autoeif_certificate' depends on axioms: [propext]\n"
)

#: A record whose closing bracket never arrives.
TRUNCATED = (
    "'AutoEIF.Generated.autoeif_certificate' depends on axioms: [propext,\n"
    "  Classical.choice\n"
)

THEOREM = "AutoEIF.Generated.autoeif_certificate"
TOOLCHAIN = "leanprover/lean4:v4.29.1"

#: The shape `runner.type_witness` ACTUALLY emits: the witness is appended after
#: the namespace closes, so it carries its fully-qualified name.
#:
#: A witness declared short, inside the namespace, is a spelling the generator
#: never produces; `verify_bundle.sh` must match the fully-qualified spelling
#: or it reports "NO typed witness" on every bundle AutoEIF really writes. A
#: fixture written to match the check rather than the product tests the check
#: against itself.
CERT_WITH_WITNESS = """import StatLean.AsymptoticStatistics.Core.Hilbert
-- candidate sha256: {sha}
namespace AutoEIF.Generated
theorem autoeif_certificate : True := trivial
#print axioms autoeif_certificate
end AutoEIF.Generated

theorem AutoEIF.Generated.autoeif_certificate_binds_declared_statement :
    True :=
  @AutoEIF.Generated.autoeif_certificate

#print axioms AutoEIF.Generated.autoeif_certificate_binds_declared_statement
"""

#: The other legitimate spelling: declared short, inside the namespace. Nothing
#: forbids a route from emitting this, so the verifier must accept it too.
CERT_WITH_SHORT_WITNESS = """import StatLean.AsymptoticStatistics.Core.Hilbert
-- candidate sha256: {sha}
namespace AutoEIF.Generated
theorem autoeif_certificate : True := trivial
#print axioms autoeif_certificate
theorem autoeif_certificate_binds_declared_statement : True :=
  @autoeif_certificate
#print axioms autoeif_certificate_binds_declared_statement
end AutoEIF.Generated
"""

CERT_WITHOUT_WITNESS = """import StatLean.AsymptoticStatistics.Core.Hilbert
-- candidate sha256: {sha}
namespace AutoEIF.Generated
theorem autoeif_certificate : True := trivial
#print axioms autoeif_certificate
end AutoEIF.Generated
"""

FULL_SCOPE_DIMS = {
    "symbolic_derivative": "TRUSTED_COMPILER",
    "symbolic_derivative_numeric_check": "PASS",
    "candidate_representation": "PROVED",
    "tangent_connection": "DECLARED",
    "candidate_membership": "PROVED",
    "axiom_audit": "PASS",
    "functional_derivative_lean": "NONE",
    "lean_typechecked": True,
}


_RECORD = re.compile(
    r"'(?P<name>[^'\n]+)'\s+"
    r"(?:depends on axioms:\s*\[(?P<axioms>[^\]]*)\]"
    r"|does not depend on any axioms)", re.S)


def _kernel_agreeing_with(transcript: str) -> str:
    """The driver output a HONEST certificate would produce.

    Reassembled from the transcript so that "the kernel agrees" is the default
    for every existing fixture — those tests are about parsing wrapped records
    and ambiguous names, not about disagreement, and rewriting each one by hand
    would be an invitation to get one wrong and quietly weaken it.

    Tests that want the two sources to differ pass `kernel=` explicitly.
    """
    lines = []
    for m in _RECORD.finditer(transcript):
        axioms = (m.group("axioms") or "").replace("\n", " ")
        names = [a.strip() for a in axioms.split(",") if a.strip()]
        lines.append(f"AXIOMS {m.group('name')} {','.join(names)}".rstrip())
    return "".join(ln + "\n" for ln in lines)


def _fake_lean(tmp_path, transcript: str, kernel: str = None):
    """A `lean` playing BOTH roles the verifier needs.

    The script asks two different questions of two different things:

      * `lean -o … cert.lean`  — compile, and read what the CERTIFICATE says
        about its own axioms;
      * `lean --run AuditDriver.lean …` — ask the KERNEL the same question
        about the module that compile produced.

    Modelling them as separate outputs is what makes the interesting case
    testable without a toolchain: a certificate whose printed audit is clean
    while the kernel's is not. A stub that returned one string for both could
    not express the disagreement it is supposed to catch.
    """
    if kernel is None:
        kernel = _kernel_agreeing_with(transcript)
    d = tmp_path / "bin"
    d.mkdir(parents=True, exist_ok=True)
    (d / "lean").write_text(
        "#!/bin/bash\n"
        'if [ "$1" = "--version" ]; then\n'
        '  echo "Lean (version 4.29.1, commit deadbeef, Release)"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "--run" ]; then\n'
        "  cat <<'KERNEL_EOF'\n" + kernel + "KERNEL_EOF\n"
        "  exit 0\n"
        "fi\n"
        # A real `lean -o` produces the .olean, and the verifier checks it
        # is a regular file before copying it into the audit directory.
        'if [ "$1" = "-o" ]; then : > "$2"; fi\n'
        "cat <<'TRANSCRIPT_EOF'\n" + transcript + "TRANSCRIPT_EOF\n"
        "exit 0\n",
        encoding="utf-8")
    (d / "lean").chmod(0o755)
    return d


def _synthetic_bundle(root: Path, *, cert: str, scope_dims: dict,
                      certified: bool, type_checked: bool = True,
                      contract_version: int = SCOPE_CONTRACT_VERSION, include_driver: bool = True):
    """A minimal bundle with exactly the files the verifier reads."""
    root.mkdir(parents=True, exist_ok=True)
    cand_sha = hashlib.sha256(b"candidate").hexdigest()
    (root / "certificate.lean").write_text(cert.format(sha=cand_sha),
                                           encoding="utf-8")
    cert_sha = hashlib.sha256(
        (root / "certificate.lean").read_bytes()).hexdigest()
    files = {"certificate.lean": cert_sha}
    (root / "SHA256SUMS").write_text(
        "".join(f"{v}  {k}\n" for k, v in sorted(files.items())),
        encoding="utf-8")
    scope = dict(scope_dims)
    if certified:
        # A certified bundle records the binding its claim rests on (the rule
        # requires BOUND); tests of the refusals pass it explicitly.
        scope.setdefault("retained_derivative_binding", "BOUND")
    scope["notes"] = []
    scope["undischarged"] = []
    scope["certified_eif_relative_to_compiled_derivative"] = certified
    scope["contract_version"] = contract_version
    manifest = {
        "verdict": "FORMALLY_VERIFIED",
        "estimand": "Ψ(P) = E_P[Y]",
        "model": "nonparametric model on observation (Y)",
        "proof_route": "representer_full_tangent",
        "theorem": THEOREM,
        "autoeif_commit": "0" * 40,
        "statlean_rev": "1" * 40,
        "lean_toolchain": TOOLCHAIN,
        "mathlib_rev": "5e932f97dd25",
        "spec_sha256": "0" * 64,
        "candidate_sha256": cand_sha,
        "certificate_sha256": cert_sha,
        "axioms": ["propext", "Classical.choice", "Quot.sound"],
        "verification_command": "bash verify_bundle.sh .",
        "files": files,
        "proof_scope": scope,
        "certified_eif_relative_to_compiled_derivative": certified,
        "certificate_type_checked": type_checked,
        # Reported facts, consistent with `certified`: the rule that produced
        # the Boolean requires both, and the verifier refuses a manifest that
        # claims the certification with either one false.
        "candidate_bound": certified,
        "derivative_bound": certified,
        "elaboration_contained": True,
        "containment_mechanism": "bwrap user-namespace sandbox (fixture)",
        "type_witness_theorem": (THEOREM + "_binds_declared_statement"
                                 if type_checked else ""),
        "scope_contract_version": contract_version,
        "requires_pinned_build": [],
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8")
    (root / "verify_bundle.sh").write_text(
        VERIFIER.read_text(encoding="utf-8"), encoding="utf-8")
    (root / "verify_bundle.sh").chmod(0o755)
    # The real driver, not a placeholder. The stub `lean` never reads it, but
    # the verifier checks it is THERE, and a fixture that ships a stand-in would
    # stop noticing if the file were dropped from real bundles.
    if include_driver:
        (root / "AuditDriver.lean").write_text(
            AUDIT_DRIVER.read_text(encoding="utf-8"), encoding="utf-8")
    return root


def _verify(bundle: Path, lean_bin: Path):
    import subprocess

    env = {
        "PATH": "/usr/bin:/bin",
        "AUTOEIF_LEAN_BIN": str(lean_bin),
        # Non-empty so the script does not exit 3 for want of an olean path;
        # the stub `lean` never reads it.
        "LEAN_PATH": str(lean_bin),
        # These cases drive the verifier with a STUB `lean` to exercise axiom
        # record parsing, manifest cross-checks and refusal paths. None of that
        # is about elaboration containment, and the stub elaborates nothing --
        # but the verifier refuses to compile at all on a host without
        # bubblewrap, so on such a host every one of these tests would fail at
        # section 4 with "no elaboration containment on this host" instead of
        # reaching the behaviour it tests. Hosts without bwrap hit this; hosts
        # with bwrap do not.
        #
        # Opting out here is deliberate: the boundary has its own tests
        # (`test_containment.py`, `test_containment_symlink.py`) which assert
        # both that it stops an elaboration-time write and that the runner
        # refuses without it. This harness asserts something else.
        "AUTOEIF_ALLOW_UNCONTAINED": "1",
    }
    return subprocess.run(["bash", "verify_bundle.sh", "."], cwd=bundle,
                          capture_output=True, text=True, env=env)


def _case(tmp_path, transcript, *, kernel=None, **kw):
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True, **kw)
    return _verify(bundle, _fake_lean(tmp_path, transcript, kernel))


def test_the_verifier_accepts_an_honest_WRAPPED_axiom_list(tmp_path):
    """The control. A fix that rejects wrapped clean certificates is not a fix.

    Real certificates wrap: `AutoEIF.Contrast`'s theorem name is long enough
    that Lean breaks its three-axiom list across two lines.
    """
    out = _case(tmp_path, WRAPPED_CLEAN)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "2 axiom record(s)" in out.stdout
    assert "PASS: the Lean kernel re-accepted" in out.stdout


def test_relative_environment_paths_survive_bundle_verifier_chdir(tmp_path):
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    _fake_lean(tmp_path, WRAPPED_CLEAN)
    out = _verify(bundle, Path("../bin"))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "PASS: the Lean kernel re-accepted" in out.stdout


def _rebind(bundle: Path, binding, *, claim_compiled: bool,
            claim_template=None) -> None:
    """Edit a synthetic bundle's recorded binding and claims in place."""
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    scope = manifest["proof_scope"]
    if binding is None:
        scope.pop("retained_derivative_binding", None)
    else:
        scope["retained_derivative_binding"] = binding
    scope["certified_eif_relative_to_compiled_derivative"] = claim_compiled
    manifest["certified_eif_relative_to_compiled_derivative"] = claim_compiled
    if claim_template is not None:
        scope["certified_eif_relative_to_estimand_template"] = claim_template
        manifest["certified_eif_relative_to_estimand_template"] = claim_template
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True,
                               ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("binding", [None, "NOT_RECORDED", "REFUSED",
                                     "ESTIMAND_TEMPLATE_BY_DESIGN"])
def test_the_verifier_refuses_a_compiled_claim_without_a_BOUND_binding(
        tmp_path, binding):
    """Adversarial: full downstream dimensions plus a compiled-derivative claim,
    but the binding is absent, unrecorded, refused, or template. Only
    BOUND licenses the compiled-derivative certification."""
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    _rebind(bundle, binding, claim_compiled=True)
    _fake_lean(tmp_path, WRAPPED_CLEAN)
    out = _verify(bundle, tmp_path / "bin")
    assert out.returncode != 0, out.stdout + out.stderr
    assert "recomputed (compiled derivative): false" in out.stdout


def test_the_verifier_accepts_an_honest_template_bundle_as_template_only(tmp_path):
    """The control: a template-defined bundle that claims only the template
    interpretation passes, and is never recomputed as compiled-bound."""
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    _rebind(bundle, "ESTIMAND_TEMPLATE_BY_DESIGN", claim_compiled=False,
            claim_template=True)
    _fake_lean(tmp_path, WRAPPED_CLEAN)
    out = _verify(bundle, tmp_path / "bin")
    assert "recomputed (compiled derivative): false" in out.stdout
    assert ("recomputed (estimand template, separate interpretation): true"
            in out.stdout)
    assert "contradicts" not in out.stdout
    assert out.returncode == 0, out.stdout + out.stderr
    assert "TEMPLATE-DEFINED certification rule" in out.stdout
    assert "RELATIVE TO the compiled derivative" not in out.stdout


@pytest.mark.parametrize("flag", ["candidate_bound", "derivative_bound"])
def test_the_verifier_refuses_a_template_claim_with_an_unbound_flag(tmp_path, flag):
    """The template branch must be as strict as the compiled
    one. The pipeline never grants the template binding unless the kernel
    elaborated both bindings, so a manifest claiming it with either flag false
    overstates itself."""
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    _rebind(bundle, "ESTIMAND_TEMPLATE_BY_DESIGN", claim_compiled=False,
            claim_template=True)
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[flag] = False
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True,
                               ensure_ascii=False), encoding="utf-8")
    _fake_lean(tmp_path, WRAPPED_CLEAN)
    out = _verify(bundle, tmp_path / "bin")
    assert out.returncode != 0, out.stdout + out.stderr
    assert ("recomputed (estimand template, separate interpretation): false"
            in out.stdout)


def test_the_verifier_refuses_a_forged_top_level_template_claim(tmp_path):
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    _rebind(bundle, "REFUSED", claim_compiled=False)
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["certified_eif_relative_to_estimand_template"] = True
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True,
                               ensure_ascii=False), encoding="utf-8")
    _fake_lean(tmp_path, WRAPPED_CLEAN)
    out = _verify(bundle, tmp_path / "bin")
    assert out.returncode != 0, out.stdout + out.stderr
    assert "certified_eif_relative_to_estimand_template=true" in out.stdout


def test_the_verifier_refuses_a_template_claim_on_a_BOUND_bundle(tmp_path):
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    _rebind(bundle, "BOUND", claim_compiled=True, claim_template=True)
    _fake_lean(tmp_path, WRAPPED_CLEAN)
    out = _verify(bundle, tmp_path / "bin")
    assert out.returncode != 0, out.stdout + out.stderr
    assert "certified_eif_relative_to_estimand_template=true" in out.stdout


def test_a_forbidden_axiom_on_a_CONTINUATION_line_is_caught(tmp_path):
    """The bypass, reproduced and closed.

    `Lean.ofReduceBool` sits on the wrapped second line; without reassembly of the
    record it would never enter the allow-list comparison and the script would
    print PASS.
    """
    out = _case(tmp_path, WRAPPED_FORBIDDEN)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "Lean.ofReduceBool" in out.stdout
    assert "beyond Lean's three standard ones" in out.stdout
    assert "PASS:" not in out.stdout


def test_the_unwrapped_case_still_works(tmp_path):
    out = _case(tmp_path, UNWRAPPED_CLEAN)
    assert out.returncode == 0, out.stdout + out.stderr


def test_a_declaration_resting_on_no_axioms_is_an_empty_list_not_a_missing_one(tmp_path):
    """Lean says "does not depend on any axioms" in a different sentence.

    Matching only "depends on axioms" reported a legitimately axiom-free
    headline as "no #print axioms line", which is wrong in the direction of
    refusing honest work.
    """
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    # The manifest's recorded axioms must not then be asserted to reappear.
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["axioms"] = []
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8")
    out = _verify(bundle, _fake_lean(tmp_path, NO_AXIOMS_AT_ALL))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "2 axiom record(s)" in out.stdout


def test_two_records_for_the_headline_theorem_is_a_failure_not_a_choice(tmp_path):
    out = _case(tmp_path, AMBIGUOUS)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "ambiguous transcript" in out.stdout


def test_a_truncated_axiom_record_is_refused_rather_than_audited(tmp_path):
    out = _case(tmp_path, TRUNCATED)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "truncated" in out.stdout


# --- the manifest is a report, not evidence ------------------------------

def test_a_manifest_claiming_a_binding_the_artifact_lacks_is_refused(tmp_path):
    """A forged manifest, at the verifier.

    Every scope dimension is at its strongest and the Boolean recomputes to
    `true` — honestly, from the reported values. What the artifact does not
    contain is the typed witness, so the claim has no evidence behind it and
    the verifier refuses rather than announcing it.
    """
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITHOUT_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    out = _verify(bundle, _fake_lean(tmp_path, UNWRAPPED_CLEAN))
    assert out.returncode == 1, out.stdout + out.stderr
    assert "no\n      kernel-accepted typed witness" in out.stdout or \
           "kernel-accepted typed witness is present" in out.stdout


def test_a_manifest_boolean_that_contradicts_its_own_dimensions_is_refused(tmp_path):
    """Recomputation, as a check rather than as a comfort."""
    weakened = dict(FULL_SCOPE_DIMS, candidate_membership="UNVERIFIED")
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=weakened, certified=True)
    out = _verify(bundle, _fake_lean(tmp_path, UNWRAPPED_CLEAN))
    assert out.returncode == 1, out.stdout + out.stderr
    assert "recompute" in out.stdout


def test_an_unbound_artifact_is_announced_as_such_and_still_exits_zero(tmp_path):
    """An honest weak bundle: no witness, and the manifest does not claim one.

    This must PASS — the kernel really did accept the file — while announcing
    that nothing establishes which proposition was proved.
    """
    weak = dict(FULL_SCOPE_DIMS, lean_typechecked=False,
                candidate_representation="UNVERIFIED",
                tangent_connection="UNVERIFIED",
                candidate_membership="UNVERIFIED")
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITHOUT_WITNESS,
                               scope_dims=weak, certified=False,
                               type_checked=False)
    out = _verify(bundle, _fake_lean(tmp_path, UNWRAPPED_CLEAN))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "NO typed witness" in out.stdout
    assert "NOT a proof about the candidate at all" in out.stdout


def test_an_unknown_scope_contract_is_printed_but_not_interpreted(tmp_path):
    """An archived bundle must not be silently reread against a later contract."""
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True,
                               contract_version=1)
    out = _verify(bundle, _fake_lean(tmp_path, UNWRAPPED_CLEAN))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "does not" in out.stdout and "interpret" in out.stdout
    # It must not announce the strong reading off an uninterpretable payload.
    assert "formally certified" not in out.stdout.lower()


def test_the_result_separates_re_derived_evidence_from_reported_claims(tmp_path):
    out = _case(tmp_path, WRAPPED_CLEAN)
    assert "RE-DERIVED HERE:" in out.stdout
    assert "REPORTED, NOT VERIFIED HERE:" in out.stdout
    # What Lean does not check must be stated where the verdict is read.
    assert "psi -> dpsi is autoeif's symbolic" in out.stdout.lower()


def test_the_source_lint_says_it_is_lint(tmp_path):
    """`native_decide` leaves no trace in the source; only the audit sees it.

    Labelling the grep as the real check would let a wrapped axiom list walk
    past: the text is clean and only the kernel's answer shows the axioms.
    """
    out = _case(tmp_path, WRAPPED_CLEAN)
    assert "lint only" in out.stdout
    assert "axiom audit in section 4 is the real check" in out.stdout


# --- the audit does not take the certificate's word for it -------------
#
# Sections 1-4 above read output the certificate PRODUCED. That is the
# arrangement a dishonest certificate wants, and it is not hypothetical: a file
# that redefines `#print axioms` prints whatever it likes, and moving the
# command to a second file does not help, because importing an artifact makes
# its elaborator extensions active while the importing file is elaborated.
#
# `AuditDriver.lean` never imports the certificate; it loads the compiled module
# with `importModules` and walks `Lean.collectAxioms`. Section 4b of the verifier
# runs it and requires the two accounts to agree.
#
# Tested here with the kernel and the transcript supplied SEPARATELY, so the
# disagreement can be expressed. Note what the stub cannot show: that the real
# driver reads the real kernel correctly. That is exercised by the Lean-backed
# tests. What these tests establish is that the verifier ASKS, and that it acts
# on a mismatch instead of preferring whichever answer is convenient.

def test_a_certificate_that_lies_about_its_axioms_is_caught_by_the_kernel(tmp_path):
    """The whole point. Clean transcript, dirty kernel — must FAIL.

    This is what a forged `#print axioms` looks like from outside: the file
    says three standard axioms, and the environment it actually built rests on
    a fourth. A verifier that reads only the transcript would report PASS.
    """
    dirty = (
        f"AXIOMS {THEOREM} propext,Classical.choice,Quot.sound,Lean.ofReduceBool\n"
        f"AXIOMS {THEOREM}_binds_declared_statement "
        f"propext,Classical.choice,Quot.sound\n"
    )
    out = _case(tmp_path, UNWRAPPED_CLEAN, kernel=dirty)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "Lean.ofReduceBool" in out.stdout
    assert "beyond Lean's three standard ones" in out.stdout


def test_transcript_and_kernel_must_agree_even_when_both_are_permissible(tmp_path):
    """Neither side forbidden, but they differ — still a failure.

    Catching only FORBIDDEN axioms in the kernel would leave a certificate free
    to misdescribe itself in any direction that happens to stay inside the
    allow-list. A verifier that notices the contradiction and resolves it in
    the artifact's favour has not verified anything, so disagreement itself is
    the failure.
    """
    # Both sides are inside the allow-list, and the manifest's recorded axioms
    # are all present in the transcript — so every gate BEFORE 4b is satisfied
    # and the disagreement is the only thing left to catch. Choosing a fixture
    # that also broke an earlier check would have tested the earlier check.
    kernel_fewer = (
        f"AXIOMS {THEOREM} propext\n"
        f"AXIOMS {THEOREM}_binds_declared_statement "
        f"propext,Classical.choice,Quot.sound\n"
    )
    out = _case(tmp_path, UNWRAPPED_CLEAN, kernel=kernel_fewer)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "disagrees with the kernel" in out.stdout


def test_a_bundle_with_no_driver_cannot_be_verified_and_says_so(tmp_path):
    """Missing auditor ⟹ CANNOT VERIFY (3), never PASS.

    Exit 3, not 1: nothing is wrong with the proof, the bundle simply predates
    the trusted audit and cannot be checked to the current standard. There is
    deliberately no flag to continue without the driver — an option to skip the
    check would be taken, and the PASS would mean less than it appears to.
    """
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True,
                               include_driver=False)
    out = _verify(bundle, _fake_lean(tmp_path, UNWRAPPED_CLEAN))
    assert out.returncode == 3, out.stdout + out.stderr
    assert "CANNOT VERIFY" in out.stdout
    assert "no AuditDriver.lean" in out.stdout
    assert "RESULT: PASS" not in out.stdout


def test_an_audit_that_fails_to_run_is_a_failure_not_a_pass(tmp_path):
    """Fail closed. The driver erroring must not fall back to the transcript.

    The same rule the in-process runner follows: an audit that could not be
    performed is not an audit that came back clean. The temptation here is real
    — the transcript is right there and says the proof is fine.
    """
    d = tmp_path / "bin"
    d.mkdir(parents=True, exist_ok=True)
    (d / "lean").write_text(
        "#!/bin/bash\n"
        'if [ "$1" = "--version" ]; then\n'
        '  echo "Lean (version 4.29.1, commit deadbeef, Release)"\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$1" = "--run" ]; then\n'
        '  echo "ERROR declaration not found: nonsense"\n'
        "  exit 1\n"
        "fi\n"
        # A real `lean -o` produces the .olean, and the verifier checks it
        # is a regular file before copying it into the audit directory.
        'if [ "$1" = "-o" ]; then : > "$2"; fi\n'
        "cat <<'TRANSCRIPT_EOF'\n" + UNWRAPPED_CLEAN + "TRANSCRIPT_EOF\n"
        "exit 0\n",
        encoding="utf-8")
    (d / "lean").chmod(0o755)
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    out = _verify(bundle, d)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "kernel audit did not run" in out.stdout


def test_the_witness_is_confirmed_from_the_kernel_not_the_transcript(tmp_path):
    """The binding must rest on the declaration EXISTING, not on a printed line.

    `collectAxioms` answering about a name is evidence the declaration is in the
    environment — that it elaborated. A `#print axioms` record is only evidence
    that the file printed something, which is exactly the weaker fact the
    forgery exploits.
    """
    kernel_without_witness = f"AXIOMS {THEOREM} propext,Classical.choice,Quot.sound\n"
    out = _case(tmp_path, UNWRAPPED_CLEAN, kernel=kernel_without_witness)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "has no such declaration" in out.stdout


@lean_available
def test_the_real_verifier_runs_the_real_driver_against_a_real_bundle(tmp_path):
    """End to end, with an actual kernel. The stubs above cannot show this.

    Every other test of section 4b substitutes a shell script for `lean`, which
    proves the verifier ASKS the kernel and acts on the answer — but not that
    the question is well-formed. A wrong module name, a LEAN_PATH missing the
    audit directory, a driver that cannot find `lean` on PATH: each of those
    makes the real audit fail while every stub test still passes, and because
    the verifier fails closed, the symptom would be a correct bundle reported
    as unverifiable.

    So this runs the shipped script, on a bundle AutoEIF actually produced,
    with the pinned toolchain, and requires a PASS. It is slow — one full
    certificate compile plus one environment load — and it is the only test
    here whose failure would mean the trusted audit does not work at all.
    """
    import subprocess

    r = _run(tmp_path)
    assert r.verdict == Verdict.FORMALLY_VERIFIED
    write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    root = tmp_path / "bundle"

    env = {
        "PATH": f"{DEFAULT_CONFIG.lean_exe.parent}:/usr/bin:/bin",
        # AUTOEIF_LEAN_BIN is the DIRECTORY holding `lean`, for the verifier
        # script and for `formal/config.py` alike.
        "AUTOEIF_LEAN_BIN": str(DEFAULT_CONFIG.lean_exe.parent),
        "LEAN_PATH": DEFAULT_CONFIG.lean_path(),
        "HOME": str(tmp_path),
    }
    out = subprocess.run(["bash", "verify_bundle.sh", "."], cwd=root,
                         capture_output=True, text=True, env=env, timeout=1800)
    assert out.returncode == 0, out.stdout + out.stderr

    # The kernel was actually consulted, and agreed with the certificate.
    assert "Re-reading the axioms FROM THE KERNEL" in out.stdout
    assert "AGREES with the kernel" in out.stdout, out.stdout
    assert "no axiom outside" in out.stdout
    # And the binding rests on the kernel having the declaration.
    assert ("the kernel audited it" in out.stdout
            or "provably has the type" in out.stdout), out.stdout


def test_the_verifier_pins_the_driver_it_is_about_to_execute():
    """The pinned hash must be the hash of the driver in this repository.

    A constant that drifts from the file it names turns into a check that
    refuses every honest bundle — which is how a safety check gets deleted.
    Asserting it here means updating `AuditDriver.lean` without updating the pin
    fails loudly and immediately, in the cheapest test in the suite.
    """
    import re as _re

    expected = hashlib.sha256(AUDIT_DRIVER.read_bytes()).hexdigest()
    text = VERIFIER.read_text(encoding="utf-8")
    m = _re.search(r'EXPECTED_DRIVER_SHA256="([0-9a-f]{64})"', text)
    assert m, "verify_bundle.sh does not pin the driver it executes"
    assert m.group(1) == expected, (
        f"verify_bundle.sh pins {m.group(1)} but lean/audit/AuditDriver.lean "
        f"hashes to {expected}; the pin has drifted and every honest bundle "
        f"would be refused")

    # …and the bytes a bundle actually receives are those same bytes. Without
    # this the pin could agree with the checkout while `write_bundle` shipped
    # something else — the pin would then reject every bundle AutoEIF produces,
    # which is the failure mode that gets a check deleted rather than fixed.
    from autoeif.formal.runner import audit_driver_source

    shipped = audit_driver_source()
    assert shipped is not None, "no audit driver is reachable at all"
    assert hashlib.sha256(shipped.encode("utf-8")).hexdigest() == expected, (
        "the driver `write_bundle` ships is not the driver the verifier pins")


def test_a_doctored_driver_in_the_bundle_is_refused_before_it_runs(tmp_path):
    """The auditor is EXECUTED, so it cannot come from the bundle unchecked.

    Without the pin this is the shortest way past section 4b: ship a driver that
    prints a clean `AXIOMS` line for whatever it is asked about, and the kernel
    re-read becomes a re-read of the attacker's opinion. The forgery here is not
    subtle on purpose — the point is that nothing about it needs to be.
    """
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    (bundle / "AuditDriver.lean").write_text(
        "-- a driver that always agrees with whoever is holding it\n"
        "def main (args : List String) : IO UInt32 := do\n"
        "  for a in args.drop 1 do\n"
        "    IO.println s!\"AXIOMS {a} propext,Classical.choice,Quot.sound\"\n"
        "  return 0\n",
        encoding="utf-8")
    out = _verify(bundle, _fake_lean(tmp_path, UNWRAPPED_CLEAN))
    assert out.returncode == 1, out.stdout + out.stderr
    assert "not the auditor this script pins" in out.stdout


def test_the_witness_is_recognised_in_either_spelling(tmp_path):
    """Qualified or namespace-relative, both are real declarations.

    The qualified form is what the generator emits today and is covered by every
    other test through `CERT_WITH_WITNESS`; this pins the short form so a future
    tightening of the pattern cannot quietly stop accepting it.
    """
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_SHORT_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    out = _verify(bundle, _fake_lean(tmp_path, UNWRAPPED_CLEAN))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "the kernel audited it" in out.stdout


def test_a_similarly_named_theorem_is_not_mistaken_for_the_witness(tmp_path):
    """The optional namespace prefix must end at a `.`, not anywhere.

    Without that, `decoy_autoeif_certificate_binds_declared_statement` would
    satisfy the search and the binding would rest on a declaration nobody
    checked — the same substring-matching mistake that let `cert_decoy` shadow
    `cert` in the axiom audit.
    """
    decoy = CERT_WITH_WITNESS.replace(
        "theorem AutoEIF.Generated.autoeif_certificate_binds_declared_statement :",
        "theorem decoy_autoeif_certificate_binds_declared_statement :")
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=decoy,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    out = _verify(bundle, _fake_lean(tmp_path, UNWRAPPED_CLEAN))
    assert out.returncode == 1, out.stdout + out.stderr
    assert "kernel-accepted typed witness is present" in out.stdout


# ---------------------------------------------------------------------------
# The installed-wheel loop, run for real
#
# Everything above builds bundles from the checkout, where `bundle.py` finds
# `scripts/verify_bundle.sh` at `parents[2]` whether or not the wheel ships it.
# That is precisely the blind spot `tests/test_packaging_resources.py` exists
# for, and those tests answer it by SIMULATING an installed layout. This one
# does not simulate: it builds the wheel, installs it, generates a bundle with
# the installed package, and runs the bundle's own verifier over the result.
# ---------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]


def _index_reachable(host: str = "pypi.org", port: int = 443) -> bool:
    """Can this machine fetch the declared build backend?

    Asked so that a failed wheel build is classified honestly. `hatchling` is
    not installed in the test environment on purpose, so `pip wheel` has to
    fetch it. If it cannot be fetched, the loop below is impossible here and
    says so; if it CAN, then a build failure is a build failure and must not be
    written off as an environment problem.
    """
    try:
        with socket.create_connection((host, port), timeout=5):
            return True
    except OSError:
        return False


def _child_env() -> dict:
    """The environment an installed AutoEIF actually runs in.

    `PYTHONPATH` is stripped, and that single line is what makes this test mean
    anything: the suite runs with `PYTHONPATH=src`, so an inherited environment
    would put the CHECKOUT ahead of the installed package on `sys.path` and the
    whole loop would quietly measure the checkout again.
    """
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


_GENERATE = '''
import json, sys
from pathlib import Path

import autoeif
from autoeif.bundle import _checkout_verifier, write_bundle
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

out = Path(sys.argv[1])
SPEC = {"estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}}
s = ProblemSpec.from_dict(SPEC)
s.validate()
r = run(s, artifact_dir=out / "lean")
m = write_bundle(r, out / "bundle", spec_dict=SPEC, pdf=False)
print(json.dumps({
    "module": autoeif.__file__,
    "checkout_verifier": str(_checkout_verifier()),
    "checkout_verifier_exists": _checkout_verifier().exists(),
    "verdict": str(r.verdict),
    "command": m.verification_command,
    "autoeif_commit": m.autoeif_commit,
    # Carried back so a failed verdict is diagnosable from the assertion
    # message instead of requiring the loop to be re-run by hand.
    "formal_status": getattr(r.formal, "status", ""),
    "formal_reason": getattr(r.formal, "reason", ""),
    "formal_stderr": (getattr(r.formal, "stderr", "") or "")[-2000:],
}))
'''


@lean_available
@pytest.mark.slow
def test_a_wheel_install_writes_a_bundle_that_re_verifies(tmp_path):
    """Wheel → venv → bundle → `bash verify_bundle.sh .`, for real.

    WHAT THIS COVERS. A wheel is built from this checkout by the backend
    `pyproject.toml` declares; it is installed into a throwaway venv; a bundle
    is generated by THAT installation — asserted, not assumed: the child
    reports `autoeif.__file__` under the venv and reports that
    `bundle._checkout_verifier()` does not exist, so nothing in the bundle can
    have come from the source tree — and the bundle's own `verify_bundle.sh`
    is then run over it and must exit 0.

    That is the loop the force-include in `pyproject.toml` exists to make work.
    Without it, an installed AutoEIF would ship no verifier and record `bash
    lean/scripts/run_lean.sh …` instead: a path in the repository, not in the
    bundle. The other bundle tests cannot see this, because they all run from a
    checkout where the fallback resolves.

    WHAT THIS DOES NOT COVER.

    * The wheel is built from the working tree, not from a clean `git archive`,
      so uncommitted edits are packaged exactly as they sit on disk. This tests
      the packaging configuration, not the release tag.
    * The venv is created with `--system-site-packages`, so `sympy` and `numpy`
      come from the outer interpreter. Only `autoeif` itself is installed from
      the wheel; a genuinely empty environment with resolved dependencies is
      not exercised.
    * Lean, StatLean and mathlib come from this machine's pinned read-only
      trees. The point of the bundle is that a reader with those and NO AutoEIF
      checkout can re-check it; what is measured here is the "no AutoEIF
      checkout" half. A machine without the pinned Lean is not exercised —
      `@lean_available` skips instead, and `verify_bundle.sh` would exit 3.
    * The final step also depends on `verify_bundle.sh`'s
      `EXPECTED_DRIVER_SHA256` matching `lean/audit/AuditDriver.lean`. If the
      pin has drifted, this test fails at section 4b with "not the auditor this
      script pins" — that is the pin, not the packaging, and
      `test_the_verifier_pins_the_driver_it_is_about_to_execute` says so in a
      second rather than in minutes. Check that one first.
    * `autoeif_commit` is read with `git -C` from the installed location, so
      from a venv outside any repository it is `"unknown"` and the bundle is
      not tied to the code that produced it. That gap is a known limitation;
      this test asserts what actually happens rather than papering over it.
    """
    wheels = tmp_path / "wheels"
    build = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "-w", str(wheels)],
        cwd=str(REPO), capture_output=True, text=True, env=_child_env(),
        timeout=900)
    if build.returncode != 0:
        tail = (build.stdout + build.stderr)[-2000:]
        have_backend = (
            subprocess.run([sys.executable, "-c", "import hatchling"],
                           capture_output=True, env=_child_env()).returncode == 0)
        if have_backend or _index_reachable():
            pytest.fail(
                "the wheel could not be built even though the build backend "
                "was obtainable, so this is a packaging failure and not an "
                f"environment one:\n{tail}")
        pytest.skip(
            "`hatchling` is not installed here and no package index is "
            "reachable, so no wheel can be built on this machine. The "
            "installed-layout SIMULATION in tests/test_packaging_resources.py "
            f"still runs and still covers the resource lookup.\n{tail}")

    built = sorted(wheels.glob("autoeif-*.whl"))
    assert len(built) == 1, f"expected exactly one autoeif wheel, got {built}"

    venv = tmp_path / "venv"
    # `--system-site-packages` for sympy/numpy only; `autoeif` itself is
    # installed from the wheel below and shadows anything outside.
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages",
                    str(venv)], check=True, capture_output=True,
                   env=_child_env(), timeout=600)
    py = venv / "bin" / "python"
    # `--system-site-packages` exposes the BASE interpreter's packages, which
    # is not where sympy/numpy live when this suite itself runs from a venv
    # (uv's .venv). Expose the running interpreter's site-packages through a
    # .pth file as well: .pth entries are appended AFTER the new venv's own
    # site-packages, so the wheel-installed `autoeif` still shadows any
    # `autoeif` outside -- which the import-location control below asserts.
    import sysconfig
    child_site = subprocess.run(
        [str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        check=True, capture_output=True, text=True, env=_child_env()).stdout.strip()
    (Path(child_site) / "_autoeif_test_parent_site.pth").write_text(
        sysconfig.get_paths()["purelib"] + "\n", encoding="utf-8")
    install = subprocess.run(
        [str(py), "-m", "pip", "install", "--no-deps", "--no-index", "-q",
         str(built[0])],
        capture_output=True, text=True, env=_child_env(), timeout=900)
    assert install.returncode == 0, install.stdout + install.stderr

    script = tmp_path / "generate.py"
    script.write_text(_GENERATE, encoding="utf-8")
    gen = subprocess.run([str(py), str(script), str(tmp_path / "out")],
                         capture_output=True, text=True, cwd=str(tmp_path),
                         env=_child_env(), timeout=3600)
    assert gen.returncode == 0, gen.stdout + gen.stderr
    info = json.loads(gen.stdout.strip().splitlines()[-1])

    # The controls. Without these the loop could be measuring the checkout.
    assert str(venv) in info["module"], (
        f"the bundle was generated by {info['module']}, which is not the "
        f"installed package under {venv}")
    assert not info["checkout_verifier_exists"], (
        f"the checkout fallback {info['checkout_verifier']} resolved from the "
        f"installed layout, so this test cannot tell a shipped verifier from "
        f"a found one")
    assert info["verdict"] == Verdict.FORMALLY_VERIFIED, (
        f"{info['verdict']}: {info['formal_status']} — "
        f"{info['formal_reason']}\n{info['formal_stderr']}")

    bundle = tmp_path / "out" / "bundle"
    verifier = bundle / "verify_bundle.sh"
    assert verifier.is_file(), (
        "an installed AutoEIF wrote a bundle with no verifier in it; the "
        "`scripts/verify_bundle.sh` force-include in pyproject.toml is what "
        "prevents that")
    assert verifier.read_text(encoding="utf-8") == (
        REPO / "scripts" / "verify_bundle.sh").read_text(encoding="utf-8"), (
        "the shipped verifier is not the one in the checkout")
    assert info["command"] == "bash verify_bundle.sh .", (
        f"the recorded command is {info['command']!r}, which is not runnable "
        f"from inside the bundle")
    # Documented, not asserted away: outside a checkout there is no commit.
    assert (info["autoeif_commit"] == "unknown"
            or re.fullmatch(r"[0-9a-f]{40}(\+dirty)?", info["autoeif_commit"])), \
        info["autoeif_commit"]

    check = subprocess.run(["bash", "verify_bundle.sh", "."], cwd=str(bundle),
                           capture_output=True, text=True, env=_child_env(),
                           timeout=3600)
    assert check.returncode == 0, (
        f"the bundle an installed AutoEIF produced did not re-verify "
        f"(exit {check.returncode}):\n{check.stdout[-4000:]}\n{check.stderr[-2000:]}")
    assert "PASS: the Lean kernel re-accepted" in check.stdout, check.stdout[-4000:]



# --- emitted text derived from the bundle's own state --------------------------

def _dressed_bundle_result(tmp_path, *, candidate_bound: bool):
    """A real (formal-skipped) result dressed as kernel-accepted, with its
    certificate file inside the bundle directory under `lean/`, as the CLI's
    `--out-dir` lays it out. Needs no Lean."""
    from autoeif.formal.runner import LeanResult
    from autoeif.formal.scope import ProofScope

    r = _run(tmp_path, skip_formal=True)
    cert_dir = tmp_path / "bundle" / "lean"
    cert_dir.mkdir(parents=True)
    cert = cert_dir / "AutoEIFCertificate_test.lean"
    cert.write_text(f"import StatLean.AsymptoticStatistics.Core.NondominatedPathwise\n"
                    f"-- candidate {r.candidate_sha}\ntheorem t : True := trivial\n",
                    encoding="utf-8")
    r.formal = LeanResult(
        status="VERIFIED", theorem="AutoEIF.Generated.autoeif_certificate",
        artifact_path=str(cert), axioms=["propext"], candidate_bound=candidate_bound,
        certificate_sha=hashlib.sha256(cert.read_bytes()).hexdigest(),
        statlean_rev="1" * 40, lean_toolchain=TOOLCHAIN)
    r.proof_scope = ProofScope(
        symbolic_derivative_numeric_check="PASS", candidate_representation="PROVED",
        tangent_connection="STRUCTURAL", candidate_membership="PROVED", axiom_audit="PASS",
        functional_derivative_lean="NONE", lean_typechecked=True)
    r.verdict = Verdict.FORMALLY_VERIFIED
    return r


@pytest.mark.parametrize("candidate_bound", [True, False])
def test_reproduce_md_states_this_bundles_facts_and_lists_every_unhashed_file(
        tmp_path, candidate_bound):
    r = _dressed_bundle_result(tmp_path, candidate_bound=candidate_bound)
    root = tmp_path / "bundle"
    (root / "stray.txt").write_text("not written by the bundle\n", encoding="utf-8")
    m = write_bundle(r, root, spec_dict=MEAN_SPEC, pdf=False)
    text = (root / "REPRODUCE.md").read_text(encoding="utf-8")

    # The run's own copy of the certificate is hashed like every other file.
    assert m.files["lean/AutoEIFCertificate_test.lean"] == m.files["certificate.lean"]
    listed = {line.split("  ", 1)[1] for line in (root / "SHA256SUMS").read_text().splitlines()}
    assert listed == set(m.files)
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    unlisted = on_disk - listed
    assert unlisted == {"manifest.json", "REPRODUCE.md", "SHA256SUMS", "stray.txt"}
    for name in unlisted:
        assert f"`{name}`" in text, name
    assert "every file listed in manifest.json" in text
    assert "# every file in this bundle" not in text

    # No fixed counts and no claim about routes in general: the fact of THIS bundle.
    for stale in ("five links", "seven routes", "today", "honesty"):
        assert stale not in text, stale
    assert f"`candidate_bound: {'true' if candidate_bound else 'false'}`" in text
    assert "`lake build`" in text and "read-only and lake" not in text


def test_pinned_build_file_explains_itself_and_the_verifier_reads_only_modules(tmp_path):
    r = _dressed_bundle_result(tmp_path, candidate_bound=True)
    root = tmp_path / "bundle"
    m = write_bundle(r, root, spec_dict=MEAN_SPEC, pdf=False)
    lines = (root / "PINNED_BUILD_REQUIRED.txt").read_text(encoding="utf-8").splitlines()
    modules = [ln for ln in lines if ln.strip() and not ln.startswith("#")]
    assert modules == m.requires_pinned_build
    assert lines[0].startswith("# StatLean modules")
    reproduce = (root / "REPRODUCE.md").read_text(encoding="utf-8")
    assert "`PINNED_BUILD_REQUIRED.txt`" in reproduce

    # The verifier lists the modules, never the header.
    bundle = _synthetic_bundle(tmp_path / "synthetic", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    (bundle / "PINNED_BUILD_REQUIRED.txt").write_text(
        "# a comment line\n#\nStatLean.Example.Module\n\n", encoding="utf-8")
    out = _verify(bundle, _fake_lean(tmp_path, WRAPPED_CLEAN))
    assert "      StatLean.Example.Module" in out.stdout
    assert "a comment line" not in out.stdout
    (bundle / "PINNED_BUILD_REQUIRED.txt").write_text("# header only\n", encoding="utf-8")
    out = _verify(bundle, _fake_lean(tmp_path, WRAPPED_CLEAN))
    assert "prebuilt oleans suffice" in out.stdout
    assert "PREREQUISITE." not in out.stdout


def test_missing_prerequisites_say_what_ran_and_what_did_not(tmp_path):
    bundle = _synthetic_bundle(tmp_path / "bundle", cert=CERT_WITH_WITNESS,
                               scope_dims=FULL_SCOPE_DIMS, certified=True)
    empty = tmp_path / "no-lean"
    empty.mkdir()
    out = _verify(bundle, empty)
    assert out.returncode == 3, out.stdout
    assert "OK  1 file(s) match SHA256SUMS" in out.stdout
    assert "nothing was checked" not in out.stdout
    assert "the Lean re-check (sections 4-6) did not run" in out.stdout
    assert "not yet checked" not in out.stdout


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.org",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org"})


def test_autoeif_commit_records_clean_dirty_and_unknown(tmp_path):
    from autoeif.bundle import DIRTY_SUFFIX, _describe_commit, autoeif_commit

    assert autoeif_commit(tmp_path) == "unknown"          # not a git checkout
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "code.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "c")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    assert autoeif_commit(repo) == head
    # Changes outside the generating code (a bundle being regenerated) do not count.
    (repo / "examples").mkdir()
    (repo / "examples" / "out.json").write_text("{}\n")
    assert autoeif_commit(repo) == head
    (repo / "src" / "code.py").write_text("x = 2\n")
    assert autoeif_commit(repo) == head + DIRTY_SUFFIX
    assert "uncommitted changes" in _describe_commit(head + DIRTY_SUFFIX)
    assert "outside a git checkout" in _describe_commit("unknown")


@pytest.mark.parametrize("pdf,theorem", [(False, True), (False, False), (True, False)])
def test_every_pdf_document_the_bundle_writes_is_listed_in_sha256sums(tmp_path, pdf, theorem):
    """`theorem=True` without `pdf` writes theorem.pdf (or its error file) BEFORE SHA256SUMS, so it is listed;
    nothing the bundle wrote is left outside the sums."""
    r = _run(tmp_path, skip_formal=True)
    root = tmp_path / "bundle"
    m = write_bundle(r, root, spec_dict=MEAN_SPEC, pdf=pdf, theorem=theorem)
    listed = {line.split("  ", 1)[1] for line in (root / "SHA256SUMS").read_text().splitlines()}
    on_disk = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert on_disk - listed == {"manifest.json", "REPRODUCE.md", "SHA256SUMS"}
    assert listed == set(m.files)
    theorem_files = {"theorem.pdf", "theorem_pdf_error.txt"} & listed
    assert bool(theorem_files) is theorem
    assert bool({"report.pdf", "report_pdf_error.txt"} & listed) is pdf


def test_reproduce_md_of_a_bundle_without_a_certificate_has_no_certificate_steps(tmp_path):
    r = _run(tmp_path, skip_formal=True)
    write_bundle(r, tmp_path / "bundle", spec_dict=MEAN_SPEC, pdf=False)
    text = (tmp_path / "bundle" / "REPRODUCE.md").read_text()
    assert "ships no Lean certificate" in text and "exits `4`" in text
    for absent in ("## 3. Re-run the proof", "sha256sum certificate.lean", "you re-run the Lean kernel yourself",
                   "(no certificate)"):
        assert absent not in text, absent
