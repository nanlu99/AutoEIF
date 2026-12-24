"""``scripts/verify_bundle.sh`` on a ``lean-assist`` bundle, up to the point where Lean is needed.

The checks of section 1b (hashes, the statement/proof relation, the lint of the added text) run before any Lean is looked for, so
they are tested here without Lean: a verifier run with no ``lean`` on PATH stops with exit 3 (prerequisites missing) only after every
earlier check passed. The kernel part is in ``tests/test_lean_assist_lean.py``.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from lean_assist_support import FakeAccept, FakeLean, Router, good_script, spec_pair, system_result

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.lean_assist.run import LeanAssistRun, Options

ROOT = Path(__file__).resolve().parent.parent
BASH = shutil.which("bash") or "/bin/bash"


def edit_models_part(text: str) -> str:
    """``text`` with the hypothesis ``hpos2`` renamed in the model's part only (the frozen blocks stay as they are)."""
    head, sep, rest = text.partition("System candidate sha256")
    assert sep and "hpos2" in rest
    return head + sep + rest.replace("hpos2", "hpos9")


def make_bundle(tmp_path, *, prove=True):
    sp, raw = spec_pair("nonparametric_mean")

    def runner(confirm=None):
        return LeanAssistRun(sp, spec_raw=raw, out_dir=tmp_path / "out", provider=provider, system_runner=lambda s, d: system_result(),
                             compile_fn=FakeLean(), accept_fn=FakeAccept(), options=Options(max_rounds=3, toolchain="t", bundle=True),
                             confirm_sha=confirm, out=lambda m: None, log=lambda m: None, config=DEFAULT_CONFIG)
    provider = Router(good_script())
    first = runner().run()
    if prove:
        runner(first.report["llm_lean"]["statement"]["sha256"]).run()
    return tmp_path / "out" / "bundle"


def reseal(bundle: Path) -> None:
    """Make the hashes of an edited bundle consistent again, so that only the checks under test can object."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    for name in list(manifest["files"]):
        manifest["files"][name] = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
    manifest["statement_sha256"] = manifest["files"]["Statement.lean"]
    if (bundle / "Proof.lean").exists():
        manifest["proof_sha256"] = manifest["files"]["Proof.lean"]
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    sums = {n: hashlib.sha256((bundle / n).read_bytes()).hexdigest() for n in manifest["files"]}
    sums["manifest.json"] = hashlib.sha256((bundle / "manifest.json").read_bytes()).hexdigest()
    sums["REPRODUCE.md"] = hashlib.sha256((bundle / "REPRODUCE.md").read_bytes()).hexdigest()
    (bundle / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())))


def verify(bundle: Path):
    # no lean on the PATH and none named: the script must stop at the prerequisites, after the checks that need no Lean
    env = {"PATH": "/usr/bin:/bin", "HOME": str(bundle)}
    return subprocess.run([BASH, "verify_bundle.sh", "."], cwd=bundle, capture_output=True, text=True, env=env, timeout=120)


def test_an_intact_bundle_passes_every_check_that_needs_no_lean(tmp_path):
    out = verify(make_bundle(tmp_path))
    assert out.returncode == 3, out.stdout + out.stderr             # prerequisites: no lean
    text = out.stdout
    assert "LLM-ASSISTED RESULT: the statement in Statement.lean was written by a model" in text and "llm_lean status: PROVED" in text
    assert "NOT AN AUTOEIF CERTIFICATE" not in text.upper()
    assert "Statement.lean matches its recorded SHA-256" in text
    assert "Proof.lean equals Statement.lean outside the lemma block and the proof region" in text
    assert "the added text contains none of the forbidden constructs" in text
    assert "no `lean` binary" in text
    assert "certified" not in text.lower() and "FORMALLY_VERIFIED" not in text


def test_a_changed_headline_is_found_by_the_statement_proof_relation(tmp_path):
    b = make_bundle(tmp_path)
    p = b / "Proof.lean"
    p.write_text(p.read_text().replace("(hpos2 : P.real {ω | G ω = 1} < 1)", "(hpos2 : P.real {ω | G ω = 1} ≤ 1)"))
    reseal(b)
    out = verify(b)
    assert out.returncode == 1 and "differs from Statement.lean outside the lemma block and the proof region" in out.stdout


def test_a_forbidden_construct_in_the_added_text_is_found(tmp_path):
    b = make_bundle(tmp_path)
    p = b / "Proof.lean"
    p.write_text(p.read_text().replace("-- BEGIN PROVER LEMMAS\n", "-- BEGIN PROVER LEMMAS\naxiom cheat : False\n", 1))
    reseal(b)
    out = verify(b)
    assert out.returncode == 1 and "forbidden construct" in out.stdout


def test_a_sorry_in_a_comment_of_the_added_text_is_not_a_forbidden_construct(tmp_path):
    b = make_bundle(tmp_path)
    p = b / "Proof.lean"
    p.write_text(p.read_text().replace("-- BEGIN PROVER LEMMAS\n", "-- BEGIN PROVER LEMMAS\n-- no sorry here\n/- nor an axiom -/\n", 1))
    reseal(b)
    out = verify(b)
    assert out.returncode == 3 and "contains none of the forbidden constructs" in out.stdout


def test_an_edited_statement_without_its_hash_is_found(tmp_path):
    b = make_bundle(tmp_path)
    (b / "Statement.lean").write_text(edit_models_part((b / "Statement.lean").read_text()))
    out = verify(b)
    assert out.returncode == 1 and "does not match the hash recorded" in out.stdout + out.stderr


def test_a_statement_edited_with_its_hashes_resealed_still_has_to_match_the_proof(tmp_path):
    b = make_bundle(tmp_path)
    (b / "Statement.lean").write_text(edit_models_part((b / "Statement.lean").read_text()))
    reseal(b)
    out = verify(b)
    assert out.returncode == 1 and "differs from Statement.lean outside" in out.stdout


def test_a_bundle_without_a_proof_exits_4_and_names_the_status(tmp_path):
    out = verify(make_bundle(tmp_path, prove=False))
    assert out.returncode == 4 and "NO PROOF" in out.stdout and "STATEMENT_NOT_CONFIRMED" in out.stdout


def test_a_marker_missing_from_the_proof_is_found(tmp_path):
    b = make_bundle(tmp_path)
    p = b / "Proof.lean"
    p.write_text(p.read_text().replace("-- END PROOF\n", "", 1))
    reseal(b)
    out = verify(b)
    assert out.returncode == 1 and "marker" in out.stdout


def test_the_verifier_help_documents_the_bundle_kind():
    text = (ROOT / "scripts" / "verify_bundle.sh").read_text()
    assert "llm_lean_assist" in text and "an LLM-assisted result" in text
    assert "NOT an AutoEIF certificate" not in text
    # the exit-code block the interface snapshot pins is unchanged
    assert "#   0  the kernel re-accepted the certificate" in text and "#   4  the bundle ships no certificate" in text


@pytest.mark.parametrize("kind", ["certificate"])
def test_a_bundle_of_the_certificate_path_is_not_read_as_lean_assist(tmp_path, kind):
    b = make_bundle(tmp_path)
    manifest = json.loads((b / "manifest.json").read_text())
    manifest.pop("bundle_kind")
    (b / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    reseal(b)
    out = verify(b)
    assert "LLM-ASSISTED RESULT" not in out.stdout and "1b." not in out.stdout


def make_library_bundle(tmp_path, monkeypatch):
    import test_lean_assist_library as T
    from test_lean_assist_library import manifest, run_with_library

    from autoeif.formal import functional_codegen as fc
    from autoeif.lean_assist import library

    real = fc.proof_source
    monkeypatch.setattr(fc, "proof_source", lambda name: T.LIB_SOURCE if name == "Fake.lean" else real(name))
    lib = library.load_library(manifest()[0])
    T.PROVIDER = Router(good_script())
    first = run_with_library(tmp_path, lib, bundle=True).run()
    run_with_library(tmp_path, lib, confirm=first.report["llm_lean"]["statement"]["sha256"], bundle=True).run()
    return tmp_path / "out" / "bundle", lib


def test_the_library_block_is_checked_against_the_statement(tmp_path, monkeypatch):
    b, lib = make_library_bundle(tmp_path, monkeypatch)
    out = verify(b)
    assert out.returncode == 3 and "the frozen library block (AffineChain version 7) is in Statement.lean" in out.stdout, out.stdout
    # the block altered inside the statement and the proof, hashes resealed
    s = b / "Statement.lean"
    s.write_text(s.read_text().replace("theorem lib_trivial : (1 : Nat) = 1 := rfl", "theorem lib_trivial : (2 : Nat) = 2 := rfl"))
    p = b / "Proof.lean"
    p.write_text(p.read_text().replace("theorem lib_trivial : (1 : Nat) = 1 := rfl", "theorem lib_trivial : (2 : Nat) = 2 := rfl"))
    reseal(b)
    bad = verify(b)
    assert bad.returncode == 1 and "library block in Statement.lean is not the pinned one" in bad.stdout
