"""``lean-assist`` against the real Lean kernel (Lean-gated: the repository's ``lean_available`` pattern).

The replies are recorded model outputs (see ``tests/lean_assist_support.py``); no network, no key. Run on a node with
the pinned Lean environment (several minutes and several GB per compile)::

    REQUIRE_LEAN=1 python -m pytest tests/test_lean_assist_lean.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from lean_assist_support import (
    CANDIDATE_SHA,
    FakeAccept,
    FakeLean,
    Router,
    good_script,
    lemmas,
    proof_body,
    spec_pair,
    statement_part,
    system_result,
)

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.lean_assist import accept, lean_io, library, prompts, records
from autoeif.lean_assist.library import frozen_prelude
from autoeif.lean_assist.run import LeanAssistRun, Options
from autoeif.lean_assist.statement import (
    assemble_proof,
    assemble_statement,
    check_statement,
    dump_suffix,
    headline_dump,
    prelude_text,
    split_declarations,
)

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

TIMEOUT = 3000
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """The recorded statement compiled once, its headline type, and the recorded proof through the acceptance stage."""
    work = tmp_path_factory.mktemp("lean-assist-recorded")
    prelude = frozen_prelude()                    # the prelude and the shipped library block
    assert prelude.startswith(prelude_text()) and library.load_library().text in prelude
    statement = assemble_statement(statement_part(), prelude, CANDIDATE_SHA, prompts.PROMPT_VERSION)
    assert check_statement(statement, prelude) == []
    run = lean_io.compile_lean(statement + dump_suffix(statement), work / "stmt", config=DEFAULT_CONFIG, timeout=TIMEOUT)
    assert run.ran and run.returncode == 0, run.output[-2000:]
    assert lean_io.sorry_warnings(run.output) == 1 and not lean_io.errors(run.output)
    dump = headline_dump(run.output, statement)
    assert dump.startswith("@eif_certificate.{u_1} :")
    asm = assemble_proof(statement, split_declarations(lemmas()), proof_body())
    result = accept.accept(statement, asm.text, work / "accept", reference_dump=dump, timeout=TIMEOUT)
    return {"work": work, "statement": statement, "dump": dump, "asm": asm, "result": result, "prelude": prelude}


@lean_available
def test_the_recorded_proof_passes_the_acceptance_stage(recorded):
    res = recorded["result"]
    assert res.accepted, (res.reason, res.stages)
    assert [s["result"] for s in res.stages] == ["PASS", "PASS", "PASS"]
    assert set(res.axioms) <= lean_io.ALLOWED_AXIOMS and res.axioms
    assert res.runner_status == "VERIFIED" and res.contained


@lean_available
def test_the_recorded_statement_file_carries_the_library_and_a_prover_lemma_may_use_it(recorded, tmp_path):
    """The shipped library block is in the compiled statement file, and a lemma of the prover can call its lemmas."""
    from autoeif.lean_assist.statement import Chunk

    assert library.load_library().text in recorded["statement"]
    uses = Chunk("library_is_visible", "theorem library_is_visible {M : ℝ} (hM : 0 < M) :\n"
                 "    ∀ᶠ t : ℝ in nhds 0, |t| < 1 / M := AffChain.eventually_abs_lt_inv hM")
    asm = assemble_proof(recorded["statement"], split_declarations(lemmas()) + [uses], proof_body())
    res = accept.accept(recorded["statement"], asm.text, tmp_path, reference_dump=recorded["dump"], timeout=TIMEOUT)
    assert res.accepted, (res.reason, res.stages)
    assert set(res.axioms) <= lean_io.ALLOWED_AXIOMS


@lean_available
def test_a_change_inside_the_library_block_is_rejected_without_a_compile(recorded, tmp_path):
    lib = library.load_library()
    asm = recorded["asm"].text
    forged = asm.replace("theorem eventually_abs_lt_inv", "theorem eventually_abs_lt_inv_changed", 1)
    assert forged != asm and lib.text in recorded["statement"]
    res = accept.accept(recorded["statement"], forged, tmp_path, reference_dump=recorded["dump"], timeout=TIMEOUT)
    assert not res.accepted and "differs from the confirmed statement" in res.reason and res.runner_status == ""


@lean_available
def test_a_corrupted_proof_is_rejected(recorded, tmp_path):
    lines = proof_body().rstrip("\n").split("\n")
    broken = assemble_proof(recorded["statement"], split_declarations(lemmas()), "\n".join(lines[:-3]) + "\n")
    res = accept.accept(recorded["statement"], broken.text, tmp_path, reference_dump=recorded["dump"], timeout=TIMEOUT)
    assert not res.accepted
    assert res.runner_status in ("PROOF_FAILED", "REJECTED")


@lean_available
def test_a_modified_statement_is_rejected_without_a_compile(recorded, tmp_path):
    asm = recorded["asm"]
    weaker = asm.text.replace("(hpos2 : P.real {ω | G ω = 1} < 1)", "(hpos2 : P.real {ω | G ω = 1} ≤ 1)")
    assert weaker != asm.text
    res = accept.accept(recorded["statement"], weaker, tmp_path, reference_dump=recorded["dump"], timeout=TIMEOUT)
    assert not res.accepted and "differs from the confirmed statement" in res.reason
    assert res.runner_status == ""          # the runner was never asked


@lean_available
def test_a_dangling_prefix_command_in_the_lemma_block_is_rejected(recorded, tmp_path):
    chunks = split_declarations(lemmas())
    from autoeif.lean_assist.statement import Chunk

    tricky = assemble_proof(recorded["statement"], chunks + [Chunk("x", "open Real in")], proof_body())
    res = accept.accept(recorded["statement"], tricky.text, tmp_path, reference_dump=recorded["dump"], timeout=TIMEOUT)
    assert not res.accepted and "prefix command" in res.reason


@lean_available
def test_a_different_headline_type_is_rejected_by_the_fresh_compile(recorded, tmp_path):
    res = accept.accept(recorded["statement"], recorded["asm"].text, tmp_path,
                        reference_dump="@eif_certificate : something else", timeout=TIMEOUT)
    assert not res.accepted and "differs" in res.reason
    assert [s["result"] for s in res.stages][:2] == ["PASS", "PASS"]


EXAMPLE = ROOT / "examples" / "lean_assist" / "difference_of_conditional_means" / "spec.json"
KEY = "sk-SYNTHETIC-unit-test-key-0123456789abcdefNEVERREAL"


@lean_available
def test_the_system_gives_the_worked_example_no_certificate_but_a_candidate(tmp_path):
    """The premise of the documented example: the normal pipeline derives a candidate and has no proof route for it."""
    from autoeif.cli import _load_spec
    from autoeif.lean_assist import cli as lcli
    from autoeif.lean_assist import run as R

    spec = _load_spec(str(EXAMPLE), None)
    assert R.model_refusal(spec) is None
    result = lcli._system_runner(spec, tmp_path / "system")
    assert result.verdict in R.ELIGIBLE_VERDICTS and R.system_refusal(result) is None, result.verdict
    assert (tmp_path / "system" / "report.md").is_file()


@lean_available
def test_the_command_end_to_end_with_recorded_replies_and_the_bundle_verifier(tmp_path, monkeypatch):
    """The real pipeline, the real Lean, the real provider code against a loopback server that replays recorded model outputs."""
    from lean_assist_support import READING, SANITY_SOUND, fixture, kind_of, lean_block, proof_reply
    from test_assist_api_provider import FakeChatServer, _completion

    from autoeif.cli import main

    def respond(request):
        kind = kind_of(request["body"]["messages"][-1]["content"])
        text = {"statement": lean_block(statement_part()), "sanity": SANITY_SOUND, "reading": READING,
                "fidelity": fixture("fidelity.txt"), "proof": proof_reply(lemmas(), proof_body())}[kind]
        return 200, _completion(text), 0
    server = FakeChatServer(respond)
    try:
        monkeypatch.setenv("AUTOEIF_TEST_API_KEY", KEY)
        pf = tmp_path / "provider.json"
        pf.write_text(json.dumps({
            "config": {"provider": "openai_compatible_api", "requested_model": "served-model-1", "api_base_url": server.base_url,
                       "api_key_env": "AUTOEIF_TEST_API_KEY", "max_calls": 40, "max_prompt_bytes": 900000,
                       "max_output_bytes": 400000, "max_total_output_bytes": 4000000, "max_output_tokens": 4096},
            "paths": {"scratch_root": str(tmp_path / "scratch")}, "ledger": str(tmp_path / "ledger.jsonl")}))
        out = tmp_path / "out"
        argv = ["lean-assist", "--spec", str(EXAMPLE), "--provider-config", str(pf), "--out-dir", str(out), "--bundle",
                "--timeout", str(TIMEOUT)]
        assert main(argv) == 20                                   # the statement, not confirmed: no proof asked for
        assert [kind_of(r["body"]["messages"][-1]["content"]) for r in server.requests] == ["statement", "sanity", "reading", "fidelity"]
        report = json.loads((out / "report.json").read_text())
        sha = report["llm_lean"]["statement"]["sha256"]
        assert report["system"]["verdict"] in ("NUMERICALLY_VERIFIED_ONLY", "FORMAL_VERIFICATION_UNSUPPORTED")
        assert main(argv + ["--confirm-statement", sha]) == 0
        report = json.loads((out / "report.json").read_text())
        assert report["llm_lean"]["status"] == "PROVED" and report["llm_lean"]["confirmation"]["confirmed_by_person"] is True
        assert (out / "report.md").read_text().startswith(
            "# AutoEIF lean-assist report\n\n" + records.banner(records.PROVED, report["llm_lean"]["statement"]["sha256"]))
        assert report["llm_lean"]["acceptance"]["axioms"] == ["propext", "Classical.choice", "Quot.sound"]
        assert KEY.encode() not in b"".join(p.read_bytes() for p in out.rglob("*") if p.is_file())
        bundle = out / "bundle"
        tool = ["sha256sum"] if shutil.which("sha256sum") else ["shasum", "-a", "256"]   # Linux, macOS
        sums = subprocess.run([*tool, "-c", "SHA256SUMS"], cwd=bundle, capture_output=True, text=True)
        assert sums.returncode == 0, sums.stdout + sums.stderr
        verify = subprocess.run(["bash", "verify_bundle.sh", "."], cwd=bundle, capture_output=True, text=True, timeout=TIMEOUT)
        assert verify.returncode == 0, verify.stdout[-3000:] + verify.stderr[-1000:]
        assert "LLM-ASSISTED RESULT: the Lean kernel re-accepted the proof of the statement in Statement.lean" in verify.stdout
        assert "which a model wrote" in verify.stdout and "NOT AN AUTOEIF CERTIFICATE" not in verify.stdout
        assert "FORMALLY_VERIFIED" not in verify.stdout and "headline's elaborated type equals" in verify.stdout
        # a bundle whose proof was altered outside the regions, with its hashes made consistent again, fails
        tampered = tmp_path / "tampered"
        shutil.copytree(bundle, tampered)
        text = (tampered / "Proof.lean").read_text()
        (tampered / "Proof.lean").write_text(text.replace("(hpos2 : P.real {ω | G ω = 1} < 1)", "(hpos2 : P.real {ω | G ω = 1} ≤ 1)"))
        from test_lean_assist_bundle_verifier import reseal

        reseal(tampered)
        bad = subprocess.run(["bash", "verify_bundle.sh", "."], cwd=tampered, capture_output=True, text=True, timeout=TIMEOUT)
        assert bad.returncode == 1 and "outside the lemma block" in bad.stdout
        # a lemma that changes what the headline means is found by the elaborated-type comparison
        sneaky = tmp_path / "sneaky"
        shutil.copytree(bundle, sneaky)
        (sneaky / "headline-type.txt").write_text("@eif_certificate.{u_1} : not the recorded type\n")
        reseal(sneaky)
        bad = subprocess.run(["bash", "verify_bundle.sh", "."], cwd=sneaky, capture_output=True, text=True, timeout=TIMEOUT)
        assert bad.returncode == 1 and "elaborated type differs" in bad.stdout
    finally:
        server.close()


@lean_available
def test_a_frozen_library_block_goes_through_the_kernel_and_the_bundle_verifier(tmp_path, monkeypatch):
    """The statement file with a library block compiles, the recorded proof is accepted over it, and the bundle re-checks."""
    import test_lean_assist_library as T

    from autoeif.formal import functional_codegen as fc
    from autoeif.lean_assist import library

    real = fc.proof_source
    monkeypatch.setattr(fc, "proof_source", lambda name: T.LIB_SOURCE if name == "Fake.lean" else real(name))
    lib = library.load_library(T.manifest()[0])
    provider = Router(good_script())

    def run(confirm=None):
        sp, raw = spec_pair("nonparametric_mean")
        return LeanAssistRun(
            sp, spec_raw=raw, out_dir=tmp_path / "out", provider=provider, system_runner=lambda s, d: system_result(),
            compile_fn=lambda src, d, name: lean_io.compile_lean(src, d, config=DEFAULT_CONFIG, timeout=TIMEOUT, name=name),
            accept_fn=lambda stmt, text, wd, dump: accept.accept(stmt, text, wd, reference_dump=dump, timeout=TIMEOUT),
            options=Options(max_rounds=3, toolchain=DEFAULT_CONFIG.toolchain, bundle=True), config=DEFAULT_CONFIG,
            out=lambda m: None, log=lambda m: None, library=lib, use_library_manifest=False, confirm_sha=confirm)
    first = run().run()
    assert first.status == records.STATEMENT_NOT_CONFIRMED
    second = run(first.report["llm_lean"]["statement"]["sha256"]).run()
    assert second.status == records.PROVED, second.report["llm_lean"]
    bundle = tmp_path / "out" / "bundle"
    verify = subprocess.run(["bash", "verify_bundle.sh", "."], cwd=bundle, capture_output=True, text=True, timeout=TIMEOUT)
    assert verify.returncode == 0, verify.stdout[-3000:] + verify.stderr[-1000:]
    assert "frozen library block (AffineChain version 7)" in verify.stdout


@lean_available
def test_the_committed_library_signatures_are_what_lean_prints(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen_sigs", ROOT / "scripts" / "gen_lean_assist_signatures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text, failed = mod.generate()
    assert failed == []
    assert text == mod.signatures.SIGNATURES_PATH.read_text(encoding="utf-8")


def test_fake_helpers_are_importable_without_lean():
    assert FakeLean and FakeAccept and Router and good_script and spec_pair and system_result and os.path.isdir(ROOT)
