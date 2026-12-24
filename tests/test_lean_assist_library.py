"""The optional frozen library block of a ``lean-assist`` statement file (no Lean needed)."""
from __future__ import annotations

import hashlib
import json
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
from autoeif.lean_assist import accept, library, prompts, records, signatures
from autoeif.lean_assist import statement as S
from autoeif.lean_assist.run import LeanAssistRun, Options

LIB_SOURCE = """import Mathlib

namespace AutoEIF.AffineLib

/-- A frozen chain-rule stand-in. -/
theorem lib_trivial : (1 : Nat) = 1 := rfl

#print axioms lib_trivial

end AutoEIF.AffineLib
"""
SIGS = "@AutoEIF.AffineLib.lib_trivial : 1 = 1"


@pytest.fixture
def lib_files(monkeypatch):
    from autoeif.formal import functional_codegen as fc

    real = fc.proof_source
    monkeypatch.setattr(fc, "proof_source", lambda name: LIB_SOURCE if name == "Fake.lean" else real(name))
    return LIB_SOURCE


def manifest(**over):
    from autoeif.formal.prelude_pin import TRANSFORMS

    body = TRANSFORMS["strip_imports_and_axiom_prints"](LIB_SOURCE, "lean/proofs/Fake.lean")
    text = library.block_text("AffineChain", "7", "Fake.lean", body)
    m = {"name": "AffineChain", "version": "7", "lean_proofs_file": "Fake.lean", "transform": "strip_imports_and_axiom_prints",
         "block_sha256": hashlib.sha256(text.encode()).hexdigest(), "signatures_file": ""}
    m.update(over)
    return m, text


ROOT = Path(__file__).resolve().parent.parent
SHIPPED_SHA256 = "e592e88383580a58b1b513830eb983099a18f1bf34034640ef796c147a2a384c"


def shipped_context():
    lib = library.load_library()
    return lib, prompts.ProblemContext(
        '{"estimand": {}}', "plain reading", "Y_star - E[Y]", "Y^* - E[Y]", CANDIDATE_SHA, library_name=lib.name,
        library_version=lib.version, library_signatures=lib.signatures, library_usage=lib.usage, library_text=lib.text,
        library_stub=library.elided(lib))


def test_the_shipped_manifest_names_the_affine_path_chain_library():
    m = json.loads((Path(library.__file__).parent / "data" / "library_block.json").read_text())
    assert (m["name"], m["version"], m["lean_proofs_file"], m["transform"]) == (
        "AffinePathChain", "1", "AffinePathChain.lean", "affine_path_chain_library")
    assert m["signatures_file"] == "AffinePathChain.signatures.txt" and m["usage_file"] == "library_usage.txt"
    lib = library.load_library()
    assert lib is not None and lib.sha256 == m["block_sha256"] == SHIPPED_SHA256
    assert lib.text.startswith("/-! ## Library block `AffinePathChain` (version 1)") and lib.text.endswith("-- END LIBRARY BLOCK\n")
    assert library.frozen_prelude().startswith(S.prelude_text()) and library.frozen_prelude().endswith(lib.text)


def test_the_shipped_block_is_the_text_between_the_markers_of_the_proof_file():
    src = (ROOT / "lean" / "proofs" / "AffinePathChain.lean").read_text(encoding="utf-8")
    inner = src.split("-- BEGIN AFFINE PATH CHAIN LIBRARY\n", 1)[1].split("-- END AFFINE PATH CHAIN LIBRARY", 1)[0]
    lib = library.load_library()
    assert inner.strip("\n") in lib.text and "namespace AffChain" in lib.text and "end AffChain" in lib.text
    # nothing of the standalone file's own header, imports or prelude copy is in the block
    for absent in ("import Mathlib", "import StatLean", "namespace AutoEIF.PsiDeriv", "#print axioms", "AFFINE-PATH CHAIN LIBRARY:"):
        assert absent not in lib.text
    assert lib.text.count("-- END LIBRARY BLOCK") == 1 and S.LIBRARY_END in lib.text


def test_the_shipped_signatures_are_the_signature_file_of_the_library():
    lib = library.load_library()
    want = (ROOT / "lean" / "proofs" / "AffinePathChain.signatures.txt").read_text(encoding="utf-8").strip()
    assert lib.signatures == want and len(lib.signatures.splitlines()) == 78
    assert all(ln.startswith("theorem AffChain.") or ln.startswith("noncomputable def AffChain.") or ln.startswith("def AffChain.")
               for ln in lib.signatures.splitlines())
    assert not any(":= by" in ln for ln in lib.signatures.splitlines())


def test_the_usage_note_names_the_three_patterns_and_only_existing_lemmas():
    lib = library.load_library()
    for needle in ("hasDerivAt_cellMean_ite_affinePath", "HasDerivAt.fun_sum", "integral_eq_sum_fiber", "condCov",
                   "hasDerivAt_expectile_sInf_affinePath", "scoreU Y θ ω = expectileScore (3/4) (Y ω) θ", "P {ω | Y ω = τ₀} = 0"):
        assert needle in lib.usage, needle
    names = prompts.signature_names(lib.signatures)
    import re

    for ref in set(re.findall(r"\b(?:AffChain\.)?((?:hasDerivAt|integral|integrable|memLp|continuousAt|expectile|eventually)_[A-Za-z0-9_']+)", lib.usage)):
        assert "AffChain." + ref in names or ref == "integral_sub", ref          # `integral_sub` is Mathlib's


def test_the_prompts_show_the_library_by_signature_and_stay_under_the_prompt_limit():
    lib, ctx = shipped_context()
    prelude = library.frozen_prelude()
    stmt = S.assemble_statement(statement_part(), prelude, CANDIDATE_SHA, prompts.PROMPT_VERSION)
    assert S.check_statement(stmt, prelude) == []
    sp = prompts.statement_prompt(ctx, prelude)
    assert lib.text not in sp and library.elided(lib) in sp and "hasDerivAt_cellMean_ite_affinePath" in sp
    assert "LIBRARY BLOCK `AffinePathChain` (version 1" in sp and sp.count("theorem AffChain.hasDerivAt_cellMean_ite_affinePath") == 1
    for kind, text in (("statement", sp), ("repair", prompts.statement_repair_prompt(ctx, statement_part(), "x"))):
        assert len(text.encode()) < 200000 and "<<" not in text, kind
    pp = prompts.proof_prompt(prompts.show(stmt, ctx), headline="eif_certificate", round_no=1, max_rounds=20, max_output_tokens=32768,
                              toolchain="t", library_block=prompts.library_section(ctx), block_signatures=lib.signatures)
    assert lib.text not in pp and library.elided(lib) in pp and len(pp.encode()) < 200000
    # the general list and the library list share no identifier
    general = prompts.without_names(signatures.library_signatures(), prompts.signature_names(lib.signatures))
    assert prompts.signature_names(general).isdisjoint(prompts.signature_names(lib.signatures))
    assert len(signatures.library_signatures().splitlines()) == 195


def test_a_name_in_both_signature_lists_is_shown_once():
    both = "theorem AffChain.foo : True\n@Mathlib.bar : True"
    general = "@AffChain.foo : False\n@Mathlib.baz : True"
    assert prompts.signature_names(both) == {"AffChain.foo", "@Mathlib.bar".lstrip("@")}
    assert prompts.without_names(general, prompts.signature_names(both)) == "@Mathlib.baz : True"


def test_a_pinned_library_block_is_loaded_and_framed(lib_files):
    m, text = manifest()
    lib = library.load_library(m)
    assert lib is not None and lib.text == text and lib.sha256 == m["block_sha256"]
    assert lib.text.startswith("/-! ## Library block `AffineChain` (version 7)") and lib.text.endswith("-- END LIBRARY BLOCK\n")
    assert "import Mathlib" not in lib.text and "#print axioms" not in lib.text and "lib_trivial" in lib.text
    assert lib.record() == {"name": "AffineChain", "version": "7", "source": "Fake.lean", "sha256": lib.sha256}
    assert library.frozen_prelude(lib).startswith(S.prelude_text()) and library.frozen_prelude(lib).endswith(lib.text)


def test_a_library_file_that_changed_without_a_new_pin_is_refused(lib_files, monkeypatch):
    m, _ = manifest()
    from autoeif.formal import functional_codegen as fc

    monkeypatch.setattr(fc, "proof_source", lambda name: LIB_SOURCE + "\n-- edited\ntheorem x : True := trivial\n")
    with pytest.raises(library.LibraryError, match="changed without a new manifest"):
        library.load_library(m)
    for bad in (dict(version=""), dict(transform="nope"), dict(block_sha256="")):
        with pytest.raises(library.LibraryError):
            library.load_library({**m, **bad})


def frozen():
    return library.frozen_prelude(library.load_library(manifest()[0]))


def test_the_statement_file_is_prelude_library_header_and_part(lib_files):
    pre = frozen()
    text = S.assemble_statement(statement_part(), pre, CANDIDATE_SHA, prompts.PROMPT_VERSION)
    assert text.startswith(S.prelude_text()) and "lib_trivial" in text.split("System candidate sha256")[0]
    assert S.check_statement(text, pre) == []
    assert S.own_part(text, pre).startswith("/-! ## Statement:")
    # a model that repeats the prelude and the library block changes nothing
    assert S.assemble_statement(pre + "\n" + statement_part(), pre, CANDIDATE_SHA, prompts.PROMPT_VERSION) == text
    again = S.prelude_text() + "\n" + library.load_library(manifest()[0]).text + statement_part()
    assert S.assemble_statement(again, pre, CANDIDATE_SHA, prompts.PROMPT_VERSION) == text


def test_a_change_inside_the_library_block_fails_the_text_gate_and_the_prelude_check(lib_files):
    pre = frozen()
    st = S.assemble_statement(statement_part(), pre, CANDIDATE_SHA, prompts.PROMPT_VERSION)
    proof = S.assemble_proof(st, S.split_declarations(lemmas()), proof_body()).text
    assert accept.text_gate(st, proof) is None
    forged = proof.replace("theorem lib_trivial : (1 : Nat) = 1 := rfl", "theorem lib_trivial : False := sorry")
    assert forged != proof and "before the lemma block" in (accept.text_gate(st, forged) or "")
    assert S.check_statement(st.replace("lib_trivial", "lib_other", 1), pre) == ["the file does not start with the frozen prelude, byte for byte"]


def test_the_model_cannot_extend_the_library_namespace_by_name(lib_files):
    pre = frozen()
    part = statement_part().replace("noncomputable def psiFun", "def AutoEIF.PsiDeriv.extra := 1\nnoncomputable def psiFun")
    assert any("may not be extended" in p for p in S.check_statement(S.assemble_statement(part, pre, CANDIDATE_SHA, "v"), pre))


def run_with_library(tmp_path, lib, confirm=None, bundle=False):
    sp, raw = spec_pair("nonparametric_mean")
    return LeanAssistRun(sp, spec_raw=raw, out_dir=tmp_path / "out", provider=PROVIDER, system_runner=lambda s, d: system_result(),
                         compile_fn=FakeLean(), accept_fn=FakeAccept(), options=Options(max_rounds=3, toolchain="t", bundle=bundle),
                         confirm_sha=confirm, out=SAID.append, log=lambda m: None, config=DEFAULT_CONFIG, library=lib,
                         use_library_manifest=False)


PROVIDER = None
SAID: list = []


def test_the_run_pastes_the_library_into_the_statement_lists_its_signatures_and_bundles_it(tmp_path, lib_files, monkeypatch):
    global PROVIDER
    lib = library.load_library(manifest()[0])
    lib = library.LibraryBlock(lib.name, lib.version, lib.source, lib.text, lib.sha256, SIGS)
    PROVIDER = Router(good_script())
    SAID.clear()
    first = run_with_library(tmp_path, lib, bundle=True).run()
    assert first.status == records.STATEMENT_NOT_CONFIRMED
    saved = (tmp_path / "out" / "lean-assist" / "Statement.lean").read_text()
    assert saved.startswith(S.prelude_text()) and lib.text in saved
    stmt_prompt = PROVIDER.prompts[0]
    assert "LIBRARY BLOCK `AffineChain` (version 7" in stmt_prompt and SIGS in stmt_prompt
    st = first.report["llm_lean"]["statement"]
    assert st["library"] == lib.record() and first.report["llm_lean"]["statement"]["sufficient"] == "unclear"
    assert any("Frozen library block: AffineChain version 7" in line for line in SAID)
    assert "frozen library block: `AffineChain` version 7" in first.markdown
    second = run_with_library(tmp_path, lib, confirm=st["sha256"], bundle=True).run()
    assert second.status == records.PROVED
    assert "LIBRARY BLOCK `AffineChain`" in PROVIDER.prompts[-1] and SIGS in PROVIDER.prompts[-1]
    b = tmp_path / "out" / "bundle"
    assert (b / "Library.lean").read_text() == lib.text
    m = json.loads((b / "manifest.json").read_text())
    assert (m["library_name"], m["library_version"], m["library_sha256"]) == ("AffineChain", "7", lib.sha256)
    assert "Library.lean" in m["files"] and lib.sha256 in (b / "REPRODUCE.md").read_text()


def test_a_run_without_a_library_records_none(tmp_path):
    global PROVIDER
    PROVIDER = Router(good_script())
    out = run_with_library(tmp_path, None).run()
    assert out.report["llm_lean"]["statement"]["library"] is None
    first = run_with_library(tmp_path / "b", None, bundle=True).run()
    m = json.loads((tmp_path / "b" / "out" / "bundle" / "manifest.json").read_text())
    assert m["library_name"] == "" and m["library_sha256"] == "" and not (tmp_path / "b" / "out" / "bundle" / "Library.lean").exists()
    assert first.status == records.STATEMENT_NOT_CONFIRMED


def test_a_library_pin_failure_is_a_resource_exit(tmp_path, monkeypatch, lib_files):
    sp, raw = spec_pair("nonparametric_mean")
    m, _ = manifest(block_sha256="0" * 64)
    monkeypatch.setattr(library, "_manifest", lambda: m)
    run = LeanAssistRun(sp, spec_raw=raw, out_dir=tmp_path / "o", provider=Router(good_script()), system_runner=lambda s, d: system_result(),
                        compile_fn=FakeLean(), accept_fn=FakeAccept(), options=Options(), out=lambda x: None, log=lambda x: None)
    out = run.run()
    assert out.exit_code == records.EXIT_RESOURCE == 13
