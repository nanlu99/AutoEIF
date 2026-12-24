"""``lean-assist``: the system's own static checks, the file layout, the acceptance logic (no Lean, no model)."""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from lean_assist_support import CANDIDATE_SHA, lemmas, proof_body, statement_part

from autoeif.lean_assist import accept, prompts, signatures
from autoeif.lean_assist import statement as S
from autoeif.lean_assist.lean_io import (
    LeanRun,
    axioms_of,
    errors,
    format_errors,
    messages,
    sorry_warnings,
)

PRELUDE = S.prelude_text()


def stmt(part: str | None = None) -> str:
    return S.assemble_statement(part if part is not None else statement_part(), PRELUDE, CANDIDATE_SHA, prompts.PROMPT_VERSION)


def problems(part: str) -> list[str]:
    return S.check_statement(stmt(part), PRELUDE)


# --- the prelude and the file layout ---------------------------------------------------------------
def test_the_prelude_is_the_repositorys_own_copy_inlined_as_the_certificates_inline_it():
    from autoeif.formal.functional_codegen import proof_source
    from autoeif.formal.prelude_pin import psideriv_block

    block = psideriv_block(proof_source("PsiDeriv.lean"), condexp=False)
    assert PRELUDE.endswith(block)
    assert PRELUDE.startswith("import StatLean.AsymptoticStatistics.Core.EIF\nimport Mathlib\n")
    assert "namespace AutoEIF.PsiDeriv" in PRELUDE and "psiMean_hasDerivAt_affine" in PRELUDE


def test_the_statement_file_is_prelude_header_and_the_models_part():
    text = stmt()
    assert text.startswith(PRELUDE)
    assert S.own_part(text, PRELUDE).startswith("/-! ## Statement:")
    assert f"System candidate sha256: {CANDIDATE_SHA}" in text
    # a model that repeats the prelude, or the header, changes nothing
    assert stmt(PRELUDE + "\n" + statement_part()) == text
    assert S.assemble_statement(S.own_part(text, PRELUDE), PRELUDE, CANDIDATE_SHA, prompts.PROMPT_VERSION) == text


def test_the_recorded_statement_passes_the_static_checks():
    assert S.check_statement(stmt(), PRELUDE) == []


def test_a_changed_prelude_is_refused():
    changed = stmt().replace("affinePath_zero", "affinePath_nonzero", 1)
    assert S.check_statement(changed, PRELUDE) == ["the file does not start with the frozen prelude, byte for byte"]


@pytest.mark.parametrize("edit,expect", [
    (lambda p: p.replace("-- BEGIN PROVER LEMMAS\n", ""), "BEGIN PROVER LEMMAS"),
    (lambda p: p.replace("  sorry\n", "  sorry\n  sorry\n"), "exactly the single line `sorry`"),
    (lambda p: p.replace("  sorry\n", "  trivial\n"), "exactly the single line `sorry`"),
    (lambda p: p.replace("-- BEGIN PROVER LEMMAS\n", "-- BEGIN PROVER LEMMAS\nlemma x : True := trivial\n"), "must be empty"),
    (lambda p: p + "\ntheorem other : True := trivial\n", "only the headline theorem"),
    (lambda p: p.replace("theorem eif_certificate", "theorem renamed"), "exactly one `theorem eif_certificate`"),
    (lambda p: p.replace("noncomputable def psiFun", "axiom bad : False\nnoncomputable def psiFun"), "forbidden constructs"),
    (lambda p: p.replace("noncomputable def psiFun", "instance : Inhabited Nat := ⟨0⟩\nnoncomputable def psiFun"), "forbidden constructs"),
    (lambda p: p.replace("noncomputable def psiFun", "set_option pp.all true in\nnoncomputable def psiFun"), "forbidden constructs"),
    (lambda p: "import Lean\n" + p, "forbidden constructs"),
    (lambda p: p.replace("noncomputable def psiFun", "namespace AutoEIF.PsiDeriv\ndef zz := 1\nnoncomputable def psiFun"),
     "may not be extended"),
    (lambda p: p.replace("noncomputable def psiFun", "def AutoEIF.PsiDeriv.zz := 1\nnoncomputable def psiFun"), "may not be extended"),
    (lambda p: p.replace("HasDerivAt", "HasDerivWithinAt"), "required form"),
    (lambda p: p.replace("MemLp (phiCand P Y G) 2 P\n    ∧", "True\n    ∧"), "required form"),
])
def test_static_checks_refuse(edit, expect):
    got = problems(edit(statement_part()))
    assert got and any(expect in g for g in got), got


def test_resource_options_are_allowed_other_set_options_are_not():
    ok = statement_part().replace("/-- **Candidate EIF statement.**", "set_option maxHeartbeats 400000 in\n/-- **Candidate EIF statement.**")
    assert S.check_statement(stmt(ok), PRELUDE) == []
    bad = statement_part().replace("/-- **Candidate EIF statement.**", "set_option autoImplicit true in\n/-- **Candidate EIF statement.**")
    assert any("set_option autoImplicit" in g for g in problems(bad))


def test_the_lemma_block_must_come_before_the_theorem():
    p = statement_part()
    lem = "-- BEGIN PROVER LEMMAS\n-- END PROVER LEMMAS\n"
    moved = p.replace(lem, "")
    moved = moved.replace("  -- END PROOF", "  -- END PROOF\n\n" + lem)
    assert any("must come before" in g for g in problems(moved))


# --- reading the theorem ---------------------------------------------------------------------------
def test_headline_signature_lists_binders_and_the_conclusion():
    binders, concl = S.headline_signature(stmt())
    assert [b.kind for b in binders][:4] == ["implicit", "instance", "explicit", "instance"]
    assert [b.text for b in binders][5] == "(hY : Measurable Y)"
    assert [n for b in S.hypotheses(binders) for n in b.names] == ["hY", "hG", "hYL2", "hGbin", "hpos1", "hpos2"]
    assert concl.startswith("MemLp (phiCand P Y G) 2 P") and concl.endswith("(∫ ω, phiCand P Y G ω * s ω ∂P) 0")


def test_the_qualified_name_follows_namespaces():
    text = "namespace A.B\nsection\nend\ntheorem eif_certificate : True := trivial\n"
    assert S.qualified_headline(text) == "A.B.eif_certificate"
    assert S.qualified_headline("namespace A\nend A\ntheorem eif_certificate : True := trivial") == "eif_certificate"
    assert S.qualified_headline(stmt()) == "eif_certificate"


def test_the_headline_dump_is_cut_from_the_lean_output():
    s = stmt()
    out = "x.lean:3:0: warning: declaration uses 'sorry'\n@eif_certificate : ∀ (a : Nat),\n  a = a\n"
    assert S.headline_dump(out, s) == "@eif_certificate : ∀ (a : Nat),\n  a = a"
    assert S.headline_dump("nothing", s) == ""
    assert S.headline_dump("@eif_certificate.{u_1} : Foo\n  bar", s) == "@eif_certificate.{u_1} : Foo\n  bar"
    assert S.headline_dump("eif_certificate : Foo", s) == "eif_certificate : Foo"
    assert "set_option pp.all true in\n#check @eif_certificate" in S.dump_suffix(s)


# --- the regions -----------------------------------------------------------------------------------
def test_split_declarations_keeps_docstrings_attributes_and_modifiers_together():
    text = ("/-- A doc\nspanning lines. -/\nnoncomputable def a (x : Nat) : Nat := x\n\n"
            "@[simp] lemma b : True := trivial\n\nprivate lemma c : True := by\n  trivial\n\n"
            "set_option maxHeartbeats 400000 in\ntheorem d : True := trivial\n\n/-- doc -/\nlemma e : True := trivial")
    got = S.split_declarations(text)
    assert [c.name for c in got] == ["a", "b", "c", "d", "e"]
    assert got[0].text.startswith("/-- A doc") and got[3].text.startswith("set_option")
    assert S.declaration_names(text) == ["a", "b", "c", "d", "e"]


def test_assemble_proof_replaces_only_the_two_regions_and_reports_lines():
    s = stmt()
    asm = S.assemble_proof(s, S.split_declarations(lemmas()), proof_body())
    lines = asm.text.split("\n")
    assert S.outside_regions(asm.text) == S.outside_regions(s) or S.outside_regions(asm.text)[:2] == S.outside_regions(s)[:2]
    assert "lemma deriv_cm" in lines[asm.chunk_lines[-1][1] - 1] or "deriv_cm" in "\n".join(lines[asm.chunk_lines[-1][1] - 1:asm.chunk_lines[-1][1] + 3])
    assert lines[asm.proof_first_line - 1].strip().startswith("have hm1")
    assert asm.lemma_first_line == s.split("-- BEGIN PROVER LEMMAS")[0].count("\n") + 2
    assert S.region_texts(asm.text)["lemmas"].strip().startswith("noncomputable def uu")
    assert S.with_audit(asm.text, s).endswith("#print axioms eif_certificate\n")


def test_outside_regions_needs_every_marker_once():
    assert S.outside_regions("nothing") is None
    assert S.outside_regions(stmt()) is not None
    assert S.outside_regions(stmt() + "\n-- BEGIN PROOF\n") is None


def test_scope_commands_are_refused_in_the_added_text():
    for text in ("namespace Foo", "section", "end Foo", "open Real", "universe u", "variable (x : Nat)", "export Foo (bar)"):
        assert S.forbidden_hits(text, scope_commands=True), text
    assert not S.forbidden_hits("open Real in\nlemma a : True := trivial", scope_commands=True)
    assert not S.forbidden_hits("-- namespace\n/- end -/\nlemma a : True := trivial", scope_commands=True)
    assert S.forbidden_hits("lemma a : False := by sorry")
    assert S.forbidden_hits("lemma a : True := by native_decide")
    assert not S.forbidden_hits("lemma a : True := by trivial")


# --- the acceptance stage's own logic (the runner and the compile are doubles) ----------------------
class Runner:
    def __init__(self, status="VERIFIED", axioms=("propext", "Classical.choice", "Quot.sound"), contained=True, reason=""):
        self.status, self.axioms, self.contained, self.reason = status, list(axioms), contained, reason
        self.containment, self.stdout, self.stderr = "bwrap", "'eif_certificate' depends on axioms: [propext]\n", ""
        self.calls = []

    def __call__(self, source, theorem, path, **kw):
        self.calls.append((source, theorem, kw))
        return SimpleNamespace(status=self.status, axioms=self.axioms, contained=self.contained,
                               containment=self.containment, stdout=self.stdout, stderr=self.stderr, reason=self.reason)


def fresh(dump="@eif_certificate : T", axioms="propext, Classical.choice, Quot.sound", extra="", rc=0, status="RAN"):
    def compile_fn(source, d, name):
        out = extra + (f"'eif_certificate' depends on axioms: [{axioms}]\n" if axioms is not None else "") + dump + "\n"
        return LeanRun(status, rc, out, 0.1, True, "bwrap", "x" if status != "RAN" else "")
    return compile_fn


def good_proof():
    s = stmt()
    return s, S.assemble_proof(s, S.split_declarations(lemmas()), proof_body()).text


def test_acceptance_passes_with_a_verified_runner_and_a_clean_fresh_compile(tmp_path):
    s, p = good_proof()
    runner = Runner()
    res = accept.accept(s, p, tmp_path, reference_dump="@eif_certificate : T", compile_fn=fresh(), check=runner)
    assert res.accepted and [x["result"] for x in res.stages] == ["PASS", "PASS", "PASS"]
    source, theorem, kw = runner.calls[0]
    assert theorem == "eif_certificate" and source.endswith("#print axioms eif_certificate\n")
    assert kw["allow_resource_options"] is True
    assert set(kw) == {"config", "timeout", "allow_resource_options"}       # nothing else relaxed


@pytest.mark.parametrize("kw,why", [
    (dict(status="PROOF_FAILED", reason="Lean reported errors"), "Lean reported errors"),
    (dict(status="REJECTED", reason="the trusted audit found non-standard axioms"), "non-standard axioms"),
    (dict(axioms=("propext", "sorryAx")), "outside the allow-list"),
    (dict(status="UNAVAILABLE", reason="no containment"), "no containment"),
])
def test_acceptance_fails_when_the_runner_does_not_verify(tmp_path, kw, why):
    s, p = good_proof()
    res = accept.accept(s, p, tmp_path, reference_dump="@eif_certificate : T", compile_fn=fresh(), check=Runner(**kw))
    assert not res.accepted and why in res.reason
    assert res.unavailable == (kw.get("status") == "UNAVAILABLE")


def test_a_verified_but_uncontained_run_is_not_an_acceptance(tmp_path):
    s, p = good_proof()
    res = accept.accept(s, p, tmp_path, reference_dump="x", compile_fn=fresh(), check=Runner(contained=False))
    assert not res.accepted and res.unavailable and "not contained" in res.reason


@pytest.mark.parametrize("kw,why", [
    (dict(dump="@eif_certificate : OTHER"), "differs from the one of the confirmed statement"),
    (dict(extra="x.lean:5:0: warning: declaration uses 'sorry'\n"), "sorry"),
    (dict(extra="x.lean:5:0: error: boom\n", rc=1), "errors"),
    (dict(axioms="propext, Classical.choice, Quot.sound, myAxiom"), "outside the allow-list"),
    (dict(axioms=None), "printed no axioms"),
    (dict(dump=""), "could not be read"),
    (dict(status="TIMEOUT"), "x"),
])
def test_the_fresh_compile_can_still_reject(tmp_path, kw, why):
    s, p = good_proof()
    res = accept.accept(s, p, tmp_path, reference_dump="@eif_certificate : T", compile_fn=fresh(**kw), check=Runner())
    assert not res.accepted and why in res.reason
    assert [x["result"] for x in res.stages] == ["PASS", "PASS", "FAIL"]


def test_the_text_gate_reports_what_changed(tmp_path):
    s, p = good_proof()
    for old, new, where in (("(hpos2 : P.real {ω | G ω = 1} < 1)", "(hpos2 : P.real {ω | G ω = 1} ≤ 1)", "between"),
                            ("noncomputable def condMean01", "noncomputable def condMeanX", "before"),
                            ("Y ω * P.real", "Y ω + P.real", "before")):
        assert old in p
        bad = p.replace(old, new, 1)
        res = accept.accept(s, bad, tmp_path, reference_dump="x", compile_fn=fresh(), check=Runner())
        assert not res.accepted and "differs from the confirmed statement" in res.reason and where in res.reason, res.reason
    tail = p + "\ntheorem extra : True := trivial\n"
    assert "after the proof region" in (accept.text_gate(s, tail) or "")
    empty = S.assemble_proof(s, [], "sorry").text
    assert accept.text_gate(s, empty) == "the proof region is empty"


def test_the_text_gate_refuses_forbidden_text_and_dangling_prefix_commands():
    s = stmt()
    for lem in ("lemma a : True := by sorry", "namespace X\nlemma a : True := trivial\nend X", "instance : Inhabited Nat := ⟨0⟩",
                "open Real in", "lemma a : True := trivial\nset_option maxHeartbeats 1 in"):
        asm = S.assemble_proof(s, S.split_declarations(lem), "trivial")
        assert accept.text_gate(s, asm.text), lem
    ok = S.assemble_proof(s, S.split_declarations("open Real in\nlemma a : True := trivial"), "trivial")
    assert accept.text_gate(s, ok.text) is None


# --- Lean output parsing ---------------------------------------------------------------------------
OUT = ("Check.lean:10:2: error(lean.unknownIdentifier): Unknown identifier `foo`\n  hint\n"
       "Check.lean:30:0: warning: declaration uses 'sorry'\n"
       "'a.b' depends on axioms: [propext,\n  Classical.choice]\n'c' does not depend on any axioms\n")


def test_lean_messages_axioms_and_error_formatting():
    ms = messages(OUT)
    assert [(m.severity, m.line) for m in ms] == [("error", 10), ("warning", 30)]
    assert len(errors(OUT)) == 1 and sorry_warnings(OUT) == 1
    assert axioms_of(OUT, "a.b") == ["Classical.choice", "propext"] and axioms_of(OUT, "c") == [] and axioms_of(OUT, "zz") is None
    text = format_errors(OUT, [("LEMMAS", 5, 12), ("PROOF", 20, 25)])
    assert "(LEMMAS, line 6)" in text and "Unknown identifier" in text and "(file line 30)" in text
    assert "sorry" not in format_errors(OUT, [], include_sorry=False)
    assert len(format_errors("Check.lean:1:0: error: " + "y" * 9000, [])) <= 3100


# --- the prompts and the signatures ----------------------------------------------------------------
CTX = prompts.ProblemContext('{"estimand": {}}', "plain reading", "Y_star - E[Y]", "Y^* - E[Y]", CANDIDATE_SHA)


def test_prompts_are_filled_and_carry_the_binding_rules():
    p = prompts.statement_prompt(CTX, PRELUDE)
    assert "<<" not in p and "Y_star - E[Y]" in p and PRELUDE.rstrip() in p and "HYPOTHESIS SUFFICIENCY" in p
    assert "exactly one `sorry`" in p and "ONE ```lean fenced block" in p
    assert "A product of two L² functions is in general only in L¹" in p and "sufficiency check" in p
    assert "R3b" in p and "a docstring followed by `set_option` is a syntax error" in p and "`open scoped X` lines are allowed" in p
    assert "LIBRARY BLOCK" not in p                                  # no library block: no such section
    assert prompts.PROMPT_VERSION == "lean_assist_v4"
    q = prompts.sanity_prompt(CTX, statement_part())
    assert "a product of two L² functions is not" in q and "VERDICT: ok | counterexample" in q and "FIX:" in q
    assert "<<" not in prompts.reading_prompt(CTX, statement_part())
    f = prompts.fidelity_prompt(CTX, statement_part(), "r")
    assert "<<" not in f and "SUFFICIENT: yes | no | unclear" in f and "also answer \"not faithful\" if SUFFICIENT is no" in f
    r = prompts.statement_repair_prompt(CTX, statement_part(), "STATIC CHECKS FAILED")
    assert "STATIC CHECKS FAILED" in r and "TRUE as written" in r and "R3b" in r


def test_the_library_block_section_appears_only_with_a_library():
    lib = prompts.ProblemContext(CTX.spec_json, CTX.plain_reading, CTX.candidate_sympy, CTX.candidate_latex, CANDIDATE_SHA,
                                 library_name="AffineChain", library_version="3", library_signatures="@chain : True")
    for text in (prompts.statement_prompt(lib, PRELUDE), prompts.statement_repair_prompt(lib, statement_part(), "x")):
        assert "LIBRARY BLOCK `AffineChain` (version 3" in text and "@chain : True" in text
    proof = prompts.proof_prompt(stmt(), headline="eif_certificate", round_no=1, max_rounds=20, max_output_tokens=1, toolchain="t",
                                 library_block=prompts.library_section(lib))
    assert "@chain : True" in proof


def test_proof_prompt_states_the_accumulation_protocol():
    first = prompts.proof_prompt(stmt(), headline="eif_certificate", round_no=1, max_rounds=20, max_output_tokens=32768, toolchain="t")
    assert "round 1 of at most 20" in first and "Nothing is accepted yet" in first
    assert "```lemmas" in first and "```plan" in first and "```proof" in first and "ZERO\n   open lemmas" in first
    assert "BEFORE the docstring" in first and "`open scoped X` is fine" in first
    again = prompts.proof_prompt(stmt(), headline="eif_certificate", round_no=3, max_rounds=20, max_output_tokens=1000, toolchain="t",
                                 accepted=["lemma ok : True"], open_lemmas=["lemma ph : True := by sorry"],
                                 failed=["lemma bad : True := by\n  nope"], proof="exact foo", errors="error (PROOF block, line 1): x")
    assert "State after round 2" in again and "lemma ok : True   -- ACCEPTED" in again and "lemma ph : True := by sorry" in again
    assert "lemma bad" in again and "PROOF block, line 1" in again and "1000 tokens" in again
    assert prompts.parse_proof_reply("```lemmas\nA\n```\n```plan\nP\n```\n```proof\nB\n```") == {"lemmas": "A\n", "plan": "P\n", "proof": "B\n"}
    assert prompts.parse_proof_reply("nothing") == {"lemmas": None, "plan": None, "proof": None}
    with pytest.raises(ValueError):
        prompts.fill("<<a>> <<b>>", a="1")


def test_the_sanity_and_fidelity_verdicts_are_parsed_strictly():
    assert prompts.sanity_verdict("VERDICT: counterexample\nCONJUNCT: x") == "DEFECT"
    assert prompts.sanity_verdict("VERDICT: ok") == "SOUND" and prompts.sanity_verdict("the statement is fine") == "UNCLEAR"
    assert prompts.sanity_verdict("VERDICT: DEFECT") == "DEFECT" and prompts.sanity_verdict("VERDICT: sound") == "SOUND"
    text = "VERDICT: counterexample\nCONJUNCT: MemLp phi\nDETAILS: heavy tail\nFIX: assume L4"
    assert prompts.sanity_issue_text(text).startswith("CONJUNCT: MemLp phi") and "FIX: assume L4" in prompts.sanity_issue_text(text)
    assert prompts.fidelity_verdict("VERDICT: not faithful\n") == "not faithful" and prompts.fidelity_verdict("???") == "unclear"
    assert prompts.fidelity_sufficient("VERDICT: faithful\nSUFFICIENT: no\n") == "no" and prompts.fidelity_sufficient("x") == "unclear"


def test_the_library_signatures_are_type_signatures_without_proof_bodies():
    ids = signatures.identifiers()
    assert len(ids) == len(set(ids)) >= 100
    sigs = signatures.library_signatures().splitlines()
    assert sigs and all(ln.startswith("@") and " : " in ln for ln in sigs)
    assert not any(":= by" in ln or ":=" in ln.split(" : ", 1)[1].split("→")[0] and "fun" in ln.split(" : ", 1)[0] for ln in sigs)
    names = {ln.split(" : ", 1)[0][1:] for ln in sigs}
    for must in ("AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine", "HasDerivAt.div", "HasDerivAt.mul"):
        assert any(n.endswith(must) or n == must for n in names), must
    assert any("MemLp.mul" in n for n in names) and any("integral_finset_sum" in n for n in names)


def test_the_format_example_is_a_statement_of_the_required_form():
    ex = prompts.format_example()
    assert S.check_statement(S.assemble_statement(ex, PRELUDE, CANDIDATE_SHA, "v"), PRELUDE) == []
    assert not re.search(r"(?<![A-Za-z0-9])[A-Z][0-9]{2}[a-z]?(?![A-Za-z0-9])", ex)
