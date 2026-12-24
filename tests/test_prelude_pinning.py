"""Prelude pinning, without Lean (the Lean half is tests/test_prelude_pinning_lean.py).

What is decided here, without a compiler:

* generation records a pin for every prelude a certificate pastes, including a
  raw ``proof_source`` paste and the StatLean-complement blocks, through the
  ``Route`` hook, for any route class;
* the trusted REFERENCE source is rebuilt from the repository files and the
  recorded commands, refuses repository drift, and contains nothing of the
  certificate;
* the generated names the statement may name are the heads of the route's own
  binding equations and the named generated lemmas;
* a generated helper (F04's ``occDens``) is pinned with the commands before it
  and joins the reference from the generation-time record;
* the early text check refuses drift before the toolchain is consulted, and --
  stated plainly -- does NOT refuse a comment-wrapped prelude: that is the
  reference check's job, in the audit driver (Lean half).
"""
from __future__ import annotations

import pytest

from autoeif.formal import prelude_pin as pp
from autoeif.formal import routes as R
from autoeif.formal.functional_codegen import proof_source
from autoeif.formal.runner import bare_open_lines, check_artifact

THEOREM = "AutoEIF.Generated.autoeif_certificate"
PRELUDE = "TransportedMediation.lean"
LAW = "AutoEIF.TransportedMediation.TransportLaw"
EXPECTED = (f"∀ {{Ω : Type*}} [m₀ : MeasurableSpace Ω] (P : Measure Ω) "
            f"(h : {LAW} P), candidate P = hRepr P")
BINDINGS = ("∀ {Ω : Type*} [m₀ : MeasurableSpace Ω] (P : Measure Ω), "
            "hRepr P = fun _ => (0 : ℝ)",)
ANCHOR = "  held : HeldDefinitions κZ κM b u ubar v vbar\n"
TAIL = ("\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n\n"
        "theorem autoeif_certificate : True := trivial\n\n"
        "#print axioms autoeif_certificate\n\nend AutoEIF.Generated\n")


def _head() -> str:
    return ("/-\n  AUTOMATICALLY GENERATED (test fixture)\n-/\n" + R._IMPORTS
            + "import Mathlib.MeasureTheory.Integral.Prod\n" + R._OPENS + "\n")


def _cert():
    with pp.recording() as rec:
        block = pp.inline_prelude(PRELUDE, "strip_imports_and_axiom_prints")
    src = _head() + block + TAIL
    return src, pp.pin_source(src, rec)


def test_the_pin_describes_the_bytes_the_file_and_the_commands_before_it():
    src, (pin,) = _cert()
    assert pin.source == "lean/proofs/" + PRELUDE
    assert pin.transform == "strip_imports_and_axiom_prints"
    data = src.encode("utf-8")
    assert pp._sha(data[pin.offset:pin.offset + pin.length]) == pin.block_sha256
    assert pin.file_sha256 == pp._sha(proof_source(PRELUDE))
    assert pp._sha(pin.context) == pin.context_sha256
    assert pin.context.splitlines()[0].startswith("import ")
    assert "open MeasureTheory" in pin.context.splitlines()
    assert pp.PreludePin.from_dict(pin.to_dict()) == pin
    assert pp.prelude_violation(src, (pin,)) is None


def test_the_reference_is_the_repository_text_after_the_recorded_commands():
    src, pins = _cert()
    ref = pp.reference_source(pins)
    block = pp.TRANSFORMS["strip_imports_and_axiom_prints"](proof_source(PRELUDE), "")
    assert ref == pins[0].context + "\n" + block + ("" if block.endswith("\n") else "\n")
    # Nothing of the certificate: a tampered certificate gives the same reference.
    bad = src.replace(ANCHOR, ANCHOR + "  zz_vacuous : False\n", 1)
    assert pp.reference_source(pins) == ref and "zz_vacuous" not in ref and bad != src


def test_the_reference_refuses_repository_drift(monkeypatch):
    _, pins = _cert()
    real = pp.read_repository_source
    monkeypatch.setattr(pp, "read_repository_source",
                        lambda p: real(p).replace(ANCHOR, ANCHOR + "  extra : True\n"))
    with pytest.raises(pp.PreludePinError, match="has changed since"):
        pp.reference_source(pins)
    assert "has changed since" in pp.prelude_violation(_cert()[0], pins)


def test_the_reference_refuses_an_inconsistent_context():
    _, (pin,) = _cert()
    forged = pp.PreludePin(**{**pin.to_dict(), "context": pin.context + "\nopen Real"})
    with pytest.raises(pp.PreludePinError, match="inconsistent"):
        pp.reference_source((forged,))


@pytest.mark.parametrize("edit", ["field", "move"])
def test_the_early_text_check_refuses_drift_before_any_toolchain(edit, tmp_path):
    src, pins = _cert()
    bad = (src.replace(ANCHOR, ANCHOR + "  zz_vacuous : False\n", 1) if edit == "field"
           else src.replace(R._OPENS, R._OPENS + "open Real\n", 1))
    assert pp.prelude_violation(bad, pins).startswith(pp.DRIFT)
    res = check_artifact(bad, THEOREM, tmp_path / "t.lean", expected_type=EXPECTED,
                         candidate_binding=BINDINGS, prelude_pins=pins)
    assert res.status == "REJECTED" and res.reason.startswith(pp.DRIFT), res.to_dict()
    assert res.to_dict()["prelude_pins"] == [p.to_dict() for p in pins]


def test_the_text_check_does_not_see_a_comment_wrapped_prelude():
    """A text-only check accepts the honest block placed inside a block comment with a
    modified copy after it. The bytes at the pinned offset are still the repository's,
    so the TEXT check passes; the reference check in the audit driver is what refuses
    it (tests/test_prelude_pinning_lean.py)."""
    src, (pin,) = _cert()
    s = src.encode("utf-8")
    o, n = pin.offset, pin.length
    assert s[o - 2:o] == b"\n\n"
    blk = s[o:o + n]
    bad = s[:o - 2] + b"/-" + blk + b"-/\n" + blk.replace(
        ANCHOR.encode(), (ANCHOR + "  zz_vacuous : False\n").encode()) + s[o + n:]
    assert pp.prelude_violation(bad.decode("utf-8"), (pin,)) is None


def test_binding_heads_are_the_generated_names_the_equations_pin():
    heads = pp.binding_heads((
        "∀ {Ω : Type*} (P : Measure Ω) (hh : MemLp (hRepr P Y) 2 P), "
        "(candidate P Y hh).raw = fun ω => (∫ ω', Y ω' ∂P)",
        "∀ {Ω : Type*} (P : Measure Ω), hRepr P Y = fun ω => (Y ω)",
        "∀ {Ω : Type*} (P : Measure Ω) (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        "  deriv P Y hh T = (_root_.innerSL ℝ (hh.toLp (hRepr P Y)))",
        "∀ (X : Ω → ℝ), (hRepr1 P X, hRepr0 P X) = (fun ω => 1, fun ω => 0)",
        'referenceMeasure = "lebesgue"',
        "",
    ))
    assert heads == ["candidate", "hRepr", "deriv", "hRepr1", "hRepr0", "referenceMeasure"]
    assert pp.generated_names(THEOREM, ("hRepr P = 0",), ("T",)) == [
        "AutoEIF.Generated.hRepr", "AutoEIF.Generated.hRepr_memLp", "AutoEIF.Generated.T"]


def test_only_bare_open_lines_reach_the_driver():
    clean = ("open MeasureTheory\nopen scoped ENNReal InnerProductSpace\n"
             "open MeasureTheory in theorem zz : True := trivial\n"
             "  open Foo hiding bar\nopen Foo (bar)\nopen Foo renaming bar → baz\n")
    assert bare_open_lines(clean) == ["open MeasureTheory",
                                      "open scoped ENNReal InnerProductSpace"]


def test_a_raw_proof_source_paste_is_pinned_automatically():
    """The pattern of the routes written before `inline_prelude` existed (F03's
    MDP3Value route among them): read with `proof_source`, strip by hand."""
    with pp.recording() as rec:
        text = proof_source(PRELUDE)
        body = "\n".join(ln for ln in text.split("\n")
                         if not ln.startswith("import ") and not ln.startswith("#print axioms"))
    src = _head() + body + TAIL
    (pin,) = pp.pin_source(src, rec)
    assert pin.transform == "strip_imports_and_axiom_prints"
    assert pp.prelude_violation(src, (pin,)) is None


def test_an_unrecognised_paste_fails_generation():
    with pp.recording() as rec:
        text = proof_source(PRELUDE)
    pasted = "\n".join("  " + ln if ln.startswith("theorem") else ln
                       for ln in text.split("\n") if not ln.startswith("import "))
    with pytest.raises(pp.PreludePinError):
        pp.pin_source(_head() + pasted + TAIL, rec)


def test_a_block_present_twice_cannot_be_pinned():
    with pp.recording() as rec:
        block = pp.inline_prelude(PRELUDE, "strip_imports_and_axiom_prints")
    with pytest.raises(pp.PreludePinError):
        pp.pin_source(_head() + block + "\n" + block + TAIL, rec)


def test_every_route_class_pins_through_the_generation_hook():
    class LegacyStyle(R.Route):
        name = "prelude_pin_probe"

        def generate(self, spec, candidate):
            text = proof_source(PRELUDE)
            body = "\n".join(ln for ln in text.split("\n")
                             if not ln.startswith("import ")
                             and not ln.startswith("#print axioms"))
            return R.GeneratedArtifact(
                route=self.name, source=_head() + body + TAIL, theorem_name=THEOREM,
                module_name="Probe", assumptions=(), candidate_sha="",
                expected_type=EXPECTED)

    class Child(LegacyStyle):
        def generate(self, spec, candidate):
            return super().generate(spec, candidate)

    for route in (LegacyStyle(), Child()):
        art = route.generate(None, None)
        assert [p.source for p in art.prelude_pins] == ["lean/proofs/" + PRELUDE]
        assert pp.prelude_violation(art.source, art.prelude_pins) is None


def test_ext_blocks_are_pinned_through_the_inline_plan():
    from autoeif.formal.statlean_ext import inline_plan, module_relpath

    mod = "StatLean.AsymptoticStatistics.Efficiency.TangentSpaceClosure"
    with pp.recording() as rec:
        plan = inline_plan([mod])
    src = "import Mathlib\n" + plan.blocks + R._OPENS + "\n" + TAIL
    pins = pp.pin_source(src, rec)
    assert "lean/statlean_ext/" + module_relpath(mod) in {p.source for p in pins}
    assert all(p.transform == "statlean_ext_section" for p in pins)
    assert pp.prelude_violation(src, pins) is None
    ref = pp.reference_source(pins)
    assert ref.startswith("import Mathlib\n") and plan.blocks in ref
    bad = src.replace("\nsection\n", "\nsection\ntheorem zz : True := trivial\n", 1)
    assert pp.prelude_violation(bad, pins).startswith(pp.DRIFT)


def test_the_reference_is_compiled_only_when_the_statement_can_name_a_prelude():
    _, pins = _cert()
    assert pp.statement_names_a_prelude(pins, EXPECTED)
    assert not pp.statement_names_a_prelude(pins, "∀ (P : Measure Ω), True")


HELPER = ("/-- A generated helper. -/\n"
          "noncomputable def occDens (s : ℝ) : ℝ := s * 2\n")


def _cert_with_helper():
    with pp.recording() as rec:
        block = pp.inline_prelude(PRELUDE, "strip_imports_and_axiom_prints")
        helper = pp.pinned_generated(HELPER)
    src = (_head() + block + "\nnamespace AutoEIF.Generated\n\nvariable {Ω : Type*}\n\n"
           + helper + "\ntheorem autoeif_certificate : True := trivial\n\n"
           "end AutoEIF.Generated\n")
    return src, pp.pin_source(src, rec)


def test_a_generated_helper_is_pinned_with_the_commands_before_it():
    src, pins = _cert_with_helper()
    assert [p.transform for p in pins] == ["strip_imports_and_axiom_prints",
                                           pp.GENERATED_HELPER]
    prelude, helper = pins
    assert helper.source == "generated" and helper.text == HELPER
    assert pp._sha(src.encode("utf-8")[helper.offset:helper.offset + helper.length]) \
        == helper.block_sha256
    assert helper.context.startswith(prelude.context)
    assert helper.context.endswith("namespace AutoEIF.Generated\nvariable {Ω : Type*}")
    assert pp.prelude_violation(src, pins) is None
    assert pp.PreludePin.from_dict(helper.to_dict()) == helper


def test_a_generated_helper_joins_the_reference_after_its_recorded_commands():
    src, pins = _cert_with_helper()
    ref = pp.reference_source(pins)
    assert ref.endswith("namespace AutoEIF.Generated\nvariable {Ω : Type*}\n" + HELPER)
    # From the record, not from the certificate.
    bad = src.replace("s * 2", "s * 3", 1)
    assert bad != src and pp.reference_source(pins) == ref
    assert pp.prelude_violation(bad, pins).startswith(pp.DRIFT)
    forged = pp.PreludePin(**{**pins[1].to_dict(), "text": HELPER.replace("2", "3")})
    with pytest.raises(pp.PreludePinError, match="its own text"):
        pp.reference_source((pins[0], forged))


def test_the_f04_helper_is_emitted_through_the_pin():
    from autoeif.formal import discounted_value_codegen as dvc

    assert dvc.OCC_DENS.count("noncomputable def occDens") == 1
    with pp.recording() as rec:
        assert pp.pinned_generated(dvc.OCC_DENS) == dvc.OCC_DENS
    assert [r.block for r in rec.explicit] == [dvc.OCC_DENS]
