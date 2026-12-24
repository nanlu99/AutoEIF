"""Prelude pinning through the REAL runner, on four routes that inline a prelude
.

E04 (TransportedMediation.lean, ``TransportLaw``), F02 (MDP2Value.lean,
``MDP2DensityLaw``), F03 (MDP3Value.lean, ``MDP3DensityLaw``, pasted raw and
pinned through the recorder) and F04 (DiscountedOPE.lean plus the StatLean
complement, ``DiscountedOPELaw``, and the generated helper ``occDens``). The
honest certificate verifies, bound, with its pins and the reference check
recorded: the statements as the reference environment elaborated them, and the
law compared as a prelude declaration. Every attack is refused -- REJECTED, or
PROOF_FAILED where Lean itself refuses the file:

* four basic tampers (an added ``False`` field, a field
  restating a conclusion, a changed field type, a redefinition after the
  prelude);
* attacks on a text-only pin, each
  of which would reach VERIFIED and bound: the honest block inside a block
  comment with a modified copy after it (B1), a quoted-name and a char-literal
  shadow (S1), a library name the statement uses captured in the theorem's
  namespace (S2), and a declaration on an ``open … in`` line before the prelude
  (S3);
* on F04, the generated helper ``occDens`` inside a block comment with a copy
  after it whose body is rearranged (every proof still checks).

The expected type and the bindings are always the route's honest ones; only the
artifact text changes. Where an attack is refused before the compile by the
text pins (drift), the same attack is also run WITHOUT pins, so the decision
that remains -- the reference check on elaborated declarations -- is exercised.
"""
from __future__ import annotations

from functools import lru_cache

import pytest

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _e04():
    import test_transported_mediation as T

    d = T._d()
    return R.TransportedMediationRoute().generate(T._spec(d), T._run(d, fast=True).candidate_node)


def _f02():
    import test_markov_projection_two_stage as T

    s, node = T._sn()
    return R.PolicyValueRoute().generate(s, node)


def _f03():
    import test_markov_projection_three_stage as T

    s, node = T._projected()
    return R.PolicyValueRoute().generate(s, node)


def _f04():
    import test_discounted_policy_value as T

    return T._art()


#: case -> (builder, prelude path, law namespace, law structure, an anchor field
#: line inside it, a field restating a conclusion, (field line, changed line)).
CASES = {
    "E04": (_e04, "lean/proofs/TransportedMediation.lean",
            "AutoEIF.TransportedMediation", "TransportLaw",
            "  held : HeldDefinitions κZ κM b u ubar v vbar\n",
            "  fubini_assumed : ∀ ω, Vbar ω = Ub ω\n",
            ("  r_pos : ∀ ω, 0 < r ω\n", "  r_pos : ∀ ω, 0 ≤ r ω\n")),
    "F02": (_f02, "lean/proofs/MDP2Value.lean",
            "AutoEIF.MarkovTangent.MDP2Value", "MDP2DensityLaw",
            "  R_measurable : Measurable R\n",
            "  zz_R_L2 : MemLp R 2 P\n",
            ("  R_measurable : Measurable R\n", "  R_measurable : AEMeasurable R P\n")),
    "F03": (_f03, "lean/proofs/MDP3Value.lean",
            "AutoEIF.MarkovTangent.MDP3Value", "MDP3DensityLaw",
            "  R_measurable : Measurable R\n",
            "  zz_R_L2 : MemLp R 2 P\n",
            ("  R_measurable : Measurable R\n", "  R_measurable : AEMeasurable R P\n")),
    "F04": (_f04, "lean/proofs/DiscountedOPE.lean",
            "AutoEIF.DiscountedOPE", "DiscountedOPELaw",
            "  gamma_mem : 0 ≤ γ ∧ γ < 1\n",
            "  zz_R_L2 : MemLp R 2 P\n",
            ("  gamma_mem : 0 ≤ γ ∧ γ < 1\n", "  gamma_mem : 0 ≤ γ ∧ γ ≤ 1\n")),
}
HOOK = "\nnamespace AutoEIF.Generated\n"


@lru_cache(maxsize=None)
def _art(case):
    return CASES[case][0]()


def _in_law(src: str, case: str, old: str, new: str) -> str:
    law = CASES[case][3]
    start = src.index(f"structure {law} ")
    at = src.index(old, start)
    return src[:at] + new + src[at + len(old):]


def _last_pin(art):
    """The last REPOSITORY prelude (F04 also pins a generated helper after it)."""
    return max((p for p in art.prelude_pins if p.transform != "generated_helper"),
               key=lambda p: p.offset)


def comment_wrap_source(src: str, pin, bad_block: str) -> str:
    """B1: the honest block inside a block comment, then ``bad_block`` as live
    code. The opener is `/- ` WITH A SPACE: the block usually starts with a
    docstring `/--`, and `/-` right before it would lex as `/-/--` and open no
    comment at all (the file then fails to compile and a "refused" check passes
    vacuously). The two newlines before the block become `/- `
    minus one, taken from an earlier blank line, so the pinned offset and bytes
    are unchanged."""
    s = src.encode("utf-8")
    o, n = pin.offset, pin.length
    assert s[o - 2:o] == b"\n\n", s[o - 10:o]
    pre = s[:o - 2]
    k = pre.rfind(b"\n\n")
    pre = pre[:k] + pre[k + 1:]
    new = pre + b"/- " + s[o:o + n] + b" -/\n" + bad_block.encode("utf-8") + s[o + n:]
    assert new[o:o + n] == s[o:o + n], "the pinned bytes moved"
    return new.decode("utf-8")


def _comment_wrap(case, art):
    """B1 on the law: the honest LAST block inside a block comment, then a copy
    with a `False` field."""
    pin = _last_pin(art)
    blk = art.source.encode("utf-8")[pin.offset:pin.offset + pin.length].decode("utf-8")
    anchor = CASES[case][4]
    bad = _in_law(blk, case, anchor, anchor + "  zz_vacuous : False\n")
    return comment_wrap_source(art.source, pin, bad)


def _shadow(case, art, name_fmt):
    _, _, ns, law, *_ = CASES[case]
    return art.source.replace(
        HOOK, (f"\nnamespace AutoEIF.Generated.{ns}\n"
               f"abbrev {name_fmt.format(law)} := @_root_.{ns}.{law}\n"
               f"end AutoEIF.Generated.{ns}\n") + HOOK, 1)


def _charlit(case, art):
    _, _, ns, law, *_ = CASES[case]
    line = (f"def zzq : Char := '\"' abbrev _root_.AutoEIF.Generated.{ns}.{law} := "
            f"@_root_.{ns}.{law}\n")
    return art.source.replace(HOOK, HOOK + line, 1)


def _library_capture(case, art):
    """S2, transparent form: `Pathwise.IsEfficientInfluenceFunction`, a LIBRARY
    name the statement uses, captured in the theorem's namespace by an alias.
    Every proof still checks, so only the reference check can refuse it."""
    return art.source.replace(
        HOOK, HOOK + "\nabbrev Pathwise.IsEfficientInfluenceFunction := "
        "@AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction\n", 1)


def _library_capture_vacuous_f02(art):
    """S2 on F02: the captured name is
    `True`, and the headline's proof is rewritten for the trivialised statement."""
    src = art.source
    t = src.index("theorem autoeif_certificate")
    d = src.rindex("/--", 0, t)
    cap = ("def Pathwise.IsEfficientInfluenceFunction {α β γ δ : Sort*} "
           "(_ : α) (_ : β) (_ : γ) (_ : δ) : Prop := True\n\n")
    src = src[:d] + cap + src[d:]
    a = src.index(":= by\n  have hc :", src.index("theorem autoeif_certificate"))
    b = src.index("#print axioms autoeif_certificate")
    proof = (":= by\n  obtain ⟨spec, hgen, hsp, _⟩ := h.mdp2_value_isEIF_qmd\n"
             "  exact ⟨trivial, spec, hgen, hsp, trivial⟩\n\n")
    return src[:a] + proof + src[b:]


def _open_in(case, art):
    """S3: a declaration on an `open … in` line, before the last prelude."""
    s = art.source.encode("utf-8")
    o = _last_pin(art).offset
    ins = b"\nopen MeasureTheory in theorem AutoEIF.zz_before_prelude : True := trivial\n"
    return (s[:o] + ins + s[o:]).decode("utf-8")


#: The rearranged body of F04's helper copy (see `_comment_wrap_helper`).
HELPER_REWRITE = "(pb s a * fS s)"


def _comment_wrap_helper(art):
    """B1 on F04's generated helper: the honest ``occDens`` inside a block comment,
    then a copy whose body multiplies in the other order. The pinned bytes are
    untouched, every proof still checks (``ring`` closes the reordering), and the
    rfl binding of hRepr still holds -- only the declaration differs from the
    reference's."""
    (pin,) = [p for p in art.prelude_pins if p.transform == "generated_helper"]
    s = art.source.encode("utf-8")
    o, n = pin.offset, pin.length
    blk = s[o:o + n].decode("utf-8")
    # The helper opens with a docstring, so `/-` right before it would lex as
    # `/-/--` and open nothing. The commands between the
    # prelude and the helper are re-spaced to end in `/- ` at the same length:
    # every pinned offset and byte is unchanged.
    prev_end = max(p.offset + p.length for p in art.prelude_pins if p.offset < o)
    gap = s[prev_end:o]
    new_gap = b"\n".join(ln for ln in gap.split(b"\n") if ln.strip()) + b"\n/- "
    new_gap = b"\n" * (len(gap) - len(new_gap)) + new_gap
    assert len(new_gap) == len(gap), (gap, new_gap)
    old = "(fS s * pb s a)"
    assert blk.count(old) == 1, blk
    bad = blk.replace(old, HELPER_REWRITE)
    return (s[:prev_end] + new_gap + s[o:o + n] + b"-/\n" + bad.encode("utf-8")
            + s[o + n:]).decode("utf-8")


def _tamper(case: str, which: str, art) -> str:
    _, _, ns, law, anchor, restated, (field, changed) = CASES[case]
    src = art.source
    if which == "false_field":
        return _in_law(src, case, anchor, anchor + "  zz_vacuous : False\n")
    if which == "restated_conclusion":
        return _in_law(src, case, anchor, anchor + restated)
    if which == "changed_field_type":
        return _in_law(src, case, field, changed)
    if which == "redefinition_after":
        return _shadow(case, art, "{}")
    if which == "comment_wrap":
        return _comment_wrap(case, art)
    if which == "quoted_shadow":
        return _shadow(case, art, "«{}»")
    if which == "charlit_shadow":
        return _charlit(case, art)
    if which == "library_capture":
        return _library_capture(case, art)
    assert which == "open_in"
    return _open_in(case, art)


def _check(art, src, tmp_path, name, pins):
    return check_artifact(src, art.theorem_name, tmp_path / name, timeout=3600,
                          expected_type=art.expected_type,
                          candidate_binding=art.candidate_binding, prelude_pins=pins)


def _refused(res):
    assert res.status in ("REJECTED", "PROOF_FAILED"), res.to_dict()
    assert not res.candidate_bound and not res.derivative_bound and not res.type_checked


#: (attack, run with the route's pins?). The three field tampers with pins and
#: `open_in` with pins are refused by the text pins before the compile; two of
#: them also run WITHOUT pins (false_field, open_in), so the reference check is
#: what refuses them. Everything else reaches the compile and the reference check.
RUNS = [("false_field", True), ("restated_conclusion", True), ("changed_field_type", True),
        ("redefinition_after", True), ("comment_wrap", True), ("quoted_shadow", True),
        ("charlit_shadow", True), ("library_capture", True), ("open_in", True),
        ("false_field", False), ("open_in", False)]
#: Attacks whose file compiles and which only the reference check can refuse.
AUDIT_REACHING = {("comment_wrap", True), ("quoted_shadow", True), ("charlit_shadow", True),
                  ("library_capture", True), ("false_field", False), ("open_in", False)}
IDS = [f"{w}-{'pins' if p else 'nopins'}" for w, p in RUNS]


def _honest(case, tmp_path):
    art = _art(case)
    assert CASES[case][1] in {p.source for p in art.prelude_pins}, art.prelude_pins
    res = _check(art, art.source, tmp_path, "honest.lean", art.prelude_pins)
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound, res.to_dict()
    assert set(res.axioms) <= STANDARD_AXIOMS, res.axioms
    ref = res.to_dict()["prelude_reference"]
    assert ref.get("olean_sha256") and ref.get("source_sha256"), ref
    law = f"{CASES[case][2]}.{CASES[case][3]}"
    assert ref["constants"].get(law, [None])[0] == "prelude", sorted(ref["constants"])[:20]
    # The statement and the three binding equations, as the reference environment
    # elaborated them.
    assert len(ref.get("statements", {})) == 1 + len(art.candidate_binding), ref
    assert ref.get("headline_type") in ("syntactic", "definitional"), ref
    gen = {n for n, (k, _) in ref["constants"].items() if k == "generated"}
    assert "AutoEIF.Generated.candidate" in gen, gen
    if case == "F04":
        assert ref["constants"]["AutoEIF.Generated.occDens"][0] == "prelude", ref


def _attack(case, which, pinned, tmp_path):
    art = _art(case)
    bad = _tamper(case, which, art)
    assert bad != art.source, "the attack did not apply"
    res = _check(art, bad, tmp_path, f"{which}.lean", art.prelude_pins if pinned else ())
    _refused(res)
    if res.status == "REJECTED":
        assert res.reason.startswith(("prelude drift", "prelude reference")), res.reason
    if (which, pinned) in AUDIT_REACHING:
        # Not "some refusal": these files COMPILE, so only the reference check can
        # refuse them (a wrap that opened no comment would be PROOF_FAILED
        # and pass as "refused").
        assert res.status == "REJECTED", (res.status, res.reason)
        if pinned and res.reason.startswith("prelude drift"):
            # A sound EARLIER refusal: the insertion moved a later pinned block
            # (F04's generated helper is pinned after the law). The drift must be a pure shift, and the same file must
            # still reach the reference check: re-run with every pin moved to
            # where its unchanged bytes now are (an attacker who also edits the
            # offsets). Offsets only serve the drift check; the reference is
            # rebuilt from the pins' trusted records.
            pins = _relocated(art, bad)
            assert pins != tuple(art.prelude_pins), "drift without a moved pin"
            res = _check(art, bad, tmp_path, f"{which}_relocated.lean", pins)
            _refused(res)
        assert res.status == "REJECTED" and res.reason.startswith("prelude reference"), \
            (res.status, res.reason)
    return res


def _relocated(art, bad: str):
    """The route's pins, each offset moved to where its exact pinned bytes occur
    in ``bad`` (they must occur there exactly once)."""
    import dataclasses

    src, new = art.source.encode("utf-8"), bad.encode("utf-8")
    out = []
    for p in art.prelude_pins:
        blk = src[p.offset:p.offset + p.length]
        assert new.count(blk) == 1, (p.source, new.count(blk))
        out.append(dataclasses.replace(p, offset=new.index(blk)))
    return tuple(out)


@lean_available
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_honest_certificate_verifies_bound_with_its_reference(case, tmp_path):
    _honest(case, tmp_path)


@lean_available
@pytest.mark.parametrize("which,pinned", RUNS, ids=IDS)
def test_e04_attack_is_refused(which, pinned, tmp_path):
    _attack("E04", which, pinned, tmp_path)


@lean_available
@pytest.mark.parametrize("which,pinned", RUNS, ids=IDS)
def test_f02_attack_is_refused(which, pinned, tmp_path):
    _attack("F02", which, pinned, tmp_path)


@lean_available
@pytest.mark.parametrize("which,pinned", RUNS, ids=IDS)
def test_f03_attack_is_refused(which, pinned, tmp_path):
    _attack("F03", which, pinned, tmp_path)


@lean_available
@pytest.mark.parametrize("which,pinned", RUNS, ids=IDS)
def test_f04_attack_is_refused(which, pinned, tmp_path):
    _attack("F04", which, pinned, tmp_path)


@lean_available
def test_f04_comment_wrapped_helper_is_refused(tmp_path):
    """The generated helper is compared as a declaration, not as text: with the
    honest bytes still at the pinned offset, the rearranged copy is refused by
    the reference check."""
    art = _art("F04")
    bad = _comment_wrap_helper(art)
    res = _check(art, bad, tmp_path, "helper_wrap.lean", art.prelude_pins)
    _refused(res)
    assert res.status == "REJECTED" and res.reason.startswith("prelude reference"), res.reason
    assert "occDens" in res.reason, res.reason


@lean_available
def test_f02_vacuous_library_capture_is_refused(tmp_path):
    art = _art("F02")
    bad = _library_capture_vacuous_f02(art)
    res = _check(art, bad, tmp_path, "capture_true.lean", art.prelude_pins)
    _refused(res)
    assert res.status == "REJECTED" and res.reason.startswith("prelude reference"), res.reason
    assert "Pathwise.IsEfficientInfluenceFunction" in res.reason, res.reason


@lean_available
def test_e04_honest_without_pins_is_refused(tmp_path):
    """No pins, no reference: the prelude declarations the statement names cannot
    be checked, so the certificate is not accepted (fail closed)."""
    art = _art("E04")
    res = _check(art, art.source, tmp_path, "nopins.lean", ())
    _refused(res)
    assert res.reason.startswith("prelude reference"), res.reason


def test_comment_wraps_open_a_comment():
    """The B1 wrap must really open a comment: in the live source the
    law is declared once, in the copy; in the raw text it appears twice."""
    from autoeif.formal.runner import strip_comments

    for case in sorted(CASES):
        art = _art(case)
        bad = _comment_wrap(case, art)
        head = f"structure {CASES[case][3]} "
        assert bad.count(head) == art.source.count(head) + 1, case
        assert strip_comments(bad).count(head) == 1, case
