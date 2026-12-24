"""The runner's lexer reads Lean the way Lean does.

Lean strings span lines and contain escapes; a quote after an identifier character
is a prime; comments nest. A lexer that ended a
string at the line break would let a string inject `open`/`import` lines into the
driver spec, and would hide an `#eval` behind a `/-` that is really string
content.
"""
from __future__ import annotations

from autoeif.formal.runner import (
    _scan_source,
    bare_open_lines,
    header_region,
    restricted_language_violation,
    strip_comments,
    strip_comments_and_literals,
)

HIDDEN_EVAL = (
    'def zzstr : String := "\n/-"\n'
    '#eval (do IO.println "HIDDEN_EVAL_RAN" : IO Unit)\n'
    '-- -/\n'
    'theorem t : 2 + 2 = 4 := rfl\n'
)


def test_a_multiline_string_is_one_token():
    src = 'def a : String := "x\nopen Real\nimport Mathlib.Foo\n"\n#eval 1\n'
    stripped = strip_comments(src)
    assert stripped == src                      # nothing is a comment
    masked = strip_comments_and_literals(src)
    assert "open Real" not in masked and "import" not in masked
    assert masked.count("\n") == src.count("\n")
    assert "#eval 1" in masked


def test_a_hidden_eval_is_visible_and_refused():
    assert "#eval" in strip_comments(HIDDEN_EVAL)
    assert "#eval" in (restricted_language_violation(HIDDEN_EVAL) or "")
    assert _scan_source(HIDDEN_EVAL)


def test_escapes_and_a_backslash_before_the_line_break():
    src = 'def a := "q\\"/-\\\n/-"\n#eval 1\ndef b := 2\n'
    assert "#eval 1" in strip_comments(src)
    assert restricted_language_violation(src)


def test_raw_strings_and_char_literals():
    src = 'def a := r#"a"b /- "#\ndef c := \'"\'\n#eval 2\n'
    assert "#eval 2" in strip_comments(src)
    assert "#eval" in (restricted_language_violation(src) or "")


def test_a_prime_is_not_a_char_literal_and_comments_still_nest():
    src = "theorem h' : True := trivial\n/- a /- b -/ c -/\ndef d' := 1\n"
    out = strip_comments(src)
    assert "h'" in out and "d'" in out and " c " not in out
    assert restricted_language_violation(src) is None


def test_an_open_inside_a_string_never_reaches_the_driver_header():
    src = ('import Mathlib.Foo\nopen MeasureTheory\n'
           'def z : String := "\nopen Evil\nimport Lean\n"\nopen Late\n')
    header = header_region(strip_comments_and_literals(src))
    assert "Evil" not in header and "Lean" not in header
    assert "Late" not in header                  # after the first command
    assert bare_open_lines(header) == ["open MeasureTheory"]
    # Opens are read from the whole lexed file: the string's `open Evil` is data,
    # a real later `open Late` counts, `open ... in` never does.
    whole = strip_comments_and_literals(src + "open Foo in theorem x : True := trivial\n")
    assert bare_open_lines(whole) == ["open MeasureTheory", "open Late"]
    split_in = strip_comments_and_literals("open A\nopen B\n  in theorem y : True := trivial\n")
    assert bare_open_lines(split_in) == ["open A"]
    assert "import Mathlib.Foo" in header
