#!/usr/bin/env python3
"""Helpers for check.sh (standard library only).

  check_lib.py text    <frozen Statement.lean> <candidate>
  check_lib.py verdict <compile.out> <compile.exit> <audit.out> <audit.exit>

Each prints one line `OK ...` (exit 0) or `FAIL: <reason>` (exit 1).
"""
import re
import sys
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
JOINED = "AutoEIF.Generated.autoeif_certificate_joined"
AUDITED = (JOINED, "AutoEIF.Generated.audit_joined_type", "AutoEIF.Generated.target_derivative")

#: Tokens that must not occur ANYWHERE in the proof text (comments included: the
#: scan is deliberately not comment-aware, so that a false FAIL is possible but a
#: false PASS through a mis-parsed comment is not).
BANNED_SUBSTRINGS = ("sorry", "@[", "debug.")
BANNED_WORDS = (
    "admit", "axiom", "theorem", "lemma", "def", "abbrev", "instance", "opaque",
    "macro", "macro_rules", "syntax", "notation", "infix", "infixl", "infixr",
    "prefix", "postfix", "elab", "elab_rules", "declare_syntax_cat", "namespace",
    "section", "end", "attribute", "import", "initialize", "builtin_initialize",
    "unsafe", "partial", "run_cmd", "run_elab", "run_meta", "example",
    "structure", "inductive", "class", "mutual", "universe", "variable",
    "export", "private", "protected", "noncomputable", "deriving", "alias",
    "implemented_by", "extern", "csimp",
)
SET_OPTION_OK = ("maxHeartbeats", "maxRecDepth", "synthInstance.maxHeartbeats",
                 "synthInstance.maxSize")
_ID = r"A-Za-z0-9_'!?."


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def split_frozen(text: str):
    lines = text.split("\n")
    holes = [i for i, ln in enumerate(lines) if ln == "  sorry"]
    if len(holes) != 1:
        fail(f"frozen statement must contain exactly one hole line, found {len(holes)}")
    i = holes[0]
    prefix = "\n".join(lines[:i]) + "\n"
    suffix = "\n" + "\n".join(lines[i + 1:])
    assert prefix + "  sorry" + suffix == text
    if not prefix.endswith(":= by\n"):
        fail("internal: frozen prefix does not end at the theorem statement")
    return prefix, suffix


def cmd_text(frozen_path: str, cand_path: str) -> None:
    frozen = Path(frozen_path).read_bytes().decode("utf-8")
    try:
        cand = Path(cand_path).read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        fail("candidate is not valid UTF-8")
    prefix, suffix = split_frozen(frozen)
    if not cand.startswith(prefix):
        n = next((i for i, (x, y) in enumerate(zip(cand, prefix)) if x != y),
                 min(len(cand), len(prefix)))
        line = prefix.count("\n", 0, n) + 1
        fail("the text up to and including the statement of `target_derivative` is not "
             f"byte-identical to the frozen file (first difference at line {line})")
    if len(cand) < len(prefix) + len(suffix) or not cand.endswith(suffix):
        fail("the text after the proof (joined headline, axiom prints, type witness) is "
             "not byte-identical to the frozen file")
    body = cand[len(prefix):len(cand) - len(suffix)]
    if not body.strip():
        fail("empty proof")
    for tok in BANNED_SUBSTRINGS:
        if tok in body:
            line = prefix.count("\n") + body.count("\n", 0, body.index(tok)) + 1
            fail(f"forbidden token `{tok}` in the proof text (line {line})")
    for word in BANNED_WORDS:
        m = re.search(rf"(?<![{_ID}]){re.escape(word)}(?![{_ID[:-1]}])", body)
        if m:
            line = prefix.count("\n") + body.count("\n", 0, m.start()) + 1
            fail(f"forbidden keyword `{word}` in the proof text (line {line}); the proof "
                 "must be a single tactic block (helpers via `have`)")
    m = re.search(r"(?<![A-Za-z0-9_'.])#[A-Za-z_]", body)
    if m:
        line = prefix.count("\n") + body.count("\n", 0, m.start()) + 1
        fail(f"`#` command in the proof text (line {line})")
    for m in re.finditer(r"set_option\s+(\S+)", body):
        if m.group(1) not in SET_OPTION_OK:
            fail(f"`set_option {m.group(1)}` is not allowed (allowed: {', '.join(SET_OPTION_OK)})")
    print(f"OK text: frozen prefix ({len(prefix.encode())} bytes) and suffix "
          f"({len(suffix.encode())} bytes) byte-identical; proof body {len(body.encode())} bytes, "
          "no forbidden token")


def _axioms_after(text: str, header: str):
    """The bracketed list following `header` (possibly spread over lines)."""
    i = text.find(header)
    if i < 0:
        return None
    j = text.find("[", i)
    k = text.find("]", j)
    if j < 0 or k < 0:
        return None
    return {a.strip() for a in text[j + 1:k].replace("\n", " ").split(",") if a.strip()}


def cmd_verdict(comp_out: str, comp_exit: str, audit_out: str, audit_exit: str) -> None:
    comp = Path(comp_out).read_text(errors="replace")
    if comp_exit.strip() != "0":
        first = next((ln for ln in comp.split("\n") if ": error" in ln), "(no error line)")
        fail(f"does not compile (lean exit {comp_exit.strip()}): {first[:300]}")
    if re.search(r": error", comp):
        fail("lean reported an error: " + next(ln for ln in comp.split("\n") if ": error" in ln)[:300])
    if re.search(r"declaration uses [`'‘]?sorry", comp):
        fail("a declaration uses `sorry` (lean warning)")
    printed = _axioms_after(comp, f"'{JOINED}' depends on axioms:")
    if printed is None:
        if f"'{JOINED}' does not depend on any axioms" in comp:
            printed = set()
        else:
            fail(f"no `#print axioms` output for {JOINED}")
    if not printed <= ALLOWED_AXIOMS:
        fail(f"`#print axioms {JOINED}` is outside the allow-list: "
             f"{sorted(printed - ALLOWED_AXIOMS)}")
    audit = Path(audit_out).read_text(errors="replace")
    if audit_exit.strip() != "0" or re.search(r": error", audit):
        first = next((ln for ln in audit.split("\n") if ": error" in ln), "(no error line)")
        fail(f"independent audit failed (exit {audit_exit.strip()}): the joined headline of the "
             f"compiled candidate does not have the frozen type, or the audit did not run: {first[:300]}")
    for name in AUDITED:
        axs = _axioms_after(audit, f"AUDIT_AXIOMS {name} ")
        if axs is None:
            fail(f"audit printed no axiom list for {name}")
        if not axs <= ALLOWED_AXIOMS:
            fail(f"axioms of {name} outside the allow-list: {sorted(axs - ALLOWED_AXIOMS)}")
    print(f"OK lean: compiles, no sorry, #print axioms {JOINED} = {sorted(printed)}; "
          "independent audit: frozen type re-elaborated, collected axioms within the allow-list")


if __name__ == "__main__":
    {"text": cmd_text, "verdict": cmd_verdict}[sys.argv[1]](*sys.argv[2:])
