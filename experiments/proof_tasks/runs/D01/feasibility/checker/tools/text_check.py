#!/usr/bin/env python3
"""Textual gate of check.sh (stdlib only; run with `python3 -I`).

    text_check.py <candidate.lean> <statement.sha256> [<frozen Statement.lean>]

Exit 0 and print `TEXT ok` iff
  * the candidate contains each of the two marker lines exactly once;
  * the bytes up to and including the BEGIN marker line hash to the frozen
    `prefix` digest, and the bytes from the END marker line to EOF hash to the
    frozen `suffix` digest (so: imports, definitions, the default certificate,
    `psiFun`, the statement of `target_derivative`, the joined theorem and the
    `#print axioms` lines are byte-identical to the frozen file);
  * the proof region between them is non-empty, at most 256 KiB, and contains
    none of the forbidden tokens (see FORBIDDEN): no `sorry`/`admit`/`sorryAx`,
    no command keyword (so it cannot end the proof and declare something else,
    e.g. an `axiom`, an `instance`, a notation or a shadowing definition that
    would change what the frozen suffix means), no block comments, no
    metaprogramming escape.
Otherwise exit 1 and print `TEXT FAIL: <reason>`.
"""
import hashlib
import re
import sys

BEGIN = b"  -- BEGIN PROOF (prover-written region starts on the next line; nothing up to and including this line may change)\n"
END = b"  -- END PROOF (nothing from this line to the end of the file may change)\n"

# Whole-word tokens that may not occur ANYWHERE in the proof region (comments included).
FORBIDDEN_WORDS = [
    # incomplete proofs
    "sorry", "admit", "sorryAx", "stop",
    # commands / declarations: the region must stay inside ONE tactic proof
    "theorem", "lemma", "def", "abbrev", "instance", "axiom", "example", "opaque",
    "structure", "inductive", "class", "namespace", "section", "end", "open",
    "export", "variable", "universe", "include", "omit", "import", "mutual",
    "attribute", "notation", "infix", "infixl", "infixr", "prefix", "postfix",
    "macro", "macro_rules", "syntax", "elab", "elab_rules", "declare_syntax_cat",
    "binder_predicate", "initialize", "builtin_initialize", "deriving",
    "noncomputable", "private", "protected", "unsafe", "partial", "local", "scoped",
    # kernel / compiler escapes and metaprogramming
    "native_decide", "implemented_by", "extern", "csimp", "run_cmd", "run_tac",
    "run_elab", "run_meta", "by_elab", "unsafeCast", "ofReduceBool", "trustCompiler",
    "addDecl", "modifyEnv", "set_option",
]
FORBIDDEN_SUBSTRINGS = ["/-", "-/", "#", "@[", "Lean.", "«", "»", "debug.", "\x00"]


def fail(msg: str) -> "None":
    print(f"TEXT FAIL: {msg}")
    raise SystemExit(1)


def main() -> None:
    cand = open(sys.argv[1], "rb").read()
    digests = {}
    for line in open(sys.argv[2], encoding="utf-8"):
        d, name = line.split()
        digests[name] = d
    frozen = open(sys.argv[3], "rb").read() if len(sys.argv) > 3 else None

    def first_diff(a: bytes, b: bytes) -> str:
        la, lb = a.split(b"\n"), b.split(b"\n")
        for k, (x, y) in enumerate(zip(la, lb), 1):
            if x != y:
                return ("first differing line %d: frozen `%s` vs candidate `%s`"
                        % (k, y[:160].decode("utf-8", "replace"), x[:160].decode("utf-8", "replace")))
        return f"line counts differ ({len(lb)} frozen vs {len(la)} candidate)"

    if cand.count(BEGIN) != 1 or cand.count(END) != 1:
        fail("the BEGIN PROOF / END PROOF marker lines must each occur exactly once, unmodified")
    i = cand.index(BEGIN) + len(BEGIN)
    j = cand.index(END)
    if j < i:
        fail("END PROOF marker precedes BEGIN PROOF marker")
    prefix, body, suffix = cand[:i], cand[i:j], cand[j:]
    if hashlib.sha256(prefix).hexdigest() != digests["prefix"]:
        why = ""
        if frozen is not None:
            fi = frozen.index(BEGIN) + len(BEGIN)
            why = "; " + first_diff(prefix, frozen[:fi])
        fail("text before the proof (definitions / theorem statement) differs from the frozen file" + why)
    if hashlib.sha256(suffix).hexdigest() != digests["suffix"]:
        why = ""
        if frozen is not None:
            why = "; " + first_diff(suffix, frozen[frozen.index(END):])
        fail("text after the proof (joined theorem / axiom prints) differs from the frozen file" + why)
    if not body.strip():
        fail("empty proof region")
    if len(body) > 256 * 1024:
        fail("proof region larger than 256 KiB")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        fail("proof region is not UTF-8")
    for sub in FORBIDDEN_SUBSTRINGS:
        k = text.find(sub)
        if k >= 0:
            line = text.count("\n", 0, k) + 1
            fail(f"forbidden text {sub!r} in the proof region (proof line {line})")
    # identifier characters: letters, digits, _ ' . ! ? and non-ASCII
    for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_'!?]*", text):
        w = m.group(0)
        if w in FORBIDDEN_WORDS:
            before = text[m.start() - 1] if m.start() > 0 else " "
            if before == ".":
                continue  # a field / namespaced name such as `foo.end` is not the keyword
            line = text.count("\n", 0, m.start()) + 1
            fail(f"forbidden token {w!r} in the proof region (proof line {line})")
    print(f"TEXT ok (proof region: {len(body)} bytes, {text.count(chr(10))} lines)")


if __name__ == "__main__":
    main()
