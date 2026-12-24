#!/usr/bin/env python3
"""Static + output checks for an LLM-written proof of the frozen statement.

Called by check.sh; see that file for usage.  Two sub-commands:

  check.py static  <frozen-dir> <candidate.lean>
      byte-identity of the frozen prefix and suffix, and a lint of the proof
      region (the only text a prover may write).
  check.py output  <frozen-dir> <lean-output.txt> <lean-exit-code>
      Lean's verdict: exit code, no error, no sorry, and the axioms of the
      required theorems inside the allow-list.

Each prints `OK: ...` lines and exits 0, or prints `REASON: ...` and exits 1.
"""
import hashlib
import re
import sys
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

# Theorems whose `#print axioms` line must be present (the frozen suffix prints
# them), each inside the allow-list.
REQUIRED = (
    "AutoEIF.Generated.target_derivative",
    "AutoEIF.Generated.joined_certificate",
    "AutoEIF.Generated.joined_certificate_binds_declared_statement",
)

# The proof region is a tactic proof (optionally followed by a `where` block of
# auxiliary lemmas, which stay inside the same declaration).  Nothing that
# starts a new top-level command, changes the environment for the frozen suffix,
# or is a known proof-escape may appear in it.
FORBIDDEN_WORDS = (
    # proof escapes
    "sorry", "admit", "sorryAx", "stop", "native_decide", "ofReduceBool", "trustCompiler",
    "lcProof", "unsafe", "partial", "implemented_by", "extern",
    # new declarations / commands
    "axiom", "theorem", "lemma", "def", "abbrev", "instance", "example", "structure",
    "class", "inductive", "opaque", "mutual", "alias", "irreducible_def",
    "macro", "macro_rules", "syntax", "notation", "infix", "infixl", "infixr", "prefix",
    "postfix", "elab", "elab_rules", "namespace", "section", "end", "attribute",
    "universe", "variable", "import", "initialize", "export", "include", "omit",
    "local", "scoped", "deriving", "run_cmd", "run_elab", "run_meta", "run_tac", "by_elab",
    "add_decl_doc", "noncomputable", "private", "protected",
)
# `set_option ... in` and `open ... in` are tactic/term forms and are allowed;
# the bare commands are not.
IN_FORMS = {
    "set_option": re.compile(r"set_option\s+[\w.]+\s+\S+\s+in\b"),
    "open": re.compile(r"open\s+[\w.\s]+?\s+in\b"),
}


def fail(msg: str) -> None:
    print(f"REASON: {msg}")
    sys.exit(1)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_frozen(frozen: Path):
    prefix = (frozen / "prefix.lean").read_bytes()
    suffix = (frozen / "suffix.lean").read_bytes()
    want = {}
    for line in (frozen.parent / "statement.sha256").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            want[parts[1].lstrip("*")] = parts[0]
    for name, blob in (("frozen/prefix.lean", prefix), ("frozen/suffix.lean", suffix)):
        if want.get(name) != sha(blob):
            fail(f"the reference file {name} does not match statement.sha256 "
                 f"(the frozen statement itself was modified)")
    return prefix, suffix


def strip_comments(text: str) -> str:
    """Remove Lean comments (`-- ...` and nested `/- ... -/`); keep strings."""
    out, i, n, depth = [], 0, len(text), 0
    while i < n:
        two = text[i:i + 2]
        if depth:
            if two == "/-":
                depth += 1; i += 2
            elif two == "-/":
                depth -= 1; i += 2
            else:
                if text[i] == "\n":
                    out.append("\n")
                i += 1
        elif two == "/-":
            depth = 1; i += 2
        elif two == "--":
            while i < n and text[i] != "\n":
                i += 1
        elif text[i] == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1]); i = j + 1
        else:
            out.append(text[i]); i += 1
    if depth:
        fail("unterminated block comment in the proof region (it would swallow the frozen suffix)")
    return "".join(out)


def static(frozen: Path, cand_path: Path) -> None:
    prefix, suffix = load_frozen(frozen)
    cand = cand_path.read_bytes()
    if not cand.startswith(prefix):
        k = next((i for i, (a, b) in enumerate(zip(cand, prefix)) if a != b), min(len(cand), len(prefix)))
        line = prefix[:k].count(b"\n") + 1
        fail(f"text up to and including the theorem statement is NOT byte-identical to the frozen "
             f"file: first difference at byte {k} (line {line} of the frozen prefix)")
    print(f"OK: frozen prefix byte-identical ({len(prefix)} bytes, sha256 {sha(prefix)[:16]}…)")
    if len(cand) < len(prefix) + len(suffix) or not cand.endswith(suffix):
        fail("text after the proof (joined theorem, axiom prints, type witnesses) is NOT "
             "byte-identical to the frozen suffix")
    print(f"OK: frozen suffix byte-identical ({len(suffix)} bytes, sha256 {sha(suffix)[:16]}…)")
    try:
        region = cand[len(prefix):len(cand) - len(suffix)].decode("utf-8")
    except UnicodeDecodeError:
        fail("the proof region is not valid UTF-8")
    if not region.strip():
        fail("the proof region is empty")
    code = strip_comments(region)
    for word in FORBIDDEN_WORDS:
        m = re.search(rf"(?<![\w.'!?]){re.escape(word)}(?![\w'!?])", code)
        if m:
            line = code[:m.start()].count("\n") + 1
            fail(f"forbidden token `{word}` in the proof region (line {line} of the region)")
    for word, ok in IN_FORMS.items():
        for m in re.finditer(rf"(?<![\w.'!?]){word}(?![\w'!?])", code):
            if not ok.match(code, m.start()):
                line = code[:m.start()].count("\n") + 1
                fail(f"`{word}` outside the `{word} … in` form in the proof region (line {line} of the region)")
    m = re.search(r"#\s*[A-Za-z_]", code)
    if m:
        fail(f"`#` command in the proof region (line {code[:m.start()].count(chr(10)) + 1} of the region)")
    if re.search(r"@\[", code):
        fail("attribute syntax `@[` in the proof region")
    print(f"OK: proof region lint ({len(region.splitlines())} lines) -- no sorry/admit/axiom, no new command")


def output(frozen: Path, out_path: Path, exit_code: str) -> None:
    text = out_path.read_text(errors="replace")
    if exit_code != "0":
        first = next((l for l in text.splitlines() if "error" in l), "(no error line captured)")
        fail(f"Lean did not compile the file (exit code {exit_code}); first error: {first.strip()[:300]}")
    if re.search(r"(?m)^\S*:\d+:\d+: error", text) or re.search(r"(?m)^error", text):
        fail("Lean reported an error")
    print("OK: Lean compiled the file (exit code 0, no error)")
    if re.search(r"declaration uses .?sorry", text) or "sorryAx" in text:
        fail("the file uses `sorry` (Lean: declaration uses sorry / sorryAx among the axioms)")
    print("OK: no `sorry` reported by Lean")
    # `#print axioms` blocks; the list may wrap over several lines.
    found = {}
    for m in re.finditer(r"'([^'\n]+)' depends on axioms: \[([^\]]*)\]", text):
        found.setdefault(m.group(1), set()).update(
            a.strip() for a in m.group(2).replace("\n", " ").split(",") if a.strip())
    for m in re.finditer(r"'([^'\n]+)' does not depend on any axioms", text):
        found.setdefault(m.group(1), set())
    for name, axioms in found.items():
        extra = axioms - ALLOWED_AXIOMS
        if extra:
            fail(f"`{name}` depends on axioms outside the allow-list: {sorted(extra)}")
    for name in REQUIRED:
        if name not in found:
            fail(f"no `#print axioms` output for `{name}` (the frozen suffix was not elaborated to the end)")
        print(f"OK: axioms of {name}: {sorted(found[name])}")


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("static", "output"):
        sys.exit(__doc__)
    if sys.argv[1] == "static":
        static(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        output(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
