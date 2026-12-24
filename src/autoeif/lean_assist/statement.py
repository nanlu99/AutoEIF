"""The Lean file of a ``lean-assist`` run: frozen prelude, model-written statement, proof regions.

A statement file is

    <frozen prelude>                    byte-identical to the repository's own prelude copy
    <library block>                     optional; frozen, byte-pinned (see :mod:`autoeif.lean_assist.library`)
    <system header comment>             the candidate's SHA-256, written by the system
    <the model's part>                  definitions, then ONE headline theorem whose proof is `sorry`

and the model's part carries two marked regions, the only text a prover may change:

    -- BEGIN PROVER LEMMAS / -- END PROVER LEMMAS     auxiliary lemmas, between the definitions and the theorem
    -- BEGIN PROOF / -- END PROOF                     the proof of the headline theorem

Everything here is mechanical text handling and static checks. Nothing here judges whether a
statement is faithful; the user does.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..formal.runner import _scan_source, strip_comments, strip_comments_and_literals

#: The name of the headline theorem of every statement file.
HEADLINE = "eif_certificate"
M_LEM_B, M_LEM_E = "-- BEGIN PROVER LEMMAS", "-- END PROVER LEMMAS"
M_PRF_B, M_PRF_E = "-- BEGIN PROOF", "-- END PROOF"
MAX_FILE_BYTES = 400_000
#: The line that ends the optional frozen library block (see :mod:`autoeif.lean_assist.library`).
LIBRARY_END = "-- END LIBRARY BLOCK"

#: Pieces the headline must contain: the statement form of this command (a mean-zero L2 function whose
#: integral against every bounded mean-zero score is the two-sided derivative of the functional along
#: the affine path). A statement without them is not of that form.
REQUIRED_FORM = (
    ("MemLp", "`MemLp phi 2 P` (the candidate is in L2)"),
    ("HasDerivAt", "a two-sided `HasDerivAt` of the functional along the path"),
    ("affinePath", "the path `AutoEIF.PsiDeriv.affinePath P s t`"),
    ("∫", "an integral (the mean-zero condition and the derivative `∫ phi * s dP`)"),
)

#: Constructs the model's text may not contain (checked on comment-stripped text). `sorry` is handled
#: separately: the statement carries exactly one, in the proof region.
FORBIDDEN = (
    r"\badmit\b", r"\baxiom\b", r"\bnative_decide\b", r"\bimplemented_by\b", r"@\[extern", r"\bunsafe\b",
    r"\bopaque\b", r"\bmacro\b", r"\bsyntax\b", r"\belab\b", r"\bnotation\b", r"open\s+private",
    r"^\s*import\b", r"#eval", r"run_cmd", r"run_tac", r"\binitialize\b", r"\binstance\b", r"\battribute\b",
    r"\bvariable\b", r"\blocal\b", r"\bscoped\b", r"\bsorryAx\b", r"\bunsafeCast\b", r"\bpartial\b",
)
#: Additionally refused in the text a prover adds (lemma block and proof): commands that change the
#: scope the frozen headline is read in.
SCOPE_COMMANDS = (r"^\s*namespace\b", r"^\s*section\b", r"^\s*end\b", r"^\s*export\b", r"^\s*universe\b",
                  r"^\s*include\b", r"^\s*omit\b", r"^\s*mutual\b", r"^\s*open\b(?!.*\bin\b)")
RESOURCE_OPTIONS = ("maxHeartbeats", "maxRecDepth")

_HEADER_IMPORTS = ("import StatLean.AsymptoticStatistics.Core.EIF\nimport Mathlib\n\n"
                   "open MeasureTheory\nopen AsymptoticStatistics.Core\nopen AsymptoticStatistics.Core.Hilbert\n"
                   "open scoped ENNReal\nopen scoped InnerProductSpace\n\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prelude_text() -> str:
    """The frozen prelude: the imports and ``open`` lines, then the repository's ``lean/proofs/PsiDeriv.lean``
    as the certificates inline it (``AutoEIF.PsiDeriv``: the affine path and its proved facts)."""
    from ..formal.functional_codegen import proof_source
    from ..formal.prelude_pin import psideriv_block

    return _HEADER_IMPORTS + psideriv_block(proof_source("PsiDeriv.lean"), condexp=False)


def system_header(candidate_sha256: str, prompt_version: str) -> str:
    return ("/- AutoEIF lean-assist. LLM-assisted result: the text below this comment is written by a language model, not derived "
            f"by AutoEIF; how faithful it is rests on the person who confirms it. System candidate sha256: {candidate_sha256}. Prompt version: {prompt_version}. -/\n\n")


def assemble_statement(part: str, prelude: str, candidate_sha256: str, prompt_version: str) -> str:
    """Prelude + system header + the model's part (its text with the prelude removed, if it repeated it)."""
    mine = _model_part(part, prelude)
    return prelude.rstrip("\n") + "\n\n" + system_header(candidate_sha256, prompt_version) + mine.rstrip() + "\n"


def _model_part(block: str, prelude: str) -> str:
    """What the model wrote beyond the prelude (a model that repeated the prelude or its end is tolerated)."""
    if block.startswith(prelude):
        block = block[len(prelude):]
    elif "end AutoEIF.PsiDeriv" in block:
        block = block.split("end AutoEIF.PsiDeriv", 1)[1]
        block = block.split("\n", 1)[1] if "\n" in block else ""
        if LIBRARY_END in block:                      # a repeated library block ends at its marker
            block = block.split(LIBRARY_END, 1)[1]
            block = block.split("\n", 1)[1] if "\n" in block else ""
    block = re.sub(r"\A\s*/- AutoEIF lean-assist\..*?-/\s*", "", block, flags=re.S)
    return block.lstrip("\n")


def own_part(statement: str, prelude: str) -> str:
    """The text of a statement file after the prelude and the system header (what the model wrote)."""
    rest = statement[len(prelude):] if statement.startswith(prelude) else statement
    return re.sub(r"\A\s*/- AutoEIF lean-assist\..*?-/\s*", "", rest, flags=re.S)


def fenced_blocks(text: str) -> List[Tuple[str, str]]:
    """``[(label, body)]`` of every ``` fence in a reply."""
    return [(m.group(1).lower(), m.group(2))
            for m in re.finditer(r"```([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", text, flags=re.S)]


# --- static checks of a statement file ---------------------------------------------------------
def forbidden_hits(src: str, *, allow_sorry: bool = False, scope_commands: bool = False) -> List[str]:
    # `open scoped X` is harmless (the prelude uses it); the word `scoped` is refused only as a command of its own
    code = re.sub(r"\bopen\s+scoped\b", "open", strip_comments(src))
    hits = [p for p in FORBIDDEN if re.search(p, code, flags=re.M)]
    if scope_commands:
        hits += [p for p in SCOPE_COMMANDS if re.search(p, code, flags=re.M)]
    if not allow_sorry and re.search(r"\bsorry\b", code):
        hits.append(r"\bsorry\b")
    for m in re.finditer(r"set_option\s+(\S+)", code):
        if m.group(1) not in RESOURCE_OPTIONS:
            hits.append("set_option " + m.group(1))
    return hits


def strip_comments_keep_lines(src: str) -> str:
    """``src`` with comments replaced by blanks of the same line structure (line numbers stay valid)."""
    return re.sub(r"/-.*?-/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), re.sub(r"--[^\n]*", lambda m: " " * len(m.group(0)), src), flags=re.S)


def headline_text(text: str) -> str:
    """The headline theorem from ``theorem`` up to ``:= by`` (its statement), or ``""``."""
    code = strip_comments_keep_lines(text)
    m = re.search(rf"^theorem\s+{re.escape(HEADLINE)}\b", code, flags=re.M)
    if not m:
        return ""
    end = code.find(":=", m.end())
    return code[m.start(): end if end >= 0 else len(code)]


def qualified_headline(text: str) -> str:
    """The fully qualified name of the headline theorem (the ``namespace`` lines before it applied)."""
    code = strip_comments_keep_lines(text)
    m = re.search(rf"^theorem\s+{re.escape(HEADLINE)}\b", code, flags=re.M)
    if not m:
        return HEADLINE
    stack: List[str] = []
    for ln in code[: m.start()].split("\n"):
        mm = re.match(r"^namespace\s+([\w.]+)\s*$", ln)
        if mm:
            stack.append(mm.group(1))
            continue
        mm = re.match(r"^end\s+([\w.]+)\s*$", ln)
        if mm and stack and stack[-1] == mm.group(1):
            stack.pop()
    return ".".join(stack + [HEADLINE])


@dataclass(frozen=True)
class LemmaContext:
    """The scope the lemma block of a statement file is compiled in."""

    namespace: str = ""
    opens: Tuple[str, ...] = ()

    def qualified(self, name: str) -> str:
        """The full name of a lemma declared as ``name`` in the lemma block."""
        if not name or name.startswith("_root_."):
            return name[len("_root_."):] if name else name
        return f"{self.namespace}.{name}" if self.namespace else name


def lemma_context(statement: str) -> LemmaContext:
    """The ``namespace`` and the ``open`` commands in effect where the lemma block of ``statement`` starts."""
    pre = statement.split(M_LEM_B, 1)[0]
    frames: List[Tuple[str, str, List[str]]] = [("file", "", [])]
    for ln in strip_comments_keep_lines(pre).split("\n"):
        m = re.match(r"^namespace\s+([\w.]+)\s*$", ln)
        if m:
            frames.append(("namespace", m.group(1), []))
            continue
        m = re.match(r"^section(?:\s+([\w.]+))?\s*$", ln)
        if m:
            frames.append(("section", m.group(1) or "", []))
            continue
        m = re.match(r"^end(?:\s+([\w.]+))?\s*$", ln)
        if m and len(frames) > 1 and (not m.group(1) or frames[-1][1] == m.group(1)):
            frames.pop()
            continue
        if re.match(r"^open\b", ln) and not re.search(r"\bin\s*$", ln.strip()):
            frames[-1][2].append(" ".join(ln.split()))
    namespace = ".".join(name for kind, name, _ in frames if kind == "namespace")
    return LemmaContext(namespace, tuple(o for _, _, opens in frames for o in opens))


def check_statement(text: str, prelude: str) -> List[str]:
    """Static problems of a statement file (empty means it passes). The system's checks, no model."""
    probs: List[str] = []
    if len(text.encode("utf-8")) > MAX_FILE_BYTES:
        return [f"the file is larger than {MAX_FILE_BYTES} bytes"]
    if not text.startswith(prelude):
        return ["the file does not start with the frozen prelude, byte for byte"]
    mine = own_part(text, prelude)
    for mk in (M_LEM_B, M_LEM_E, M_PRF_B, M_PRF_E):
        n = mine.count(mk)
        if n != 1:
            probs.append(f"the marker line '{mk}' must occur exactly once (found {n})")
    if probs:
        return probs
    code = strip_comments_keep_lines(mine)
    heads = re.findall(rf"^theorem\s+{re.escape(HEADLINE)}\b", code, flags=re.M)
    others = re.findall(r"^\s*(?:private\s+|protected\s+)*(?:theorem|lemma)\s+(?!" + re.escape(HEADLINE) + r"\b)\S+",
                        code, flags=re.M)
    if len(heads) != 1:
        probs.append(f"the file must contain exactly one `theorem {HEADLINE}` (found {len(heads)})")
    if others:
        probs.append("only the headline theorem may be a theorem or lemma in the statement; helper lemmas belong "
                     f"to the prover (found {others[0].strip()!r})")
    lem = mine.split(M_LEM_B, 1)[1].split(M_LEM_E, 1)[0]
    if lem.strip():
        probs.append("the PROVER LEMMAS block must be empty in the statement")
    region = mine.split(M_PRF_B, 1)[1].split(M_PRF_E, 1)[0]
    if region.strip() != "sorry":
        probs.append("the region between BEGIN PROOF and END PROOF must be exactly the single line `sorry`")
    m = re.search(rf"^theorem\s+{re.escape(HEADLINE)}\b", mine, flags=re.M)
    if m and mine.index(M_LEM_E) > m.start():
        probs.append(f"the PROVER LEMMAS block must come before `theorem {HEADLINE}`")
    hits = forbidden_hits(mine, allow_sorry=True)
    if hits:
        probs.append("forbidden constructs: " + ", ".join(hits))
    if re.search(r"/--(?:(?!-/).)*-/\s*set_option\b", mine, flags=re.S):
        probs.append("a docstring directly before `set_option ... in` is a syntax error: write `set_option ... in` first, then "
                     "the docstring, then the declaration")
    n_sorry = len(re.findall(r"\bsorry\b", strip_comments(mine)))
    if n_sorry != 1:
        probs.append(f"exactly one `sorry` is allowed (the proof of the headline theorem); found {n_sorry}")
    if re.search(r"namespace\s+AutoEIF\.PsiDeriv\b", code) or re.search(r"^\s*(?:theorem|lemma|def)\s+AutoEIF\.PsiDeriv\.", code, flags=re.M):
        probs.append("the prelude's namespace `AutoEIF.PsiDeriv` may not be extended")
    for im in re.finditer(r"^\s*import\s+(\S+)", strip_comments_and_literals(text), flags=re.M):
        if not re.match(r"(StatLean|Mathlib)\b", im.group(1)):
            probs.append(f"imports {im.group(1)!r}: only StatLean and Mathlib may be imported")
    _, conclusion = headline_signature(mine)
    for token, why in REQUIRED_FORM:
        if headline_text(mine) and token not in conclusion:
            probs.append(f"the headline is not of the required form: its conclusion must state {why}")
    if not probs:
        scan_src = text.replace(region, "skip", 1) if region else text
        bad = _scan_source(_without_resource(scan_src))
        if bad:
            probs.append(f"the runner's restricted-language scan refuses the file: {bad}")
    return probs


def _without_resource(src: str) -> str:
    from ..formal.runner import _without_resource_options

    return _without_resource_options(src)


# --- the headline's binders, for the confirmation display ---------------------------------------
@dataclass
class Binder:
    kind: str            # explicit | implicit | instance
    names: List[str]
    type: str
    text: str


def headline_signature(text: str) -> Tuple[List[Binder], str]:
    """``(binders, conclusion)`` of the headline theorem, read from the text by bracket matching."""
    head = headline_text(text)
    if not head:
        return [], ""
    s = head[head.index(HEADLINE) + len(HEADLINE):]
    binders: List[Binder] = []
    i, n = 0, len(s)
    pairs = {"(": ")", "{": "}", "[": "]"}
    while i < n:
        c = s[i]
        if c in pairs:
            depth, j = 0, i
            while j < n:
                if s[j] in "([{⟨":
                    depth += 1
                elif s[j] in ")]}⟩":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = " ".join(s[i + 1:j].split())
            kind = {"(": "explicit", "{": "implicit", "[": "instance"}[c]
            if kind == "instance" and ":" not in inner:
                names, typ = [], inner
            else:
                lhs, _, typ = inner.partition(" : ")
                names = lhs.split() if _ else []
                typ = typ if _ else inner
            binders.append(Binder(kind, names, typ.strip(), " ".join(s[i:j + 1].split())))
            i = j + 1
        elif c == ":":
            return binders, " ".join(s[i + 1:].split())
        else:
            i += 1
    return binders, ""


def hypotheses(binders: List[Binder]) -> List[Binder]:
    """The explicit binders named ``h...``: by convention the hypotheses (a classification by NAME, which the
    confirmation display says; the full binder list is always shown beside it)."""
    return [b for b in binders if b.kind == "explicit" and b.names and all(re.match(r"h", nm) for nm in b.names)]


# --- the frozen definitions a headline relies on ------------------------------------------------
_DEFINITION_LINE = re.compile(r"^(?:(?:noncomputable|private|protected|partial|unsafe)\s+)*(?:def|abbrev|structure|inductive|class)\s+"
                              r"([A-Za-z_][\w.'?!]*)")
_IDENTIFIER = re.compile(r"[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)*")
#: Lines of a definition that the confirmation display shows.
DEFINITION_DISPLAY_LINES = 8


@dataclass(frozen=True)
class FrozenDefinition:
    """A definition of a frozen block (the prelude or the library block) that the headline theorem names."""

    name: str          # fully qualified (the ``namespace`` lines applied)
    source: str        # the label of the block it comes from
    text: str          # its first lines, without its docstring


def frozen_definitions(headline: str, sources: List[Tuple[str, str]], *, exclude: Sequence[str] = ()) -> List[FrozenDefinition]:
    """The definitions of the frozen blocks ``sources`` (``(label, Lean text)`` pairs) that ``headline`` names, in order of first use.

    An identifier of the headline names a definition when it is its qualified name or the end of it (``affinePath`` for
    ``AutoEIF.PsiDeriv.affinePath``); identifiers of fewer than 3 characters and the names in ``exclude`` (the headline's own
    binders) never do. The definitions are found by their keyword (``def``, ``abbrev``, ``structure``, ``inductive``, ``class``) and
    the ``namespace`` and ``section`` lines around them, so nothing is listed by name: a new frozen block needs no change here."""
    found: Dict[str, FrozenDefinition] = {}
    for label, text in sources:
        original = text.split("\n")
        stack: List[Tuple[str, str]] = []
        for i, line in enumerate(strip_comments_keep_lines(text).split("\n")):
            ns = re.match(r"^namespace\s+([\w.]+)\s*$", line)
            sec = re.match(r"^section(?:\s+([\w.]+))?\s*$", line)
            end = re.match(r"^end(?:\s+([\w.]+))?\s*$", line)
            if ns:
                stack.append(("namespace", ns.group(1)))
            elif sec:
                stack.append(("section", sec.group(1) or ""))
            elif end and stack:
                stack.pop()
            else:
                m = _DEFINITION_LINE.match(line)
                if not m:
                    continue
                qualified = ".".join([n for kind, n in stack if kind == "namespace"] + [m.group(1)])
                j = i + 1
                while j < len(original) and (not original[j].strip() or original[j][:1] in (" ", "\t")):
                    j += 1
                body = [ln.rstrip() for ln in original[i:j]]
                while body and not body[-1]:
                    body.pop()
                if len(body) > DEFINITION_DISPLAY_LINES:
                    body = body[:DEFINITION_DISPLAY_LINES] + ["  ..."]
                found.setdefault(qualified, FrozenDefinition(qualified, label, "\n".join(body)))
    names = [n for n in _IDENTIFIER.findall(strip_comments_keep_lines(headline)) if len(n) >= 3 and n not in set(exclude)]
    out: List[FrozenDefinition] = []
    for token in names:
        for qualified, definition in found.items():
            if (qualified == token or qualified.endswith("." + token)) and definition not in out:
                out.append(definition)
    return out


# --- the two regions ----------------------------------------------------------------------------
_DECL_START = re.compile(r"^(?:theorem|lemma|def|noncomputable|abbrev|private|protected|structure|inductive)\b")
_DECL_KEYWORD = re.compile(r"(?:^|\s)(?:theorem|lemma|def|abbrev|structure|inductive)\s+([A-Za-z_][\w.'?!]*)")
_PREFIX = re.compile(r"^(?:/--|/-|set_option|@\[|open\b)")


@dataclass
class Chunk:
    """One top-level declaration of a lemma block, with its name (``None`` if it has none)."""

    name: Optional[str]
    text: str


def split_declarations(text: str) -> List[Chunk]:
    """Split a lemma block into declarations (each with its docstring, attributes and ``set_option ... in``)."""
    chunks: List[List[str]] = []
    cur: List[str] = []
    has_decl = False
    in_comment = False
    for ln in text.strip("\n").split("\n"):
        col0 = ln[:1] not in (" ", "\t", "")
        starts_comment = col0 and ln.startswith(("/--", "/-"))
        if not in_comment and col0 and (_DECL_START.match(ln) or _PREFIX.match(ln)):
            if has_decl:
                chunks.append(cur)
                cur, has_decl = [], False
            # a modifier or attribute line may carry the keyword on the same line
            if re.search(r"\b(?:theorem|lemma|def|abbrev|structure|inductive)\b", ln):
                has_decl = True
        cur.append(ln)
        if starts_comment and "-/" not in ln:
            in_comment = True
        elif in_comment and "-/" in ln:
            in_comment = False
    if cur:
        chunks.append(cur)
    out: List[Chunk] = []
    for c in chunks:
        t = "\n".join(c).strip("\n")
        if not t.strip():
            continue
        m = _DECL_KEYWORD.search(strip_comments(t))
        out.append(Chunk(m.group(1) if m else None, t))
    return out


def declaration_signature(text: str, limit: int = 700) -> str:
    """A declaration's text up to its proof: cut at the first ``:=`` outside brackets (no proof body is shown)."""
    code = text
    depth, cut = 0, len(code)
    for i in range(len(code) - 1):
        ch = code[i]
        if ch in "([{⟨":
            depth += 1
        elif ch in ")]}⟩":
            depth -= 1
        elif depth <= 0 and code[i:i + 2] == ":=":
            cut = i
            break
    sig = code[:cut].rstrip()
    return sig if len(sig) <= limit else sig[:limit] + " ..."


def declaration_names(text: str) -> List[str]:
    return [c.name for c in split_declarations(text) if c.name]


@dataclass
class Assembled:
    """A proof file assembled from a frozen statement and the regions a prover supplies."""

    text: str
    lemma_first_line: int
    proof_first_line: int
    proof_last_line: int
    chunk_lines: List[Tuple[Chunk, int, int]] = field(default_factory=list)


def assemble_proof(statement: str, lemma_chunks: List[Chunk], proof: str) -> Assembled:
    """``statement`` with the lemma block and the proof region replaced (line numbers are 1-based)."""
    pre, rest = statement.split(M_LEM_B, 1)
    _, rest2 = rest.split(M_LEM_E, 1)
    line = pre.count("\n") + 2
    bodies: List[str] = []
    lines: List[Tuple[Chunk, int, int]] = []
    for ch in lemma_chunks:
        k = ch.text.count("\n") + 1
        lines.append((ch, line, line + k - 1))
        bodies.append(ch.text)
        line += k + 1
    lem_text = "\n\n".join(bodies)
    head = pre + M_LEM_B + "\n" + (lem_text + "\n" if lem_text.strip() else "") + M_LEM_E
    pre2, rest3 = rest2.split(M_PRF_B, 1)
    _, tail = rest3.split(M_PRF_E, 1)
    plines = proof.strip("\n").split("\n")
    nonblank = [ln for ln in plines if ln.strip()]
    ind = min((len(ln) - len(ln.lstrip()) for ln in nonblank), default=0)
    body = "\n".join(("  " + ln[ind:]) if ln.strip() else "" for ln in plines)
    full_head = head + pre2 + M_PRF_B + "\n"
    first = full_head.count("\n") + 1
    text = full_head + body + "\n  " + M_PRF_E + tail
    return Assembled(text, pre.count("\n") + 2, first, first + len(plines) - 1, lines)


def audit_line(statement: str) -> str:
    """The line appended to a proof file so that Lean prints the axioms of the headline."""
    return f"#print axioms {qualified_headline(statement)}\n"


def with_audit(text: str, statement: str) -> str:
    return text.rstrip("\n") + "\n\n" + audit_line(statement)


def dump_suffix(statement: str) -> str:
    """Appended to a compile (never to the file that is kept): Lean prints the headline's type with every
    name and instance fully elaborated, so two files can be compared by what their headline MEANS."""
    return f"\nset_option pp.all true in\n#check @{qualified_headline(statement)}\n"


def headline_dump(output: str, statement: str) -> str:
    """The ``#check @headline`` text of a compile's output (``""`` if it is absent).

    With ``pp.all`` Lean prints the constant with its universe levels (``@name.{u_1} : ...``); the text is cut from that
    line to the end of the output, which is where the dump command is placed."""
    name = re.escape(qualified_headline(statement))
    m = re.search(rf"(?m)^@?{name}(?:\.\{{[^}}\n]*\}})? :", output)
    return output[m.start():].strip() if m else ""


def region_texts(proof_file: str) -> Dict[str, str]:
    """The lemma block and the proof region of a proof file (``{}`` when a marker is missing)."""
    for mk in (M_LEM_B, M_LEM_E, M_PRF_B, M_PRF_E):
        if proof_file.count(mk) != 1:
            return {}
    lem = proof_file.split(M_LEM_B, 1)[1].split(M_LEM_E, 1)[0]
    prf = proof_file.split(M_PRF_B, 1)[1].split(M_PRF_E, 1)[0]
    return {"lemmas": lem, "proof": prf}


def outside_regions(text: str) -> Optional[Tuple[str, str, str]]:
    """The three frozen stretches of a statement or proof file: before the lemma block, between the two
    regions, after the proof region. ``None`` when a marker is missing or repeated."""
    if not region_texts(text):
        return None
    pre, rest = text.split(M_LEM_B, 1)
    _, rest2 = rest.split(M_LEM_E, 1)
    mid, rest3 = rest2.split(M_PRF_B, 1)
    _, tail = rest3.split(M_PRF_E, 1)
    return pre, mid, tail
