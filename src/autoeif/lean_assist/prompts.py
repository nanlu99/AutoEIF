"""Every prompt text of ``autoeif lean-assist``, in one module.

The prompts: the statement, its repair, the sanity check (is the statement false as written), the plain-language
reading, the fidelity review (with a sufficiency verdict) and the proof round (with its accumulation protocol). The texts are plain
strings with ``<<name>>`` slots filled by :func:`fill`, so Lean's braces need no escaping. ``PROMPT_VERSION`` is
recorded in every report, record and statement header; change it whenever a text here changes what is asked.

A prompt only asks. What a reply may contain is decided by the static checks of
:mod:`autoeif.lean_assist.statement` and, for a proof, by the kernel and :mod:`autoeif.lean_assist.accept`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .signatures import library_signatures
from .statement import HEADLINE, M_LEM_B, M_LEM_E, M_PRF_B, M_PRF_E

PROMPT_VERSION = "lean_assist_v4"

@dataclass(frozen=True)
class ProblemContext:
    """What the model is told about the problem; every field comes from the system, none from a model."""

    spec_json: str
    plain_reading: str
    candidate_sympy: str
    candidate_latex: str
    candidate_sha256: str
    #: The optional frozen library block (:mod:`autoeif.lean_assist.library`): its name, version and type signatures.
    library_name: str = ""
    library_version: str = ""
    library_signatures: str = ""
    library_usage: str = ""
    #: The block's exact text and the one-comment stand-in shown in its place (the model reads signatures, not proofs).
    library_text: str = ""
    library_stub: str = ""


_SLOT = re.compile(r"<<([a-z_]+)>>")


def fill(template: str, **values: str) -> str:
    """``template`` with every ``<<name>>`` slot replaced in one pass (a slot-like text inside a value is left as it is)."""
    left = sorted({f"<<{k}>>" for k in _SLOT.findall(template) if k not in values})
    if left:
        raise ValueError(f"unfilled prompt slots: {left}")
    return _SLOT.sub(lambda m: values[m.group(1)], template)


def format_example() -> str:
    res = files("autoeif.lean_assist").joinpath("data").joinpath("format_example.lean")
    if res.is_file():
        return res.read_text(encoding="utf-8")
    return (Path(__file__).resolve().parent / "data" / "format_example.lean").read_text(encoding="utf-8")


def library_section(ctx: "ProblemContext") -> str:
    """The prompt section for the frozen library block (empty when there is none)."""
    if not ctx.library_name:
        return ""
    usage = f"\n{ctx.library_usage.strip()}\n" if ctx.library_usage.strip() else ""
    return (f"## LIBRARY BLOCK `{ctx.library_name}` (version {ctx.library_version}; frozen, pasted after the prelude, proved)\n"
            "These lemmas are in the file already. Use them by name in your statement and in proofs; you cannot change them. "
            "Signatures only:\n```\n" + (ctx.library_signatures or "(no signatures were supplied)") + "\n```\n" + usage)


def show(text: str, ctx: "ProblemContext") -> str:
    """``text`` as a prompt shows it: the library block, which the file carries in full, replaced by its stand-in."""
    if ctx.library_text and ctx.library_stub and ctx.library_text in text:
        return text.replace(ctx.library_text, ctx.library_stub, 1)
    return text


_SIG_NAME = re.compile(r"^(?:@(\S+)|(?:private\s+|protected\s+|noncomputable\s+)*(?:theorem|lemma|def|abbrev|structure|inductive|class)\s+(\S+))")


def signature_names(signatures: str) -> set:
    """The declaration names of a signature listing (one declaration per line, ``@name : type`` or ``theorem name ...``)."""
    out = set()
    for line in signatures.splitlines():
        m = _SIG_NAME.match(line.strip())
        if m:
            out.add(m.group(1) or m.group(2))
    return out


def without_names(signatures: str, names: set) -> str:
    """``signatures`` without the lines whose declaration is one of ``names`` (a name listed twice is shown once)."""
    keep = []
    for line in signatures.splitlines():
        m = _SIG_NAME.match(line.strip())
        if m and (m.group(1) or m.group(2)) in names:
            continue
        keep.append(line)
    return "\n".join(keep)


# --------------------------------------------------------------------------------------------
# the problem
# --------------------------------------------------------------------------------------------
PROBLEM_BLOCK = """### The problem

#### Typed specification (JSON, as given to the system)
```json
<<spec_json>>
```

#### Plain-English reading of the specification (deterministic, produced by the system's `explain-spec`)
```
<<plain_reading>>
```

#### The system's candidate efficient influence function phi (from its report)
`*_star` is the evaluation point O* = (Y*, A*, Z*, ...); `f` is the joint probability mass function of the observed data;
an `Integral` over a discrete coordinate is a sum under the counting measure.
sympy form:
```
<<candidate_sympy>>
```
LaTeX form:
```latex
<<candidate_latex>>
```
The claim to formalise: phi is the efficient influence function of Psi at P in the model above. You may restate phi
in an equivalent simpler closed form inside the Lean statement, but it must be the SAME function of (O*, P).
"""


def problem_block(ctx: ProblemContext) -> str:
    return fill(PROBLEM_BLOCK, spec_json=ctx.spec_json.strip(), plain_reading=ctx.plain_reading.strip(),
                candidate_sympy=ctx.candidate_sympy.strip(), candidate_latex=ctx.candidate_latex.strip())


# --------------------------------------------------------------------------------------------
# the statement
# --------------------------------------------------------------------------------------------
STATEMENT_RULES = """## What you must produce
YOUR PART of a Lean 4 file, in ONE fenced ```lean block. The PRELUDE (imports, `open` lines, the namespace
`AutoEIF.PsiDeriv` with its proved lemmas) is prepended to your block mechanically: do NOT repeat it and write no
`import` line. Your block continues right after the line `end AutoEIF.PsiDeriv`. The assembled file must typecheck with
exactly one `sorry`, the proof of the headline theorem `<<headline>>`.

## What the headline theorem says ("phi is the efficient influence function of Psi at P in the model")
Model the observation as measurable coordinate maps on an abstract measurable space `Ω` with a probability measure `P`
(`Y : Ω → ℝ`, ...; a discrete 0/1 coordinate is `∀ ω, G ω = 0 ∨ G ω = 1`; state the typed assumptions of the problem as
hypotheses on `P`). The statement has these parts:
 (a) `psiFun (Q : Measure Ω) ... : ℝ` defines Psi AS A FUNCTION OF THE MEASURE Q with EVERY nuisance (conditional
     expectation, regression, propensity, density, root of an estimating equation, ...) recomputed under Q. Nothing
     may be frozen at P, clipped, or replaced by a free function or a surrogate. Prefer explicit integrals and
     ratios of integrals over events to abstract conditional expectations when the conditioning variable is discrete.
 (b) phi is an explicit function of the evaluation point and of P (nuisances computed from P). The theorem concludes
     `MemLp phi 2 P` and `∫ phi ∂P = 0`.
 (c) for EVERY bounded, measurable, mean-zero score `s` (`|s| ≤ cM`, `0 < cM`; bounded scores are dense in the whole
     tangent space L²₀(P) of a nonparametric model): `AutoEIF.PsiDeriv.affinePath P s 0 = P`, the path is a probability
     measure absolutely continuous w.r.t. P for `|t| < 1/cM`, and
     `HasDerivAt (fun t => psiFun (AutoEIF.PsiDeriv.affinePath P s t) ...) (∫ ω, phi ω * s ω ∂P) 0` (two-sided).
 The model is nonparametric: its tangent space is all of L²₀(P), so membership of phi in the tangent space is
 automatic once (b) holds.

## Rules (binding)
 R1. psiFun equals the problem's Psi at every law Q the path visits: no frozen nuisance, no clipping, no surrogate.
 R2. Hypotheses: only those of the problem (typed assumptions, positivity, discreteness of declared coordinates) plus
     regularity the mathematics genuinely needs (measurability, integrability, moments). Say in a comment what each
     hypothesis means and which are NOT in the problem. NEVER add a hypothesis that is false for typical laws, that
     restricts P to degenerate laws, that assumes the conclusion, that trivialises the tangent space, or that is
     quantified over all t. Tie every nuisance in psiFun and phi to P or Q (no free nuisance functions).
 R3. HYPOTHESIS SUFFICIENCY. The statement must be TRUE as written, so every hypothesis the conclusion needs must be present.
     Go through each conjunct of the conclusion and each term of phi and of psiFun:
      * `MemLp phi 2 P`: EVERY term of phi must be in L². For a term `x * y` (a product of two random quantities, e.g. `X * Y`,
        `m(Z)^2 * (Y - m(Z))^2`, `Y * Y`) assume what makes the product square-integrable: boundedness, or both factors in L⁴
        (`MemLp X 4 P`), or `MemLp (fun ω => X ω * Y ω) 2 P` directly. A product of two L² functions is in general only in L¹, so
        `X, Y ∈ L²` alone is NOT enough. Conditional means used as nuisances must be bounded or in L⁴ as the terms require.
      * Quotients: positivity or a lower bound of every denominator (cell probabilities, propensities, conditional probabilities),
        also along the path.
      * The derivative along bounded affine paths: every integral that appears in psiFun(P_t) must be finite for the bounded scores
        (integrability of the coordinates times cell indicators).
      * Write, in a comment above the theorem, a short "sufficiency check": for each conjunct, which hypotheses give it. If a
        hypothesis strengthens the problem (bounded outcome, finite support, L⁴ moment), say so in the comment; prefer the weakest
        sufficient one (product in L², then L⁴, then bounded).
 R3b. If you use `set_option ... in`, put it BEFORE the docstring: `set_option maxHeartbeats 400000 in`, then `/-- doc -/`, then
     `theorem ...`; a docstring followed by `set_option` is a syntax error. `open scoped X` lines are allowed.
 R4. The part you write contains exactly one `sorry`, the proof of `<<headline>>`, and no `axiom`, `admit`,
     `native_decide`, `opaque`, `unsafe`, `instance`, `attribute`, `variable`, `local`, `scoped`, `macro`/`syntax`/
     `notation`/`elab`, no `import`, and `set_option` only as `set_option maxHeartbeats N in` or
     `set_option maxRecDepth N in` on a line of its own. The only theorem in your part is the headline one.
 R5. Comments: say in plain words what the definitions and the headline mean. The user reads them.

## Exact layout of the end of the file (the markers are checked mechanically)
```lean
-- ... your definitions (psiFun, phi, ...) ...

<<lem_b>>
<<lem_e>>

/-- docstring: what the theorem says, and each hypothesis -/
theorem <<headline>> ... :
    ... := by
  <<prf_b>>
  sorry
  <<prf_e>>
```
The two marker pairs occur exactly once each. The lemma block stays empty in the statement: a prover fills it and replaces `sorry`.
"""


def statement_rules() -> str:
    return fill(STATEMENT_RULES, headline=HEADLINE, lem_b=M_LEM_B, lem_e=M_LEM_E, prf_b=M_PRF_B, prf_e=M_PRF_E)


STATEMENT_TASK = """# Task: write the Lean 4 STATEMENT that the system's candidate is the efficient influence function

AutoEIF derived the candidate below and checked it numerically. It has NO Lean proof route for this problem, so it
has no Lean certificate. In this task a language model (you) writes the Lean theorem STATEMENT; a language model will
later try to prove it; the user will read and confirm your statement before any proof is attempted; the Lean kernel
checks the proof. The result is an LLM-assisted result of AutoEIF, and it is only as good as your statement. An unfaithful or
false statement is worse than none.

<<problem>>
<<rules>>
<<libsection>>
<<variant>>## PRELUDE (prepended to your block automatically; shown so that you know exactly what is available)
```lean
<<prelude>>
```

## One complete example of a statement block (proof still `sorry`)
It states the same kind of theorem for another functional. Your block has the same layout.
```lean
<<example>>
```

Reply with YOUR PART (everything after the prelude) in ONE ```lean fenced block.
"""


def variant_note(index: int, count: int) -> str:
    """The paragraph that tells a statement author it is one of several independent candidates (empty for a single one)."""
    if count <= 1:
        return ""
    return (f"## Statement candidate {index} of {count}\n"
            "The user asked for several independent formulations of this statement and will compare them side by side before "
            "confirming one. Write your own formulation; where the problem leaves a choice (the form of a nuisance, the weakest "
            "sufficient moment hypothesis, how a conditional mean is written), choose the one you judge most faithful and say why "
            "in a comment.\n\n")


def statement_prompt(ctx: ProblemContext, prelude: str, *, index: int = 1, count: int = 1) -> str:
    return fill(STATEMENT_TASK, problem=problem_block(ctx), rules=statement_rules(), libsection=library_section(ctx),
                variant=variant_note(index, count), prelude=show(prelude, ctx).rstrip(), example=format_example().rstrip())


STATEMENT_REPAIR = """# Task: repair your Lean 4 statement (same task as before)

<<problem>>
<<rules>>
<<libsection>>
## Your previous block (the prelude is prepended automatically)
```lean
<<previous>>
```

## What is wrong with it
```
<<problems>>
```

Fix it so that the file typechecks with exactly one `sorry` (in `<<headline>>`), keeping the statement faithful to the
problem and TRUE as written. Reply with the COMPLETE corrected block (no prelude, no imports) in ONE ```lean fenced block.
"""


def statement_repair_prompt(ctx: ProblemContext, previous: str, problems: str) -> str:
    return fill(STATEMENT_REPAIR, problem=problem_block(ctx), rules=statement_rules(), libsection=library_section(ctx),
                previous=previous.rstrip(), problems=problems.strip(), headline=HEADLINE)


# --------------------------------------------------------------------------------------------
# the sanity check: is the statement false as written?
# --------------------------------------------------------------------------------------------
SANITY = """# Task: is this Lean statement TRUE? (counterexample search, one reply)

A model wrote the Lean 4 statement below ("phi is the efficient influence function of Psi at P in a nonparametric model": phi in L²,
mean zero, and a two-sided HasDerivAt of t -> psiFun(P_t) at 0 with derivative the integral of phi*s, for every bounded measurable mean-zero
score s, where P_t = (1 + t s) P). A prover will later try to prove it (the fixed prelude defines
`affinePath P s t := P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))`); if it is FALSE the prover wastes its whole budget. Your job:
look for a way the statement can be false even though every hypothesis holds. Check in particular:
 1. each conjunct of the conclusion against the hypotheses: is every term of phi in L² (a product of two L² functions is not)? are all
    integrals that occur in psiFun(P_t) finite? are all denominators bounded away from zero along the path?
 2. measurability and pathological-version issues (a function that is only a.e. equal to a measurable one, non-measurable nuisance functions);
 3. whether psiFun(P_t) is really the problem's functional (its derivative must equal the integral of phi*s: check on a 2- or 3-point law
    if you can);
 4. whether the hypotheses can all hold simultaneously (non-vacuous; not quantified over all t);
 5. a one-sided or clipped definition of the derivative or of the path.
Be concrete: give the counterexample (law, variables, values) or say precisely why none exists. Do not try to prove the statement.

<<problem>>
<<report>>## The statement (everything after the fixed prelude)
```lean
<<statement>>
```

Reply in exactly this format (plain text, no code fences):
VERDICT: ok | counterexample
CONJUNCT: <which conjunct or hypothesis is affected, or none>
DETAILS: <concrete counterexample, or the short argument why the statement is true>
FIX: <the minimal extra hypothesis that repairs it, or none>
"""


PROVER_REPORT = """## Reports of a prover (model output, not verified)
A language model that tried to PROVE this statement reported, in <<count>> consecutive rounds, that the statement is false as written.
Its reports (a counterexample or the reason it gave):
```
<<reports>>
```
Check whether they identify a real counterexample or a real gap in the hypotheses. A report can be wrong (the prover may have
failed to find a proof): answer `VERDICT: counterexample` only when you can state a concrete law or a concrete missing hypothesis.

"""


def sanity_prompt(ctx: ProblemContext, statement_part: str, prover_reports: Optional[Sequence[str]] = None) -> str:
    report = ""
    if prover_reports:
        report = fill(PROVER_REPORT, count=str(len(prover_reports)),
                      reports="\n---\n".join(r.strip()[:2000] for r in prover_reports))
    return fill(SANITY, problem=problem_block(ctx), report=report, statement=statement_part.rstrip())


def sanity_issue_text(reply: str) -> str:
    """The CONJUNCT / DETAILS / FIX text of a sanity reply, for the repair prompt."""
    m = re.search(r"CONJUNCT:\s*(.*)", reply, flags=re.S)
    return (m.group(0) if m else reply).strip()


def sanity_verdict(reply: str) -> str:
    """``SOUND`` (``VERDICT: ok``), ``DEFECT`` (``VERDICT: counterexample``) or ``UNCLEAR`` (a reply that does not follow the format)."""
    m = re.search(r"VERDICT:\s*(ok|counterexample|sound|defect)", reply, flags=re.I)
    if not m:
        return "UNCLEAR"
    return "DEFECT" if m.group(1).lower() in ("counterexample", "defect") else "SOUND"


# --------------------------------------------------------------------------------------------
# the reading and the fidelity review (both advisory; both labelled as model output)
# --------------------------------------------------------------------------------------------
READING = """# Task: say in plain language what a Lean statement claims

A person who does not read Lean will confirm or reject this statement on the basis of your text, so be exact and
neutral: describe what is written, do not defend it. Do not say that anything is proved.

<<problem>>
## The Lean statement (the part after the fixed prelude)
```lean
<<statement>>
```

Reply in exactly this format (plain text, no code fences):
READING: <one or two short paragraphs: what the functional psiFun is as a function of the measure, what phi is, and what the theorem concludes>
HYPOTHESES:
- <hypothesis as written>: <what it means>; CLASS: problem | technical-regularity | nuisance-linking | strengthening-of-the-model
CONCLUSION: <what the theorem concludes, including which paths and scores it covers>
NOT_COVERED: <what the statement does not say: paths outside the bounded affine paths, estimation, asymptotics>
"""


def reading_prompt(ctx: ProblemContext, statement_part: str) -> str:
    return fill(READING, problem=problem_block(ctx), statement=statement_part.rstrip())


FIDELITY = """# Task: adversarial fidelity review of a Lean statement (you see the problem, the statement and its reading, not any proof)

A language model wrote the Lean 4 statement below and a plain-language reading of it. Decide whether the statement
FAITHFULLY says "phi is the efficient influence function (EIF) of Psi at P in this model": along every bounded measurable
mean-zero score path the derivative of t -> Psi(P_t) at 0 equals E_P[phi s], phi has mean zero and finite variance, and phi
lies in the tangent space (all of L²₀(P): the model is nonparametric). Be adversarial. Check in particular:
 1. psiFun: is `psiFun Q` really Psi evaluated at the measure Q, with EVERY nuisance recomputed under Q, or is something
    frozen at P, a free function, a surrogate? Is it the right functional (conditioning sets, fixed laws, denominators,
    estimating equation)?
 2. Is the phi of the statement the SAME function as the system's candidate? Check term by term.
 3. Hypotheses: list each one that is not in the problem. Classify: harmless technical, nuisance linking, strengthening of
    the model, or TRIVIALISING (assumes the conclusion, degenerate laws only, jointly unsatisfiable, quantified over all t,
    a free nuisance not tied to P). Are the moment and integrability hypotheses SUFFICIENT for the statement to be true?
 4. Conclusion: a two-sided `HasDerivAt` at 0 of t -> psiFun(P_t) with derivative ∫ phi s dP for every bounded measurable
    mean-zero s, with `MemLp phi 2 P` and mean zero? Or weaker?
 5. Is the path class (bounded scores, path (1+ts)P) the whole tangent set, and are the paths in the model?
 6. SUFFICIENCY: are the hypotheses sufficient for the conclusion? Check each term of phi for membership in L² (a product of two L²
    functions is only L¹: look for X*Y and m(Z)^2*(Y-m)^2 terms), each denominator, each integral in psiFun(P_t); try to construct a
    counterexample (a law satisfying all hypotheses where a conjunct fails). Answer SUFFICIENT below.

<<problem>>
## The Lean statement (the part after the fixed prelude)
```lean
<<statement>>
```
## The model's own plain-language reading of it
```
<<reading>>
```

Reply in exactly this format (plain text, no code fences):
VERDICT: faithful | not faithful | unclear
SUFFICIENT: yes | no | unclear
PSIFUN: correct | incorrect | unclear
PHI_MATCHES_CANDIDATE: yes | no | unclear
TRIVIALISING_OR_FALSE_RISK: none | <list>
RESTRICTIONS_BEYOND_PROBLEM: none | <list>
READING_MATCHES_STATEMENT: yes | no | unclear
REASON: <one paragraph>
"faithful" means the statement says the right thing (harmless technical restrictions listed under RESTRICTIONS are fine); "not faithful"
means a defect in 1-5, and also answer "not faithful" if SUFFICIENT is no.
"""


def fidelity_prompt(ctx: ProblemContext, statement_part: str, reading: str) -> str:
    return fill(FIDELITY, problem=problem_block(ctx), statement=statement_part.rstrip(), reading=reading.strip())


def fidelity_sufficient(reply: str) -> str:
    """The ``SUFFICIENT`` answer of a fidelity review: ``yes``, ``no`` or ``unclear``."""
    m = re.search(r"SUFFICIENT:\s*(yes|no|unclear)", reply, flags=re.I)
    return m.group(1).lower() if m else "unclear"


def fidelity_verdict(reply: str) -> str:
    m = re.search(r"VERDICT:\s*(not faithful|faithful|unclear)", reply, flags=re.I)
    return m.group(1).lower() if m else "unclear"


# --------------------------------------------------------------------------------------------
# the proof
# --------------------------------------------------------------------------------------------
PROOF_TASK = """# Task: prove the frozen Lean 4 theorem `<<headline>>` by accumulating lemmas (round <<round>> of at most <<max_rounds>>)<<attempt>>

You are a Lean 4 / Mathlib prover (Lean <<toolchain>>, Mathlib, StatLean). The frozen statement file below typechecks with one `sorry`. Prove
`<<headline>>`. Nothing in the file may change except the lemma block (between `<<lem_b>>` and `<<lem_e>>`, immediately before the theorem)
and the proof body; your reply is spliced into the file mechanically.

HOW THE ROUNDS WORK: every round you can send up to three fenced blocks:
 * ```lemmas : complete auxiliary lemmas and definitions WITH proofs (no `sorry`). Each declaration is compiled; every one that compiles
   and rests on no open lemma is KEPT permanently as ACCEPTED and is available in all later rounds, so you never repeat it. A declaration
   with the name of an OPEN lemma replaces that placeholder. Do not reuse the name of an accepted lemma (a repeat is ignored).
 * ```plan : lemma STATEMENTS with `sorry` as the proof ("open lemmas"): you plan the decomposition; the placeholders are typechecked,
   kept, and the main proof may use them at once. Prove them in later rounds (send the same name in ```lemmas). Final success needs ZERO
   open lemmas. A lemma that compiles but uses an open lemma stays open until the lemmas it uses are proved.
 * ```proof : the tactic proof of `<<headline>>` (what replaces `sorry`, without the `by`); it may use accepted and open lemmas. It is checked
   every round and must not contain `sorry`. It may be empty while you are still proving lemmas.
Work in small steps: decompose the proof into lemmas of moderate size (a few to about 60 lines each), accept the easy ones first, keep the main
proof short (it should mostly assemble lemmas). A long single reply is risky: a reply that reaches the output limit is lost completely (hidden
reasoning counts), so plan briefly and write Lean text early. Your reply is limited to <<max_output_tokens>> tokens. Errors of this round are
shown to you in the next round.

Forbidden in any block: `sorry` (except in ```plan), `admit`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, `opaque`, `macro`/`syntax`/
`elab`/`notation`, `instance`, `attribute`, `variable`, `local`, `import`, `namespace`/`section`/`end`/`universe`/`export`, `partial`, `#eval`, a
bare `open` (write `open Foo in` before one declaration or tactic; `open scoped X` is fine), and `set_option` other than
`set_option maxHeartbeats N in` / `set_option maxRecDepth N in` (write it BEFORE the docstring, never after). `#print axioms <<headline>>` may show
only `propext`, `Classical.choice`, `Quot.sound`.

NAMES: accepted and open lemmas are listed with their fully qualified names. Your lemmas are compiled in the scope shown below, so a lemma `foo`
you write there has the full name `<namespace>.foo`; call a listed lemma by its short name or by its full name, and never write `_root_.` before it
(`_root_.foo` names a declaration outside every namespace, which does not exist).

STATEMENT FALSE: only when you believe the statement is FALSE as written (not merely hard to prove), add a fourth fenced block ```verdict whose first
line is `STATEMENT_FALSE: <a concrete counterexample, or the exact reason the statement cannot hold>`. Send no ```verdict block otherwise. A reply
may carry it together with lemmas, plan and proof.

## Where your lemmas are compiled
```
<<scope>>
```

## Library: lemma signatures that exist (checked with `#check`; no proof bodies)
Mathlib, StatLean and prelude lemmas, as they resolve with the opens of the file (`open MeasureTheory`, ...). Only names listed here or in the
file are guaranteed to exist.
```
<<library>>
```
<<libsection>>
## The frozen statement file
```lean
<<statement>>
```

<<state>>
## Reply format
Up to three fenced blocks, labelled exactly ```lemmas, ```plan, ```proof (any of them may be omitted or empty), and a ```verdict block only as
described above. Do not repeat the statement file or accepted lemmas.
"""

FIRST_ROUND_STATE = "## State: round 1. Nothing is accepted yet and there is no open lemma.\n"

ROUND_STATE = """## <<heading>>

### ACCEPTED lemmas (signatures only; compiled and kept; do not repeat)
```lean
<<accepted>>
```

### OPEN lemmas (placeholders with `sorry`, usable now, and lemmas that wait for one; prove a placeholder by sending the same name in ```lemmas)
```lean
<<open_lemmas>>
```

### Lemmas of your last round that FAILED (not kept; fix them or replace them)
```lean
<<failed>>
```

### Your last main proof
```lean
<<proof>>
```

### Lean errors of the last round (errors only; line numbers are relative to the named lemma or to your proof block; truncated)
```
<<errors>>
```
"""


#: A lemma as the prompt lists it: its text (a signature for an accepted lemma) and its declared name.
LemmaListing = Union[str, Tuple[str, Optional[str]]]


def scope_text(namespace: str, opens: Sequence[str]) -> str:
    """The compilation scope of the lemma block, as the prompt shows it."""
    lines = [f"namespace {namespace}" if namespace else "(no namespace: short and full names coincide)"]
    lines += list(opens)
    return "\n".join(lines)


def qualified(namespace: str, name: Optional[str]) -> str:
    """The full name of a lemma declared as ``name`` in ``namespace``."""
    if not name:
        return ""
    if name.startswith("_root_."):
        return name[len("_root_."):]
    return f"{namespace}.{name}" if namespace else name


def _listing(item: LemmaListing, namespace: str, tag: str) -> str:
    text, name = (item, None) if isinstance(item, str) else item
    full = qualified(namespace, name)
    if not full:
        return f"{text}   -- {tag}"
    if "\n" in text:
        return f"-- {tag}: full name {full}\n{text}"
    return f"{text}   -- {tag}: full name {full}"


def proof_prompt(statement: str, *, headline: str, round_no: int, max_rounds: int, max_output_tokens: int, toolchain: str,
                 accepted: Optional[Sequence[LemmaListing]] = None, open_lemmas: Optional[Sequence[LemmaListing]] = None,
                 failed: Optional[List[str]] = None, proof: str = "", errors: str = "", library_block: str = "",
                 block_signatures: str = "", namespace: str = "", opens: Sequence[str] = (), attempt: str = "") -> str:
    """The prompt of one proof round. ``accepted`` holds the SIGNATURES of the accepted lemmas, ``open_lemmas`` the full texts of the
    open ones (each either a text or ``(text, declared name)``; a name is listed with its fully qualified name in ``namespace``),
    ``failed`` the texts of last round's lemmas that Lean did not accept. ``opens`` are the ``open`` commands in effect where the
    lemma block is compiled. ``block_signatures`` is the listing of a frozen library block: its names are left out of the general
    signature list, which is shown beside it. ``attempt`` labels one of several independent attempts."""
    accepted, open_lemmas, failed = list(accepted or []), list(open_lemmas or []), failed or []
    if round_no <= 1 and not (accepted or open_lemmas or failed or proof or errors):
        state = FIRST_ROUND_STATE
    else:
        state = fill(ROUND_STATE, heading=("State at the start of round 1: lemmas carried over from an earlier statement of this run, "
                                           "checked again against this statement" if round_no <= 1 else f"State after round {round_no - 1}"),
                     accepted="\n".join(_listing(a, namespace, "ACCEPTED") for a in accepted) or "(none yet)",
                     open_lemmas="\n\n".join(_listing(o, namespace, "OPEN") for o in open_lemmas) or "(none)",
                     failed="\n\n".join(failed) or "(none)",
                     proof=proof.strip() or "(none)", errors=errors.strip() or "(none)")
    return fill(PROOF_TASK, headline=headline, round=str(round_no), max_rounds=str(max_rounds),
                toolchain=toolchain, lem_b=M_LEM_B, lem_e=M_LEM_E, max_output_tokens=str(max_output_tokens),
                library=without_names(library_signatures(), signature_names(block_signatures)),
                libsection=library_block, statement=statement.rstrip(), state=state, scope=scope_text(namespace, opens),
                attempt=f" ({attempt}; independent of the other attempts, which you cannot see)" if attempt else "")


def parse_proof_reply(reply: str) -> Dict[str, Optional[str]]:
    """``{"lemmas", "plan", "proof"}`` (text or ``None``) from the fenced blocks of a proof reply."""
    from .statement import fenced_blocks

    out: Dict[str, Optional[str]] = {"lemmas": None, "plan": None, "proof": None}
    for label, body in fenced_blocks(reply):
        label = {"lemma": "lemmas", "plans": "plan"}.get(label, label)
        if label in ("lemmas", "plan") and out[label] is None:
            out[label] = body
        elif label in ("proof", "lean", "lean4") and out["proof"] is None:
            out["proof"] = body
    return out


_VERDICT_FALSE = re.compile(r"^\s*STATEMENT_FALSE\s*:[ \t]*(.*)\Z", flags=re.S)


def parse_verdict(reply: str) -> Optional[str]:
    """The reason of a ```verdict block that starts with ``STATEMENT_FALSE:``, or ``None`` when the reply carries no such block.

    The prover is asked for this block only when it believes the statement is false; no free text is read for it."""
    from .statement import fenced_blocks

    for label, body in fenced_blocks(reply):
        if label == "verdict":
            m = _VERDICT_FALSE.match(body)
            if m:
                return m.group(1).strip() or "(no reason given)"
    return None


def listing(lines: List[str]) -> str:
    return "\n".join(lines)
