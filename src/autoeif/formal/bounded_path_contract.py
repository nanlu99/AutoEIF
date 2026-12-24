"""The bounded-score path-class clause, as the EXTERNAL contract states it.

The route ``expression_target_derivative_full_tangent`` (the target-derivative
request; on by default in the CLI) ends its headline
in a clause in StatLean's own vocabulary:

* the declared functional Ψ is pathwise differentiable at ``P`` relative to the
  class of bounded-score affine paths ``dP_t = (1 + t·g) dP`` (StatLean's
  ``NondominatedPathwiseDifferentiableAt`` on ``boundedScoreCone P``; van der
  Vaart §25.3 with the submodels of his Example 25.16);
* the tangent space of that class is all of ``L²₀(P)``;
* the candidate is the efficient influence function of every (hence the)
  pathwise derivative of Ψ relative to that class, and that derivative is the
  compiled one.

This module renders the clause for the INDEPENDENT side: the declared type the
runner elaborates outside the artifact. It shares no text with
``bounded_path_codegen``, which renders the same clause inside the proposed
certificate; the kernel-checked typed witness is what shows the two agree. It
names the path class explicitly and makes no claim about other QMD paths.
"""
from __future__ import annotations

import re
from typing import Optional, Sequence, Tuple

__all__ = [
    "SCOPE_VALUE", "REQUIRED_STATLEAN_MODULES", "bounded_path_clause",
    "bridged_statement", "SECOND_CLAUSE_MARKER", "bounded_path_statement_violation",
]

#: The proof-scope value a statement-bound, verified bridged headline earns.
SCOPE_VALUE = "PROVED_BOUNDED_SCORE_PATH_CLASS"

#: StatLean modules the clause is STATED against beyond `Core.EIF`. The
#: certificate imports the first and last literally, so the runner's
#: pre-compilation olean check (`runner.unaudited_statlean_imports`) reports a
#: host without them as UNAVAILABLE; `scripts/setup_lean.sh` builds them because
#: `lean/proofs/BoundedScorePath.lean` imports them.
REQUIRED_STATLEAN_MODULES: Tuple[str, ...] = (
    "StatLean.AsymptoticStatistics.Core.MassMethod",
    "StatLean.AsymptoticStatistics.ForMathlib.PairwiseQMDAnalytic",
    "StatLean.AsymptoticStatistics.Core.NondominatedQMDPath",
    "StatLean.AsymptoticStatistics.Core.NondominatedTangent",
    "StatLean.AsymptoticStatistics.Core.PathwiseVec",
    "StatLean.AsymptoticStatistics.Core.NondominatedPathwise",
)

#: Where every two-clause opt-in statement starts its affine-path clause.
SECOND_CLAUSE_MARKER = " ∧\n  ∀ (g"

_DIFFERENTIABLE = ("AsymptoticStatistics.Core.NondominatedPathwise."
                   "NondominatedPathwiseDifferentiableAt")
_TANGENT = "AsymptoticStatistics.Core.NondominatedTangent.tangentSpace"
_CLASS = "(AutoEIF.BoundedScorePath.boundedScoreCone P)"


def bounded_path_clause(functional: str, derivative: str, candidate: str,
                        regularity: Sequence[Tuple[str, str]] = ()) -> str:
    """The final clause of the declared headline.

    ``functional`` is Ψ as a Lean function of the measure, ``derivative`` the
    compiled derivative on ``⊤``, ``candidate`` the candidate's ``L²₀(P)``
    element. ``regularity`` lists score-free hypotheses ``(name, type)`` the
    affine-path clause carries per score; here they are premises of the clause.
    Nothing in it is quantified over an individual score.
    """
    premises = ""
    if regularity:
        premises = "∀ " + " ".join(f"({n} : {t})" for n, t in regularity) + ",\n    "
    return (
        premises
        + f"Nonempty ({_DIFFERENTIABLE} P {_CLASS}\n      ({functional})) ∧\n"
        + f"    {_TANGENT} {_CLASS} = ⊤ ∧\n"
        + f"    ∀ (hpd : {_DIFFERENTIABLE} P {_CLASS}\n      ({functional})),\n"
        + f"      Pathwise.IsEfficientInfluenceFunction P ({_TANGENT} {_CLASS})\n"
        + f"        hpd.derivative {candidate} ∧\n"
        + f"      ∀ (v : ↥({_TANGENT} {_CLASS})),\n"
        + f"        hpd.derivative v = {derivative} ⟨(v : ↥(L2ZeroMean P)), Submodule.mem_top⟩"
    )


def bridged_statement(two_clause: str, clause: str) -> str:
    """``A ∧ ∀ g s …, B`` becomes ``A ∧ (∀ g s …, B) ∧ <clause>``.

    The affine-path clause is parenthesised because a trailing ``∧`` would
    otherwise be read inside its ``∀``. The split point must be unique: a
    statement of another shape is refused rather than guessed at.
    """
    if two_clause.count(SECOND_CLAUSE_MARKER) != 1:
        raise ValueError("the opt-in statement has an unexpected shape")
    head, tail = two_clause.split(SECOND_CLAUSE_MARKER)
    return head + " ∧\n  (∀ (g" + tail + ") ∧\n  (" + clause + ")"


#: What a premise of the final clause may be: a score-free regularity condition
#: on ``P``. Anything else is refused.
_PREMISE = re.compile(
    r"^(?:Integrable \(fun ω => .* P|Measurable \S+|psiDen\d+ P [^≠]* ≠ 0)$")

#: Text that would make the final clause, or the theorem's own hypotheses,
#: ASSUME a derivative of the target along a path instead of proving it.
_PATH_TEXT = ("HasDerivAt", "affinePath", "withDensity", "Tendsto",
              "NondominatedPathwiseDifferentiableAt", "PathwiseDifferentiableAt")


def _mentions(text: str, word: str) -> bool:
    """Whether ``word`` occurs in ``text`` as an identifier (or a component of a dotted
    one), not inside a longer name: a coordinate spelled ``affinePath_c`` is not a mention
    of the path."""
    return re.search(r"(?<![\w'])" + re.escape(word) + r"(?![\w'])", text) is not None


def _split_premises(text: str) -> Optional[list]:
    """``(a : A) (b : B)`` -> ``["A", "B"]`` by bracket depth, or None."""
    out: list = []
    depth, start = 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return None
            if depth == 0:
                body = text[start + 1:i]
                if " : " not in body:
                    return None
                out.append(body.split(" : ", 1)[1].strip())
        elif depth == 0 and not ch.isspace():
            return None
    return out if depth == 0 else None


def bounded_path_statement_violation(expected_type: str) -> str:
    """Why this declared statement may NOT earn :data:`SCOPE_VALUE`, or ``""``.

    All the statistical content of the bounded-score conclusion is the
    derivative of the target along every bounded affine path. A statement that
    merely ASSUMED it — as a hypothesis of the theorem, or as a premise of the
    final clause — would still end in StatLean's predicate and would prove
    nothing about the target. This check refuses such a statement mechanically:

    * the statement ends in exactly one bounded-score clause, with the
      selected-path differentiability and the tangent-space equation;
    * that clause's premises are score-free regularity conditions only
      (integrability of a kernel, measurability of a coordinate, a non-zero
      source denominator) — no derivative, no path, no quantifier, no arrow;
    * the theorem's hypotheses (everything before its first conclusion clause)
      mention no path, no path derivative and no differentiability predicate;
    * the affine-path derivative is itself a CONCLUSION clause of the statement.

    It reads the declared type, which the kernel-checked typed witness binds to
    the certificate's theorem, so a proof cannot satisfy it by assumption.
    """
    opener = f"Nonempty ({_DIFFERENTIABLE} P {_CLASS}"
    if expected_type.count(opener) != 1:
        return "the statement does not end in exactly one bounded-score path-class clause"
    conclusion = "Pathwise.IsEfficientInfluenceFunction"
    if conclusion not in expected_type:
        return "the statement has no influence-function clause"
    hypotheses = expected_type.split(conclusion, 1)[0]
    for word in _PATH_TEXT:
        if _mentions(hypotheses, word):
            return (f"the theorem's hypotheses mention {word!r}: the path derivative "
                    "must be proved, not assumed")
    head, tail = expected_type.split(opener)
    if f"{_TANGENT} {_CLASS} = ⊤" not in tail:
        return "the final clause does not state the tangent space of the path class"
    if _mentions(tail, "HasDerivAt") or _mentions(tail, "affinePath"):
        return "the final clause states a path derivative instead of concluding from one"
    if "HasDerivAt (fun t =>" not in head.split(conclusion, 1)[1]:
        return "the affine-path derivative is not a conclusion of the statement"
    clause_start = head.rfind(" ∧\n")
    if clause_start < 0:
        return "the final clause is not a separate conjunct"
    lead = head[clause_start + len(" ∧\n"):].strip()
    if not lead.startswith("("):
        return "the final clause is not parenthesised"
    lead = lead[1:].strip()
    if not lead:
        return ""
    if not (lead.startswith("∀ ") and lead.endswith(",")):
        return "the final clause has an unexpected premise block"
    premises = _split_premises(lead[2:-1].strip())
    if premises is None:
        return "the final clause's premises could not be read"
    for premise in premises:
        if not _PREMISE.match(premise) or any(_mentions(premise, w) for w in _PATH_TEXT) or any(w in premise for w in ("∀", "→")):
            return ("a premise of the final clause is not a score-free regularity "
                    f"condition: {premise[:80]}")
    return ""
