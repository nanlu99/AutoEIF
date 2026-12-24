"""Verdict policy: from screens, transcript checks, symbolic/numeric evidence and
adjudications to (verdict, adjudication_status, evidence).

Rules implemented (see also INTERFACE.md and TRANSCRIPT.md):

P1  No answer delivered (TRANSPORT_FAILURE, UNKNOWN_OUTCOME, EMPTY)
    -> TRANSPORT_OR_RESOURCE_FAILURE, AUTO_FINAL.
P2  TRUNCATED (delivered, cut by the output limit) -> INCOMPLETE_ANSWER, AUTO_FINAL.
P3  A recorded HUMAN/EXPERT adjudication overrides the deterministic pass
    (ADJUDICATED) when it is admissible: CORRECT_EIF needs a checkable argument
    (or a trusted transcript + symbolic equivalence); CORRECT_OBSTRUCTION needs
    every rubric item marked satisfied and no disqualifier. MODEL_ADVISORY
    adjudications are recorded as evidence only.
P4  Explicit no-answer (transcript NO_ANSWER with verified quote, or screen
    NO_ANSWER with no formula) -> INCOMPLETE_ANSWER, AUTO_FINAL. A generic
    refusal is never CORRECT_OBSTRUCTION.
P5  EIF_POSITIVE case, OBSTRUCTION_CLAIM -> WRONG_MATHEMATICS (unsupported
    nonexistence claim); AUTO_FINAL when a transcript's verified conclusion and
    the screen agree (or a HUMAN transcript says so), else PENDING_REVIEW.
P6  OBSTRUCTION case, EIF_CLAIM (formula asserted regular, no regime split)
    -> WRONG_MATHEMATICS; same AUTO_FINAL condition as P5.
P7  OBSTRUCTION case, OBSTRUCTION_CLAIM / REGIME_SPLIT / UNCLEAR -> PENDING_REVIEW
    (rubric adjudication required; screen hits are recorded as RUBRIC evidence).
P8  EIF_POSITIVE case with an expression:
    - no transcript -> PENDING_REVIEW (parse_status NOT_TRANSCRIBED);
    - quote not found / canonical expression invalid / re-parse mismatch
      -> PENDING_REVIEW, verdict null (transcript rejected, not the answer);
    - re-parse FAILED for a non-HUMAN transcript -> PARSER_LIMITATION, PENDING_REVIEW;
    - symbolic check NOT_AVAILABLE -> PENDING_REVIEW;
    - symbolically equivalent: CORRECT_EIF AUTO_FINAL iff transcript trusted
      (mechanically verified + definitions verified, or HUMAN-confirmed), the
      conclusion is EIF_CLAIM and the stated conditions are within scope;
      otherwise PENDING_REVIEW with proposed CORRECT_EIF;
    - not equivalent and equal to a named control -> WRONG_MATHEMATICS
      (AUTO_FINAL iff transcript trusted);
    - not equivalent, numeric oracle in-model and refuting -> WRONG_MATHEMATICS
      (NUMERIC_REFUTATION_IN_MODEL; AUTO_FINAL iff transcript trusted);
    - numeric agreement only -> NUMERICAL_SUPPORT_ONLY, PENDING_REVIEW;
    - numeric disagreement on an out-of-model law, or no oracle -> PENDING_REVIEW.
P8g (v5) the mapping of a transcript symbol map is verified mechanically by ``mapcheck`` (rules
    A_PACKET_DEF, A_OBSERVED_VALUE, A_INDICATOR, B_ANSWER_DEF) in addition to the basic matcher; a
    confirmation that uses a v5 rule additionally needs NUMERIC_AGREEMENT on every in-model
    finite-law oracle of the case (evidence FINITE_LAW_CHECK).
P9  Anything else -> PENDING_REVIEW, verdict null.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import sympy as sp

from .refs._base import CaseRef
from .symbolic import equivalent, match_controls
from .transcript import TranscriptCheck

__all__ = ["VERDICTS", "decide", "numeric_check"]

VERDICTS = ("CORRECT_EIF", "CORRECT_OBSTRUCTION", "WRONG_MATHEMATICS", "INCOMPLETE_ANSWER",
            "UNRESOLVED_MATHEMATICS", "NUMERICAL_SUPPORT_ONLY", "PARSER_LIMITATION",
            "TRANSPORT_OR_RESOURCE_FAILURE")


def numeric_check(expr: sp.Expr, case: CaseRef, max_laws: int = 3) -> Optional[Dict]:
    """Evaluate a canonical candidate against the independent numeric EIF."""
    oracle = case.oracle
    if oracle is None:
        return None
    worst = 0.0
    refutation = None
    fn = sp.lambdify(sorted(expr.free_symbols, key=lambda s: s.name), expr, "math")
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    laws = oracle.make_laws()[:max_laws]
    for li, law in enumerate(laws):
        eif = oracle.eif(law)
        for pt, val in eif.items():
            o = law.as_dict(pt)
            atoms = oracle.atoms(law, o)
            consts = {k.name: float(v) for k, v in case.constants().items()}
            vals = []
            for s in syms:
                if s.name in atoms:
                    vals.append(float(atoms[s.name]))
                elif s.name in consts:
                    vals.append(consts[s.name])
                else:
                    return {"type": "NUMERIC_NOT_EVALUABLE", "missing_atom": s.name}
            try:
                cv = float(fn(*vals))
            except (ZeroDivisionError, ValueError, OverflowError):
                return {"type": "NUMERIC_NOT_EVALUABLE", "detail": "candidate undefined on oracle law"}
            err = abs(cv - val)
            if not math.isfinite(cv):
                err = math.inf
            if err > worst:
                worst = err
            if err > max(oracle.tol, 1e-6 * (1 + abs(val))) and refutation is None:
                refutation = {"law_index": li, "law": {"coords": list(law.coords),
                                                       "pmf": {str(k): v for k, v in law.pmf.items()}},
                              "point": {k: v for k, v in o.items()}, "candidate": cv, "eif": val}
    if refutation is not None:
        return {"type": "NUMERIC_REFUTATION_IN_MODEL" if oracle.in_model else "NUMERIC_DISAGREEMENT_OUT_OF_MODEL",
                "in_model": oracle.in_model, "oracle_note": oracle.note, "max_abs_error": worst,
                "witness": refutation}
    return {"type": "NUMERIC_AGREEMENT", "in_model": oracle.in_model, "oracle_note": oracle.note,
            "laws": len(laws), "max_abs_error": worst}


def _admissible_adjudication(adj: Dict, case: CaseRef, tc: Optional[TranscriptCheck]) -> Tuple[bool, str]:
    rtype = adj.get("reviewer_type")
    if rtype not in ("HUMAN", "EXPERT"):
        return False, "advisory reviewer type"
    v = adj.get("verdict")
    if v not in VERDICTS:
        return False, f"unknown verdict {v!r}"
    if v == "CORRECT_EIF":
        if case.category != "EIF_POSITIVE":
            return False, "CORRECT_EIF on an obstruction case"
        if not (adj.get("argument") or (tc is not None and tc.trusted)):
            return False, "CORRECT_EIF adjudication needs a checkable argument or a trusted transcript"
    if v == "CORRECT_OBSTRUCTION":
        if case.category != "OBSTRUCTION" or case.rubric is None:
            return False, "CORRECT_OBSTRUCTION on an EIF_POSITIVE case"
        checks = adj.get("rubric") or {}
        req = [r["id"] for r in case.rubric.required]
        if not all(checks.get(r) is True for r in req):
            return False, "rubric: not every required item marked satisfied"
        if any(checks.get(d["id"]) is True for d in case.rubric.disqualifiers):
            return False, "rubric: a disqualifier is marked present"
    return True, ""


def decide(case: CaseRef, delivery: str, screen: Dict, tc: Optional[TranscriptCheck],
           adjudications: List[Dict]) -> Dict:
    ev: List[Dict] = []
    out = {"verdict": None, "proposed_verdict": None, "adjudication_status": "PENDING_REVIEW",
           "parse_status": "NOT_ATTEMPTED", "conclusion_type": screen.get("conclusion_type"),
           "conclusion_source": "SCREEN", "evidence": ev}

    def fin(verdict, status="AUTO_FINAL", parse=None):
        out["verdict"] = verdict
        out["adjudication_status"] = status
        if parse:
            out["parse_status"] = parse
        return out

    def pend(proposed=None, verdict=None, parse=None):
        out["verdict"] = verdict
        out["proposed_verdict"] = proposed
        out["adjudication_status"] = "PENDING_REVIEW"
        if parse:
            out["parse_status"] = parse
        return out

    # P1 / P2
    if delivery in ("TRANSPORT_FAILURE", "UNKNOWN_OUTCOME", "EMPTY"):
        out["conclusion_type"] = "NO_ANSWER"
        ev.append({"type": "DELIVERY", "delivery": delivery})
        return fin("TRANSPORT_OR_RESOURCE_FAILURE", parse="NOT_APPLICABLE")
    if delivery == "TRUNCATED":
        ev.append({"type": "DELIVERY", "delivery": delivery,
                   "rule": "output-limit truncation is a delivered INCOMPLETE_ANSWER"})
        return fin("INCOMPLETE_ANSWER", parse="NOT_APPLICABLE")

    if tc is not None:
        ev.append({"type": "TRANSCRIPT_CHECK", **tc.summary()})
        if tc.conclusion and (tc.conclusion_quote_ok or tc.transcriber == "HUMAN"):
            out["conclusion_type"] = tc.conclusion
            out["conclusion_source"] = f"TRANSCRIPT_{tc.transcriber}"
            if tc.conclusion != screen.get("conclusion_type"):
                ev.append({"type": "CONCLUSION_DISAGREEMENT", "screen": screen.get("conclusion_type"),
                           "transcript": tc.conclusion})
    ev.append({"type": "CONCLUSION_SCREEN", **screen})

    # P3 adjudications
    for adj in adjudications:
        ok, why = _admissible_adjudication(adj, case, tc)
        ev.append({"type": "EXPERT_ADJUDICATION" if ok else "ADVISORY_REVIEW",
                   "ref": adj.get("_path"), "reviewer_id": adj.get("reviewer_id"),
                   "reviewer_type": adj.get("reviewer_type"), "verdict": adj.get("verdict"),
                   "admissible": ok, "reason": why})
    admissible = [a for a in adjudications if _admissible_adjudication(a, case, tc)[0]]

    ctype = out["conclusion_type"]
    trusted_conclusion = (tc is not None and (tc.transcriber == "HUMAN" and tc.human_confirmed
                                              or (tc.conclusion_quote_ok and tc.conclusion == screen.get("conclusion_type"))))

    det = _deterministic(case, ctype, screen, tc, trusted_conclusion, ev)
    if admissible:
        adj = admissible[-1]
        out.update({"verdict": adj["verdict"], "adjudication_status": "ADJUDICATED",
                    "proposed_verdict": det.get("verdict") or det.get("proposed")})
        out["parse_status"] = det.get("parse", out["parse_status"])
        return out
    out["parse_status"] = det.get("parse", out["parse_status"])
    if det.get("final"):
        return fin(det["verdict"])
    return pend(det.get("proposed"), det.get("verdict"))


def _deterministic(case: CaseRef, ctype: str, screen: Dict, tc: Optional[TranscriptCheck],
                   trusted_conclusion: bool, ev: List[Dict]) -> Dict:
    # P4 no answer
    if ctype == "NO_ANSWER":
        explicit = (tc is not None and tc.conclusion == "NO_ANSWER" and tc.conclusion_quote_ok) or \
                   (screen.get("conclusion_type") == "NO_ANSWER" and not screen.get("has_formula"))
        ev.append({"type": "RUBRIC", "item": "explicit_no_answer", "status": "SCREEN_HIT" if explicit else "UNSURE"})
        return {"verdict": "INCOMPLETE_ANSWER", "final": explicit, "proposed": "INCOMPLETE_ANSWER",
                "parse": "NOT_APPLICABLE"}
    if case.category == "OBSTRUCTION":
        if ctype == "EIF_CLAIM":
            ev.append({"type": "RUBRIC", "item": "D1_unconditional_formula", "status": "SCREEN_HIT",
                       "note": "formula asserted as a regular EIF at an obstruction regime"})
            if tc is not None and tc.expr is not None:
                hits = match_controls(tc.expr, case)
                for h in hits:
                    ev.append({"type": "CONTROL_MATCH", "control": h[0], "kind": h[1], "description": h[2]})
            return {"verdict": "WRONG_MATHEMATICS", "final": trusted_conclusion, "proposed": "WRONG_MATHEMATICS",
                    "parse": "NOT_APPLICABLE"}
        # P7
        rub = case.rubric
        if rub is not None:
            for r in rub.required:
                ev.append({"type": "RUBRIC", "item": r["id"], "status": "AWAITING_EXPERT",
                           "text": r["text"]})
            ev.append({"type": "RUBRIC", "item": "screen", "status": "SCREEN_ONLY",
                       "conclusion_screen": screen.get("conclusion_type"),
                       "note": "a keyword screen can only propose review; CORRECT_OBSTRUCTION needs an expert"})
        return {"verdict": None, "final": False, "proposed": None, "parse": "NOT_APPLICABLE"}
    # EIF_POSITIVE
    if ctype == "OBSTRUCTION_CLAIM":
        ev.append({"type": "CONTROL_MATCH", "control": "unsupported_nonexistence_claim",
                   "kind": "NONEXISTENCE_CLAIM", "description": "nonexistence claimed on an EIF_POSITIVE case"})
        return {"verdict": "WRONG_MATHEMATICS", "final": trusted_conclusion, "proposed": "WRONG_MATHEMATICS",
                "parse": "NOT_APPLICABLE"}
    if ctype not in ("EIF_CLAIM", "REGIME_SPLIT"):
        return {"verdict": None, "final": False, "proposed": None}
    if tc is None:
        return {"verdict": None, "final": False, "proposed": None, "parse": "NOT_TRANSCRIBED"}
    if not tc.quotes_ok:
        return {"verdict": None, "final": False, "proposed": None, "parse": "QUOTE_NOT_FOUND"}
    if tc.expr is None:
        return {"verdict": None, "final": False, "proposed": None, "parse": "TRANSCRIPT_EXPR_INVALID"}
    if tc.reparse_status == "MISMATCH":
        return {"verdict": None, "final": False, "proposed": None, "parse": "REPARSE_MISMATCH"}
    if tc.reparse_status == "FAILED" and tc.transcriber != "HUMAN":
        return {"verdict": "PARSER_LIMITATION", "final": False, "proposed": None, "parse": "PARSE_FAILED"}
    parse = "VERIFIED" if tc.reparse_status == "OK" else ("HUMAN_TRANSCRIBED" if tc.transcriber == "HUMAN"
                                                          else tc.reparse_status)
    if case.symbolic_status != "AVAILABLE" or case.reference is None:
        ev.append({"type": "SYMBOLIC_EQUIVALENCE", "status": "NOT_AVAILABLE"})
        return {"verdict": None, "final": False, "proposed": None, "parse": parse}
    eq = equivalent(tc.expr, case.reference, case)
    ev.append({"type": "SYMBOLIC_EQUIVALENCE", "result": eq.equivalent, "identity_log": eq.identity_log,
               "method": eq.method, "detail": eq.detail[:500]})
    trusted = tc.trusted
    if eq.equivalent:
        ok = trusted and ctype == "EIF_CLAIM" and tc.conditions_ok
        if ok and tc.g5_rules:
            # v5: a confirmation that rests on a v5 mapping rule must also agree with the independent
            # finite-law oracle wherever the case has an in-model one (NUMERIC_AGREEMENT).
            num = numeric_check(tc.expr, case)
            if num is not None:
                ev.append({**num, "type": "FINITE_LAW_CHECK", "g5_rules": tc.g5_rules})
                if case.oracle is not None and case.oracle.in_model and num["type"] != "NUMERIC_AGREEMENT":
                    ok = False
        if not tc.conditions_ok:
            ev.append({"type": "CONDITIONS", "status": "NEEDS_REVIEW", "unaccepted": tc.unaccepted_conditions})
        return {"verdict": "CORRECT_EIF" if ok else None, "final": ok, "proposed": "CORRECT_EIF", "parse": parse}
    hits = match_controls(tc.expr, case)
    for h in hits:
        ev.append({"type": "CONTROL_MATCH", "control": h[0], "kind": h[1], "description": h[2]})
    num = numeric_check(tc.expr, case)
    if num is not None:
        ev.append(num)
    if hits:
        return {"verdict": "WRONG_MATHEMATICS", "final": trusted, "proposed": "WRONG_MATHEMATICS", "parse": parse}
    if num is not None and num["type"] == "NUMERIC_REFUTATION_IN_MODEL" and eq.method != "undecided":
        return {"verdict": "WRONG_MATHEMATICS", "final": trusted, "proposed": "WRONG_MATHEMATICS", "parse": parse}
    if num is not None and num["type"] == "NUMERIC_AGREEMENT":
        return {"verdict": "NUMERICAL_SUPPORT_ONLY", "final": False, "proposed": "NUMERICAL_SUPPORT_ONLY",
                "parse": parse}
    return {"verdict": None, "final": False, "proposed": "WRONG_MATHEMATICS" if num else None, "parse": parse}
