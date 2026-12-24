"""Transcripts: lossless mappings of one stored answer into a case's canonical form.

Format and rules: see ``grading/TRANSCRIPT.md``. This module loads transcripts
(keyed by the SHA-256 of the raw answer text, so they are model-blind) and runs
the mechanical checks:

* every quote (conclusion, final expression, each symbol-map definition, each
  condition and regime statement) must occur verbatim, up to whitespace runs, in
  the raw answer;
* the transcript's canonical SymPy expression must parse strictly in the case's
  alphabet;
* the quoted final-expression LaTeX is re-parsed under the symbol map
  (``latex.reparse``) and must equal the transcript's SymPy expression;
* each symbol-map definition is checked by the deterministic definition
  matcher (``definitions.py``) where possible.

The raw answer is never modified.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import sympy as sp
import yaml

from .definitions import definition_matches
from .latex import quote_present, reparse
from .mapcheck import (
    RULES_G5,
    build_renaming,
    extract_definitions,
    indicator_rule,
    packet_heads,
    verify_fragment,
)
from .refs._base import CONSTANT, KNOWN, NUISANCE, OBSERVED, TARGET, CaseRef
from .symbolic import is_zero

__all__ = ["TRANSCRIBERS", "CONCLUSIONS", "TranscriptCheck", "load_transcripts", "check_transcript"]

TRANSCRIBERS = ("DETERMINISTIC", "HUMAN", "MODEL_ADVISORY")
CONCLUSIONS = ("EIF_CLAIM", "OBSTRUCTION_CLAIM", "NO_ANSWER", "REGIME_SPLIT", "UNCLEAR")
_PRECEDENCE = {"HUMAN": 0, "DETERMINISTIC": 1, "MODEL_ADVISORY": 2}


@dataclass
class TranscriptCheck:
    path: str
    transcriber: str
    review_id: Optional[str]
    conclusion: Optional[str]
    conclusion_quote_ok: bool
    quotes_ok: bool
    missing_quotes: List[str] = field(default_factory=list)
    expr: Optional[sp.Expr] = None
    expr_error: str = ""
    reparse_status: str = "NOT_APPLICABLE"   # OK | MISMATCH | FAILED | NOT_APPLICABLE
    reparse_detail: str = ""
    parser: Optional[str] = None
    normalisation_rules: List[str] = field(default_factory=list)
    definitions_verified: bool = False
    unverified_definitions: List[str] = field(default_factory=list)
    definition_rules: List[Dict] = field(default_factory=list)   # v5: which rule verified each entry
    conditions: List[Dict] = field(default_factory=list)
    conditions_ok: bool = True
    unaccepted_conditions: List[str] = field(default_factory=list)
    regime_statements: List[Dict] = field(default_factory=list)
    human_confirmed: bool = False
    raw: Dict = field(default_factory=dict)

    @property
    def mechanically_verified(self) -> bool:
        return self.quotes_ok and self.expr is not None and self.reparse_status == "OK"

    @property
    def g5_rules(self) -> List[str]:
        """The rules of ``RULES_G5`` (packet and indicator definitions, observed values) that verified entries of this transcript."""
        return sorted({r["rule"] for r in self.definition_rules if r["rule"] in RULES_G5})

    @property
    def trusted(self) -> bool:
        """Transcript may support an AUTO_FINAL verdict about the expression."""
        if self.transcriber == "HUMAN":
            return self.human_confirmed and self.quotes_ok and self.expr is not None
        return self.mechanically_verified and self.definitions_verified

    def summary(self) -> Dict:
        return {
            "path": self.path, "transcriber": self.transcriber, "review_id": self.review_id,
            "conclusion": self.conclusion, "conclusion_quote_ok": self.conclusion_quote_ok,
            "quotes_ok": self.quotes_ok, "missing_quotes": self.missing_quotes,
            "expr": None if self.expr is None else str(self.expr), "expr_error": self.expr_error,
            "reparse_status": self.reparse_status, "reparse_detail": self.reparse_detail,
            "parser": self.parser, "normalisation_rules": self.normalisation_rules,
            "definitions_verified": self.definitions_verified,
            "unverified_definitions": self.unverified_definitions,
            "definition_rules": self.definition_rules,
            "g5_rules": self.g5_rules,
            "conditions_ok": self.conditions_ok, "unaccepted_conditions": self.unaccepted_conditions,
            "human_confirmed": self.human_confirmed,
            "mechanically_verified": self.mechanically_verified, "trusted": self.trusted,
        }


def load_transcripts(directory: str) -> Dict[str, List[Dict]]:
    """All transcripts under ``directory``, grouped by raw_response_sha256."""
    out: Dict[str, List[Dict]] = {}
    for path in sorted(glob.glob(os.path.join(directory, "**", "*.yaml"), recursive=True)):
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        sha = data.get("raw_response_sha256")
        if not sha:
            continue
        data["_path"] = path
        out.setdefault(sha, []).append(data)
    for sha in out:
        out[sha].sort(key=lambda d: _PRECEDENCE.get(d.get("transcriber"), 9))
    return out


def _condition_ok(text: str, case: CaseRef) -> bool:
    import re
    return any(re.search(p, text, flags=re.I) for p in case.acceptable_conditions)


def check_transcript(t: Dict, raw: str, case: CaseRef, packet_text: str = "") -> TranscriptCheck:
    transcriber = t.get("transcriber")
    if transcriber not in TRANSCRIBERS:
        transcriber = "MODEL_ADVISORY"  # unknown provenance is never trusted beyond advisory
    conclusion = t.get("conclusion") if t.get("conclusion") in CONCLUSIONS else None
    hc = t.get("human_confirmation") or {}
    tc = TranscriptCheck(
        path=t.get("_path", ""), transcriber=transcriber, review_id=t.get("review_id"),
        conclusion=conclusion, conclusion_quote_ok=False, quotes_ok=True, raw=t,
        human_confirmed=bool(transcriber == "HUMAN" and hc.get("reviewer_id") and hc.get("confirms")),
    )
    # ---- quotes
    cq = t.get("conclusion_quote")
    tc.conclusion_quote_ok = bool(cq) and quote_present(cq, raw)
    quotes = []
    if cq:
        quotes.append(cq)
    fe = t.get("final_expression") or {}
    if fe.get("latex_quote"):
        quotes.append(fe["latex_quote"])
    smap = t.get("symbol_map") or []
    for e in smap:
        if e.get("answer_latex"):
            quotes.append(e["answer_latex"])
        if e.get("definition_quote"):
            quotes.append(e["definition_quote"])
    for c in t.get("stated_conditions") or []:
        if c.get("quote"):
            quotes.append(c["quote"])
    for r in t.get("regime_statements") or []:
        if r.get("quote"):
            quotes.append(r["quote"])
    tc.missing_quotes = [q for q in quotes if not quote_present(q, raw)]
    tc.quotes_ok = not tc.missing_quotes
    tc.conditions = list(t.get("stated_conditions") or [])
    tc.regime_statements = list(t.get("regime_statements") or [])
    # ---- conditions
    if tc.conditions:
        if transcriber == "HUMAN" and hc.get("conditions_within_scope") is True:
            tc.conditions_ok = True
        else:
            tc.unaccepted_conditions = [c.get("quote", "") for c in tc.conditions
                                        if not _condition_ok(c.get("quote", ""), case)]
            tc.conditions_ok = not tc.unaccepted_conditions
    if conclusion not in ("EIF_CLAIM", "REGIME_SPLIT") or not fe:
        return tc
    # ---- canonical expression
    try:
        tc.expr = case.parse_canonical(str(fe.get("sympy", "")))
    except Exception as ex:  # noqa: BLE001
        tc.expr_error = f"{type(ex).__name__}: {ex}"
        tc.expr = None
    # ---- symbol map -> canonical
    pairs = []
    ents = []
    ans_defs = extract_definitions(raw, "answer")
    pkt_defs = extract_definitions(packet_text, "packet") if packet_text else []
    for e in smap:
        frag = e.get("answer_latex") or ""
        try:
            canon = case.parse_canonical(str(e.get("canonical", "")))
        except Exception as ex:  # noqa: BLE001
            tc.expr_error = (tc.expr_error + "; " if tc.expr_error else "") + f"symbol map {frag!r}: {ex}"
            continue
        pairs.append((frag, canon))
        ents.append((e, canon, frag))
    # entries that verify without help first; then, with the names of the verified symbols, the
    # entries whose definitions are written in terms of them (recursions such as v_0 = \int q_0 ...)
    done: Dict[int, tuple] = {}
    exact, heads = {}, {}
    ground = set(packet_heads(packet_text)) if packet_text else set()
    for _round in range(4):
        grew = False
        for k, (e, canon, frag) in enumerate(ents):
            if k in done:
                continue
            rule, how = _entry_rule(e, canon, case, tc.human_confirmed, raw, ans_defs, pkt_defs, exact, heads, ground)
            if rule is not None:
                done[k] = (rule, how)
                grew = True
        if not grew:
            break
        exact, heads, g2 = build_renaming([(f, c) for k, (_, c, f) in enumerate(ents) if k in done], case)
        ground |= g2
    unverified = []
    for k, (e, canon, frag) in enumerate(ents):
        if k in done:
            tc.definition_rules.append({"fragment": frag, "canonical": str(canon), "rule": done[k][0],
                                        "how": done[k][1]})
        else:
            unverified.append(frag)
    tc.unverified_definitions = unverified
    tc.definitions_verified = not unverified and bool(pairs or tc.expr is not None)
    # ---- re-parse
    if fe.get("latex_quote") and tc.expr is not None:
        rp = reparse(fe["latex_quote"], pairs, case.implicit_map())
        tc.parser = rp.parser
        tc.normalisation_rules = rp.rules
        if not rp.ok:
            tc.reparse_status = "FAILED"
            tc.reparse_detail = rp.error
        else:
            ok, how = is_zero(sp.sympify(rp.expr) - tc.expr)
            tc.reparse_status = "OK" if ok else "MISMATCH"
            tc.reparse_detail = f"re-parse vs transcript: {how}; re-parsed = {rp.expr}"
    return tc


def _entry_rule(entry: Dict, canon: sp.Expr, case: CaseRef, human: bool, raw: str,
                ans_defs, pkt_defs, exact=None, heads=None, ground=None):
    """(rule, how) for a symbol-map entry, or (None, "") when it is not mechanically verifiable."""
    if _definition_verified(entry, canon, case, human):
        return ("G4_NOTATION" if _is_notation(entry, canon, case) else "G4_DEFINITION"), ""
    frag = entry.get("answer_latex") or ""
    syms = list(canon.free_symbols)
    # (a) indicator of a packet variable
    how = indicator_rule(frag, canon, case)
    if how:
        return "A_INDICATOR", how
    if len(syms) == 1 and canon == syms[0]:
        atom = case.atom(syms[0].name)
        # (a) lower-case value of an observed variable
        if atom.kind == OBSERVED and re.fullmatch(r"[a-z]", frag) and atom.name == frag.upper() \
                and not any(re.fullmatch(r"[a-z]", d[0].strip()) and d[0].strip() == frag for d in ans_defs):
            return "A_OBSERVED_VALUE", f"{frag} is the value of the packet variable {atom.name}"
        if atom.kind in (NUISANCE, TARGET, KNOWN):
            v = verify_fragment(frag, atom, case, ans_defs, pkt_defs, 0, exact, heads, ground)
            if v:
                return v
    return None, ""


def _is_notation(entry: Dict, canon: sp.Expr, case: CaseRef) -> bool:
    if canon.is_number:
        return True
    syms = list(canon.free_symbols)
    return len(syms) == 1 and canon == syms[0] and case.atom(syms[0].name).kind in (OBSERVED, CONSTANT)


def _definition_verified(entry: Dict, canon: sp.Expr, case: CaseRef, human: bool = False) -> bool:
    if entry.get("human_confirmed") and human:  # only a confirmed HUMAN transcript may vouch
        return True
    syms = list(canon.free_symbols)
    if canon.is_number:
        return True
    if len(syms) != 1 or canon != syms[0]:
        return False  # composite mappings need a human
    atom = case.atom(syms[0].name)
    frag = entry.get("answer_latex") or ""
    if atom.kind in (OBSERVED, CONSTANT):
        # observed coordinates / fixed constants: the answer's symbol must be the
        # packet's own spelling (optionally with an i.i.d. index subscript i)
        from .definitions import definition_key
        own = {definition_key(x) for x in (atom.latex, atom.alt_latex, atom.name) if x}
        own |= {definition_key(f"{x}_i") for x in (atom.latex, atom.name) if x}
        own |= {definition_key(x) for x in atom.def_forms}
        return definition_key(frag) in own
    forms = list(atom.def_forms)
    if atom.kind == "NUISANCE" and not atom.notation_is_definition:
        # a bare name is not a definition: drop self-referential forms (key == the atom's own
        # notation) unless they spell out an expression (integral, fraction, sum, E[.], P(.))
        from .definitions import definition_key
        own = definition_key(atom.latex)
        forms = [f for f in forms if definition_key(f) != own or _is_expression(f)]
    if definition_matches(frag, forms):
        return True
    dq = entry.get("definition_quote")
    return bool(dq) and definition_matches(dq, forms)


def _is_expression(form: str) -> bool:
    from .definitions import definition_key
    k = definition_key(form) or ""
    return k.startswith(("E[", "P[")) or any(t in k for t in ("\\int", "\\frac", "\\sum"))
