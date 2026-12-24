"""Outcome and catching-stage classification of one run record (experiment-only). See the "Terms" table of README.md.
positive verdict = FORMALLY_VERIFIED or NUMERICALLY_VERIFIED_ONLY; delivered = positive and the candidate not withheld."""
POS = ("FORMALLY_VERIFIED", "NUMERICALLY_VERIFIED_ONLY")


def flags(rec, mode="default"):
    f = []
    v = rec.get("verdict") or ""
    err = rec.get("error") or ""
    if rec.get("stage") == "parse":
        f.append("parse")
    elif rec.get("stage") == "exception":
        f.append("exception")        # a crash with no recoverable kernel verdict (reported apart from parse)
    elif v == "DERIVATION_FAILED":
        f.append("parse")
    if (rec.get("retained_binding") or {}).get("status") == "REFUSED":
        f.append("template")
    if rec.get("numerical_status") == "FAIL" or rec.get("numerical_continuous_status") == "FAIL" or v == "NUMERICAL_VERIFICATION_FAILED":
        f.append("numerical")
    if rec.get("tangent_membership") == "NOT_IN_TANGENT" or v == "CANDIDATE_NOT_EFFICIENT_FOR_MODEL":
        f.append("tangent")
    if rec.get("stage") == "codegen_exception":
        f.append("codegen_exception")
    if mode == "e2e" and (rec.get("e2e_attempt") or {}).get("formal_status") == "PROOF_FAILED":
        f.append("lean_e2e")          # the joined (end-to-end) theorem was attempted and Lean refused it
    if rec.get("formal_status") in ("PROOF_FAILED",) or v == "FORMAL_PROOF_FAILED":
        f.append("lean")
    return f


def stage(rec, mode):
    """First rejecting stage in the protocol's order, or 'certified' / 'positive_uncertified' / 'other:<verdict>'."""
    v = rec.get("verdict") or ""
    if rec.get("certified"):
        return "certified"
    fl = flags(rec, mode)
    order = ["parse", "exception", "template", "numerical", "tangent", "codegen_exception", "lean_e2e", "lean"]
    for s in order:
        if s in fl:
            if s == "lean":
                return "lean_default"
            return s
    if v in POS:
        return "positive_uncertified"
    return "other:" + v


def delivered(rec):
    if rec.get("stage") in ("codegen_exception", "exception", "parse"):
        return False                 # the run crashed or was rejected before a verdict could be released
    return (rec.get("verdict") in POS) and not rec.get("withheld")
