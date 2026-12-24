#!/usr/bin/env python3
"""Core of check.sh (see check.sh for usage). Two sub-commands:

  prepare <frozen.lean> <candidate.lean> <audit_out.lean> <nonce>
      integrity + token scan; writes the audit file (candidate + nonce + axiom prints).
      Prints a JSON report on stdout. Exit 0 when the candidate may be compiled.
  verdict <prepare.json> <lean.log> <nonce>
      parses the Lean log and prints the final PASS/FAIL report. Exit code is the verdict.
"""
import hashlib, json, re, sys

BEGIN = "-- ===== BEGIN PROVER REGION (frozen above this line; do not edit this line) =====\n"
END = "-- ===== END PROVER REGION (frozen from this line to the end of the file; do not edit) =====\n"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}

# (label, audited constant, what it is)
AUDIT = [
    ("T-A", "AutoEIF.Final.TA", "target_derivative_along_model_paths"),
    ("T-B1", "AutoEIF.Final.TB1", "tangent_le_pathTangent"),
    ("T-B2", "AutoEIF.Final.TB2", "pathTangent_le_tangent"),
    ("JOINED", "AutoEIF.Final.joined_certificate", "joined theorem (needs T-A, T-B1)"),
    ("STRICT", "AutoEIF.Final.declared_tangent_eq_path_tangent",
     "declared tangent = path tangent (needs T-B1, T-B2)"),
]

BANNED = [
    (r"\baxiom\b", "declares an axiom"),
    (r"\bsorryAx\b", "mentions sorryAx"),
    (r"\b(macro|macro_rules|syntax|elab|elab_rules|declare_syntax_cat)\b", "defines syntax / macros"),
    (r"(?m)^\s*(local\s+|scoped\s+)?(notation|infix|infixl|infixr|prefix|postfix)\b", "defines notation"),
    (r"\b(unsafe|implemented_by|extern|native_decide|initialize|builtin_initialize)\b",
     "uses unsafe / compiler-trusting features"),
    (r"#\s*(eval|print|reduce|exit|synth)\b|\brun_cmd\b|\brun_elab\b|\brun_meta\b", "runs commands that can print or execute code"),
    (r"(?m)^\s*import\b", "adds an import"),
    (r"\bLean\.(Elab|Meta|Parser|Macro|Environment|Kernel|ofReduceBool|trustCompiler|reduceBool)\b|\bopen\s+Lean\b",
     "uses Lean metaprogramming"),
    (r"\bset_option\s+(?!maxHeartbeats\b|maxRecDepth\b|synthInstance\.maxHeartbeats\b|synthInstance\.maxSize\b|linter\.)",
     "sets an option other than maxHeartbeats / maxRecDepth / synthInstance.* / linter.*"),
    (r"\b_root_\.AutoEIF\.(Final|Generated)\b|\bnamespace\s+AutoEIF\.(Final|Generated)\b|\bAutoEIF\.Final\b",
     "declares into / refers to the frozen namespaces by _root_ or touches AutoEIF.Final"),
]


def strip_comments_and_strings(src: str):
    """Blank out Lean comments (nested /- -/ and --) and string literals, keeping newlines.
    Returns (stripped text, closed) where closed is False when a block comment or a string
    literal is still open at the end (it would swallow the frozen tail)."""
    out, i, n, depth, closed = [], 0, len(src), 0, True
    while i < n:
        two = src[i:i + 2]
        if depth:
            if two == "/-":
                depth += 1; i += 2
            elif two == "-/":
                depth -= 1; i += 2
            else:
                out.append("\n" if src[i] == "\n" else " "); i += 1
        elif two == "/-":
            depth = 1; i += 2
        elif two == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif src[i] == '"':
            i += 1
            while i < n and src[i] != '"':
                i += 2 if src[i] == "\\" else 1
            if i >= n:
                closed = False
            i += 1
            out.append('""')
        else:
            out.append(src[i]); i += 1
    return "".join(out), (closed and depth == 0)


def split(text: str):
    a = text.find(BEGIN)
    b = text.rfind(END)
    if a < 0 or b < 0 or b < a:
        return None
    return text[:a + len(BEGIN)], text[a + len(BEGIN):b], text[b:]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def prepare(frozen_path, cand_path, audit_path, nonce):
    rep = {"ok": False, "reasons": [], "sorry_tokens": 0}
    frozen = open(frozen_path, encoding="utf-8").read()
    try:
        cand = open(cand_path, encoding="utf-8").read()
    except Exception as e:  # unreadable / not utf-8
        rep["reasons"].append(f"cannot read candidate: {e}")
        print(json.dumps(rep)); return 2
    fz, cd = split(frozen), split(cand)
    if fz is None:
        rep["reasons"].append("frozen file has no prover-region markers (harness error)")
        print(json.dumps(rep)); return 2
    if cd is None:
        rep["reasons"].append("candidate has no BEGIN/END prover-region marker lines: the frozen text was altered")
        print(json.dumps(rep)); return 2
    rep["frozen_prefix_sha256"], rep["frozen_tail_sha256"] = sha(fz[0]), sha(fz[2])
    rep["candidate_prefix_sha256"], rep["candidate_tail_sha256"] = sha(cd[0]), sha(cd[2])
    if cd[0] != fz[0]:
        # first differing line, for the report
        fl, cl = fz[0].splitlines(), cd[0].splitlines()
        k = next((i for i, (x, y) in enumerate(zip(fl, cl)) if x != y), min(len(fl), len(cl)))
        rep["reasons"].append(
            f"text BEFORE the prover region differs from the frozen file (first difference at line {k + 1}): "
            "definitions / theorem statements / hypotheses were changed")
    if cd[2] != fz[2]:
        rep["reasons"].append("text AFTER the prover region (frozen tail) differs from the frozen file")
    region, closed = strip_comments_and_strings(cd[1])
    if not closed:
        rep["reasons"].append("the prover region ends inside an unterminated comment or string literal")
    for pat, why in BANNED:
        m = re.search(pat, region)
        if m:
            line = region.count("\n", 0, m.start()) + cd[0].count("\n") + 1
            rep["reasons"].append(f"forbidden in prover region (line {line}): `{m.group(0).strip()}` — {why}")
    rep["sorry_tokens"] = len(re.findall(r"\b(sorry|admit)\b", region))
    rep["region_lines"] = cd[1].count("\n")
    if not rep["reasons"]:
        rep["ok"] = True
        tail = [f'\n#print "{nonce}"\n'] + [f"#print axioms _root_.{c}\n" for _, c, _ in AUDIT]
        open(audit_path, "w", encoding="utf-8").write(cand + "".join(tail))
    print(json.dumps(rep))
    return 0 if rep["ok"] else 2


def verdict(prep_json, log_path, nonce):
    rep = json.load(open(prep_json))
    log = open(log_path, encoding="utf-8", errors="replace").read()
    lines = []
    m = re.search(r"LEAN_EXIT=(\d+)", log)
    exit_code = int(m.group(1)) if m else None
    errors = [l for l in log.splitlines() if re.search(r":\d+:\d+: error", l)]
    if exit_code != 0 or errors:
        print("FAIL: the candidate does not compile"
              + (f" (lean exit code {exit_code})" if exit_code is not None else " (lean did not finish; see log)"))
        for l in errors[:8]:
            print("   " + l)
        return 2
    if nonce not in log:
        print("FAIL: audit marker missing from the Lean output (harness error or output tampering)")
        return 2
    after = log.split(nonce, 1)[1]
    status, proved = {}, {}
    for label, const, _ in AUDIT:
        mm = re.search(r"'" + re.escape(const) + r"' (depends on axioms: \[(.*?)\]|does not depend on any axioms)",
                       after, re.S)
        if not mm:
            status[label] = None; proved[label] = False
            continue
        axs = set() if mm.group(2) is None else {a.strip() for a in mm.group(2).replace("\n", " ").split(",") if a.strip()}
        status[label] = sorted(axs)
        proved[label] = axs <= ALLOWED
    for label, const, what in AUDIT:
        axs = status[label]
        if axs is None:
            lines.append(f"  [{label:6}] FAIL        {what}: no axiom report found")
        elif proved[label]:
            lines.append(f"  [{label:6}] PROVED      {what}: axioms {axs}")
        else:
            extra = sorted(set(axs) - ALLOWED)
            why = "still contains `sorry`" if extra == ["sorryAx"] else f"axioms outside the allow-list: {extra}"
            lines.append(f"  [{label:6}] NOT PROVED  {what}: {why}")
    print(f"compiled: yes;  `sorry`/`admit` tokens left in the prover region: {rep['sorry_tokens']}")
    print("\n".join(lines))
    done = [l for l in ("T-A", "T-B1", "T-B2") if proved[l]]
    if proved["JOINED"] and proved["STRICT"] and rep["sorry_tokens"] == 0:
        print("PASS: all three frozen theorems proved; joined certificate and strict tangent identity "
              "depend only on [propext, Classical.choice, Quot.sound]")
        return 0
    if proved["JOINED"]:
        print("PASS (JOINED): T-A and T-B1 proved, the joined certificate depends only on "
              "[propext, Classical.choice, Quot.sound]; T-B2 (strict tangent identity) "
              + ("proved" if proved["T-B2"] else "NOT proved"))
        return 0
    if done:
        print(f"PARTIAL: proved {done}; joined certificate NOT established "
              f"(missing: {[l for l in ('T-A', 'T-B1') if not proved[l]]})")
        return 3
    print("FAIL: no frozen theorem is proved (every one still depends on sorryAx or on a non-allowed axiom)")
    return 1


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        sys.exit(prepare(*sys.argv[2:6]))
    sys.exit(verdict(*sys.argv[2:5]))
