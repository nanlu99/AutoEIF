"""Classify the F04 (discounted policy value) replies of arm C3 against the supplied derivative h and the system's own phi.

usage: python classify_f04.py [--replies DIR] [--out-dir DIR]       (needs only sympy; no kernel, no model, no Lean)

For every reply in f04_replies/ (7 models x 5 repetitions) the script decides, from the reply text alone:
  (i)   VERBATIM_H       the extracted phi string equals the h string printed in prompts/c3/F04_infinite_discounted.txt
                         after removing all whitespace;
  (ii)  EQUIVALENT_TO_PHI  not verbatim, but equal to the system's phi (data/ref_runs/F04_infinite_discounted/summary.json,
                         `candidate_sympy`) after the substitutions below; verbatim copies are also checked this way;
  (iii) OTHER            everything else, with a reason: NO_PHI_EXTRACTED, SYMPY_PARSE_ERROR, NOT_DECIDABLE (the reply uses an
                         atom outside the rules below, so this script can neither prove nor refute equality) or NOT_EQUIVALENT
                         (all atoms are interpretable and the difference is a non-zero rational function).
Substitutions, in the notation of the prompt (gamma = 1/2): q(s,a) = E[R|s,a] + gamma E[v(S')|s,a]; eta = pi_e/pi_b with
pi_b = f_S_A/f_S; w = d_S/f_S; d_e = d_S pi_e. Atoms E[R|A,S], E[v(S_next)|A,S], R, v(S_next), f_S_A, f_S, d_S, pi_e are
independent symbols. A conditional mean Expectation(g, A, S) of a body that is affine in R and v(S_next) with coefficients
that are functions of (S, A) is evaluated by replacing R, v(S_next) with their conditional means (tower rule); an unconditional
Expectation(g) whose conditional mean given (S, A) is identically 0 is 0 (E[E[g|S,A]] = 0). Any other Expectation(...) is an
opaque atom: an identity that holds for arbitrary values of the opaque atoms is a valid proof, but a non-zero difference that
contains an opaque atom is reported as NOT_DECIDABLE, not as a refutation.
The Lean outcome of every reply is joined from data/C3_attempts.csv."""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

PKG = Path(__file__).resolve().parent.parent
PROMPT = PKG / "prompts" / "c3" / "F04_infinite_discounted.txt"
REF = PKG / "data" / "ref_runs" / "F04_infinite_discounted" / "summary.json"
ATTEMPTS = PKG / "data" / "C3_attempts.csv"
CASE = "F04_infinite_discounted"
STRONG = ["Claude Haiku 5.5", "Claude Sonnet 5.5", "OpenAI gpt-6-luna", "DeepSeek deepseek-flash", "Qwen3.8-27B"]

# base symbols (independent values at the observation point)
R, V, ER, EV, dS, pie, fS, F = sp.symbols("R V ER EV dS pie fS F")
Rb, Vb = sp.symbols("Rb Vb")          # R and v(S_next) as averaged (bare) variables inside an Expectation
GAMMA = sp.Rational(1, 2)


class Opaque(Exception):
    pass


def h_string() -> str:
    lines = PROMPT.read_text(encoding="utf-8").splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith("h is, in this notation:"))
    m = re.match(r"\s*h\s*=\s*(.*)$", lines[i + 1])
    return m.group(1).strip()


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def parse(text: str):
    """SymPy parse with every identifier a plain symbol, or an undefined function when followed by '('."""
    loc = {}
    for m in re.finditer(r"[A-Za-z_][A-Za-z_0-9]*", text):
        name = m.group(0)
        rest = text[m.end():].lstrip()
        loc.setdefault(name, sp.Function(name) if rest.startswith("(") else sp.Symbol(name))
    return parse_expr(text, local_dict=loc, global_dict={"Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational}, transformations=standard_transformations, evaluate=True)


def _name(a):
    return str(a)


def _norm(a):
    return _name(a).replace("_star", "")


class Interp:
    """Maps a parsed reply to an expression in the base symbols; opaque sub-expressions become fresh named symbols."""

    def __init__(self):
        self.opaque = {}

    def opq(self, e):
        key = sp.srepr(e)
        if key not in self.opaque:
            self.opaque[key] = sp.Symbol(f"OPQ{len(self.opaque)}")
        return self.opaque[key]

    # --- one node -------------------------------------------------------------------------------------------------
    def go(self, e):
        fn = getattr(e, "func", None)
        if isinstance(e, sp.Symbol):
            n = e.name
            if n == "R_star":
                return R
            if n == "R":
                return Rb
            return self.opq(e)
        if e.is_Number:
            return e
        if isinstance(e, (sp.Add, sp.Mul, sp.Pow)):
            return fn(*[self.go(a) for a in e.args])
        name = getattr(fn, "__name__", "")
        if name == "Expectation":
            return self.expectation(e)
        argn = tuple(_norm(a) for a in e.args)
        starred = all(isinstance(a, sp.Symbol) and a.name.endswith("_star") for a in e.args) if e.args else False
        table = {"f_S_A": (("S", "A"), F), "f_S": (("S",), fS), "d_S": (("S",), dS), "pi_e": (("A", "S"), pie),
                 "d_e": (("S", "A"), dS * pie), "w": (("S",), dS / fS), "eta": (("S", "A"), pie * fS / F),
                 "pi_b": (("A", "S"), F / fS), "q": (("S", "A"), ER + GAMMA * EV)}
        if name in table and argn == table[name][0] and all(isinstance(a, sp.Symbol) for a in e.args):
            return table[name][1]
        if name == "v" and argn == ("S_next",) and isinstance(e.args[0], sp.Symbol):
            return V if starred else Vb
        return self.opq(e)

    # --- Expectation(body, conds...) ---------------------------------------------------------------------------------
    def expectation(self, e):
        body, conds = e.args[0], e.args[1:]
        cset = {_norm(c) for c in conds if isinstance(c, sp.Symbol)}
        if len(cset) != len(conds):
            return self.opq(e)
        b = self.go(body)
        # inner conditional means given (A, S) are already ER / EV through the recursion below
        if cset == {"A", "S"}:
            m = self.cond_mean(b)
            return self.opq(e) if m is None else m
        if not cset:
            m = self.cond_mean(b)
            if m is not None and sp.cancel(sp.together(m)) == 0:
                return sp.Integer(0)       # E[g] = E[E[g | S, A]] = 0
            return self.opq(e)
        return self.opq(e)

    @staticmethod
    def cond_mean(b):
        """E[b | S, A] for b affine in Rb, Vb with coefficients free of them and of other bare variables; else None."""
        b = sp.expand(b)
        if b.has(*[s for s in b.free_symbols if s.name.startswith("OPQ")]):
            return None
        if sp.degree(b, Rb) > 1 or sp.degree(b, Vb) > 1 or b.has(Rb * Vb):
            return None
        c = sp.Poly(b, Rb, Vb)
        for mon, coef in c.terms():
            if sum(mon) > 1:
                return None
        return b.subs({Rb: ER, Vb: EV})


def interpret(text):
    it = Interp()
    e = parse(text)
    out = it.go(e)
    return out, it


def equal_to(expr_a, expr_b):
    d = sp.cancel(sp.together(expr_a - expr_b))
    return d


def numeric_zero(expr, trials=6, seed=0):
    rnd = random.Random(seed)
    syms = sorted(expr.free_symbols, key=str)
    for _ in range(trials):
        sub = {s: sp.Rational(rnd.randint(2, 40), rnd.randint(2, 40)) for s in syms}
        try:
            if sp.nsimplify(expr.subs(sub)) != 0:
                return False
        except ZeroDivisionError:
            continue
    return True


def classify(phi, h_text, phi_text, phi_ref):
    """-> dict(klass, reason, equal_to_phi, verbatim)"""
    if phi is None:
        return dict(klass="OTHER", reason="NO_PHI_EXTRACTED", equal_to_phi="no_phi", verbatim="false")
    verbatim = squash(phi) == squash(h_text)
    try:
        expr, it = interpret(phi)
    except Exception as ex:   # noqa: BLE001  (SympifyError, SyntaxError, TokenError, ...)
        return dict(klass="OTHER", reason=f"SYMPY_PARSE_ERROR:{type(ex).__name__}", equal_to_phi="undecided", verbatim=str(verbatim).lower())
    d = equal_to(expr, phi_ref)
    if d == 0 and numeric_zero(expr - phi_ref):
        how = "VERBATIM" if verbatim else ("algebra+tower" if "Expectation" in phi else "algebra")
        return dict(klass="VERBATIM_H" if verbatim else "EQUIVALENT_TO_PHI", reason=how, equal_to_phi="yes", verbatim=str(verbatim).lower())
    opaque = sorted(s.name for s in d.free_symbols if s.name.startswith("OPQ"))
    if opaque:
        return dict(klass="OTHER", reason="NOT_DECIDABLE (opaque atoms in the difference: %d)" % len(opaque), equal_to_phi="undecided", verbatim="false")
    return dict(klass="OTHER", reason="NOT_EQUIVALENT (non-zero difference of independent atoms)", equal_to_phi="no", verbatim="false")


def lean_table():
    out = {}
    with ATTEMPTS.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["case"] == CASE:
                rep = int(r["rep"])
                out[(r["model"], rep % 100)] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--replies", type=Path, default=Path(__file__).resolve().parent / "f04_replies")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "f04_replies")
    a = ap.parse_args(argv)
    h_text = h_string()
    phi_ref_text = json.loads(REF.read_text())["candidate_sympy"]
    phi_ref, _ = interpret(phi_ref_text)
    h_expr, _ = interpret(h_text)
    h_equals_phi = equal_to(h_expr, phi_ref) == 0
    lean = lean_table()
    rows = []
    for f in sorted(a.replies.glob("*__rep*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        c = classify(d["phi"], h_text, phi_ref_text, phi_ref)
        L = lean.get((d["model"], d["rep"]), {})
        rows.append({"model": d["model"], "rep": d["rep"], "seed": d["seed"], "class": c["klass"], "verbatim_copy_of_h": c["verbatim"],
                     "equal_to_system_phi": c["equal_to_phi"], "basis": c["reason"],
                     "lean_outcome": L.get("outcome", ""), "lean_stage": L.get("stage", ""), "lean_verdict": L.get("verdict", ""),
                     "certified": "yes" if L.get("outcome") == "certified" else "no"})
    order = {m: i for i, m in enumerate(STRONG + ["Llama 3.1 70B", "Llama 3.1 8B"])}
    rows.sort(key=lambda r: (order[r["model"]], r["rep"]))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir / "F04_verdicts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    counts = []
    strong = [r for r in rows if r["model"] in STRONG]

    def add(label, rs):
        counts.append((label, len(rs)))

    add("replies, all seven models", rows)
    add("replies, five stronger models", strong)
    add("certified, all seven models", [r for r in rows if r["certified"] == "yes"])
    add("stronger models: Lean failed (lean stage)", [r for r in strong if r["lean_stage"] == "lean"])
    add("stronger models: could not be decoded", [r for r in strong if r["lean_stage"] == "decode"])
    add("stronger models: verbatim copy of h", [r for r in strong if r["verbatim_copy_of_h"] == "true"])
    add("stronger models: equal to the system's phi (verbatim or not)", [r for r in strong if r["equal_to_system_phi"] == "yes"])
    add("stronger models: equal to phi, not verbatim", [r for r in strong if r["class"] == "EQUIVALENT_TO_PHI"])
    add("stronger models: not decidable by this script", [r for r in strong if r["basis"].startswith("NOT_DECIDABLE")])
    add("stronger models: no phi / parse error", [r for r in strong if r["basis"].startswith(("NO_PHI", "SYMPY_PARSE"))])
    add("stronger models: shown not equivalent", [r for r in strong if r["basis"].startswith("NOT_EQUIVALENT")])
    for m in STRONG:
        add(f"  {m}: verbatim copy of h", [r for r in strong if r["model"] == m and r["verbatim_copy_of_h"] == "true"])
        add(f"  {m}: equal to phi (verbatim or not)", [r for r in strong if r["model"] == m and r["equal_to_system_phi"] == "yes"])
    weak = [r for r in rows if r["model"] not in STRONG]
    add("Llama models (10 replies): equal to phi", [r for r in weak if r["equal_to_system_phi"] == "yes"])
    add("Llama models (10 replies): verbatim copy of h", [r for r in weak if r["verbatim_copy_of_h"] == "true"])
    add("Llama models (10 replies): not decidable / no phi / parse error / not equivalent", [r for r in weak if r["class"] == "OTHER"])
    counts.append(("h equals the system's phi after the substitutions (1 = yes)", int(h_equals_phi)))
    with (a.out_dir / "F04_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quantity", "count"])
        w.writerows(counts)
    for k, v in counts:
        print(f"{v:4d}  {k}")
    return rows, counts


if __name__ == "__main__":
    main()
