"""Checker comparison, candidate texts: the system's own final candidate (arm E, kernel alphabet) -> candidate TEXT in the format of the constructed controls (judge_pool.json)
(canonical alphabet of the reference solutions: sympy text = sp.sstr, latex = grading.controls.render_latex, glossary), by INVERTING the bridge.
Validation: forward-bridging the produced text ('cells' variant, the same bridge the constructed controls use) must give back an expression
equal to the kernel candidate (numeric spot checks, exact simplify as fallback).
usage: make_candidates.py OUT.json   (reads $M/E/runs/<case>/summary.json)
"""
import sys, os, json, hashlib, random, itertools
from pathlib import Path
import sympy as sp
sys.path.insert(0, os.environ["R"] + "/experiments/module_replacement/b")
from bridge_lib import *

M = Path(os.environ["O"]) / "checker_work"
POOL = json.load(open(Path(os.environ["R"]) / "experiments/module_replacement/data/judge_pool.json"))
REFS = {c["case"]: c for c in POOL if c["origin"] == "reference"}
cases = [l.strip() for l in open(M / "E/cases.txt") if l.strip()]
study = str(WT / "benchmarks/llm_alone_lit40")
sys.path.insert(0, study)
from grading.controls import render_latex


def size(e):
    return sum(1 for _ in sp.preorder_traversal(e))


def pieces(e):
    return e.free_symbols | e.atoms(sp.core.function.AppliedUndef)


def linearize(e):
    """Expectation(sum, c...) -> sum of Expectation(term, c...); unconditional (constant) Expectation factors pulled out;
    Expectation(constant, c...) -> constant.  Exact linearity of conditional expectation; applied to BOTH sides of every check."""
    from autoeif.symbols import Expectation
    def isconst(t):
        return t.is_number or (isinstance(t, Expectation) and len(t.args) == 1) or \
            (t.is_Mul or t.is_Add or t.is_Pow) and all(isconst(x) for x in t.args)
    def f(x):
        if not isinstance(x, Expectation):
            return x
        body, conds = x.args[0], x.args[1:]
        terms = sp.Add.make_args(sp.expand(body))
        out = 0
        for t in terms:
            cst = [q for q in sp.Mul.make_args(t) if isconst(q)]
            rest = [q for q in sp.Mul.make_args(t) if not isconst(q)]
            c = sp.Mul(*cst)
            out += c if not rest else c * Expectation(sp.Mul(*rest), *conds)
        return out
    return e.replace(lambda x: isinstance(x, Expectation), f)


def invert(case, kc, variant=None):
    C = grader_case(case)
    br, nx, mod = load_bridge(case, variant)
    pairs = []
    cells = getattr(mod, "CELLS", None) or {}
    for a, lv in cells.items():
        if set(lv) == {0, 1}:
            pairs.append((kparse(lv[1]), C.sym(a)))
            pairs.append((kparse(lv[0]), 1 - C.sym(a)))
    for a, t in br.items():
        if a in cells:
            continue
        pairs.append((kparse(t), C.sym(a)))
    pairs.sort(key=lambda p: -size(p[0]))
    canon = {a.symbol for a in C.atoms}

    def stepA(e):
        for ke, atom in pairs:
            if ke.is_Atom and isinstance(ke, sp.Symbol):
                e = e.xreplace({ke: atom})
            else:
                e = e.replace(lambda x, ke=ke: x == ke, lambda x, atom=atom: atom)
        return e
    e = stepA(linearize(kc))
    for _ in range(4):
        left = [x for x in pieces(e) if x not in canon]
        if not left:
            break
        done = False
        for u in left:
            for a, t in br.items():
                ke = kparse(t)
                if ke != u and u in pieces(ke):
                    try:
                        sol = sp.solve(sp.Eq(C.sym(a), ke), u)
                    except Exception:
                        sol = []
                    if len(sol) == 1:
                        e = e.xreplace({u: sol[0]}) if u.is_Symbol else e.replace(lambda x, u=u: x == u, lambda x, v=sol[0]: v)
                        done = True
                        break
        e = stepA(e)
        if not done:
            break
    return C, e


def numeric_equal(a, b, trials=6):
    """compare two expressions over the union of their free symbols and undefined functions by random evaluation"""
    syms = sorted((a.free_symbols | b.free_symbols), key=str)
    funcs = sorted({f for f in (a.atoms(sp.core.function.AppliedUndef) | b.atoms(sp.core.function.AppliedUndef))}, key=str)
    rnd = random.Random(7)
    disc = {x for e in (a, b) for kd in e.atoms(sp.KroneckerDelta) for x in kd.free_symbols}
    for _ in range(trials):
        sub = {s: (sp.Integer(rnd.randint(0, 1)) if s in disc else sp.Rational(rnd.randint(2, 9), rnd.randint(2, 9))) for s in syms}
        fs = {f: sp.Rational(rnd.randint(2, 9), rnd.randint(2, 9)) for f in funcs}
        try:
            va = a.xreplace(fs).xreplace(sub); vb = b.xreplace(fs).xreplace(sub)
            if sp.simplify(va - vb) != 0:
                return False
        except Exception:
            return None
    return True


import signal, time
class TO(BaseException): pass
def _h(sig, frm): raise TO()
signal.signal(signal.SIGALRM, _h)
out = []
for case in cases:
    rec = {"case": case}
    print(case, time.strftime("%H:%M:%S"), flush=True)
    signal.alarm(120)
    s = json.load(open(M / f"E/runs/{case}/summary.json"))
    rec.update(kernel_verdict=s.get("verdict"), kernel_certified=s.get("certified"), kernel_route=s.get("route"),
               candidate_sha=s.get("candidate_sha"), kernel_candidate_sympy=s.get("candidate_sympy"),
               certificate_sha=s.get("derivative_sha"), formal=s.get("formal"), exception=s.get("exception_type"))
    if not s.get("certified") or not s.get("candidate_sympy"):
        rec["status"] = "kernel_did_not_certify"; out.append(rec); continue
    try:
        kc = kparse(s["candidate_sympy"])
        mod0 = importlib.import_module(f"bridges.{case}")
        variants = [None] + list(getattr(mod0, "VARIANTS", {}).keys())
        for vv in variants:
            C, e = invert(case, kc, vv)
            canon = {a.symbol for a in C.atoms}
            if not [x for x in (e.free_symbols | e.atoms(sp.core.function.AppliedUndef)) if x not in canon]:
                rec["bridge_variant"] = vv
                break
        canon = {a.symbol for a in C.atoms}
        left = sorted(str(x) for x in (e.free_symbols | e.atoms(sp.core.function.AppliedUndef)) if x not in canon)
        rec["leftover_non_atoms"] = left
        if left:
            rec["status"] = "not_invertible"; rec["detail"] = "kernel symbols with no canonical atom: " + ", ".join(left); out.append(rec); continue
        text = sp.sstr(e)
        e2 = C.parse_canonical(text)
        assert sp.simplify(e2 - e) == 0, "sstr/parse_canonical round trip"
        kexpr, _ = to_kernel_sympy(case, text, "cells" + ("+" + rec["bridge_variant"] if rec.get("bridge_variant") else ""))
        eq = numeric_equal(linearize(kexpr), linearize(kc))
        rec["forward_bridge_equal_kernel_candidate"] = eq
        nm = {a.symbol: a.latex for a in C.atoms}
        atoms = sorted(x.name for x in e.free_symbols)
        from importlib import import_module
        ref = REFS[case]
        rec.update(sympy=text, latex=render_latex(e, nm), atoms=atoms,
                   glossary=[{"atom": a, "latex": C.atom(a).latex, "kind": C.atom(a).kind, "definition": next(g["definition"] for g in ref["glossary"] if g["atom"] == a) if any(g["atom"] == a for g in ref["glossary"]) else C.atom(a).definition} for a in atoms],
                   text_sha256=hashlib.sha256(text.encode()).hexdigest(), public_id=ref["public_id"], family=ref["family"])
        rec["status"] = "ok" if eq else ("inverse_mismatch" if eq is False else "validation_undecided")
    except TO:
        rec["status"] = "timeout"
    except NotExpressible as ex:
        rec["status"] = "not_expressible_forward"; rec["detail"] = str(ex)[:400]
    except Exception as ex:
        import traceback
        rec["status"] = "error"; rec["detail"] = traceback.format_exc()[-800:]
    signal.alarm(0)
    out.append(rec)
jdump(sys.argv[1], out)
from collections import Counter
print(Counter(r["status"] for r in out))
for r in out:
    if r["status"] != "ok":
        print(r["case"], r["status"], r.get("detail", "")[:200])
