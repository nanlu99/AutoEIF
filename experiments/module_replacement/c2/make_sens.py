"""Build the injections of (a) the alphabet-sensitivity row and (b) the centring-path positive controls. Experiment-only.
(a) For every model reply that reached the kernel and uses a coordinate the harness-written alphabet declares as binary ("{0,1}", never "{0,1,2}") as a bare
    arithmetic operand NAME_star, rewrite that operand to KroneckerDelta(1, NAME_star) (the documented mapping) and inject the rewritten text as
    rep.sens.<model>.<case>.rep<k> (default mode; end-to-end mode on the 15 end-to-end cases; elsewhere the end-to-end route falls back to default and the default
    result is reused). The ORIGINAL replies and the primary rows are untouched.
(b) Centring-path positive controls: the kernel's own derivative + 1 (<case>.c1) and, where the case has a plug-in scalar psi*, + psi_plug (<case>.cp) as a text-free
    srepr injection with the normal centring policy. Must certify in default mode for a case to count as 'centring validated'."""
import ast, json, sys
import sympy as sp
from c2common import *
from c2parse import *
from autoeif.symbols import Expectation

def bin_names(case):
    a = json.loads((DATA / "cases" / case / "alphabet.json").read_text())
    return {v["name"] for v in a["observed_variables"] if "{0,1}" in v["meaning"] and "{0,1,2}" not in v["meaning"]}

def rewrite(case, text):
    B = bin_names(case)
    tree = ast.parse(text.strip().replace("^", "**"), mode="eval")
    changed = [0]
    def kd(n):
        changed[0] += 1
        return ast.Call(func=ast.Name(id="KroneckerDelta", ctx=ast.Load()), args=[ast.Constant(value=1), n], keywords=[])
    def tr(n, operand):
        if isinstance(n, ast.Name):
            return kd(n) if (operand and n.id in B) else n
        if isinstance(n, ast.BinOp):
            return ast.BinOp(left=tr(n.left, True), op=n.op, right=tr(n.right, True))
        if isinstance(n, ast.UnaryOp):
            return ast.UnaryOp(op=n.op, operand=tr(n.operand, True))
        if isinstance(n, ast.Call):
            return ast.Call(func=n.func, args=[tr(a, False) for a in n.args], keywords=n.keywords)   # direct call arguments (nuisance args, KroneckerDelta, conditions) untouched
        if isinstance(n, ast.Tuple):
            return ast.Tuple(elts=[tr(e, False) for e in n.elts], ctx=n.ctx)
        return n
    new = tr(tree.body, True)
    return ast.unparse(new), changed[0]

if __name__ == "__main__":
    excl = json.loads((DATA / "excluded_cases.json").read_text())
    # usage: make_sens.py                 -> the four models of the main run + centring controls
    #        make_sens.py MODEL [MODEL..] -> ONLY the alphabet-sensitivity injections of those models:
    #                                        manifest entries of other models are kept, list written to lists/sens_<MODEL>.txt, no centring controls
    ONLY = sys.argv[1:]
    lines, meta = [], []
    for model in (ONLY or ("haiku55", "qwen27b", "llama70b", "llama8b")):
        for s in json.loads((C2 / "scored" / f"{model}.slots.json").read_text()):
            if s["excluded"] or not s.get("run"): continue
            new, n = rewrite(s["case"], s["h"])
            if n == 0: continue
            try:
                parse_h(s["case"], new)       # must still be accepted by the safe parser
            except ParseError as e:
                meta.append({"model": model, "case": s["case"], "rep": s["rep"], "skipped": "rewritten text not parseable: " + str(e)}); continue
            key = f"rep.sens.{model}.{s['case']}.rep{s['rep']}"
            jdump(C2 / "injections" / f"{key}.json", {"case": s["case"], "kind": "text", "h": new, "centre": True, "meta": {"model": model, "rep": s["rep"], "sensitivity": "KroneckerDelta(1, NAME_star) for alphabet-binary coordinates", "original_h": s["h"]}})
            lines.append((s["case"], key, "default"))
            if s["case"] in E2E15: lines.append((s["case"], key, "e2e"))
            meta.append({"model": model, "case": s["case"], "rep": s["rep"], "key": key, "n_rewrites": n})
    if ONLY:
        old = json.loads((C2 / "sens_manifest.json").read_text()) if (C2 / "sens_manifest.json").exists() else []
        jdump(C2 / "sens_manifest.json", [m for m in old if m["model"] not in ONLY] + meta)
        (C2 / "lists" / ("sens_" + "_".join(ONLY) + ".txt")).write_text("".join(f"{a} {b} {m}\n" for a, b, m in lines))
        print("sensitivity injections", len(meta), "runs", len(lines)); sys.exit(0)
    jdump(C2 / "sens_manifest.json", meta)
    ctl = []
    for c in CASES35:
        if c in excl: continue
        d = json.loads((DATA / "kernel_facts" / f"{c}.json").read_text())
        if not d.get("compiled_srepr"): continue
        h = eval(d["compiled_srepr"], {**sp.__dict__, "Expectation": Expectation})
        for suffix, add in (("c1", sp.Integer(1)),) + ((("cp", sp.Symbol("psi_plug", real=True)),) if "psi_plug" in d["param_names"] else ()):
            e = h + add; key = f"{c}.{suffix}"
            jdump(C2 / "injections" / f"{key}.json", {"case": c, "kind": "srepr", "h": sp.srepr(e), "centre": True, "meta": {"group": "centring_pc", "name": f"own_h_plus_{suffix}"}})
            ctl.append((c, key, "default"))
            if c in E2E15: ctl.append((c, key, "e2e"))
    for nm, L in (("sens", lines), ("centring_pc", ctl)):
        (C2 / "lists" / f"{nm}.txt").write_text("".join(f"{a} {b} {m}\n" for a, b, m in L))
        print(nm, len(L), "runs", sum(1 for a, _, _ in L if a.startswith("D02")), "D02")
    print("sens injections", sum(1 for m in meta if "key" in m), "skipped", [m for m in meta if "skipped" in m])
