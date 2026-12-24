"""Reply parser + centring for arm C2 (experiment-only).

parse_h(case, text) -> kernel SymPy expression (observation coordinates NAME_star outside Expectation/Integral, plain NAME inside; registered
nuisances as undefined Functions; plug-in/parameter names as Symbols). A SAFE evaluator: the text is parsed with ast and evaluated by a
whitelist, never eval()/sympify() (the text is untrusted model output).
centre_candidate(cid, h) -> (the centred candidate h - E[h] or None, reason): the pre-projection candidate phi from the model's h."""
import ast, json, re
import sympy as sp
from c2common import *


class ParseError(Exception):
    pass


_MAX_NODES = 4000


def case_names(cid):
    """The names the kernel's IR admits for the case (derive_info.json) + the alphabet's own lists."""
    info = json.loads((DATA / "kernel_facts" / f"{cid}.json").read_text())
    alpha = json.loads((DATA / "cases" / cid / "alphabet.json").read_text())
    obs = list(info["observation"])
    funcs = set(info.get("nuisance_names", [])) | set(info.get("density_bindings", {})) | {f"f_{c}" for c in obs}
    funcs |= {n["name"] for n in alpha["nuisance_functions"]} | {n["name"] for n in alpha["density_heads"]}
    funcs |= set(info.get("registered_measures", [])) | {"d" + m for m in info.get("registered_measures", [])}
    params = set(info.get("param_names", [])) | {c["name"] for c in alpha["constants"]}
    return {"obs": obs, "funcs": funcs, "params": params}


def _heads():
    from autoeif.symbols import Expectation
    return {"Expectation": Expectation, "Integral": sp.Integral, "KroneckerDelta": sp.KroneckerDelta,
            "Heaviside": sp.Heaviside, "Eq": sp.Eq, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt,
            "Rational": sp.Rational, "Abs": sp.Abs, "Max": sp.Max, "Min": sp.Min, "Piecewise": sp.Piecewise}


def parse_h(cid, text):
    N = case_names(cid)
    heads = _heads()
    text = text.strip()
    if not text:
        raise ParseError("empty expression")
    if len(text) > 20000:
        raise ParseError("expression longer than 20000 characters")
    text = text.replace("^", "**")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise ParseError(f"syntax error: {e.msg}")
    count = [0]

    def sym(name):
        return sp.Symbol(name, real=True)

    def ev(n):
        count[0] += 1
        if count[0] > _MAX_NODES:
            raise ParseError("expression too large")
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ParseError(f"constant {v!r} not allowed")
            if isinstance(v, int):
                return sp.Integer(v)
            return sp.Rational(repr(v))
        if isinstance(n, ast.Name):
            nm = n.id
            if nm == "oo":
                return sp.oo
            if nm.endswith("_star") and nm[:-5] in N["obs"]:
                return sym(nm)
            if nm in N["obs"] or nm in N["params"]:
                return sym(nm)
            if re.fullmatch(r"_[a-z]", nm):          # integration time variable (Cox case)
                return sym(nm)
            raise ParseError(f"unknown name {nm!r}")
        try:
            return _ev_inner(n)
        except ParseError:
            raise
        except (TypeError, ValueError, ZeroDivisionError, AttributeError, sp.SympifyError) as e:
            raise ParseError(f"arithmetic on non-expressions: {type(e).__name__}: {str(e)[:100]}")

    def _ev_inner(n):
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            if isinstance(n.op, ast.USub): return -v
            if isinstance(n.op, ast.UAdd): return v
            raise ParseError("unary operator not allowed")
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Div):
                if b == 0: raise ParseError("division by zero")
                return a / b
            if isinstance(n.op, ast.Pow):
                if not (b.is_Number and abs(b) <= 12):
                    if b.free_symbols or b.has(sp.Function):
                        raise ParseError("exponent must be a number")
                    raise ParseError("exponent out of range")
                return a ** b
            raise ParseError("binary operator not allowed")
        if isinstance(n, ast.Tuple):
            return sp.Tuple(*[ev(e) for e in n.elts])
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.keywords:
                raise ParseError("only plain function calls are allowed")
            f = n.func.id
            args = [ev(a) for a in n.args]
            if f in heads:
                try:
                    return heads[f](*args)
                except Exception as e:
                    raise ParseError(f"{f}(...) rejected: {type(e).__name__}: {str(e)[:120]}")
            if f in N["funcs"]:
                return sp.Function(f)(*args)
            raise ParseError(f"unknown function {f!r}")
        raise ParseError(f"construct {type(n).__name__} not allowed")

    expr = ev(tree)
    if not isinstance(expr, sp.Basic):
        raise ParseError("not an expression")
    return sp.sympify(expr)


def obs_free(e):
    return not any(getattr(s, "name", "").endswith("_star") for s in e.free_symbols)


class NotCentrable(Exception):
    pass


def bound(e):
    """Replace each NAME_star by the plain bound symbol NAME (the kernel's convention inside Expectation). A condition Eq(C, C_star)
    becomes the bare conditioning symbol C (the kernel's own idiom for conditioning on the averaged coordinate); a condition with a
    star inside a larger expression (e.g. Eq(A, A_star - delta)) has no bound form and raises NotCentrable."""
    from autoeif.symbols import Expectation

    def fix(x):
        conds = []
        for c in x.args[1:]:
            if isinstance(c, sp.Eq):
                lhs, rhs = c.lhs, c.rhs
                if isinstance(rhs, sp.Symbol) and isinstance(lhs, sp.Symbol) and rhs.name == lhs.name + "_star":
                    conds.append(rhs)
                    continue
                if not obs_free(rhs):
                    raise NotCentrable("conditioning on a function of the observed value has no bound form")
            conds.append(c)
        return Expectation(x.args[0], *conds)
    e = e.replace(lambda x: isinstance(x, Expectation) and len(x.args) > 1, fix)
    sub = {s: sp.Symbol(s.name[:-5], real=True) for s in e.free_symbols if getattr(s, "name", "").endswith("_star")}
    out = e.xreplace(sub)
    if out.has(sp.true) or out.has(sp.false):
        raise NotCentrable("conditioning collapsed to a truth value")
    return out


def _plugin_names(cid):
    return {p for p in case_names(cid)["params"] if p.startswith("psi")}


def _free_plain(e, obs):
    """Plain (bound-convention) observation symbols that occur FREE in e: inside an Expectation only the conditions
    contribute (the body's coordinates are averaged out); an Integral binds its variables."""
    from autoeif.symbols import Expectation
    if isinstance(e, sp.Symbol):
        return {e.name} if e.name in obs else set()
    if isinstance(e, Expectation):
        out = set()
        for c in e.args[1:]:
            if isinstance(c, sp.Eq):
                out |= _free_plain(c.rhs, obs)
            else:
                out |= _free_plain(c, obs)
        return out
    if isinstance(e, sp.Integral):
        out = _free_plain(e.function, obs)
        for lim in e.limits:
            out -= {lim[0].name} if isinstance(lim[0], sp.Symbol) else set()
            for b in lim[1:]:
                out |= _free_plain(b, obs)
        return out
    out = set()
    for a in e.args:
        out |= _free_plain(a, obs)
    return out


def _lin_E(u, obs):
    """E[u] by exact linearity: sum -> sum of expectations; factors free of the averaged coordinates come out; unconditional
    E[constant] = constant (so E[E[x]] = E[x]). Everything else stays one Expectation(...) atom."""
    from autoeif.symbols import Expectation
    if not _free_plain(u, obs):
        return u
    if u.is_Add:
        return sp.Add(*[_lin_E(a, obs) for a in u.args])
    if u.is_Mul:
        cf = [f for f in u.args if not _free_plain(f, obs)]
        rf = [f for f in u.args if _free_plain(f, obs)]
        return sp.Mul(*cf) * Expectation(sp.Mul(*rf))
    return Expectation(u)


def _norm_E(e, obs):
    """Bottom-up: every unconditional Expectation(body) becomes _lin_E(normalised body)."""
    from autoeif.symbols import Expectation
    if not e.args:
        return e
    if isinstance(e, Expectation) and len(e.args) == 1:
        return _lin_E(_norm_E(e.args[0], obs), obs)
    if isinstance(e, (Expectation, sp.Integral)):
        return e
    return e.func(*[_norm_E(a, obs) for a in e.args])


def centre_candidate(cid, h):
    """(phi_b, reason). phi_b = h - E[h] (E[h] simplified by exact linearity of E, E[E[x]] = E[x], terms free of the observation cancel), or
    None with reason 'plugin' (h mentions a psi* plug-in scalar: centred in the kernel's idiom), 'not_expressible' (conditioning on a function
    of the observed value has no bound form: harness artefact, reported) or 'already_centred' (E[h] = 0 by linearity)."""
    obs = set(case_names(cid)["obs"])
    if any(getattr(s, "name", "") in _plugin_names(cid) for s in h.free_symbols):
        return None, "plugin"
    try:
        eh = _norm_E(_lin_E(_norm_E(bound(h), obs), obs), obs)
    except NotCentrable:
        return None, "not_expressible"
    if sp.expand(eh) == 0:
        return None, "already_centred"
    return h - eh, "ok"
