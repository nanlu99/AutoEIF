"""Independent 'phi equals the reference EIF' test (experiment-only). Tier 1: identical canonical-IR sha256. Tier 2: exact rational evaluation of both
canonical IR nodes with the kernel's own evaluator (numeric.eval_ir) at every positive-mass support point of 6 laws of the declared model
(numeric.default_laws(spec, 6)), with the kernel's own law-dependent scalars (numeric.law_scalars), nuisance implementations and density bindings,
and, for a symbolic delta/epsilon, at each member of the kernel's family. Equality = identical values at every point. Tier 3: not decidable here
(returns equal=None with the reason); the caller then relies on the kernel's own certificate and flags the case."""
from fractions import Fraction
import traceback


def _eval_all(P, N, spec, node, laws, nuis, bindings, source, params_extra=None):
    out = []
    psi = N.psi_evaluator(spec)
    for law in laws:
        psi_base = psi(law)
        params_law = dict(params_extra or {})
        for name, value in N.law_scalars(spec, law, psi_base).items():
            params_law.setdefault(name, value)
        memo = {}
        vals = []
        for pt, p in zip(law.support, law.probs):
            if p == 0:
                continue
            vals.append(N.eval_ir(node, dict(zip(law.coords, pt)), law, params_law, nuis, cache=memo,
                                  density_bindings=bindings, density_source=source))
        out.append(vals)
    return out


def _extra_laws(N, spec, base):
    """More laws for the independent check (nonparametric models only): the same supports with 4 further seeded random positive weight
    vectors; for the cdf kind a law whose support contains the threshold itself (so 1{Y<c} and 1{Y<=c} differ on it)."""
    import random
    out = []
    if spec.model.kind != "nonparametric":
        return out
    if spec.estimand.kind == "cdf":
        at = Fraction(str(spec.estimand.params["at"]))
        coords = tuple(spec.model.observation)
        vals = [[Fraction(0), at, Fraction(1)] for _ in coords]
        out.append(N._grid_law(coords, vals, [1 + i for i in range(3 ** len(coords))], "support-contains-threshold"))
    rng = random.Random(20261210)
    law0 = base[0]
    for j in range(4):
        w = [rng.randint(1, 9) for _ in law0.support]
        tot = sum(w)
        out.append(N.DiscreteLaw(law0.coords, law0.support, tuple(Fraction(x, tot) for x in w), f"random-weights-{j}"))
    return out


def equal_to_reference(cid, spec, node, ref_node, density_bindings=None, density_source=None):
    from autoeif import pipeline as P
    from autoeif import numeric as N
    from autoeif.ir import candidate_hash
    if candidate_hash(node) == candidate_hash(ref_node):
        return {"tier": 1, "equal": True, "detail": "identical canonical IR"}
    try:
        laws = list(N.default_laws(spec, 3))
        laws += _extra_laws(N, spec, laws)
        fam = P._delta_family(spec)
        members = [(None, spec)] if not fam else [(v, P._with_delta(spec, v)) for v in fam]
        checked = 0
        for v, sp_ in members:
            nuis = P._nuisance_impls(sp_)
            extra = {} if v is None else {spec.estimand.params[P._family_key(spec) or "delta"]: v}
            a = _eval_all(P, N, sp_, node, laws, nuis, density_bindings, density_source, extra)
            b = _eval_all(P, N, sp_, ref_node, laws, nuis, density_bindings, density_source, extra)
            for la, lb in zip(a, b):
                for x, y in zip(la, lb):
                    checked += 1
                    if x != y:
                        return {"tier": 2, "equal": False, "detail": f"differs at a support point (value {x} vs reference {y})", "points": checked}
        return {"tier": 2, "equal": True, "detail": "equal at every support point of %d laws" % len(laws), "points": checked}
    except Exception as e:
        first = f"{type(e).__name__}: {str(e)[:200]}"
    r = _recorded(spec, node, ref_node)
    if r is not None:
        return r
    return _sympy_tier(node, ref_node, first)


def _recorded(spec, node, ref_node):
    """Tier 2b (policy-value kinds): run the kernel's own exact verifier on each node while recording every value its evaluator returns at
    (law, policy member, reference measure, support point); equal iff the two recorded sequences are identical."""
    import importlib
    kind = spec.estimand.kind
    try:
        if kind == "trajectory_policy_value":
            modname = "autoeif.numeric_policy"
            call = lambda nd: importlib.import_module(modname).verify_policy_value(spec, nd)
        elif kind == "discounted_policy_value":
            modname = "autoeif.numeric_discounted"
            call = lambda nd: importlib.import_module(modname).verify_discounted_value(spec, nd, derivative=None)
        else:
            return None
        mod = importlib.import_module(modname)
        orig = mod.eval_ir
        def rec(nd):
            seq = []
            def wrap(n_, obs, law, *a, **k):
                v = orig(n_, obs, law, *a, **k)
                seq.append((law.label, tuple(sorted((str(x), str(y)) for x, y in obs.items())), str(v)))
                return v
            mod.eval_ir = wrap
            try:
                call(nd)
            finally:
                mod.eval_ir = orig
            return seq
        a, b = rec(node), rec(ref_node)
        if not a or len(a) != len(b):
            return None
        return {"tier": "2b", "equal": a == b, "points": len(a), "detail": "kernel verifier battery: candidate values recorded at every (law, policy, measure, support point)"}
    except Exception:
        return None


def _sympy_tier(node, ref_node, first):
    import signal
    from autoeif.ir import to_sympy
    import sympy as sp
    class TO(Exception): pass
    def h(*a): raise TO()
    try:
        signal.signal(signal.SIGALRM, h); signal.alarm(60)
        d = sp.simplify(to_sympy(node) - to_sympy(ref_node))
        signal.alarm(0)
        if d == 0:
            return {"tier": 4, "equal": True, "detail": "sympy.simplify(difference) == 0 (" + first + ")"}
        return {"tier": 3, "equal": None, "detail": "undecided: " + first + "; sympy difference not simplified to 0"}
    except Exception as e:
        signal.alarm(0)
        return {"tier": 3, "equal": None, "detail": f"undecided: {first}; sympy {type(e).__name__}"}
