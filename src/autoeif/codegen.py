"""LaTeX and Python code generation for EIFResult."""
from __future__ import annotations

import inspect
import re

import sympy as sp


def _star_to_subscript(tex: str) -> str:
    """Map "Y_{star}" or "Y_star" -> "Y^{\\ast}" for textbook display.

    The underlying SymPy symbols are named ``Y_star`` so they survive
    arithmetic without colliding with `Y` itself; human-facing output
    renders them as the standard influence-function star superscript.

    THE BRACES ARE LOAD-BEARING. The star becomes a superscript, so anything
    SymPy already printed as a superscript on the same symbol collides with it:
    ``Y_{star}^{2}`` would become ``Y^{\\ast}^{2}``, and "Double superscript"
    is a LaTeX *error*, not a warning -- no PDF is produced at all. Wrapping
    the result gives ``{Y^{\\ast}}^{2}``, which is legal and reads as
    :math:`(Y^{*})^{2}`, the meaning intended. Second moment and variance are
    the candidates that need this.
    """
    tex = re.sub(r"([A-Za-z]+)_\{star\}", r"{\1^{\\ast}}", tex)
    tex = re.sub(r"([A-Za-z]+)_star",     r"{\1^{\\ast}}", tex)
    return tex


def to_latex(expr: sp.Expr) -> str:
    return _star_to_subscript(sp.latex(expr))


def to_martingale_form(expr: sp.Expr) -> sp.Expr:
    """Cosmetic rewrite of Cox-style EIF terms in counting-process notation.

    The Gâteaux engine emits the textbook martingale residual

        ``Δ* · DiracDelta(T − T*) · g(T)``

    inside an Integral over ``T`` (or any of the registered RVs).
    Counting-process theory writes this as

        ``∫ g(s) · dN*(s)``

    where ``dN*(s) = δ(s − T*)·Δ*`` is the observed counting-process
    increment. The two are *symbolically equal* — the rewrite is purely
    cosmetic, replacing the Dirac-delta product by a single
    ``dN_T(s)`` Function call so the printout reads in the textbook form.

    For non-Cox expressions the pattern won't match (no
    ``Δ*·δ(T−T*)`` block) and the input is returned unchanged.

    Notes
    -----
    The rewrite recognises the following two shapes:

    1. **Inside an Integral.** ``Integral(Δ*·δ(T−T*)·g(T), (T, …))``
       → ``Integral(g(s)·dN_T(s), (s, 0, ∞))``. The bound variable ``T``
       is renamed to ``s`` to match standard counting-process notation.

    2. **Outside an Integral (top-level Mul).** A top-level
       ``Δ*·δ(T−T*)·g(T*)`` term is turned into ``g(T*)·dN_T(T*)`` —
       i.e. interpreted as the value of ``∫g·dN`` evaluated at the
       observed event point.

    The rewrite preserves the symbolic content under
    :func:`sp.lambdify`/numerical evaluation (``δ`` and ``dN`` are
    measure-equivalent on the data sigma-algebra).
    """
    from .symbols import _REGISTRY

    if not _REGISTRY:
        return expr

    rv_metas = list(_REGISTRY.values())

    def _rv_for_star(star_sym: sp.Symbol) -> sp.Symbol | None:
        for meta in rv_metas:
            if meta.star == star_sym:
                return meta.symbol
        return None

    def _split_dirac(factors):
        """Find ``δ(rv − rv_star)`` × ``rv_star_other`` (the censoring
        atom) inside a Mul-like sequence of factors. Returns
        ``(rv_sym, rv_star, censoring_star, others)`` or ``None``."""
        dirac = None
        rv_sym = None
        rv_star = None
        for f in factors:
            if isinstance(f, sp.DiracDelta) and len(f.args) == 1:
                arg = f.args[0]
                # arg should be ``rv − rv_star`` for some registered RV.
                args_set = arg.free_symbols
                stars_in = [s for s in args_set if s.name.endswith("_star")]
                if len(stars_in) == 1:
                    cand_star = stars_in[0]
                    cand_rv = _rv_for_star(cand_star)
                    if cand_rv is not None and sp.simplify(arg - (cand_rv - cand_star)) == 0:
                        dirac = f
                        rv_sym = cand_rv
                        rv_star = cand_star
                        break
        if dirac is None:
            return None
        # Among the remaining factors, find a star symbol from a *different*
        # registered RV (the censoring/event indicator).
        cens_star = None
        others = []
        seen_dirac = False
        for f in factors:
            if not seen_dirac and f is dirac:
                seen_dirac = True
                continue
            if isinstance(f, sp.Symbol) and f.name.endswith("_star") and f != rv_star and cens_star is None:
                cens_star = f
            else:
                others.append(f)
        if cens_star is None:
            return None
        return rv_sym, rv_star, cens_star, others

    def _try_rewrite_in_integral(it: sp.Integral) -> sp.Expr:
        body = it.function
        if not isinstance(body, sp.Mul):
            return it
        match = _split_dirac(body.args)
        if match is None:
            return it
        rv_sym, rv_star, cens_star, others = match
        # The Integral must have ``rv_sym`` as one of its bound vars.
        bound_vars = [lim[0] for lim in it.limits]
        if rv_sym not in bound_vars:
            return it
        s = sp.Symbol("s", real=True)
        # rename rv_sym -> s in the integrand "others"
        renamed = sp.Mul(*others).xreplace({rv_sym: s})
        dN = sp.Function(f"dN_{rv_sym.name}")
        new_body = renamed * dN(s)
        # Rebuild limits: replace rv_sym's limit with (s, 0, ∞).
        new_limits = []
        for lim in it.limits:
            if lim[0] == rv_sym:
                new_limits.append((s, sp.S.Zero, sp.oo))
            else:
                new_limits.append(lim)
        return sp.Integral(new_body, *new_limits)

    out = expr.replace(lambda x: isinstance(x, sp.Integral),
                       _try_rewrite_in_integral)

    # Top-level: a Mul whose factors include ``Δ*·δ(T−T*)·g(...)`` (no
    # surrounding Integral). Rewrite to ``g(T*)·dN_T(T*)``.
    def _try_top_level_mul(m: sp.Mul) -> sp.Expr:
        if not isinstance(m, sp.Mul):
            return m
        match = _split_dirac(m.args)
        if match is None:
            return m
        rv_sym, rv_star, cens_star, others = match
        dN = sp.Function(f"dN_{rv_sym.name}")
        return sp.Mul(*others) * dN(rv_star)

    out = out.replace(lambda x: isinstance(x, sp.Mul) and
                      any(isinstance(a, sp.DiracDelta) for a in x.args),
                      _try_top_level_mul)
    return out


# Function names treated as built-in (NOT user-named nuisances).
_BUILTIN_FUNC_NAMES = {"f", "KroneckerDelta", "DiracDelta", "Piecewise"}


def _star_symbols(expr: sp.Expr) -> list[sp.Symbol]:
    """Extract free symbols whose name ends in '_star', sorted."""
    stars = [s for s in expr.free_symbols if s.name.endswith("_star")]
    return sorted(stars, key=lambda s: s.name)


def _named_nuisance_calls(expr: sp.Expr) -> list[sp.Function]:
    """Top-level Function calls that look like named nuisances (e.g. pi(Z_star))."""
    out = []
    seen = set()
    for atom in expr.atoms(sp.Function):
        name = atom.func.__name__
        if name in _BUILTIN_FUNC_NAMES:
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append(atom)
    return sorted(out, key=lambda a: a.func.__name__)


def to_python(expr: sp.Expr) -> str:
    """Emit Python source for ``compute_eif(df, nuisances, psi_plug)``.

    Strategy:
      1. Reject expressions containing unevaluated ``sp.Integral`` nodes —
         those are residual Ψ-correction terms the user must either simplify
         further or pre-substitute with ``sp.Symbol('psi_plug')``.
      2. Replace ``KroneckerDelta(a, b)`` with a NumPy-friendly ``Piecewise``.
      3. Strip the conditioning arguments from named nuisance calls
         (``pi(Z_star) -> pi``) so the generated code reads them out of the
         ``nuisances`` dict as plain arrays.
      4. ``sp.lambdify`` the expression on (stars + nuisance names + psi_plug),
         then wrap it in a ``compute_eif`` shell that pulls columns from ``df``
         and entries from ``nuisances``.
    """
    from .symbols import Expectation
    leftover_int = expr.atoms(sp.Integral)
    leftover_exp = {a for a in expr.atoms(sp.Function) if isinstance(a, Expectation)}
    if leftover_int or leftover_exp:
        items = list(leftover_int) + list(leftover_exp)
        listing = "\n".join(f"    - {it}" for it in sorted(items, key=str))
        raise NotImplementedError(
            "to_python cannot lambdify residual Integral / Expectation nodes:\n"
            f"{listing}\n"
            "Either simplify these expectations further (e.g. with a "
            "ModelIdentity rename) or substitute each one with "
            "sp.Symbol('psi_plug') (or another scalar) before calling to_python."
        )

    # 1. Star symbols become DataFrame columns.
    stars = _star_symbols(expr)
    col_map = {s: sp.Symbol(s.name[: -len("_star")], real=True) for s in stars}
    col_syms = [col_map[s] for s in stars]
    col_names = [c.name for c in col_syms]

    # 2. Named nuisance functions become Symbols of the same name.
    nuis_calls = _named_nuisance_calls(expr)
    nuis_syms = [sp.Symbol(c.func.__name__) for c in nuis_calls]
    nuis_names = [s.name for s in nuis_syms]
    nuis_sub = {call: sym for call, sym in zip(nuis_calls, nuis_syms)}

    # 3. KroneckerDelta -> Piecewise (vectorisable under NumPy).
    expr_pw = expr.replace(
        sp.KroneckerDelta,
        lambda a, b: sp.Piecewise((1, sp.Eq(a, b)), (0, True)),
    )

    # 4. Apply both substitutions.
    expr_lamb = expr_pw.xreplace(nuis_sub).xreplace(col_map)

    psi_sym = sp.Symbol("psi_plug", real=True)
    args = col_syms + nuis_syms + [psi_sym]
    fn = sp.lambdify(args, expr_lamb, modules="numpy")

    try:
        body_src = inspect.getsource(fn)
    except (OSError, TypeError):  # lambdify-generated fns aren't always inspectable
        from sympy.printing.numpy import NumPyPrinter

        printer = NumPyPrinter()
        body_src = (
            "def _lambdifygenerated({args}):\n    return {body}\n".format(
                args=", ".join(a.name for a in args),
                body=printer.doprint(expr_lamb),
            )
        )

    # Indent the lambdified body for embedding inside compute_eif. The body
    # uses bare NumPy names (``select``, ``equal``, ``nan``, ...), exposed
    # by a module-level ``from numpy import *`` emitted at the top of the
    # generated source.
    inner = "\n".join("    " + line for line in body_src.strip().splitlines())

    col_unpack = "\n".join(
        f"    {name} = df[{name!r}].to_numpy()" for name in col_names
    )
    nuis_unpack = "\n".join(
        f"    {name} = nuisances[{name!r}]" for name in nuis_names
    )

    call_args = ", ".join(col_names + nuis_names + ["psi_plug"])
    src = (
        "import numpy as np\n"
        "from numpy import *  # noqa: F401,F403  (resolves lambdify's bare NumPy names)\n"
        "\n"
        "def compute_eif(df, nuisances, psi_plug):\n"
        '    """Auto-generated EIF evaluator (autoeif).\n\n'
        "    Parameters\n"
        "    ----------\n"
        "    df : pandas.DataFrame with columns " + ", ".join(col_names) + "\n"
        "    nuisances : dict mapping nuisance name -> array, keys: "
        + ", ".join(nuis_names) + "\n"
        '    psi_plug : scalar plug-in estimate of Ψ (substitutes leftover Ψ-correction integrals)\n'
        '    """\n'
        + (col_unpack + "\n" if col_unpack else "")
        + (nuis_unpack + "\n" if nuis_unpack else "")
        + inner
        + "\n"
        + f"    return _lambdifygenerated({call_args})\n"
    )
    return src
