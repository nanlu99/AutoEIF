"""Nuisance as a SymPy-constructible atom (single-declaration mode).

Confirms the additive convenience: a Nuisance can be referenced directly
inside an estimand expression (eliminating the duplicate ``E(...)`` typed
once in the estimand and once in ``Nuisance(name, expr=...)`` for
refolder cosmetics) without changing the resulting EIF.

Critical correctness gate: the AIPW EIF derived with an explicit
nuisance list + duplicated ``E(...)`` must agree symbolically with the
EIF derived with a single declaration + auto-collection.
"""
import pytest
import sympy as sp

from autoeif import RV, E, Estimand, Nuisance, Prob, derive
from autoeif.symbols import all_nuisance_atoms


def _build_aipw_rvs():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    return Y, R, Z


def test_explicit_and_single_declaration_aipw_eif_agree_symbolically():
    """The critical correctness gate: byte-equivalent AST → same EIF."""
    Y, R, Z = _build_aipw_rvs()
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()

    # Explicit declaration: explicit duplicated E(...) and explicit nuisances=[...]
    mu1_old = Nuisance("mu1", expr=E(Y | (sp.Eq(Rv, 1), Zv)))
    psi_old = Estimand(E(E(Y | (sp.Eq(Rv, 1), Zv)), over=(Z,)))
    eif_old = derive(psi_old, nuisances=[mu1_old]).raw

    # Single declaration: single Nuisance declaration, referenced inside the
    # estimand. derive() auto-collects from the estimand expression.
    mu1_new = Nuisance("mu1", E(Y | (sp.Eq(Rv, 1), Zv)))
    psi_new = Estimand(E(mu1_new, over=(Z,)))
    eif_new = derive(psi_new).raw

    diff = sp.simplify(eif_old - eif_new)
    assert diff == 0, (
        f"explicit/single-declaration AIPW EIFs disagree: simplify(diff) = {diff!r}\n"
        f"  eif_old = {eif_old}\n"
        f"  eif_new = {eif_new}"
    )


def test_same_nuisance_yields_same_atom_class():
    """Two Nuisance instances with the same (name, expr) share an atom class.

    This is the contract that lets a user reuse the same nuisance handle in
    multiple places (or rebuild it from a helper) and have the compiler
    resolve every call site to the same lowered expression.
    """
    Y, R, Z = _build_aipw_rvs()
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()

    mu1_a = Nuisance("mu1", E(Y | (sp.Eq(Rv, 1), Zv)))
    mu1_b = Nuisance("mu1", E(Y | (sp.Eq(Rv, 1), Zv)))

    # Same Function class → same atom call → SymPy structural equality.
    assert mu1_a._atom_func is mu1_b._atom_func
    assert mu1_a.atom() == mu1_b.atom()
    assert mu1_a(Zv) == mu1_b(Zv)


def test_distinct_nuisances_with_same_name_raise():
    """Reusing a name with a *different* expr is a likely user bug."""
    Y, R, Z = _build_aipw_rvs()
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()

    Nuisance("pi", Prob(sp.Eq(Rv, 1), given=(Zv,)))
    with pytest.raises(ValueError, match="already registered"):
        # Same name, completely different expr → must reject.
        Nuisance("pi", E(Y | (sp.Eq(Rv, 1), Zv)))


def test_explicit_nuisances_kwarg_still_works():
    """Backwards-compat: passing ``derive(psi, nuisances=[...])`` keeps
    working unchanged; the auto-collection merges with explicit entries
    by name (explicit list wins on dedup).
    """
    Y, R, Z = _build_aipw_rvs()
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()

    # Build everything new-style ...
    mu1 = Nuisance("mu1", E(Y | (sp.Eq(Rv, 1), Zv)))
    pi = Nuisance("pi", Prob(sp.Eq(Rv, 1), given=(Zv,)))
    fz = Nuisance("fZ", ("marginal", (Z,)))

    psi = Estimand(E(mu1, over=(Z,)))

    # ... then pass nuisances= explicitly (overlapping with auto-collected).
    res = derive(psi, nuisances=[mu1, pi, fz])

    # The folded EIF should mention all named nuisances (pi and fZ are not
    # auto-discovered from the estimand expression — only mu1 is — so the
    # explicit list is what keeps them refolded).
    names = {
        f.func.__name__
        for f in sp.preorder_traversal(res.raw)
        if isinstance(f, sp.Function)
    }
    assert "mu1" in names
    assert "pi" in names
    assert "fZ" in names


def test_nuisance_atom_registered_globally():
    """Constructing a Nuisance registers its atom in the global registry."""
    Y, R, Z = _build_aipw_rvs()
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()

    assert all_nuisance_atoms() == {}

    mu1 = Nuisance("mu1", E(Y | (sp.Eq(Rv, 1), Zv)))
    registry = all_nuisance_atoms()
    assert mu1._atom_func in registry
    assert registry[mu1._atom_func] is mu1
