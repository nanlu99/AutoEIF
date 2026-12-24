import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand, Nuisance, Prob


def test_derive_returns_result_with_latex_for_aipw():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()
    mu = Nuisance("mu1", E(Y | (sp.Eq(Rv, 1), Zv)))
    pi = Nuisance("pi", Prob(sp.Eq(Rv, 1), given=(Zv,)))
    fz = Nuisance("fZ", ("marginal", (Z,)))
    psi = Estimand(E(E(Y | (sp.Eq(Rv, 1), Zv)), over=(Z,)))

    res = autoeif.derive(psi, nuisances=[mu, pi, fz])
    tex = res.to_latex()
    assert isinstance(tex, str)
    assert r"Y^{\ast}" in tex, tex
    assert "pi" in tex or r"\pi" in tex, tex
    assert "mu1" in tex or r"\mu" in tex, tex


def test_to_python_stub_raises():
    Y = RV("Y", continuous=True)
    psi = Estimand(E(Y.symbol()))
    res = autoeif.derive(psi)
    with pytest.raises(NotImplementedError,
                       match="cannot lambdify residual"):
        res.to_python()


def test_a_starred_symbol_raised_to_a_power_is_legal_latex():
    """`Y_star**2` must not print as `Y^{\\ast}^{2}`.

    `_star_to_subscript` turns the marker into a SUPERSCRIPT, so any power
    SymPy already printed on the same symbol collides with it. LaTeX treats a
    double superscript as an error and emits no PDF at all, so the
    second-moment and variance theorem documents would not typeset while every substring
    assertion in this file still passed -- `Y^{\\ast}` is present in the broken
    string too. That is why this test typesets instead of matching text.
    """
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from autoeif.codegen import to_latex

    Ystar = sp.Symbol("Y_star")
    tex = to_latex(Ystar ** 2 - sp.Symbol("m"))

    assert "}^{2}" in tex or "}^{2" in tex, tex
    assert r"\ast}^{2}" not in tex, (
        "the star superscript is directly followed by a power: " + tex)

    engine = next((e for e in ("xelatex", "lualatex") if shutil.which(e)), None)
    if engine is None:
        pytest.skip("no Unicode-capable LaTeX engine here")

    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "p.tex"
        src.write_text(
            "\\documentclass{article}\n\\usepackage{amsmath,amssymb}\n"
            "\\begin{document}\n$" + tex + "$\n\\end{document}\n",
            encoding="utf-8")
        subprocess.run(
            [engine, "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory", d, str(src)],
            capture_output=True, text=True, timeout=300)
        assert (Path(d) / "p.pdf").is_file(), (
            "the rendered candidate does not typeset: " + tex)
