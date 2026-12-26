# Quickstart

## Install

```bash
pip install -e .
# or, with the dev and docs extras:
pip install -e ".[dev,docs]"
```

`autoeif` supports Python 3.10 to 3.12. The hard runtime dependencies are
`sympy>=1.13` and `numpy>=1.24`. AutoEIF ends at the influence function: fit
the nuisance functions with a library of your choice.

## AIPW workflow template: treated potential-outcome mean

This is an API template, not a standalone script: supply your data and the
fitted nuisance values in place of the ellipses. For a copy-and-run command,
see the bundled CLI example on the [documentation home page](index.md).

```python
import autoeif as ae
from autoeif import RV, E, Prob, Nuisance, Estimand
import numpy as np
import pandas as pd
import sympy as sp

# -- 1. Define the estimand symbolically -----------------------------
with ae.model() as m:
    Y = m.RV("Y"); A = m.RV("A", continuous=False); Z = m.RV("Z")
    Yv, Av, Zv = Y.symbol(), A.symbol(), Z.symbol()
    mu1 = Nuisance("mu1", E(Y | (sp.Eq(Av, 1), Zv)))
    pi  = Nuisance("pi",  Prob(sp.Eq(Av, 1), given=(Zv,)))
    fZ  = Nuisance("fZ",  ("marginal", (Z,)))
    psi = Estimand(E(E(Y | (sp.Eq(Av, 1), Zv)), over=(Z,)))
    res = ae.derive(psi, nuisances=[mu1, pi, fZ])

# -- 2. Inspect the derived EIF (LaTeX or NumPy) ---------------------
print(res.to_latex())

# -- 3. The EIF at every row of your data (columns Y, A, Z) ----------
df: pd.DataFrame = ...
nuisances = {
    "pi":  ...,                   # P(A = 1 | Z) at every row
    "mu1": ...,                   # E[Y | A = 1, Z] at every row
    "fZ":  np.ones(len(df)),      # cancels in this EIF
}
phi = res.evaluate(df, nuisances=nuisances, psi_plug=nuisances["mu1"].mean())
```

## What just happened

1. `with ae.model() as m:` opens a fresh registry scope so RVs declared
   inside don't leak into other estimands.
2. `Nuisance(name, expr)` registers each nuisance as both a refolder
   label and a SymPy-callable atom, so the same expression never has to be
   typed twice.
3. `ae.derive(psi)` runs the derivation pipeline (see {doc}`theory`):
   lower → Gâteaux differentiate → Dirac sift → refold → unified
   identity loop (user identities + auto-recognise iterated to a
   fix-point).
4. `res.evaluate` applies the EIF to the data and the fitted nuisance values:
   one number per row. `psi_plug` is your plug-in estimate of Ψ.

## Where next

- Picking the right constructor for *your* estimand →
  {doc}`choosing_an_estimand`.
- More worked examples → {doc}`example-outputs` (the bundled specs),
  {doc}`causal-examples` (mediation, incremental propensity score) and
  {doc}`estimand-corpus` (literature cases such as the Cox model, and
  blocked ones such as Powell's average derivative, with the cause).
- The mathematical background → {doc}`theory`.
- API reference → {doc}`api/index`.
