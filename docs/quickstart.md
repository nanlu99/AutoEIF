# Quickstart

## Install

```bash
pip install -e .
# or, with the dev and docs extras:
pip install -e ".[dev,docs]"
```

`autoeif` supports Python 3.10 to 3.12. The hard runtime dependencies are
`sympy>=1.13` and `numpy>=1.24`. The inference helpers
(`cross_fit`, `confidence_interval`, `bootstrap_ci`) are
dependency-free at the module level; bring your own sklearn (or
xgboost/lightgbm) for cross-fitted nuisance estimation.

## AIPW workflow template: treated potential-outcome mean

This is an API template, not a standalone script: supply a `DataFrame` in place
of the ellipsis, and install scikit-learn yourself (it is in no extra). For a
copy-and-run command, see the bundled CLI example on the
[documentation home page](index.md).

```python
import autoeif as ae
from autoeif import RV, E, Prob, Nuisance, Estimand, confidence_interval
from sklearn.linear_model import LogisticRegression, LinearRegression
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

# -- 3. Prepare data (df has columns Y, A, Z) ------------------------
df: pd.DataFrame = ...

# -- 4. Cross-fit nuisances out-of-fold ------------------------------
class OnTreated:
    """Fits E[Y | A = 1, Z] on the treated rows; its columns are [A, Z]."""
    def __init__(self, est): self.est = est
    def fit(self, X, y):
        keep = X[:, 0] == 1
        self.est.fit(X[keep, 1:], y[keep]); return self
    def predict(self, X): return self.est.predict(X[:, 1:])   # every row, at A = 1

cf = res.cross_fit(df, nuisance_models={
    "pi":  (LogisticRegression(),                {"X": ["Z"], "y": "A"}),
    "mu1": (OnTreated(LinearRegression()),       {"X": ["A", "Z"], "y": "Y"}),
}, folds=5, seed=2026)

# -- 5. Plug-in + EIF correction → one-step + CI ---------------------
treated_mean_plug = cf["mu1"].mean()              # naive plug-in
nuisances = {**cf, "fZ": np.ones(len(df))}
psi_hat, lower, upper = res.confidence_interval(
    df, nuisances, psi_plug=treated_mean_plug, alpha=0.05
)
print(f"Treated mean = {psi_hat:.3f}, 95% CI [{lower:.3f}, {upper:.3f}]")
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
4. `res.cross_fit` does K-fold sample-splitting; predictions for each
   row come from a model not trained on that row. It fits each estimator
   on the columns it is given, so a regression conditioned on `A = 1`
   needs an estimator that selects the treated rows itself (`OnTreated`).
5. `res.confidence_interval` lambdifies the symbolic EIF, applies it
   to the cross-fitted nuisances, and returns the asymptotic-normal
   95% CI (`std(EIF, ddof=1) / sqrt(n)` SE).

## Where next

- Picking the right constructor for *your* estimand →
  {doc}`choosing_an_estimand`.
- More worked examples → {doc}`example-outputs` (the bundled specs),
  {doc}`causal-examples` (mediation, incremental propensity score) and
  {doc}`estimand-corpus` (literature cases such as the Cox model, and
  blocked ones such as Powell's average derivative, with the cause).
- The mathematical background → {doc}`theory`.
- API reference → {doc}`api/index`.
