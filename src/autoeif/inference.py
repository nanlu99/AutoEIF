"""Inference helpers — turn an EIFResult into a point estimate + CI.

The EIF comes from the symbolic derivation; this module turns it into a
one-step estimate and an asymptotic-normal or bootstrap interval, with
cross-fitted nuisances.

Public API
----------
- ``cross_fit(result, df, nuisance_models, folds=5, seed=None)``:
  out-of-fold sample-splitting nuisance estimation.
- ``point_estimate(result, df, nuisance_arrays, psi_plug)``: one-step.
- ``confidence_interval(result, df, nuisance_arrays, psi_plug, alpha=0.05)``:
  asymptotic-normal CI using EIF variance.
- ``bootstrap_ci(result, df, nuisance_arrays, psi_plug, B=1000, alpha=0.05)``:
  nonparametric percentile bootstrap.

Dependencies are *duck-typed*: the helpers do not require sklearn or
scipy. Estimator objects passed to ``cross_fit`` only need ``fit(X, y)``
and ``predict(X)``, or ``predict_proba(X)`` for a classifier (a
classifier with more than two classes also needs ``classes_`` and a
``"level"`` entry in the nuisance's spec).
"""
from __future__ import annotations

from typing import Any, Mapping, Tuple

import numpy as np

# ----------------------------------------------------------------------
# Asymptotic-normal critical values (z_{1-α/2}) for common α
# ----------------------------------------------------------------------
_Z_TABLE = {
    0.10: 1.6448536269514722,
    0.05: 1.959963984540054,
    0.01: 2.5758293035489004,
}


def _z_critical(alpha: float) -> float:
    if alpha in _Z_TABLE:
        return _Z_TABLE[alpha]
    try:
        from scipy.stats import norm  # optional dep — only used if installed
        return float(norm.ppf(1 - alpha / 2))
    except ImportError:
        raise NotImplementedError(
            f"alpha={alpha} not in built-in table {sorted(_Z_TABLE)}; "
            "install scipy or pick a built-in level."
        )


# ----------------------------------------------------------------------
# point_estimate — one-step estimator
# ----------------------------------------------------------------------
def point_estimate(
    result,
    df,
    nuisance_arrays: Mapping[str, np.ndarray],
    psi_plug: float,
) -> float:
    """Return the one-step estimator ψ̂ = ψ_plug + mean(EIF).

    Wraps :meth:`EIFResult.evaluate`. Trivial but useful as the
    canonical entry point for "give me a point estimate".
    """
    eif = result.evaluate(df, nuisances=dict(nuisance_arrays), psi_plug=psi_plug)
    return float(psi_plug) + float(np.mean(eif))


# ----------------------------------------------------------------------
# confidence_interval — asymptotic normal
# ----------------------------------------------------------------------
def confidence_interval(
    result,
    df,
    nuisance_arrays: Mapping[str, np.ndarray],
    psi_plug: float,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Asymptotic-normal CI for the one-step estimator.

    Returns ``(psi_hat, lower, upper)`` with
    ``psi_hat = psi_plug + mean(EIF)``,
    ``se = std(EIF, ddof=1) / sqrt(n)``,
    ``[lower, upper] = psi_hat ± z_{1-alpha/2} · se``.

    α defaults to 0.05 (95% CI). Built-in z-table covers
    α ∈ {0.10, 0.05, 0.01}; other α requires scipy.
    """
    eif = result.evaluate(df, nuisances=dict(nuisance_arrays), psi_plug=psi_plug)
    eif = np.asarray(eif)
    n = len(eif)
    psi_hat = float(psi_plug) + float(np.mean(eif))
    se = float(np.std(eif, ddof=1) / np.sqrt(n))
    z = _z_critical(alpha)
    return psi_hat, psi_hat - z * se, psi_hat + z * se


# ----------------------------------------------------------------------
# bootstrap_ci — nonparametric percentile bootstrap
# ----------------------------------------------------------------------
def bootstrap_ci(
    result,
    df,
    nuisance_arrays: Mapping[str, np.ndarray],
    psi_plug: float,
    B: int = 1000,
    alpha: float = 0.05,
    seed: int | None = None,
) -> Tuple[float, float, float]:
    """Nonparametric percentile bootstrap CI.

    Returns ``(psi_hat, lower, upper)`` where ``[lower, upper]`` are the
    α/2 and 1-α/2 percentiles of B bootstrap-resampled one-step
    estimates. The per-row EIF values are computed once on the full
    sample and resampled by row index; the nuisances and ``psi_plug``
    are not refitted.
    """
    rng = np.random.default_rng(seed)
    n = len(df)

    # Build the EIF once on the full sample, then resample its values —
    # since each row's EIF contribution is fully determined by that
    # row's data + nuisances, sample the *EIF array* directly. This is
    # the standard practitioner trick: bootstrap on φ̂_i, not the data.
    eif_full = result.evaluate(
        df, nuisances=dict(nuisance_arrays), psi_plug=psi_plug
    )
    eif_full = np.asarray(eif_full)

    boot_psis = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        boot_psis[b] = float(psi_plug) + float(np.mean(eif_full[idx]))

    psi_hat = float(psi_plug) + float(np.mean(eif_full))
    lower = float(np.percentile(boot_psis, 100 * alpha / 2))
    upper = float(np.percentile(boot_psis, 100 * (1 - alpha / 2)))
    return psi_hat, lower, upper


# ----------------------------------------------------------------------
# cross_fit — K-fold sample-splitting for nuisance estimation
# ----------------------------------------------------------------------
def _kfold_indices(n: int, folds: int, seed: int | None) -> list[np.ndarray]:
    """Return a list of length ``folds``; entry k is the held-out indices."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return [arr for arr in np.array_split(perm, folds)]


_NO_LEVEL = object()


def _predict(model: Any, X: np.ndarray, level: Any = _NO_LEVEL) -> np.ndarray:
    """Predict one nuisance value per row of ``X``; returns a 1-D array.

    A model with ``predict_proba`` is treated as a classifier and the
    result is the predicted probability of one class: ``level`` when it
    is given (looked up in ``model.classes_``), otherwise the second
    class of a binary classifier (``P(y = 1)`` for 0/1 labels). With
    more than two classes ``level`` is required. Any other model returns
    ``predict(X)``.
    """
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))
        if proba.ndim != 2 or proba.shape[0] != len(X):
            raise ValueError(
                "predict_proba returned an array of shape "
                f"{proba.shape}; expected (n_rows, n_classes)"
            )
        if level is not _NO_LEVEL:
            classes = getattr(model, "classes_", None)
            if classes is None:
                raise ValueError(
                    "the nuisance spec gives a 'level', but the model has "
                    "no classes_ attribute to locate it in predict_proba"
                )
            matches = np.flatnonzero(np.asarray(classes) == level)
            if matches.size != 1:
                raise ValueError(
                    f"level {level!r} is not one of the model's classes "
                    f"{list(np.asarray(classes))}"
                )
            return proba[:, int(matches[0])]
        if proba.shape[1] == 2:
            return proba[:, 1]
        raise ValueError(
            f"predict_proba returned {proba.shape[1]} class columns; give "
            "the class whose probability the nuisance is, as "
            "{'X': [...], 'y': ..., 'level': <class>} in the nuisance spec"
        )
    if level is not _NO_LEVEL:
        raise ValueError(
            "the nuisance spec gives a 'level', but the model has no "
            "predict_proba"
        )
    pred = np.asarray(model.predict(X))
    if pred.ndim != 1:
        pred = pred.reshape(len(X), -1)
        if pred.shape[1] != 1:
            raise ValueError(
                f"predict returned an array of shape {pred.shape}; a "
                "nuisance needs one value per row"
            )
        pred = pred[:, 0]
    return pred


def _known_nuisance_names(result: Any) -> set[str] | None:
    """Nuisance names ``result`` declares or reads, or ``None`` if unknown."""
    names: set[str] = set()
    known = False
    declared = getattr(result, "nuisances", None)
    if declared is not None:
        known = True
        names.update(str(getattr(n, "name", n)) for n in declared)
    raw = getattr(result, "raw", None)
    if raw is not None:
        try:
            from .codegen import _named_nuisance_calls

            names.update(c.func.__name__ for c in _named_nuisance_calls(raw))
            known = True
        except (AttributeError, TypeError):
            pass
    return names if known else None


def cross_fit(
    result,
    df,
    nuisance_models: Mapping[str, Tuple[Any, Mapping[str, Any]]],
    folds: int = 5,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """K-fold cross-fitted nuisance estimation.

    For each held-out fold, every nuisance model is *trained* on the
    other folds and *predicts* on the held-out fold. After all folds
    are processed, each nuisance has a length-``n`` out-of-fold
    prediction array — every row's prediction came from a model not
    trained on that row, satisfying the cross-fitting requirement of
    DML.

    Parameters
    ----------
    result : EIFResult
        Every key of ``nuisance_models`` must name a nuisance of
        ``result`` (a declared ``Nuisance`` or a named nuisance call in
        the EIF); an unknown name raises ``ValueError``. Pass ``None``
        to skip this check.
    df : pandas.DataFrame
        Full sample; rows are indexed 0..n-1.
    nuisance_models : dict
        ``{name: (estimator, {"X": list[str], "y": str})}`` —
        explicit feature/target mapping per nuisance. The estimator
        must implement ``fit(X, y)`` and ``predict(X)``, or
        ``predict_proba(X)`` for a classifier. An optional ``"level"``
        entry names the class whose predicted probability is the
        nuisance; it is required when the classifier has more than two
        classes, and defaults to the second class of a binary one.
    folds : int, default 5
    seed : int, optional
        For reproducible fold assignment.

    Returns
    -------
    dict[str, np.ndarray]
        ``{nuisance_name: out_of_fold_predictions_array}``.
    """
    if result is not None:
        known = _known_nuisance_names(result)
        if known is not None:
            unknown = sorted(set(nuisance_models) - known)
            if unknown:
                raise ValueError(
                    f"cross_fit(): {', '.join(unknown)} "
                    f"{'is' if len(unknown) == 1 else 'are'} not a nuisance "
                    "of this EIF (known: "
                    f"{', '.join(sorted(known)) or 'none'})"
                )
    n = len(df)
    holdouts = _kfold_indices(n, folds, seed)

    out: dict[str, np.ndarray] = {
        name: np.full(n, np.nan) for name in nuisance_models
    }

    for k, hold in enumerate(holdouts):
        train_mask = np.ones(n, dtype=bool)
        train_mask[hold] = False
        train_idx = np.where(train_mask)[0]

        for name, (estimator, spec) in nuisance_models.items():
            X_cols = list(spec["X"])
            y_col = spec["y"]
            X_train = np.asarray(df.iloc[train_idx][X_cols])
            y_train = np.asarray(df.iloc[train_idx][y_col])
            X_hold = np.asarray(df.iloc[hold][X_cols])

            # Fresh fit per fold; many sklearn estimators are stateful.
            from copy import deepcopy

            est_k = deepcopy(estimator)
            est_k.fit(X_train, y_train)
            out[name][hold] = _predict(
                est_k, X_hold, spec.get("level", _NO_LEVEL)
            )

    return out


__all__ = [
    "point_estimate",
    "confidence_interval",
    "bootstrap_ci",
    "cross_fit",
]
