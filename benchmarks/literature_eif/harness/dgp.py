"""Finite discrete laws — the benchmark's own numerical oracle.

Why this exists even though AutoEIF ships ``autoeif.numeric``
-------------------------------------------------------------
``autoeif.numeric`` is an excellent independent falsifier, but it evaluates Ψ
from a typed :class:`~autoeif.spec.ProblemSpec`, so its reach is exactly the
typed-spec estimand set. Most of this corpus — survival, incremental propensity
score interventions, mediation, off-policy evaluation — is stated on the DSL or
MDP surfaces, which that module cannot see. Those cases would otherwise have no
numerical layer at all.

So the benchmark carries its own oracle. It shares no code with AutoEIF: a law
is a finite list of atoms with rational masses, Ψ is computed by *direct
summation over the law as the paper defines it*, and the reference influence
function is a hand-transcribed Python callable of ``(obs, law)``. If AutoEIF's
compiler, Gâteaux engine, sifter or refolder is wrong, this side is unaffected
and the numbers disagree.

Exact arithmetic
----------------
Masses and values are :class:`fractions.Fraction`, so ``E_P[φ] = 0`` is checked
as an exact identity rather than against a tolerance — no false alarm from
floating-point cancellation, and no false pass from a tolerance set too wide.
Finite differences necessarily reintroduce a step size; those are reported as a
*sequence* over shrinking steps so a genuine mismatch (error plateaus at a
constant) is distinguishable from truncation error (error falls with ``h``).

What the von Mises check actually establishes
---------------------------------------------
On a finite discrete support every mixture ``(1-t)P + tδ_o`` is still a law on
that support, so the point-mass path is a genuine submodel of the *nonparametric*
model and its score is bounded. That makes

    d/dt Ψ(P_t)|_{t=0} = φ(o)

a real test of "φ is *a* gradient" — and, in a nonparametric model where the
tangent space is all of L²₀(P), of "φ is *the* efficient influence function".

In a **restricted** model it establishes strictly less, and the harness says so:
a point mass generally leaves a restricted model, so passing this check there
does not certify efficiency. That is precisely the gap the Luedtke-Carone-van
der Laan family is built to probe, and :func:`affine_path` exists so restricted
models can be perturbed along paths that stay inside them.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "Atom",
    "FiniteLaw",
    "centred",
    "random_laws",
    "product_law",
    "von_mises_point_mass",
    "von_mises_affine",
    "mean_zero_residual",
    "second_moment",
]

Atom = Tuple[Fraction, ...]
Obs = Dict[str, Fraction]


def _F(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


@dataclass(frozen=True)
class FiniteLaw:
    """A probability law on a finite product support, with exact masses.

    ``coords`` names the observed variables in a fixed order; ``atoms`` are the
    support points; ``masses[i]`` is P(O = atoms[i]). Zero-mass atoms are
    permitted (they make positivity violations expressible) but conditioning on
    a zero-mass event raises, rather than silently returning 0.
    """

    coords: Tuple[str, ...]
    atoms: Tuple[Atom, ...]
    masses: Tuple[Fraction, ...]
    name: str = ""

    def __post_init__(self) -> None:
        if len(set(self.coords)) != len(self.coords):
            raise ValueError("coordinate names must be unique")
        if len(set(self.atoms)) != len(self.atoms):
            raise ValueError("support atoms must be unique")
        if len(self.atoms) != len(self.masses):
            raise ValueError("atoms and masses must have equal length")
        if any(m < 0 for m in self.masses):
            raise ValueError("masses must be non-negative")
        total = sum(self.masses, Fraction(0))
        if total != 1:
            raise ValueError(f"masses must sum to exactly 1, got {total}")
        width = len(self.coords)
        if any(len(a) != width for a in self.atoms):
            raise ValueError("every atom must have one entry per coordinate")

    # ---------------------------------------------------------------- build

    @staticmethod
    def from_mapping(coords: Sequence[str], mapping: Mapping[Atom, object],
                     name: str = "") -> "FiniteLaw":
        atoms = tuple(tuple(_F(v) for v in k) for k in mapping)
        masses = tuple(_F(v) for v in mapping.values())
        return FiniteLaw(tuple(coords), atoms, masses, name)

    def obs(self, i: int) -> Obs:
        """Atom ``i`` as a ``{coordinate: value}`` mapping."""
        return dict(zip(self.coords, self.atoms[i]))

    def support(self) -> Iterable[Tuple[Obs, Fraction]]:
        for atom, mass in zip(self.atoms, self.masses):
            yield dict(zip(self.coords, atom)), mass

    def positive_support(self) -> Iterable[Tuple[Obs, Fraction]]:
        for o, m in self.support():
            if m > 0:
                yield o, m

    # ------------------------------------------------------------- moments

    def expect(self, fn: Callable[[Obs], object]) -> Fraction:
        """E_P[fn(O)] by direct summation. Zero-mass atoms are not evaluated.

        Skipping zero-mass atoms matters: a nuisance such as ``1/π(Z)`` is
        undefined there, and a law that assigns them no mass should not be
        forced to define it.
        """
        total = Fraction(0)
        for o, m in self.support():
            if m == 0:
                continue
            total += m * _F(fn(o))
        return total

    def prob(self, pred: Callable[[Obs], bool]) -> Fraction:
        return sum((m for o, m in self.support() if pred(o)), Fraction(0))

    def cond_expect(self, fn: Callable[[Obs], object],
                    given: Callable[[Obs], bool]) -> Fraction:
        """E_P[fn(O) | given(O)]. Raises on a zero-probability condition."""
        denom = self.prob(given)
        if denom == 0:
            raise ZeroDivisionError(
                "conditioning on a probability-zero event; the law does not "
                "define this nuisance"
            )
        num = sum((m * _F(fn(o)) for o, m in self.support() if given(o)),
                  Fraction(0))
        return num / denom

    def marginal_prob(self, coord_values: Mapping[str, Fraction]) -> Fraction:
        return self.prob(lambda o: all(o[k] == _F(v)
                                       for k, v in coord_values.items()))

    def values(self, coord: str) -> List[Fraction]:
        """Distinct values of one coordinate, in sorted order."""
        i = self.coords.index(coord)
        return sorted({a[i] for a in self.atoms})

    # --------------------------------------------------------------- paths

    def mix_point_mass(self, obs: Obs, t: Fraction) -> "FiniteLaw":
        """``P_t = (1-t)P + t·δ_obs``.

        The atom must already be in the support (possibly with zero mass), so
        that the path stays on a fixed finite support and Ψ remains computable
        by the same summation.
        """
        target = tuple(_F(obs[c]) for c in self.coords)
        if target not in self.atoms:
            raise ValueError(
                f"point mass at {obs} is off the declared support; add it as a "
                f"zero-mass atom if the path should be legal"
            )
        t = _F(t)
        masses = tuple(
            (1 - t) * m + (t if atom == target else Fraction(0))
            for atom, m in zip(self.atoms, self.masses)
        )
        return FiniteLaw(self.coords, self.atoms, masses, f"{self.name}+δ")

    def tilt(self, score: Callable[[Obs], object], t: Fraction) -> "FiniteLaw":
        """``dP_t/dP = 1 + t·s`` for a centred, bounded score ``s``.

        This is the path to use inside a *restricted* model: choose ``s`` in the
        model's tangent space and the whole path stays in the model, which a
        point-mass mixture generally does not.
        """
        t = _F(t)
        vals = {}
        for o, m in self.support():
            vals[tuple(_F(o[c]) for c in self.coords)] = _F(score(o)) if m > 0 else Fraction(0)
        mean = sum((m * vals[a] for a, m in zip(self.atoms, self.masses)),
                   Fraction(0))
        if mean != 0:
            raise ValueError(f"score must be centred under P; E[s] = {mean}")
        masses = []
        for atom, m in zip(self.atoms, self.masses):
            factor = 1 + t * vals[atom]
            if factor < 0:
                raise ValueError(
                    f"step {t} leaves the simplex: 1 + t·s = {factor} < 0 at {atom}"
                )
            masses.append(m * factor)
        return FiniteLaw(self.coords, self.atoms, tuple(masses), f"{self.name}·tilt")


def centred(law: "FiniteLaw", fn: Callable[[Obs], object]) -> Callable[[Obs], Fraction]:
    """``fn`` with its mean under ``law`` removed, so it is a legal score.

    A tangent direction must satisfy ``E_P[s] = 0``; :meth:`FiniteLaw.tilt`
    refuses one that does not, deliberately, because an uncentred "score"
    silently perturbs total mass and the resulting path is not a family of
    probability measures. This helper is the supported way to build one, so a
    case author states the *shape* of the direction and the centring is not
    something they can get wrong.
    """
    mean = law.expect(fn)
    return lambda o: _F(fn(o)) - mean


# ------------------------------------------------------------------ builders


def product_law(marginals: Mapping[str, Mapping[object, object]],
                name: str = "") -> FiniteLaw:
    """An independent product law — the simplest valid DGP for smoke cases."""
    coords = tuple(marginals)
    grids = [list(marginals[c].items()) for c in coords]
    atoms, masses = [], []
    for combo in itertools.product(*grids):
        atoms.append(tuple(_F(v) for v, _ in combo))
        p = Fraction(1)
        for _, q in combo:
            p *= _F(q)
        masses.append(p)
    return FiniteLaw(coords, tuple(atoms), tuple(masses), name)


def random_laws(
    coords: Sequence[str],
    values: Mapping[str, Sequence[object]],
    n_laws: int = 5,
    seed: int = 20260918,
    min_mass: Fraction = Fraction(1, 200),
    denominator: int = 720,
) -> List[FiniteLaw]:
    """Several valid laws on a fixed finite support, with rational masses.

    ``min_mass`` keeps every cell strictly positive so that conditional
    nuisances and inverse weights are defined everywhere — a benchmark should
    fail because a formula is wrong, not because a random law happened to make
    a propensity exactly zero. Positivity violations are constructed
    deliberately elsewhere, never sampled by accident.
    """
    rng = random.Random(seed)
    grid = [tuple(_F(v) for v in values[c]) for c in coords]
    atoms = tuple(itertools.product(*grid))
    k = len(atoms)
    if k * min_mass > 1:
        raise ValueError("min_mass too large for this support size")
    out: List[FiniteLaw] = []
    for j in range(n_laws):
        weights = [rng.randint(1, denominator) for _ in range(k)]
        total = sum(weights)
        # Reserve the floor first, distribute the rest proportionally, and put
        # the rounding remainder on the last cell so the masses sum to EXACTLY
        # one. Renormalising floats here would break the exactness guarantee
        # the whole module rests on.
        free = 1 - k * min_mass
        masses = [min_mass + free * Fraction(w, total) for w in weights]
        masses[-1] += 1 - sum(masses, Fraction(0))
        out.append(FiniteLaw(tuple(coords), atoms, tuple(masses),
                             name=f"law{j}"))
    return out


# ------------------------------------------------------------------- checks


def mean_zero_residual(law: FiniteLaw, phi: Callable[[Obs], object]) -> Fraction:
    """``E_P[φ]`` — exactly zero for any influence function."""
    return law.expect(phi)


def second_moment(law: FiniteLaw, phi: Callable[[Obs], object]) -> Fraction:
    """``E_P[φ²]`` — finite is required; on a finite law it always is, so this
    is reported as a magnitude rather than as a pass/fail."""
    return law.expect(lambda o: _F(phi(o)) ** 2)


DEFAULT_STEPS: Tuple[Fraction, ...] = (
    Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000),
    Fraction(1, 10_000), Fraction(1, 100_000),
)


def von_mises_point_mass(
    psi: Callable[[FiniteLaw], Fraction],
    law: FiniteLaw,
    phi: Callable[[Obs], object],
    steps: Sequence[Fraction] = DEFAULT_STEPS,
) -> Dict[str, object]:
    """Test ``d/dt Ψ((1-t)P + tδ_o)|_0 = φ(o)`` at every support point.

    Returns the worst error over support points at each step size, so the
    caller can see whether the error *falls* with the step (correct, truncation
    only) or *plateaus* (a genuinely different derivative).

    Because the arithmetic is exact, the difference quotient carries no
    round-off; the only error is the O(t) truncation of a first-order
    difference. A correct φ therefore drives the error to zero linearly, and a
    wrong one converges to the non-zero gap between the two derivatives.
    """
    base = _F(psi(law))
    per_step: List[Dict[str, object]] = []
    for t in steps:
        worst = Fraction(0)
        worst_at: Optional[Obs] = None
        for o, m in law.support():
            if m == 0:
                continue
            quotient = (_F(psi(law.mix_point_mass(o, t))) - base) / t
            err = abs(quotient - _F(phi(o)))
            if err > worst:
                worst, worst_at = err, o
        per_step.append({"step": str(t), "max_abs_error": float(worst),
                         "at": {k: str(v) for k, v in (worst_at or {}).items()}})
    errs = [d["max_abs_error"] for d in per_step]
    # "Converging" = the error shrinks by roughly the step-size ratio. A
    # constant offset (a different derivative) fails this while still looking
    # "small" if one only ever looked at the last step.
    converging = all(errs[i + 1] <= errs[i] * 0.5 + 1e-18
                     for i in range(len(errs) - 1))
    return {"path": "point_mass", "per_step": per_step,
            "converging": bool(converging),
            "final_error": errs[-1] if errs else None}


def von_mises_affine(
    psi: Callable[[FiniteLaw], Fraction],
    law: FiniteLaw,
    phi: Callable[[Obs], object],
    scores: Sequence[Callable[[Obs], object]],
    steps: Sequence[Fraction] = DEFAULT_STEPS[:4],
) -> Dict[str, object]:
    """Test ``d/dt Ψ(P_t)|_0 = E_P[φ·s]`` along ``dP_t/dP = 1 + t·s``.

    Pass scores drawn from the model's tangent space. In a restricted model
    this is the only one of the two paths that stays inside the model, so it is
    the check that carries meaning there.
    """
    base = _F(psi(law))
    out: List[Dict[str, object]] = []
    for idx, s in enumerate(scores):
        target = law.expect(lambda o, s=s: _F(phi(o)) * _F(s(o)))
        per_step = []
        for t in steps:
            quotient = (_F(psi(law.tilt(s, t))) - base) / t
            per_step.append({"step": str(t),
                             "abs_error": float(abs(quotient - target))})
        errs = [d["abs_error"] for d in per_step]
        out.append({
            "score_index": idx,
            "target_E_phi_s": float(target),
            "per_step": per_step,
            "converging": all(errs[i + 1] <= errs[i] * 0.5 + 1e-18
                              for i in range(len(errs) - 1)),
        })
    return {"path": "affine", "scores": out,
            "converging": all(bool(d["converging"]) for d in out)}
