"""Layer 4R: the restricted-tangent comparison.

Why this exists
---------------
On a model with structural restrictions (a DAG / declared conditional
independences) the efficient influence function is the projection of any
influence function onto the model's tangent space, ``EIF_M = Π_T IF``. AutoEIF
returns exactly that projection, as a sum of conditional-expectation blocks,
while a paper prints the efficient influence function in its own closed form --
or, for an unrestricted-looking statement, the nonparametric one. Requiring
SYNTACTIC equality between the two (layers 1-3) is the wrong question: the comparison
asks instead for the projection onto the model tangent space, tangent membership and the derivative identity,
with declared/conditional tangent assumptions kept apart from proved full-model
efficiency. This module is that comparison. It runs only for a case that
DECLARES its restricted model (``CaseDefinition.restricted_model``); every other
case is scored without it.

What is compared
----------------
The declared model is the one the case's typed specification states (no new
per-item mathematics): ``ProblemSpec.model.tangent`` compiled by
:mod:`autoeif.model_compiler` (``T = ⊕_v B(v | pa_v)`` for a DAG). The reference
is the case's own finite-law transcription of the published formula
(``NumericPlan.phi_ref``); the candidate is AutoEIF's printed formula read by the
case's own atom hook (``NumericPlan.atom_values``, the generic typed-atom
interpreter). Two tiers, both exact:

**Tier 1 -- the declared laws** (rational arithmetic). On every law of the case's
numeric plan, after checking that it satisfies every declared independence
(``FactorizedTangent.law_violations``; a law off the model is refused, never
tested): (i) ``Π_T(reference)`` by the compiled projection
(``FactorizedTangent.project``); (ii) candidate ``=`` ``Π_T(reference)`` at every
support point; (iii) the candidate's membership ``‖φ − Π_T φ‖² = 0``; (iv) the
derivative identity ``d/dt Ψ(P(1 + t·b))|₀ = E[φ·b]`` along EVERY direction of a
complete basis of ``T`` (``FactorizedTangent.tangent_basis``), with the derivative
computed EXACTLY (``Ψ`` of the case evaluated on the tilted law with masses in the
rational-function field ``ℚ(t)``, differentiated at ``t = 0``), plus ``E[φ] = 0``;
and the compiled projection's geometry on the complete basis
(``FactorizedTangent.verify_orthogonality``: idempotence, self-adjointness,
residual ⟂ range, block orthogonality, ``range(Π)`` equal to the span of the
model's one-factor tilt scores). This is evidence at finitely many laws: on its
own it is level-D evidence and never promotes anything.

**Tier 2 -- every law of the declared model on the declared support**
(rational-function arithmetic). A GENERIC law of the declared model on the
product grid of the coordinate values the case's laws use: every conditional
``p(v = x | pa_v = u)`` is a free parameter (one per value but the last, which is
one minus the others), so the masses are polynomials in those parameters and
every declared independence holds by construction (re-checked exactly). Ψ, the
reference, its projection and the candidate are evaluated on that law in the
field ``ℚ(θ)`` (SymPy ``FracElement``: canonical, so ``a − b == 0`` is an exact
identity test). These are exact computer-algebra computations, not kernel proofs.
The tier establishes, as identities of rational functions:
(ii) candidate ``=`` ``Π_T(reference)`` at every grid point; (iii) membership;
``E[φ] = 0``; (iv) ``∂Ψ/∂θ_k = E[φ · ∂_k log p_θ]`` for EVERY parameter -- the
scores ``∂_k log p_θ`` span the declared tangent space at every law of the
model on the grid. An identity of rational functions holds at every parameter
value where every original expression is defined, conditional on strictly
positive conditional probabilities and nonzero evaluation denominators. Full
support alone need not make an arbitrary rational estimand defined. This is a
symbolic, universally quantified statement on a
declared support -- the same kind of statement as the declared-support case split
of layer 3d, which the runner records at level B -- and only it can promote.

The outcome class
-----------------
Both tiers ESTABLISHED gives ``PASS_RESTRICTED_TANGENT_EQUIVALENT`` at equivalence
level ``B``, with ``tangent_scope: DECLARED``. It never yields
``PASS_REFERENCE_MATCH`` or level A. An ordinary symbolic match does not bypass
the restricted checks; a failed or incomplete check cannot retain that pass.

What it establishes, and what it does not
-----------------------------------------
It establishes: on every law of the DECLARED model with full support on the
declared grid, AutoEIF's candidate equals the projection of the published formula
onto the DECLARED tangent space, lies in that tangent space, and satisfies the
derivative identity along a spanning set of it; on the declared laws, the same
with the compiled projection's geometry checked on a complete basis. It does NOT
establish full-model (nonparametric or continuous-law) efficiency, the
correctness of the declared model, score attainability or block orthogonality as
theorems (the compiled DAG tangent stays ``TANGENT_UNVERIFIED``), anything about
laws off the declared grid or on its boundary (zero cells), or a certificate: no
Lean statement is involved. The CAS derivation of the candidate is not re-checked
here beyond these identities.
"""
from __future__ import annotations

import itertools
import json
import time
from collections import namedtuple
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import sympy as sp

from . import compare as cmp_mod

__all__ = [
    "RESTRICTED_MODEL_SOURCES",
    "ESTABLISHED",
    "FAILED",
    "NOT_ESTABLISHED",
    "NOT_ATTEMPTED",
    "ExactFieldLaw",
    "generic_model_law",
    "restricted_comparison",
    "score_restricted",
]

#: Where a case may declare its restricted model from. ``typed_spec``: the model
#: of the case's own typed specification (``CaseDefinition.spec_path``).
RESTRICTED_MODEL_SOURCES = ("typed_spec",)

ESTABLISHED = "ESTABLISHED"
#: A check ran and DISAGREED (an equality, membership or derivative identity is
#: false). Never promotes; recorded with the failing law/point/direction.
FAILED = "FAILED"
#: The comparison could not be completed (a law refused, a value undefined, an
#: atom unread, a budget, an unsupported model). Never promotes.
NOT_ESTABLISHED = "NOT_ESTABLISHED"
NOT_ATTEMPTED = "NOT_ATTEMPTED"

#: Tier 1 runs on supports of at most this many positive-mass points (the
#: complete-basis checks cost ``n² · dim T`` exact operations), as in
#: ``autoeif.numeric.MAX_COMPLETE_BASIS_SUPPORT``.
MAX_FINITE_SUPPORT = 32
#: Tier 2 bounds: the generic law's grid size and parameter count.
MAX_GENERIC_SUPPORT = 64
MAX_GENERIC_PARAMETERS = 24

_SCOPE = "DECLARED"

#: ``autoeif.projection`` reads a law through ``coords`` / ``support`` /
#: ``probs`` only; this carries the generic law's rational-function masses.
_ProjectionLaw = namedtuple("_ProjectionLaw", "coords support probs label")


class _NotEvaluated(Exception):
    """A value the comparison needs is undefined or unread; never a pass."""


def _is_field_element(value: Any) -> bool:
    from sympy.polys.fields import FracElement

    return isinstance(value, FracElement)


def _exact(value: Any) -> Any:
    """``value`` as an exact field element: a ``Fraction`` or a ``FracElement``."""
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if _is_field_element(value):
        return value
    if isinstance(value, sp.Rational):
        return Fraction(int(value.p), int(value.q))
    raise TypeError(f"{value!r} is not an exact field element")


def _text(value: Any) -> str:
    return str(value)[:300]


def _eq(a: Any, b: Any) -> bool:
    """Exact equality of two field elements, by ``a − b == 0``.

    Never ``a == b`` across types: SymPy's ``FracElement.__eq__`` against a
    non-``FracElement`` compares the NUMERATOR with it and requires the
    denominator to be one, so ``FracElement(-2/45) == Fraction(-2, 45)`` is
    False. A difference is a canonical field element, and its comparison with
    zero is exact.
    """
    return (a - b) == 0


# ---------------------------------------------------------------------------
# A finite law with masses in an exact field
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExactFieldLaw:
    """A finite law whose masses lie in an exact field: ``ℚ`` or a field of
    rational functions ``ℚ(θ)`` (SymPy ``FracElement``).

    The read API of :class:`~benchmarks.literature_eif.harness.dgp.FiniteLaw`
    (``coords``, ``atoms``, ``masses``, ``name``, ``obs``, ``support``,
    ``positive_support``, ``expect``, ``prob``, ``cond_expect``,
    ``marginal_prob``, ``values``), so a case's own ``psi`` / ``phi_ref`` and the
    typed-atom interpreter evaluate on it unchanged. Coordinate values stay
    rational; only masses are field elements. Every mass is NONZERO by
    construction (a generic law has full support on its grid), and is not
    compared with zero by order: ``>`` is undefined on ``ℚ(θ)``, so a reading
    that needs an order on a law-dependent value raises and is declined.
    """

    coords: Tuple[str, ...]
    atoms: Tuple[Tuple[Fraction, ...], ...]
    masses: Tuple[Any, ...]
    name: str = ""

    def __post_init__(self) -> None:
        if len(self.atoms) != len(self.masses):
            raise ValueError("atoms and masses must have equal length")
        if any(m == 0 for m in self.masses):
            raise ValueError("an exact-field law carries no zero-mass atom")
        total = sum(self.masses, Fraction(0))
        if total != 1:
            raise ValueError(f"masses must sum to exactly 1, got {total}")

    def obs(self, i: int) -> Dict[str, Fraction]:
        return dict(zip(self.coords, self.atoms[i]))

    def support(self):
        for atom, mass in zip(self.atoms, self.masses):
            yield dict(zip(self.coords, atom)), mass

    def positive_support(self):
        # Every mass is nonzero and, on the open parameter domain, positive.
        yield from self.support()

    def exact_positive_support(self) -> List[Tuple[Dict[str, Fraction], Any]]:
        """The hook :class:`~benchmarks.literature_eif.harness.typed_atoms.TypedAtomInterpreter`
        reads instead of filtering ``m > 0`` (undefined on ``ℚ(θ)``)."""
        return [(dict(zip(self.coords, atom)), mass)
                for atom, mass in zip(self.atoms, self.masses)]

    def expect(self, fn: Callable[[Dict[str, Fraction]], Any]) -> Any:
        total: Any = Fraction(0)
        for o, m in self.support():
            total += m * _exact(fn(o))
        return total

    def prob(self, pred: Callable[[Dict[str, Fraction]], bool]) -> Any:
        return sum((m for o, m in self.support() if pred(o)), Fraction(0))

    def cond_expect(self, fn, given) -> Any:
        denom = self.prob(given)
        if denom == 0:
            raise ZeroDivisionError(
                "conditioning on a probability-zero event; the law does not define "
                "this nuisance")
        num = sum((m * _exact(fn(o)) for o, m in self.support() if given(o)), Fraction(0))
        return num / denom

    def marginal_prob(self, coord_values: Mapping[str, Any]) -> Any:
        return self.prob(lambda o: all(o[k] == Fraction(v) for k, v in coord_values.items()))

    def values(self, coord: str) -> List[Fraction]:
        i = self.coords.index(coord)
        return sorted({a[i] for a in self.atoms})


def _tilted_law(law, direction: Sequence[Fraction], t) -> ExactFieldLaw:
    """``dP_t/dP = 1 + t·b`` with ``t`` the generator of ``ℚ(t)``: Ψ of it is a
    rational function of ``t`` whose derivative at 0 is the exact pathwise
    derivative along ``b``."""
    masses = tuple(m * (1 + t * b) for m, b in zip(law.masses, direction))
    return ExactFieldLaw(tuple(law.coords), tuple(law.atoms), masses, f"{law.name}·tilt")


# ---------------------------------------------------------------------------
# The declared model
# ---------------------------------------------------------------------------
def declared_tangent(case_def, repo_root):
    """``(spec, tangent)`` of the case's declared restricted model.

    Only the typed-specification source exists: the model is the one the case's
    own spec states, compiled by :mod:`autoeif.model_compiler` exactly as the
    pipeline compiles it. Nothing here is item-specific.
    """
    from autoeif.spec import ProblemSpec

    source = getattr(case_def, "restricted_model", "")
    if source not in RESTRICTED_MODEL_SOURCES:
        raise _NotEvaluated(f"unknown restricted-model source {source!r}; supported: "
                            f"{list(RESTRICTED_MODEL_SOURCES)}")
    path = repo_root / case_def.spec_path
    spec = ProblemSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    spec.validate()
    return spec, spec.model.tangent


def _independence_text(tangent) -> List[str]:
    text = getattr(tangent, "_independence_text", None)
    return [text(rec) if text else str(rec) for rec in getattr(tangent, "independences", ())]


def _positive_discrete(law):
    """The harness law's positive-mass support as an ``autoeif`` ``DiscreteLaw``
    (same coordinate order), for the compiled projection."""
    from autoeif.numeric import DiscreteLaw

    support, probs = [], []
    for atom, mass in zip(law.atoms, law.masses):
        if mass > 0:
            support.append(tuple(atom))
            probs.append(mass)
    return DiscreteLaw(tuple(law.coords), tuple(support), tuple(probs), law.name)


# ---------------------------------------------------------------------------
# Reading the candidate and the reference
# ---------------------------------------------------------------------------
def _hook_values(plan, law, obs, atoms) -> Mapping[str, Any]:
    from .runner import _atom_values

    return _atom_values(plan, law, obs, atoms)


def _combine(expr: sp.Basic, values: Mapping[sp.Basic, Any]) -> Any:
    """The exact value of ``expr`` from its atoms' values: ``Add`` / ``Mul`` /
    integer ``Pow`` of atoms and rationals, in whatever exact field the values
    live in. Any other top-level shape is declined (never approximated)."""
    hit = values.get(expr)
    if hit is not None:
        return hit
    if isinstance(expr, sp.Rational):
        return Fraction(int(expr.p), int(expr.q))
    if isinstance(expr, sp.Add):
        return sum((_combine(a, values) for a in expr.args), Fraction(0))
    if isinstance(expr, sp.Mul):
        out: Any = Fraction(1)
        for a in expr.args:
            out = out * _combine(a, values)
        return out
    if isinstance(expr, sp.Pow) and isinstance(expr.exp, sp.Integer):
        base = _combine(expr.base, values)
        k = int(expr.exp)
        if k < 0 and base == 0:
            raise _NotEvaluated(f"{expr}: zero base with a negative power")
        return base ** k
    raise _NotEvaluated(f"{str(expr)[:200]}: no exact reading of this shape")


def _candidate_values(plan, law, auto_expr: sp.Expr, atoms) -> List[Any]:
    """AutoEIF's candidate at every atom of ``law``, through the case's own atom
    hook (the same reading layer 4 uses), combined exactly."""
    out = []
    for o, _mass in law.positive_support():
        returned = _hook_values(plan, law, o, atoms)
        values: Dict[sp.Basic, Any] = {}
        for atom in atoms:
            key = str(atom)
            if key not in returned:
                reason = (getattr(returned, "refusals", None) or {}).get(key, "")
                raise _NotEvaluated(f"atom {key[:200]} is not read under law "
                                    f"{law.name!r}" + (f": {reason[:300]}" if reason else ""))
            values[atom] = _exact(returned[key])
        out.append(_exact(_combine(auto_expr, values)))
    return out


def _reference_values(plan, law) -> List[Any]:
    return [_exact(plan.phi_ref(law, o)) for o, _m in law.positive_support()]


def _inner(probs, f, g) -> Any:
    return sum((p * a * b for p, a, b in zip(probs, f, g)), Fraction(0))


def _derivative(value: Any, generator) -> Any:
    """``∂ value / ∂ generator`` in ``ℚ(θ)``; a rational constant has derivative 0."""
    value = _exact(value)
    return value.diff(generator) if _is_field_element(value) else Fraction(0)


def _over(deadline: Optional[float]) -> bool:
    return deadline is not None and time.monotonic() > deadline


# ---------------------------------------------------------------------------
# Tier 1: the declared laws
# ---------------------------------------------------------------------------
def _finite_tier(plan, spec, tangent, auto_expr, atoms, deadline) -> Dict[str, Any]:
    from sympy import QQ, field

    from autoeif.ir import Nuisance, Obs
    from autoeif.model_compiler import LawOutsideModelError
    from autoeif.numeric import _complete_tangent_basis
    from autoeif.projection import inner
    from autoeif.tangent_verify import verify_tangent

    per_law: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {"status": NOT_ATTEMPTED, "per_law": per_law, "failures": [],
                           "basis": ("FactorizedTangent.tangent_basis: the projection of every "
                                     "support indicator onto each block, kept when "
                                     "independent (exact Gram-Schmidt); complete"),
                           "derivative": ("exact: Psi of the case on the tilted law "
                                          "P(1 + t b) in Q(t), differentiated at t = 0")}
    failures: List[str] = out["failures"]
    incomplete: List[str] = []
    _field, t = field("t", QQ)
    for law in plan.laws:
        entry: Dict[str, Any] = {"law": law.name}
        per_law.append(entry)
        if _over(deadline):
            incomplete.append(f"[{law.name}] the run's soft symbolic deadline passed")
            entry["checked"] = False
            continue
        dl = _positive_discrete(law)
        violations = tangent.law_violations(dl)
        if violations:
            entry.update(checked=False, in_model=False, reason=violations[0][:500])
            incomplete.append(f"[{law.name}] law outside the declared model: "
                              f"{violations[0][:300]}")
            continue
        entry["in_model"] = True
        if len(dl.support) > MAX_FINITE_SUPPORT:
            entry.update(checked=False, reason=(
                f"support of {len(dl.support)} points exceeds {MAX_FINITE_SUPPORT}; not "
                f"checked rather than sampled"))
            incomplete.append(f"[{law.name}] support too large for the complete basis")
            continue
        try:
            ref = _reference_values(plan, law)
            cand = _candidate_values(plan, law, auto_expr, atoms)
            proj_ref = tangent.project(dl, ref)
            proj_cand = tangent.project(dl, cand)
            basis, basis_text = _complete_tangent_basis(tangent, dl)
            if basis is None:
                raise _NotEvaluated(basis_text)
            psi = plan.psi
            psi_base = _exact(psi(law))
            # Adapt the ACTUAL interpreted candidate values to the existing IR
            # evaluator, without deriving or reconstructing a reference answer.
            table = dict(zip(dl.support, cand))
            membership = verify_tangent(
                spec, Nuisance("a13_observed_candidate", tuple(Obs(c) for c in dl.coords)),
                laws=(dl,), params={spec.estimand.parameter_name: psi_base},
                nuisances={"a13_observed_candidate": lambda *pt, law: table[pt]})
        except (_NotEvaluated, LawOutsideModelError, ZeroDivisionError, TypeError,
                ValueError, KeyError, AttributeError) as exc:
            entry.update(checked=False, reason=f"{type(exc).__name__}: {_text(exc)}")
            incomplete.append(f"[{law.name}] {type(exc).__name__}: {_text(exc)}")
            continue
        entry["checked"] = True
        entry["support_size"] = len(dl.support)
        diffs = [abs(a - b) for a, b in zip(cand, proj_ref)]
        worst = max(diffs) if diffs else Fraction(0)
        entry["candidate_equals_projected_reference"] = worst == 0
        entry["max_abs_difference"] = _text(worst)
        if worst != 0:
            at = dl.support[diffs.index(worst)]
            failures.append(f"[{law.name}] candidate != Pi_T(reference) at "
                            f"{dict(zip(dl.coords, map(str, at)))}: |difference| = {worst}")
        entry["reference_in_tangent"] = all(_eq(a, b) for a, b in zip(ref, proj_ref))
        entry["reference_mean_zero"] = inner(dl, ref, [Fraction(1)] * len(ref)) == 0
        if not entry["reference_mean_zero"]:
            failures.append(f"[{law.name}] the reference is not mean-zero")
        residual = [a - b for a, b in zip(cand, proj_cand)]
        res_norm = inner(dl, residual, residual)
        entry["membership_verifier"] = membership.to_dict()
        entry["candidate_in_tangent"] = membership.membership == "IN_TANGENT"
        if membership.membership not in ("IN_TANGENT", "NOT_IN_TANGENT"):
            incomplete.append(f"[{law.name}] membership not evaluated: "
                              f"{membership.membership}")
        elif entry["candidate_in_tangent"] != (res_norm == 0):
            failures.append(f"[{law.name}] membership verifier and direct residual disagree")
        if membership.projection_laws != "OK":
            incomplete.append(f"[{law.name}] membership projection checks: "
                              f"{membership.projection_laws}")
        entry["membership_residual_norm_sq"] = _text(res_norm)
        if res_norm != 0:
            failures.append(f"[{law.name}] candidate is not in the declared tangent space "
                            f"(||phi - Pi_T phi||^2 = {res_norm})")
        mean = inner(dl, cand, [Fraction(1)] * len(cand))
        entry["mean_zero"] = mean == 0
        if mean != 0:
            failures.append(f"[{law.name}] E[phi] = {mean} != 0")
        bad: List[str] = []
        bad_ref: List[str] = []
        try:
            for label, b in basis:
                if _over(deadline):
                    raise _NotEvaluated("deadline passed during the complete-basis check")
                target = inner(dl, cand, b)
                value = _exact(psi(_tilted_law(_exact_law(law, dl), b, t)))
                base = value.subs(t, 0) if _is_field_element(value) else value
                if not _eq(_exact(base), psi_base):
                    raise _NotEvaluated("tilted functional at zero differs from Psi(P)")
                derivative = _derivative(value, t)
                if _is_field_element(derivative):
                    derivative = _exact(derivative.subs(t, 0))
                if not _eq(derivative, target):
                    bad.append(label)
                if not _eq(derivative, inner(dl, ref, b)):
                    bad_ref.append(label)
        except (_NotEvaluated, ZeroDivisionError, TypeError, ValueError,
                AttributeError, KeyError) as exc:
            entry.update(derivative_identity=None, reference_derivative_identity=None,
                         derivative_error=f"{type(exc).__name__}: {_text(exc)}")
            incomplete.append(f"[{law.name}] derivative identity not evaluated: "
                              f"{type(exc).__name__}: {_text(exc)}")
        else:
            entry["basis_dimension"] = len(basis)
            entry["derivative_identity"] = not bad
            entry["reference_derivative_identity"] = not bad_ref
            if bad_ref:
                failures.append(f"[{law.name}] the reference derivative identity fails along "
                                f"{len(bad_ref)} complete-basis directions")
            if bad:
                failures.append(f"[{law.name}] the derivative identity fails along "
                                f"{len(bad)} of {len(basis)} complete-basis directions "
                                f"(first {bad[0]!r})")
        try:
            if _over(deadline):
                raise _NotEvaluated("deadline passed before the geometry check")
            geometry = tangent.verify_orthogonality(dl)
        except Exception as exc:  # noqa: BLE001 -- recorded, never a pass
            entry["projection_geometry_ok"] = None
            incomplete.append(f"[{law.name}] projection geometry not checked: "
                              f"{type(exc).__name__}: {_text(exc)}")
            continue
        entry["projection_geometry_ok"] = bool(geometry.ok)
        if not geometry.ok:
            failures.append(f"[{law.name}] projection geometry: "
                            + ("; ".join(geometry.failures[:2]) or geometry.reason))
    if failures:
        out["status"] = FAILED
    elif incomplete or not any(e.get("checked") for e in per_law):
        out["status"] = NOT_ESTABLISHED
        out["reason"] = "; ".join(incomplete[:3]) or "no declared law was checked"
    else:
        out["status"] = ESTABLISHED
    return out


def _exact_law(law, dl) -> ExactFieldLaw:
    """The harness law's positive support as an :class:`ExactFieldLaw` (rational
    masses), aligned point for point with ``dl``."""
    return ExactFieldLaw(tuple(dl.coords), tuple(tuple(a) for a in dl.support),
                         tuple(dl.probs), law.name)


# ---------------------------------------------------------------------------
# Tier 2: the generic law of the declared model on the declared grid
# ---------------------------------------------------------------------------
def _grid(laws) -> Tuple[Tuple[str, ...], Dict[str, List[Fraction]]]:
    coords = tuple(laws[0].coords)
    if any(tuple(law.coords) != coords for law in laws):
        raise _NotEvaluated("the declared laws do not share one coordinate order")
    values = {c: sorted({v for law in laws for v in law.values(c)}) for c in coords}
    return coords, values


def generic_model_law(tangent, coords: Sequence[str], values: Mapping[str, Sequence[Fraction]]):
    """A generic law of the declared factorised model with full support on the grid.

    ``p(o) = ∏_v p(o_v | o_{pa_v})`` with every conditional a free parameter: for
    each factor, parent cell ``u`` and value ``x_j`` but the last, a generator
    ``θ`` of ``ℚ(θ)``; the last value takes ``1 − Σ θ``. Only unrestricted factors
    are supported (a known or parametric factor is declined). Returns
    ``(law, parameters)`` with ``parameters = [(generator, "p(v = x | pa = u)")]``.
    """
    from sympy import QQ, field

    factors = getattr(tangent, "factors", ())
    if not factors:
        raise _NotEvaluated("the declared tangent has no factorisation to parametrise")
    for f in factors:
        if f.status != "unrestricted":
            raise _NotEvaluated(f"factor {f.describe()} is {f.status}; the generic law "
                                f"parametrises unrestricted factors only")
    if sorted(f.of for f in factors) != sorted(coords):
        raise _NotEvaluated("the declared factors do not cover the laws' coordinates")
    cells: List[Tuple[Any, Tuple[Fraction, ...], List[Fraction]]] = []
    names: List[str] = []
    labels: List[str] = []
    for f in factors:
        for u in itertools.product(*(values[c] for c in f.given)):
            xs = list(values[f.of])
            for x in xs[:-1]:
                names.append(f"theta{len(names)}")
                cond = ", ".join(f"{c}={w}" for c, w in zip(f.given, u))
                labels.append(f"p({f.of}={x}" + (f" | {cond})" if cond else ")"))
            cells.append((f, tuple(u), xs))
    if len(names) > MAX_GENERIC_PARAMETERS:
        raise _NotEvaluated(f"{len(names)} parameters exceed {MAX_GENERIC_PARAMETERS}")
    if not names:
        raise _NotEvaluated("the declared model has no free parameter on this grid")
    _field, *gens = field(",".join(names), QQ)
    table: Dict[Tuple[str, Tuple[Fraction, ...], Fraction], Any] = {}
    k = 0
    for f, u, xs in cells:
        rest: Any = Fraction(1)
        for x in xs[:-1]:
            table[(f.of, u, x)] = gens[k]
            rest = rest - gens[k]
            k += 1
        table[(f.of, u, xs[-1])] = rest
    atoms = tuple(itertools.product(*(values[c] for c in coords)))
    if len(atoms) > MAX_GENERIC_SUPPORT:
        raise _NotEvaluated(f"grid of {len(atoms)} points exceeds {MAX_GENERIC_SUPPORT}")
    masses = []
    for atom in atoms:
        at = dict(zip(coords, atom))
        mass: Any = Fraction(1)
        for f in factors:
            mass = mass * table[(f.of, tuple(at[c] for c in f.given), at[f.of])]
        masses.append(mass)
    law = ExactFieldLaw(tuple(coords), atoms, tuple(masses), "generic-model-law")
    return law, list(zip(gens, labels))


def _independences_hold(tangent, plaw) -> List[str]:
    """Exact re-check, on the generic law, of every declared independence
    ``v ⟂ omitted | pa``: ``P(v = x | predecessors) = P(v = x | pa)`` as rational
    functions at every grid point (they hold by construction; this checks it)."""
    from autoeif.projection import conditional_expectation

    bad: List[str] = []
    order = tuple(tangent.order)
    for v, omitted, pa in tangent.independences:
        prev = order[: order.index(v)]
        vi = plaw.coords.index(v)
        for x in sorted({pt[vi] for pt in plaw.support}):
            ind = [Fraction(int(pt[vi] == x)) for pt in plaw.support]
            full = conditional_expectation(plaw, ind, prev)
            part = conditional_expectation(plaw, ind, pa)
            if not all(_eq(a, b) for a, b in zip(full, part)):
                bad.append(f"{v} ⟂ {', '.join(omitted)} | {', '.join(pa) or '∅'}")
                break
    return bad


def _generic_tier(plan, tangent, auto_expr, atoms, deadline) -> Dict[str, Any]:
    out: Dict[str, Any] = {"status": NOT_ATTEMPTED, "failures": []}
    if plan.rational_model_evaluation is not True:
        out["reason"] = "no reviewed rational-in-masses evaluation contract; finite-law evidence only"
        return out
    failures: List[str] = out["failures"]
    try:
        coords, values = _grid(plan.laws)
        law, params = generic_model_law(tangent, coords, values)
    except _NotEvaluated as exc:
        out.update(status=NOT_ATTEMPTED, reason=str(exc))
        return out
    out["support"] = {c: [str(v) for v in vs] for c, vs in values.items()}
    out["grid_points"] = len(law.atoms)
    out["parameters"] = [label for _g, label in params]
    out["law"] = ("every conditional p(v = x | pa_v = u) of the declared factorisation a "
                  "free parameter (the last value of each takes one minus the others); "
                  "full support on the grid; masses in Q(theta)")
    plaw = _ProjectionLaw(law.coords, law.atoms, law.masses, law.name)
    bad = _independences_hold(tangent, plaw)
    if bad:
        out.update(status=FAILED, reason="generic law violates " + "; ".join(bad))
        failures.append(out["reason"])
        return out
    try:
        if _over(deadline):
            raise _NotEvaluated("the run's soft symbolic deadline passed")
        psi = _exact(plan.psi(law))
        ref = _reference_values(plan, law)
        proj_ref = tangent.blockwise_sum(plaw, ref)
        if _over(deadline):
            raise _NotEvaluated("the run's soft symbolic deadline passed")
        cand = _candidate_values(plan, law, auto_expr, atoms)
        proj_cand = tangent.blockwise_sum(plaw, cand)
    except (_NotEvaluated, ZeroDivisionError, TypeError, ValueError, KeyError,
            AttributeError) as exc:
        out.update(status=NOT_ESTABLISHED, reason=f"{type(exc).__name__}: {_text(exc)}")
        return out
    unequal = [i for i, (a, b) in enumerate(zip(cand, proj_ref)) if not _eq(a, b)]
    out["candidate_equals_projected_reference"] = not unequal
    if unequal:
        at = dict(zip(law.coords, map(str, law.atoms[unequal[0]])))
        failures.append(f"candidate != Pi_T(reference) as rational functions at {len(unequal)} "
                        f"of {len(law.atoms)} grid points (first {at})")
    out["reference_in_tangent"] = all(_eq(a, b) for a, b in zip(ref, proj_ref))
    out["reference_mean_zero"] = _inner(law.masses, ref, [Fraction(1)] * len(ref)) == 0
    if not out["reference_mean_zero"]:
        failures.append("the reference is not mean-zero as a rational function")
    out["candidate_in_tangent"] = all(_eq(a, b) for a, b in zip(cand, proj_cand))
    if not out["candidate_in_tangent"]:
        failures.append("candidate is not in the declared tangent space (phi != Pi_T phi "
                        "as rational functions)")
    mean = _inner(law.masses, cand, [Fraction(1)] * len(cand))
    out["mean_zero"] = mean == 0
    if mean != 0:
        failures.append("E[phi] != 0 as a rational function")
    bad_params: List[str] = []
    bad_ref_params: List[str] = []
    try:
        for gen, label in params:
            if _over(deadline):
                raise _NotEvaluated("the run's soft symbolic deadline passed during the "
                                    "derivative identity")
            lhs = _derivative(psi, gen)
            rhs = sum((c * _derivative(m, gen) for c, m in zip(cand, law.masses)), Fraction(0))
            if not _eq(lhs, rhs):
                bad_params.append(label)
            reference_rhs = sum((r * _derivative(m, gen) for r, m in zip(ref, law.masses)),
                                Fraction(0))
            if not _eq(lhs, reference_rhs):
                bad_ref_params.append(label)
    except (_NotEvaluated, ZeroDivisionError, TypeError, ValueError,
            AttributeError, KeyError) as exc:
        out.update(status=NOT_ESTABLISHED, derivative_identity=None,
                   reference_derivative_identity=None,
                   reason=f"derivative identity not evaluated: {type(exc).__name__}: {_text(exc)}")
        return out
    out["derivative_identity"] = not bad_params
    out["reference_derivative_identity"] = not bad_ref_params
    out["derivative_directions"] = len(params)
    if bad_ref_params:
        failures.append("the reference derivative identity fails for "
                        f"{len(bad_ref_params)} free conditional probabilities")
    if bad_params:
        failures.append(f"dPsi/dtheta != E[phi * dlog p/dtheta] for {len(bad_params)} of "
                        f"{len(params)} parameters (first {bad_params[0]})")
    out["status"] = FAILED if failures else ESTABLISHED
    return out


# ---------------------------------------------------------------------------
# The record and its scoring
# ---------------------------------------------------------------------------
ESTABLISHES = (
    "on every law of the DECLARED model with full support on the declared grid "
    "(rational-function identities in the model's free conditional probabilities, hence "
    "equalities at every such law where both sides are defined): "
    "the candidate equals the projection of the published formula onto the DECLARED "
    "tangent space, lies in that tangent space, has mean zero, and satisfies the "
    "derivative identity along a spanning set of it; on each declared law, the same "
    "exactly, with the derivative identity along a complete basis and the compiled "
    "projection's geometry checked")
DOES_NOT_ESTABLISH = (
    "full-model (nonparametric or continuous-law) efficiency; the correctness of the "
    "declared model; block orthogonality or score attainability as theorems (the "
    "compiled tangent keeps its own status); anything at laws off the declared grid or "
    "on its boundary; a certificate (no Lean statement is involved)")


def restricted_comparison(case_def, plan, auto_expr: Optional[sp.Expr], repo_root, *,
                          deadline: Optional[float] = None) -> Dict[str, Any]:
    """Layer 4R for one case that declares its restricted model. Pure evidence:
    the scorer (:func:`score_restricted`) decides what it is worth."""
    from autoeif.tangent_verify import declared_dag_scope

    t0 = time.perf_counter()
    record: Dict[str, Any] = {
        "status": NOT_ATTEMPTED,
        "tangent_scope": _SCOPE,
        "full_model_claim": False,
        "certificate": False,
        "trusted_symbolic_steps": ["exact evaluation of the retained printed candidate",
                                   "rational-function differentiation and equality"],
        "conditions": ["strictly positive conditional probabilities on the declared grid",
                       "each conditional probability row sums to one",
                       "all original estimand, reference and candidate evaluation denominators nonzero",
                       "reviewed rational-in-masses psi, phi_ref and atom hook; no law-dependent branching"],
        "source": getattr(case_def, "restricted_model", ""),
        "symbolic_layers": ("layers 1-3 compare against a machine-readable reference only; "
                            "a projected symbolic reference is not formed"),
    }

    def done(status: str, reason: str = "") -> Dict[str, Any]:
        record["status"] = status
        if reason:
            record["reason"] = reason
        record["seconds"] = round(time.perf_counter() - t0, 3)
        return record

    if auto_expr is None:
        return done(NOT_ATTEMPTED, "no candidate formula")
    from .case import NumericPlan

    if not isinstance(plan, NumericPlan) or not plan.laws:
        return done(NOT_ATTEMPTED, "the case has no finite-law numeric plan")
    if plan.atom_values is None:
        return done(NOT_ATTEMPTED, "the case declares no atom reading for its candidate")
    try:
        spec, tangent = declared_tangent(case_def, repo_root)
    except Exception as exc:  # noqa: BLE001 -- recorded, never a pass
        return done(NOT_ESTABLISHED, f"declared model not compiled: "
                                     f"{type(exc).__name__}: {_text(exc)}")
    record["tangent"] = tangent.describe()
    record["tangent_status"] = getattr(tangent, "status", "")
    record["declared_independences"] = _independence_text(tangent)
    record["scope"] = declared_dag_scope(tangent) or {
        "tangent": getattr(tangent, "kind", "?"), "connection": "DECLARED",
        "full_model_claim": False}
    if getattr(tangent, "is_full", True):
        return done(NOT_ATTEMPTED, "the declared tangent space is the nonparametric one; "
                                   "the ordinary comparison applies")
    for method in ("project", "blockwise_sum", "law_violations", "tangent_basis",
                   "verify_orthogonality"):
        if not callable(getattr(tangent, method, None)):
            return done(NOT_ATTEMPTED, f"tangent kind {getattr(tangent, 'kind', '?')!r} "
                                       f"has no {method}")
    atoms = tuple(cmp_mod.atoms_of(auto_expr))
    finite = _finite_tier(plan, spec, tangent, auto_expr, atoms, deadline)
    record["finite_laws"] = finite
    if finite["status"] != ESTABLISHED:
        record["generic_law"] = {"status": NOT_ATTEMPTED,
                                 "reason": f"tier 1 is {finite['status']}"}
        return done(finite["status"], finite.get("reason") or "; ".join(finite["failures"][:2]))
    generic = _generic_tier(plan, tangent, auto_expr, atoms, deadline)
    record["generic_law"] = generic
    if generic["status"] != ESTABLISHED:
        return done(FAILED if generic["status"] == FAILED else NOT_ESTABLISHED,
                    generic.get("reason") or "; ".join(generic["failures"][:2]))
    record["level"] = "B"
    record["establishes"] = ESTABLISHES
    record["does_not_establish"] = DOES_NOT_ESTABLISH
    return done(ESTABLISHED)



def restricted_reference_validated(record: Mapping[str, Any]) -> bool:
    """Complete declared-model reference checks, never status alone.

    This discharges the ordinary numeric plan's missing-direction coverage only
    when the independent finite and generic checks actually validated the
    reference itself. It does not override a scoring error or numeric error.
    """
    finite = record.get("finite_laws") or {}
    generic = record.get("generic_law") or {}
    laws = finite.get("per_law") or []
    return (record.get("status") == ESTABLISHED
            and finite.get("status") == ESTABLISHED and bool(laws)
            and all(law.get("checked") is True and law.get("in_model") is True
                    and law.get("reference_mean_zero") is True
                    and law.get("reference_derivative_identity") is True
                    and law.get("projection_geometry_ok") is True for law in laws)
            and generic.get("status") == ESTABLISHED
            and generic.get("reference_mean_zero") is True
            and generic.get("reference_derivative_identity") is True)


def score_restricted(record: Mapping[str, Any], severity, level, note: str):
    """``(severity, level, note)`` after layer 4R, and an extra row note.

    A declared restricted comparison can pass only in the new class at level B.
    Ordinary symbolic equality cannot bypass membership or derivative checks.
    A harness error is preserved. Cases without a declaration never call this.
    """
    from .status import EquivalenceLevel, Severity

    status = record.get("status", NOT_ATTEMPTED)
    if severity == Severity.HARNESS_ERROR:
        return severity, level, note, "restricted comparison cannot override a harness error"
    if status != ESTABLISHED:
        reason = str(record.get("reason", ""))[:300]
        if status == FAILED:
            severity, level = Severity.REFERENCE_MISMATCH, EquivalenceLevel.E
            note = "the candidate failed the declared tangent comparison"
        elif severity in (Severity.PASS_REFERENCE_MATCH, Severity.PASS_EQUIVALENT_FORM,
                        Severity.PASS_RESTRICTED_TANGENT_EQUIVALENT):
            severity, level = Severity.TANGENT_UNVERIFIED, EquivalenceLevel.E
            note = "ordinary formula equality does not establish the declared tangent comparison"
        return (severity, level, note,
                f"restricted-tangent comparison {status}" + (f": {reason}" if reason else "")
                + "; no restricted equivalence established")
    generic = record.get("generic_law") or {}
    independences = "; ".join(record.get("declared_independences") or []) or "none"
    return (Severity.PASS_RESTRICTED_TANGENT_EQUIVALENT, EquivalenceLevel.B,
            "equal to the projection of the published formula onto the DECLARED tangent "
            f"space (declared independences: {independences}) as rational-function "
            f"identities on every law of the declared model with full support on the "
            f"declared grid ({generic.get('grid_points')} points, "
            f"{len(generic.get('parameters') or [])} free conditional probabilities), in "
            "that tangent space, with the derivative identity along a spanning set; "
            "confirmed exactly on every declared law (complete basis). Tangent scope "
            "DECLARED: not a full-model efficiency claim and not a certificate",
            "")
