"""What a benchmark case module must provide.

Each entry in ``specs/`` is a Python module exposing a module-level ``CASE``
built by :func:`case`. The module's job is to state, for one published
estimand:

* how to ask AutoEIF for it **through a public entry surface**, and
* how to check the answer **without using AutoEIF**.

The second half is what makes the corpus a benchmark rather than a change
detector. ``NumericPlan.psi`` recomputes Ψ from the law by the paper's own
definition, and ``phi_ref`` evaluates the paper's influence function directly.
Neither is allowed to call into AutoEIF.

A deliberate self-check
-----------------------
The runner applies the von Mises identity to the *reference* formula as well as
to AutoEIF's. If the transcription of the published formula is wrong, or the data-generating
law violates one of the paper's assumptions, the reference fails its own check —
and that is reported as ``reference_selfcheck: FAIL``, a defect in the
benchmark, not in AutoEIF. Without it, a mis-transcribed reference would show up
as an AutoEIF failure and be believed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import sympy as sp

from .dgp import FiniteLaw, Obs
from .status import EntrySurface

__all__ = ["DslBundle", "NumericPlan", "SymbolicPlan", "CaseDefinition", "case"]


@dataclass
class DslBundle:
    """What the public ``autoeif.derive`` entry point needs."""

    estimand: Any
    nuisances: List[Any] = field(default_factory=list)
    identities: List[Any] = field(default_factory=list)
    #: The case's DECLARED model (``autoeif.dsl_report.DSLModelDeclaration``):
    #: a typed transcription of the manifest's statistical model, passed to
    #: ``autoeif.derive(..., model=)``. ``None`` = undeclared (the default).
    model: Any = None


@dataclass
class NumericPlan:
    """Everything needed to check a formula numerically, AutoEIF-free.

    ``atom_values`` is the explicit notation bridge for layer 4: it maps the
    *printed form* of each atom appearing in AutoEIF's output to its value under
    the law. Anything the plan does not name is reported as unmapped rather
    than assumed to cancel — a benchmark that quietly dropped an unrecognised
    term would be scoring itself.
    """

    laws: List[FiniteLaw]
    psi: Callable[[FiniteLaw], Fraction]
    phi_ref: Callable[[FiniteLaw, Obs], Fraction]
    #: ``(law, obs) -> {printed_atom: value}``, or ``(law, obs, atoms)`` when
    #: the case would rather interpret whatever atoms AutoEIF emitted than
    #: enumerate their names by hand. Both arities are accepted.
    atom_values: Optional[Callable[..., Mapping[str, Fraction]]] = None
    #: Scores spanning (a subset of) the model's tangent space. Required when
    #: ``point_mass_path_legal`` is False, because then this is the only legal
    #: perturbation.
    tangent_scores: Optional[Callable[[FiniteLaw], Sequence[Callable[[Obs], Any]]]] = None
    #: False for restricted models, where a point mass leaves the model. The
    #: runner then refuses to treat a point-mass pass as evidence of efficiency.
    point_mass_path_legal: bool = True
    #: Set when the law is only an approximation of the paper's setting (e.g. a
    #: discretised continuous treatment); downgrades what a pass can claim.
    approximation_note: str = ""
    #: Optional readings of the atoms of AutoEIF's DERIVATIVE before refolding and
    #: identity rewriting (``EIFResult.derivative``), same arities as
    #: ``atom_values``. A case whose printed output is folded into named atoms sets
    #: it, and the runner then checks that derivative against the reference too:
    #: the row passes only if both pass, so a refolding that changed the value
    #: cannot pass the ordinary lane.
    raw_atom_values: Optional[Callable[..., Mapping[str, Fraction]]] = None
    #: Reviewed transcription contract for layer 4R's generic-law tier only:
    #: psi, phi_ref and atom_values use rational operations on law masses, with
    #: no law-dependent branching, support selection or conversion to floats.
    #: Observation-only events are allowed. This declaration is trusted, not a
    #: theorem about arbitrary Python callbacks. False means finite-law evidence
    #: only; returning a rational function does not itself establish this contract.
    rational_model_evaluation: bool = False


@dataclass
class ContinuousNumericPlan:
    """Layers 4 and 5 for a functional of a CONTINUOUS law, AutoEIF-free.

    A finitely supported law has no density, so a functional whose influence
    function divides by one (a quantile) cannot be checked on ``FiniteLaw``s:
    discretising it would test a different, non-differentiable functional.
    These laws are analytic one-dimensional distributions with closed-form
    CDF, quantile and density (``scipy.stats`` frozen distributions), and the
    comparison is in floating point against ``rel_tol``. Nothing here calls
    AutoEIF.

    ``psi(law)`` and ``phi_ref(law, y)`` are the paper's functional and
    influence function; ``atom_values(law, y)`` maps each printed atom of
    AutoEIF's output to its value. ``tilt(y)`` is a bounded mean-zero-able
    score used to check the reference's own derivative identity along the path
    ``p_t = p·(1 + t·(tilt − E[tilt]))``.
    """

    laws: List[Any]
    psi: Callable[[Any], float]
    phi_ref: Callable[[Any, float], float]
    atom_values: Callable[[Any, float], Mapping[str, float]]
    tilt: Callable[[float], float]
    n_points: int = 41
    rel_tol: float = 1e-9
    derivative_rel_tol: float = 1e-4
    point_mass_path_legal: bool = True
    approximation_note: str = (
        "continuous laws: the comparison is in floating point (relative "
        "tolerance stated in the row), not exact rational arithmetic")


@dataclass
class SymbolicPlan:
    """Everything needed for layers 1-3."""

    reference: Optional[sp.Expr]
    #: Printed-atom-form -> canonical symbol, e.g. ``{"Expectation(Y)": E_Y}``.
    #: Keyed by string so the identification is visible to a reader and robust
    #: to SymPy assumption metadata; see ``compare.apply_notation_map``.
    notation_map: Dict[str, sp.Expr] = field(default_factory=dict)
    alphabet: List[sp.Basic] = field(default_factory=list)
    reference_centered: bool = True
    psi_symbol: sp.Symbol = field(default_factory=lambda: sp.Symbol("Psi"))
    auto_centered: bool = True
    #: Extra case-declared identities. These must still be *generic* rewrites;
    #: the runner runs ``assert_generic`` over them against the corpus's own
    #: benchmark ids and short names.
    extra_identities: List[Any] = field(default_factory=list)
    #: A documented change of representation (martingale ↔ hazard, direct ↔
    #: adjoint). This is PROSE, printed in the report so a reader can check the
    #: derivation. It is not evidence, and on its own it promotes
    #: nothing: see ``representation_witness``.
    representation_change: str = ""
    #: The reference expression written in AutoEIF's representation, supplied
    #: so the runner can re-derive the equality itself instead of taking the
    #: prose above on trust.
    #:
    #: Level C means "equal after an explicitly PROVED change of
    #: representation". A prose ``representation_change`` alone never earns
    #: level C. A case supplying this witness gets the promotion only if the
    #: runner's own comparison against it independently reaches a symbolic
    #: level, which is replayable by anyone re-running the corpus.
    representation_witness: Optional[sp.Expr] = None
    #: Declared finite support of the observation's DISCRETE coordinates,
    #: ``{"X": (0, 1)}`` -- the same levels the case's numerical laws use. The
    #: DSL records only whether a coordinate is continuous, so the support has to
    #: be stated here. Consumed by ``compare.support_case_split`` (layer 3d),
    #: which establishes equality on this support only and records it as an
    #: assumption. Levels are exact (int, Fraction or a literal such as "1/2").
    discrete_support: Dict[str, Sequence[Union[int, Fraction, str]]] = field(
        default_factory=dict)
    #: Reference symbol -> its definition in AutoEIF's PRINTED atom alphabet,
    #: e.g. ``{"p": "f_D_X(1, 0) + f_D_X(1, 1)"}``: the paper's own named
    #: quantity written in the atoms AutoEIF prints, never a piece of an EIF.
    #: Substituted into the reference only, by layer 3d; a result that needed
    #: one is level B and lists the names in ``assumptions_used``.
    definitions: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Validate the layer-3d declarations when they are made, so a malformed
        # one is a loud case error rather than a silently skipped stage. Lazy
        # import: most plans declare neither field.
        if not (self.discrete_support or self.definitions):
            return
        from .compare import normalise_discrete_support, parse_definitions

        if self.definitions and not self.discrete_support:
            raise ValueError(
                "SymbolicPlan.definitions are consumed only by the support case "
                "split, which needs SymbolicPlan.discrete_support")
        normalise_discrete_support(self.discrete_support)
        parse_definitions(self.definitions)


@dataclass
class CaseDefinition:
    benchmark_id: str
    surface: EntrySurface
    #: typed_spec surface: path to a JSON spec, relative to the repo root.
    spec_path: str = ""
    #: dsl / mdp surface: zero-argument builder. Kept lazy so importing the
    #: corpus does not run every derivation.
    build: Optional[Callable[[], DslBundle]] = None
    symbolic: Optional[SymbolicPlan] = None
    numeric: Optional[NumericPlan] = None
    #: Required when ``surface`` is NONE: why no public surface expresses this.
    unsupported_reason: str = ""
    #: Whether the public typed pipeline projects a derived gradient onto the
    #: declared tangent space. A diagnostic of an unprojected gradient can opt
    #: out without changing the pipeline's default for ordinary callers.
    project_onto_tangent: bool = True
    #: For negative cases: what counts as AutoEIF correctly declining. The
    #: runner checks the actual behaviour against this rather than accepting
    #: any error as a refusal.
    refusal_expectation: str = ""
    #: Lazily-built plans, so a module can defer expensive construction.
    symbolic_factory: Optional[Callable[[], SymbolicPlan]] = None
    numeric_factory: Optional[Callable[[], Any]] = None
    #: The case's DECLARED restricted model, for the restricted-tangent
    #: comparison (layer 4R, ``harness/restricted.py``). ``""`` (the default):
    #: none, and the case is scored without layer 4R. ``"typed_spec"``: the model
    #: of the case's own typed specification (``spec_path``), compiled by
    #: ``autoeif.model_compiler`` -- no tangent mathematics is written by the case.
    restricted_model: str = ""

    def resolved_symbolic(self) -> Optional[SymbolicPlan]:
        if self.symbolic is not None:
            return self.symbolic
        return self.symbolic_factory() if self.symbolic_factory else None

    def resolved_numeric(self) -> Optional[NumericPlan]:
        if self.numeric is not None:
            return self.numeric
        return self.numeric_factory() if self.numeric_factory else None


def case(**kwargs) -> CaseDefinition:
    """Build a :class:`CaseDefinition`, validating the surface contract."""
    surface = kwargs.get("surface")
    if isinstance(surface, str):
        kwargs["surface"] = surface = EntrySurface(surface)
    bid = kwargs.get("benchmark_id", "<unnamed>")
    if surface == EntrySurface.TYPED_SPEC and not kwargs.get("spec_path"):
        raise ValueError(f"{bid}: typed_spec surface needs spec_path")
    if surface in (EntrySurface.DSL, EntrySurface.MDP) and not kwargs.get("build"):
        raise ValueError(f"{bid}: {surface.value} surface needs a build() callable")
    restricted = kwargs.get("restricted_model", "")
    if restricted:
        from .restricted import RESTRICTED_MODEL_SOURCES

        if restricted not in RESTRICTED_MODEL_SOURCES:
            raise ValueError(f"{bid}: restricted_model {restricted!r} is not one of "
                             f"{list(RESTRICTED_MODEL_SOURCES)}")
        if restricted == "typed_spec" and surface != EntrySurface.TYPED_SPEC:
            raise ValueError(f"{bid}: restricted_model 'typed_spec' needs the typed_spec "
                             f"surface, whose spec declares the model")
    if surface == EntrySurface.NONE and not kwargs.get("unsupported_reason"):
        raise ValueError(
            f"{bid}: surface 'none' must state unsupported_reason — "
            f"'AutoEIF cannot express this' is a finding and needs a reason"
        )
    return CaseDefinition(**kwargs)
