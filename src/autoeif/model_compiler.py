"""Compile a declared factorised model into a tangent space.

Why the tangent space is derived
--------------------------------
A model is *derived* from its declaration, not merely represented: declaring
"nonparametric" or naming a score span says only what was declared. A
statistician who writes

    p(y, a, x) = p(y | a, x) · p(a | x) · p(x)

and marks the middle factor **known** is describing a model whose tangent space
is strictly smaller than ``L²₀(P)``, and no amount of declaring "nonparametric"
captures that.

What is derived
---------------
For a chain factorisation in a fixed order ``v₁, …, v_n``, the tangent space
decomposes as an orthogonal direct sum

    T = ⊕_j T_j,      T_j = {s(v₁…v_j) : E[s | v₁…v_{j−1}] = 0},

with the projection onto each summand given by nested conditional expectations,

    Π_{T_j} f = E[f | v₁…v_j] − E[f | v₁…v_{j−1}].

The compiler's job is to decide **which blocks are present**:

======================  ==========================================
factor status           contribution to ``T``
======================  ==========================================
``unrestricted``        the whole block ``T_j``
``known``               nothing — a known factor cannot be perturbed
``parametric``          a finite-dimensional subspace of ``T_j``
======================  ==========================================

Dropping a block is the whole point. With every factor unrestricted the blocks
telescope back to ``f − E[f]``, i.e. ``T = L²₀(P)`` and the model is locally
nonparametric. Mark one factor known and the tangent space shrinks,
which *enlarges* the set of influence functions and lowers the efficiency bound.

Declared conditional independence
---------------------------------------
A factor that conditions on a STRICT subset of the coordinates before it,
``p(v_j | pa_j)`` with ``pa_j ⊊ {v₁…v_{j−1}}``, declares a conditional
independence, ``v_j ⟂ ({v₁…v_{j−1}} ∖ pa_j) | pa_j``. That is a different and
smaller model -- a directed graphical model listed in a topological order -- and
its tangent space is NOT the telescoping sum above. It is

    T = ⊕_j B_j,      B_j = {u(v_j, pa_j) : E[u | pa_j] = 0},

with the projection onto each summand

    Π_{B_j} f = E[f | v_j, pa_j] − E[f | pa_j]

(Kallus and Uehara 2020, p. 44, for their Markov model M2; Bickel, Klaassen,
Ritov and Wellner 1993, §4.4, for a factorised model in general). Two facts make
this the right object, and the second is why it is only right INSIDE the model:

* ``Π_{B_j}`` is the orthogonal projection onto ``B_j`` at every law: its value is
  a function of ``(v_j, pa_j)`` centred given ``pa_j``, and ``f − Π_{B_j} f`` is
  orthogonal to every such function;
* distinct blocks are orthogonal only at laws that SATISFY the declared
  independences: for ``k > j`` an element of ``B_k`` is centred given ``pa_k``,
  and it is centred given all of ``v₁…v_{k−1}`` -- which is what makes it
  orthogonal to ``B_j`` -- exactly because ``v_k ⟂ (v₁…v_{k−1} ∖ pa_k) | pa_k``.

So a law outside the model is refused by the projection
(:class:`LawOutsideModelError`, with the violated statement), and
:meth:`FactorizedTangent.law_violations` states which declared independence a
law breaks. A tilt ``1 + t·s`` with ``s ∈ B_j`` rescales the one factor
``p(v_j | pa_j)`` and leaves every other factor alone, so it stays in the model:
the blocks are spanned by scores of submodels of the declared factorisation on a
finite support (the finite-law statement of score attainability; the general one
is not proved by this compiler).

The declaration must be EXPLICIT. A strict subset written without
``declared_independence=True`` (the spec's ``model.conditional_independence:
"declared"``) is still refused by name: an omitted coordinate is far more often a
typo than a model, and reading a typo as a conditional independence would compute
the efficient influence function of a model nobody declared.

The degenerate end of the scale
------------------------------
If EVERY factor is known the model is the single distribution ``P``. It has no
nonconstant submodel, hence no scores, hence ``T = {0}`` — a well-defined
tangent space, on which every functional is trivially differentiable with the
zero derivative and the efficient influence function is identically ``0``. This
is *supported*, and what it buys is a refusal in the other direction: a nonzero
candidate cannot be the EIF of a model that asserts ``P`` is already known.

What is proved, and what is not
-------------------------------
``lean/proofs/FactorizedTangent.lean`` machine-checks the pieces of the
decomposition, against the pinned Mathlib, with no ``sorryAx``:

* ``blocks_orthogonal`` — two distinct blocks of the chain are orthogonal in
  ``L²(P)``, by conditioning the product on the earlier sigma-algebra;
* ``block_projection_memBlock`` — ``E[f|F_j] − E[f|F_{j−1}]`` really is an
  element of block ``j`` (measurable, and centred given ``F_{j−1}``);
* ``block_sum_eq_centred`` — the blocks TELESCOPE to ``f − E[f]``, which is the
  theorem behind :attr:`FactorizedTangent.is_full`: an all-unrestricted chain
  has the nonparametric tangent space;
* ``norm_zero_of_mem_span_other_blocks`` — a direction living in a dropped
  block and also lying in the (finite) sum of the retained blocks has zero
  norm. That is known-factor exclusion: the tangent space shrinks.

What is **not** proved is score
*attainability*. Orthogonal decomposition says these blocks are mutually
orthogonal and sum correctly; it does not say that every element of a block is
the score of an actual submodel of the declared factorisation, nor that the
declared parametric generators arise from real paths of their factor. A
restricted compiled tangent (some factor known or parametric) therefore stays at
``TANGENT_UNVERIFIED`` and the certificate's ``tangent_connection`` must not be
promoted to ``proved``.

For a factorisation that declares conditional independence the compiled status
is ``TANGENT_UNVERIFIED`` as well: block orthogonality under the declared
independences, and attainability, are proved for specific models only (Kallus and
Uehara's M2 in the ``AutoEIF.MarkovTangent`` section of
``lean/proofs/MDP2Value.lean``, including its attainability section), and a
route that uses such a proof records it in its own certificate.

Numerically, the compiled projection is checked to be idempotent, self-adjoint,
mean-zero-ranged, and block-orthogonal on every law it is used with
(:func:`autoeif.projection.tangent_diagnostics`). That is evidence the compiler
is right; it is not a proof about the model.

:meth:`FactorizedTangent.verify_orthogonality` (report-only) repeats those
checks on the COMPLETE basis of support indicators and adds the one the probes
cannot make: that the range of the compiled projection equals the span of the
scores of one-factor tilts read directly off the declaration
(:meth:`FactorizedTangent.model_tangent_scores`), by exact ranks.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

from .projection import (
    ProjectionGeometry,
    conditional_expectation,
    inner,
    project_block,
    project_span,
    projection_geometry,
)
from .tangent_space import TangentSpec

__all__ = [
    "Factor",
    "FactorizedTangent",
    "compile_factorized",
    "law_from_conditionals",
    "FACTOR_STATUSES",
    "TANGENT_STATUSES",
    "ModelCompileError",
    "LawOutsideModelError",
]


class ModelCompileError(ValueError):
    """The declared model cannot be compiled into a tangent space."""


class LawOutsideModelError(ValueError):
    """A law violates a conditional independence the factorisation declares.

    The compiled blocks of such a model are orthogonal only at laws of the model,
    so their sum is not a projection anywhere else; projecting there would return
    a plausible wrong answer, and is refused instead (with the violated statement).
    """


#: What a declared factor contributes to the tangent space.
FACTOR_STATUSES = {
    "unrestricted": "the factor is left completely free; contributes its whole "
                    "conditional mean-zero block to T",
    "known": "the factor is known to the analyst and cannot be perturbed; "
             "contributes nothing, so T shrinks",
    "parametric": "the factor follows a finite-dimensional parametric family; "
                  "contributes the span of its score, a proper subspace of the "
                  "block",
}

#: How much has actually been established about a compiled tangent space.
TANGENT_STATUSES = {
    "TANGENT_PROVED": "the decomposition the compiler used for this model is "
                      "machine-checked (lean/proofs/FactorizedTangent.lean)",
    "TANGENT_STRUCTURAL": "follows from the declared structure by construction",
    "TANGENT_MODEL_ASSUMPTION": "asserted by the user as part of the model",
    "TANGENT_UNVERIFIED": "rests on a standard theorem that is NOT formalised "
                          "here",
    "TANGENT_UNSUPPORTED": "no tangent semantics are encoded for this model",
}


@dataclass(frozen=True)
class Factor:
    """One declared conditional factor ``p(of | given)``."""

    of: str
    given: Tuple[str, ...]
    status: str = "unrestricted"
    #: For ``parametric`` factors: named generators of the score, as coordinate
    #: monomials. Declared as DATA, never as user-supplied code.
    generators: Tuple[Tuple[str, Tuple[Tuple[str, int], ...]], ...] = ()

    @property
    def varies(self) -> bool:
        return self.status != "known"

    def describe(self) -> str:
        cond = f" | {', '.join(self.given)}" if self.given else ""
        if self.status == "parametric":
            names = ", ".join(n for n, _ in self.generators)
            return f"p({self.of}{cond}) parametric, score span {{{names}}}"
        return f"p({self.of}{cond}) {self.status}"


# ---------------------------------------------------------------------------
# The compiled tangent space
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FactorizedTangent(TangentSpec):
    """``T = ⊕_j T_j`` over the blocks the declared model leaves free."""

    factors: Tuple[Factor, ...] = ()
    order: Tuple[str, ...] = ()
    kind: str = "factorized"
    status: str = "TANGENT_UNVERIFIED"
    #: The conditional independences the factorisation DECLARES: one record
    #: ``(v, omitted, parents)`` per factor whose parents are a strict subset of
    #: the coordinates before it, read ``v ⟂ omitted | parents``. Empty for a
    #: chain, whose blocks telescope.
    independences: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...]], ...] = ()

    # -- structure ---------------------------------------------------------
    def _prefix(self, j: int) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """``(v₁…v_j, v₁…v_{j−1})`` for block ``j``."""
        return self.order[: j + 1], self.order[:j]

    def _is_chain_factor(self, j: int) -> bool:
        """Does factor ``j`` condition on EVERY coordinate before it?"""
        return set(self.factors[j].given) == set(self.order[:j])

    def _block_sets(self, j: int) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        """``(coordinates block j's elements read, coordinates they are centred
        given)``: ``(v₁…v_j, v₁…v_{j−1})`` for a chain factor, ``(pa_j, v_j)`` and
        ``pa_j`` for a factor that declares a conditional independence."""
        if self._is_chain_factor(j):
            return self._prefix(j)
        f = self.factors[j]
        return tuple(f.given) + (f.of,), tuple(f.given)

    @property
    def declares_independence(self) -> bool:
        """Does the factorisation declare any conditional independence?"""
        return bool(self.independences)

    @property
    def is_full(self) -> bool:
        """``T = L²₀(P)`` exactly when every factor is left unrestricted AND the
        factorisation is a chain (it declares no conditional independence).

        The blocks then telescope: ``Σ_j (E[f|U_j] − E[f|U_{j−1}]) = f − E[f]``.
        That telescoping is not an informal remark here: it is
        ``AutoEIF.FactorizedTangent.block_sum_eq_centred`` in
        ``lean/proofs/FactorizedTangent.lean``, checked by the Lean kernel with
        no ``sorryAx``. A declared conditional independence makes the model
        smaller, so its tangent space is a proper subspace even with every factor
        free.
        """
        return (not self.independences
                and all(f.status == "unrestricted" for f in self.factors))

    @property
    def is_zero(self) -> bool:
        """``T = {0}``: every factor is known, so the model is one measure.

        This is a WELL-DEFINED tangent space, not a defect. A singleton model
        admits only the constant path, so there are no scores, so ``T = {0}``.
        Pathwise differentiability is then vacuous — every functional has the
        zero derivative on ``{0}`` — and the canonical (efficient) influence
        function is ``0``, because ``0`` is the only element of ``T``.

        The consequence that matters operationally is the opposite of
        permissive: a NONZERO candidate is wrong for such a model, and
        :meth:`obligations` and the verifier say so.
        """
        return not any(f.varies for f in self.factors)

    def _block_label(self, j: int) -> str:
        f = self.factors[j]
        if not self.independences:
            return f"T_{f.of}"
        return f"B({f.of} | {', '.join(f.given) or '∅'})"

    @staticmethod
    def _independence_text(rec) -> str:
        v, omitted, pa = rec
        return f"{v} ⟂ {', '.join(omitted)} | {', '.join(pa) or '∅'}"

    def describe(self) -> str:
        present = [self._block_label(j) for j, f in enumerate(self.factors) if f.varies]
        dropped = [f.of for f in self.factors if not f.varies]
        body = " ⊕ ".join(present) if present else "{0}"
        text = f"T = {body}"
        if self.is_full:
            text += " = L²₀(P) (every factor unrestricted)"
        else:
            text += " ⊊ L²₀(P)"
        if dropped:
            text += f"; block(s) {', '.join(dropped)} removed as known"
        if self.independences:
            text += ("; declared conditional independence: "
                     + "; ".join(self._independence_text(r) for r in self.independences))
        return text + " — " + "; ".join(f.describe() for f in self.factors)

    def formal_entry_point(self) -> str:
        return ("candidate_isEIF_of_full_tangent" if self.is_full
                else "candidate_isEIF_of_membership")

    def obligations(self) -> Tuple[str, ...]:
        out: List[str] = []
        if self.is_full:
            return ()
        if self.is_zero:
            return (
                "Every factor is declared KNOWN, so the model is the single "
                "distribution P and T = {0}. That is a tangent space, not a "
                "missing one: there is no nonconstant submodel, hence no score. "
                "Every functional is trivially pathwise differentiable with the "
                "zero derivative, and the efficient influence function is "
                "IDENTICALLY ZERO — because 0 is the only element of T. A "
                "nonzero candidate is therefore wrong for this model.",
                "Nothing is estimable at a rate governed by this bound: the "
                "efficiency bound is zero because the model asserts that P is "
                "already known. If any factor is in fact estimated, the declared "
                "model is not the analyst's model.",
            )
        out.append(
            "The candidate must lie IN the tangent space T. A restricted model "
            "admits many influence functions and only the one inside T is "
            "efficient, so this is a separate obligation from representing the "
            "derivative."
        )
        if self.independences:
            out.append(
                "The blocks B(v | pa(v)) are mutually orthogonal, and their sum is "
                "the model's tangent space, only AT LAWS OF THE MODEL: a later "
                "block is orthogonal to an earlier one because of the declared "
                "conditional independence(s) "
                + "; ".join(self._independence_text(r) for r in self.independences)
                + ". At a law that violates one of them the blockwise sum is not a "
                "projection, and the compiled projection refuses such a law. The "
                "decomposition is NOT formally verified by this compiler "
                "(TANGENT_UNVERIFIED); on a finite support each block is spanned by "
                "scores of submodels that rescale one factor, but score "
                "attainability in general is proved only for specific models, by "
                "the route that certifies them."
            )
            for r in self.independences:
                out.append(
                    f"Declared conditional independence {self._independence_text(r)}: "
                    f"part of the MODEL. If the data-generating law violates it, the "
                    f"true tangent space is larger, this efficiency bound is "
                    f"optimistic, and the efficient influence function of this model "
                    f"need not even be an influence function for that law."
                )
        else:
            out.append(
                "The blocks T_j are mutually orthogonal: this is proved in Lean "
                "(lean/proofs/FactorizedTangent.lean, `blocks_orthogonal`, with the "
                "telescoping identity `block_sum_eq_centred`; not part of the "
                "generated certificate). Not proved: that every element of a "
                "retained block is the score of a submodel of the declared "
                "factorisation (score attainability), and that the block sum is "
                "closed. That is why the compiled tangent space is reported as "
                "TANGENT_UNVERIFIED."
            )
        for f in self.factors:
            if f.status == "known":
                out.append(
                    f"p({f.of}{' | ' + ', '.join(f.given) if f.given else ''}) is "
                    f"known exactly. If it were in fact estimated, the true "
                    f"tangent space would be larger and this bound would be "
                    f"optimistic."
                )
        return tuple(out)

    # -- membership of a law in the model ----------------------------------
    def law_violations(self, law) -> List[str]:
        """The declared conditional independences ``law`` violates, each with a
        witness (empty: the law is in the model, or nothing is declared).

        ``v ⟂ omitted | pa`` holds exactly when ``P(v = x | everything before v)
        = P(v = x | pa)`` at every support point of positive mass and every value
        ``x``; checked in exact arithmetic.
        """
        out: List[str] = []
        for rec in self.independences:
            v, _omitted, pa = rec
            prev = self.order[: self.order.index(v)]
            vi = law.coords.index(v)
            values = sorted({pt[vi] for pt in law.support})
            witness = None
            for val in values:
                ind = [Fraction(1) if pt[vi] == val else Fraction(0) for pt in law.support]
                full = conditional_expectation(law, ind, prev)
                part = conditional_expectation(law, ind, pa)
                for pt, p, a, b in zip(law.support, law.probs, full, part):
                    if p > 0 and a != b:
                        witness = (val, pt, a, b)
                        break
                if witness is not None:
                    break
            if witness is not None:
                val, pt, a, b = witness
                at = ", ".join(f"{c}={x}" for c, x in zip(law.coords, pt) if c in prev)
                out.append(
                    f"{self._independence_text(rec)} fails at law "
                    f"{getattr(law, 'label', '?')!r}: P({v} = {val} | {at}) = {a}, but "
                    f"P({v} = {val} | {', '.join(pa) or '∅'}) = {b} there")
        return out

    def in_model(self, law) -> bool:
        """Does ``law`` satisfy every declared conditional independence?"""
        return not self.law_violations(law)

    def _check_law(self, law) -> None:
        if not self.independences:
            return
        bad = self.law_violations(law)
        if bad:
            raise LawOutsideModelError(
                "the law is outside the declared model, where the compiled blocks "
                "are not orthogonal and their sum is not a projection: "
                + "; ".join(bad))

    # -- projection --------------------------------------------------------
    @property
    def block_projections(self) -> Dict[str, Callable]:
        """One projector per *varying* block, for the orthogonality check."""
        out: Dict[str, Callable] = {}
        for j, f in enumerate(self.factors):
            if not f.varies:
                continue
            upto, prev = self._block_sets(j)
            if f.status == "parametric":
                out[f.of] = self._parametric_projector(f, upto, prev)
            else:
                out[f.of] = (lambda law, v, _u=upto, _p=prev:
                             project_block(law, v, _u, _p))
        return out

    def _parametric_projector(self, factor: Factor, upto, prev) -> Callable:
        """Project onto ``span`` of the declared scores *within* block ``j``.

        The generators are first projected onto the nonparametric block, so a
        generator that strays outside it cannot enlarge ``T`` beyond what the
        factorisation permits.
        """
        def proj(law, v: List[Fraction]) -> List[Fraction]:
            basis = [project_block(law, _monomial_values(law, mono), upto, prev)
                     for _name, mono in factor.generators]
            basis = [b for b in basis if inner(law, b, b) != 0]
            return project_span(law, v, basis)

        return proj

    def blockwise_sum(self, law, f: List[Fraction]) -> List[Fraction]:
        """``Σ_{j varying} Π_{T_j} f`` -- at ANY law, in or out of the model.

        Inside the model this is :meth:`project`. Outside a model that declares
        conditional independence it is not a projection (the blocks are not
        orthogonal there); it is exposed for the counterexamples that show it.
        """
        n = len(law.support)
        total = [Fraction(0)] * n
        for proj in self.block_projections.values():
            part = proj(law, list(f))
            total = [a + b for a, b in zip(total, part)]
        return total

    def project(self, law, f: List[Fraction]) -> List[Fraction]:
        """``Π_T f = Σ_{j varying} Π_{T_j} f``, valid because the blocks are
        orthogonal -- at a law of the model; a law that violates a declared
        conditional independence is refused (:class:`LawOutsideModelError`)."""
        self._check_law(law)
        return self.blockwise_sum(law, f)

    # -- perturbation directions ------------------------------------------
    def score_directions(self, law) -> List[Tuple[str, List[Fraction]]]:
        """Legal perturbations: a spanning family inside each varying block.

        Built by projecting ordinary probe functions onto the block, which
        guarantees membership by construction — a direction is never *asserted*
        to lie in ``T``, it is put there. (For a model that declares conditional
        independence, only at a law of the model: a tilt along a block direction
        rescales one factor, which keeps the law in the model.)
        """
        # A bounded prefix of indicators need not span even one block. Reuse
        # the complete basis rather than letting the falsifier miss changes
        # confined to later parent cells or higher-dimensional score spans.
        return self.tangent_basis(law)

    def block_basis(self, law) -> Dict[str, List[Tuple[str, List[Fraction]]]]:
        """A BASIS of every varying block at ``law``: the projections of the
        support indicators onto the block, kept when linearly independent of the
        ones before (an exact cell-rank test for unrestricted blocks and
        Gram--Schmidt for parametric blocks). Their union is a basis
        of ``T`` at a law of the model, where the blocks are orthogonal."""
        self._check_law(law)
        n = len(law.support)
        out: Dict[str, List[Tuple[str, List[Fraction]]]] = {}
        projectors = self.block_projections
        for j, factor in enumerate(self.factors):
            if not factor.varies:
                continue
            name, proj = factor.of, projectors[factor.of]
            kept: List[Tuple[str, List[Fraction]]] = []
            if factor.status == "unrestricted":
                # In each positive parent cell, projected indicators are
                # p_k * (1_child / P(child) - 1_parent / P(parent)).
                # Distinct children have just one relation (their mass-weighted
                # sum is zero). Thus the first r-1 distinct positive children
                # are exactly the pivots an ordered Gram--Schmidt keeps.
                # Duplicate children are proportional; null probes are zero
                # in L²(P). Different parents have disjoint positive support.
                # Keep the ORIGINAL projected probes, including values on null
                # points and their labels, rather than substituting a new basis.
                upto, prev = self._block_sets(j)
                ui = tuple(law.coords.index(c) for c in upto)
                pi = tuple(law.coords.index(c) for c in prev)
                children: Dict[tuple, set] = {}
                cells = [(tuple(pt[i] for i in pi), tuple(pt[i] for i in ui))
                         for pt in law.support]
                for (parent, child), p in zip(cells, law.probs):
                    if p:
                        children.setdefault(parent, set()).add(child)
                seen: set = set()
                counts: Dict[tuple, int] = {}
                for k, ((parent, child), p) in enumerate(zip(cells, law.probs)):
                    if not p or child in seen:
                        continue
                    seen.add(child)
                    count = counts.get(parent, 0)
                    if count == len(children[parent]) - 1:
                        continue
                    counts[parent] = count + 1
                    probe = [Fraction(0)] * n
                    probe[k] = Fraction(1)
                    kept.append((f"{name}:e{k}", proj(law, probe)))
                out[name] = kept
                continue
            ortho: List[List[Fraction]] = []
            norms: List[Fraction] = []
            for k in range(n):
                probe = [Fraction(0)] * n
                probe[k] = Fraction(1)
                s = proj(law, probe)
                r = list(s)
                for q, norm in zip(ortho, norms):
                    c = inner(law, r, q) / norm
                    r = [a - c * b for a, b in zip(r, q)]
                norm = inner(law, r, r)
                if norm == 0:
                    continue
                ortho.append(r)
                norms.append(norm)
                kept.append((f"{name}:e{k}", s))
            out[name] = kept
        return out

    def tangent_basis(self, law) -> List[Tuple[str, List[Fraction]]]:
        """:meth:`block_basis`, flattened in factor order."""
        return [d for block in self.block_basis(law).values() for d in block]

    # -- the declared model's finite-law tangent, read off the declaration ----
    def model_tangent_scores(self, law) -> List[Tuple[str, List[Fraction]]]:
        """A spanning family of the declared model's tangent space at ``law``.

        Built from the factor DECLARATIONS (each factor's ``of``, ``given`` and
        status) by direct cell sums, never from :meth:`_block_sets`,
        :func:`~autoeif.projection.project_block` or a conditional-expectation
        helper, so it is an independent reading of the model for
        :meth:`verify_orthogonality`:

        * an ``unrestricted`` factor ``p(v | pa)`` contributes the scores of the
          one-factor tilts ``1{pa = u}(1{v = x} − P(v = x | pa = u))`` for every
          parent cell ``u`` of positive mass and every value ``x``;
        * a ``parametric`` factor contributes ``E[g | pa, v] − E[g | pa]`` for each
          declared generator ``g`` (the score of the tilt ``1 + t·g`` of that one
          factor);
        * a ``known`` factor contributes nothing.

        A law that violates a declared independence is refused
        (:class:`LawOutsideModelError`): off the model these are not the scores
        of the model at that law.
        """
        self._check_law(law)
        out: List[Tuple[str, List[Fraction]]] = []
        for f in self.factors:
            if f.status == "known":
                continue
            if f.status == "parametric":
                for name, mono in f.generators:
                    g = _monomial_values(law, mono)
                    upper = _cell_mean(law, g, tuple(f.given) + (f.of,))
                    lower = _cell_mean(law, g, tuple(f.given))
                    out.append((f"{f.of}:{name}", [a - b for a, b in zip(upper, lower)]))
                continue
            vi = law.coords.index(f.of)
            pidx = [law.coords.index(c) for c in f.given]
            cells: Dict[tuple, Fraction] = {}
            joint: Dict[tuple, Fraction] = {}
            for pt, p in zip(law.support, law.probs):
                u = tuple(pt[i] for i in pidx)
                cells[u] = cells.get(u, Fraction(0)) + p
                joint[(u, pt[vi])] = joint.get((u, pt[vi]), Fraction(0)) + p
            values = sorted({pt[vi] for pt in law.support})
            for u in sorted(cells):
                if cells[u] == 0:
                    continue
                for x in values:
                    prob = joint.get((u, x), Fraction(0)) / cells[u]
                    score = []
                    for pt in law.support:
                        if tuple(pt[i] for i in pidx) != u:
                            score.append(Fraction(0))
                        else:
                            score.append((Fraction(1) if pt[vi] == x else Fraction(0)) - prob)
                    out.append((f"{f.of}|{u}:{x}", score))
        return out

    def verify_orthogonality(self, law) -> ProjectionGeometry:
        """Complete-basis geometry of the compiled projection at ``law``.

        Exact checks, on every support indicator: idempotence, self-adjointness,
        mean-zero range, residual orthogonal to the range, pairwise orthogonality
        of the block ranges, and ``range(Π) = span(model_tangent_scores(law))`` by
        exact ranks. Evidence about the compiler on this law, not a proof about
        the model; report-only, not a verdict input. A law outside the declared
        model is refused (:class:`LawOutsideModelError`).
        """
        self._check_law(law)
        return projection_geometry(
            self, law,
            model_scores=[s for _name, s in self.model_tangent_scores(law)],
            blocks=self.block_projections)

    def excluded_directions(self, law) -> List[Tuple[str, List[Fraction]]]:
        """Directions a *larger* model would allow but this one forbids.

        The blocks that were dropped (a known factor), and, for a factor that
        declares a conditional independence, the part of the CHAIN block (the
        factor read given everything before it) orthogonal to its own block
        ``B(v | pa)``: what the model without that independence would also allow.
        These exist so the test suite can assert the compiler really shrank the
        tangent space, rather than producing a smaller-looking description of the
        same space.
        """
        if self.independences:
            self._check_law(law)
        out: List[Tuple[str, List[Fraction]]] = []
        n = len(law.support)
        for j, f in enumerate(self.factors):
            if f.varies:
                continue
            upto, prev = self._block_sets(j)
            for k in range(min(n, 5)):
                probe = [Fraction(0)] * n
                probe[k] = Fraction(1)
                s = project_block(law, probe, upto, prev)
                if inner(law, s, s) != 0:
                    out.append((f"{f.of}:e{k}", s))
                    break
        for j, f in enumerate(self.factors):
            if self._is_chain_factor(j):
                continue
            chain_upto, chain_prev = self._prefix(j)
            upto, prev = self._block_sets(j)
            omitted = ",".join(c for c in self.order[:j] if c not in f.given)
            for k in range(n):
                probe = [Fraction(0)] * n
                probe[k] = Fraction(1)
                s = project_block(law, probe, chain_upto, chain_prev)
                b = project_block(law, s, upto, prev)
                e = [a - c for a, c in zip(s, b)]
                if inner(law, e, e) != 0:
                    out.append((f"{f.of}⟂{omitted}:e{k}", e))
                    break
        return out

    # -- laws of the model -------------------------------------------------
    def standard_laws(self, values: Mapping[str, Sequence]) -> List[Tuple[str, Tuple, Tuple]]:
        """Three exactly rational laws IN the declared model, one point per
        combination of the declared values (in factor order): ``uniform``, every
        conditional uniform; ``skewed``, each conditional depending on the value
        and on every parent; ``near-degenerate``, one cell 200 times heavier given
        the lowest parents. Built factor by factor
        (:func:`law_from_conditionals`), so every declared independence holds by
        construction. Returns ``[(label, support, probs)]`` with the points in
        ``self.order``."""
        idx = {c: {x: i for i, x in enumerate(values[c])} for c in self.order}

        def uniform(_v, _x, _pa):
            return 1

        def skewed(v, x, pa):
            k = 1 + sum((m + 2) * idx[c][y] for m, (c, y) in enumerate(pa.items()))
            return 1 + (idx[v][x] + 1) * k

        def near(v, x, pa):
            if idx[v][x] == 0 and all(idx[c][y] == 0 for c, y in pa.items()):
                return 200
            return 1 + idx[v][x]

        out = []
        for label, w in (("uniform", uniform), ("skewed", skewed),
                         ("near-degenerate", near)):
            support, probs = law_from_conditionals(self.order, values, self.factors, w)
            out.append((label, support, probs))
        return out


def law_from_conditionals(order: Sequence[str], values: Mapping[str, Sequence],
                          factors: Sequence[Factor],
                          weight: Callable[[str, Any, Dict[str, Any]], Any],
                          ) -> Tuple[Tuple[tuple, ...], Tuple[Fraction, ...]]:
    """A finite law of a factorised model: ``P(o) = ∏_j p(v_j | pa_j)`` with
    ``p(x | pa) = weight(v, x, pa) / Σ_y weight(v, y, pa)`` over the declared
    values of ``v``, every weight a positive rational.

    Every factor reads only its declared parents, so every conditional
    independence the factorisation declares holds by construction. The support is
    the full grid of declared values, in ``order``; the probabilities are exact.
    """
    by_of = {f.of: f for f in factors}
    norm: Dict[Tuple[str, tuple], Fraction] = {}

    def cond(v: str, x: Any, pa: Dict[str, Any]) -> Fraction:
        key = (v, tuple(sorted(pa.items(), key=lambda kv: kv[0])))
        if key not in norm:
            tot = Fraction(0)
            for y in values[v]:
                wy = Fraction(weight(v, y, pa))
                if wy <= 0:
                    raise ValueError(f"weight for p({v} = {y} | {pa}) must be positive")
                tot += wy
            norm[key] = tot
        return Fraction(weight(v, x, pa)) / norm[key]

    support: List[tuple] = []
    probs: List[Fraction] = []
    for pt in itertools.product(*(values[c] for c in order)):
        at = dict(zip(order, pt))
        p = Fraction(1)
        for v in order:
            pa = {c: at[c] for c in by_of[v].given}
            p *= cond(v, at[v], pa)
        support.append(tuple(pt))
        probs.append(p)
    return tuple(support), tuple(probs)


def _cell_mean(law, values: Sequence[Fraction], given: Sequence[str]) -> List[Fraction]:
    """``E_P[values | given]`` at every support point, by direct cell sums (zero on
    a cell of zero mass, which no integral sees)."""
    idx = [law.coords.index(c) for c in given]
    num: Dict[tuple, Fraction] = {}
    den: Dict[tuple, Fraction] = {}
    for pt, p, v in zip(law.support, law.probs, values):
        key = tuple(pt[i] for i in idx)
        num[key] = num.get(key, Fraction(0)) + p * v
        den[key] = den.get(key, Fraction(0)) + p
    out: List[Fraction] = []
    for pt in law.support:
        key = tuple(pt[i] for i in idx)
        out.append(num[key] / den[key] if den[key] else Fraction(0))
    return out


def _monomial_values(law, mono: Sequence[Tuple[str, int]]) -> List[Fraction]:
    idx = [(law.coords.index(c), e) for c, e in mono]
    out: List[Fraction] = []
    for pt in law.support:
        v = Fraction(1)
        for i, e in idx:
            v *= pt[i] ** e
        out.append(v)
    return out


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------
def compile_factorized(observation: Sequence[str],
                       factors: Sequence[Factor], *,
                       declared_independence: bool = False) -> FactorizedTangent:
    """Validate a declared factorisation and compile it into a tangent space.

    The declared factor order is the model's (topological) order: each factor may
    condition only on coordinates listed before it. Conditioning on ALL of them is
    a chain; conditioning on a strict subset declares a conditional independence,
    compiled into the blocks ``B(v | pa)`` only when ``declared_independence`` is
    true (see the module docstring), refused otherwise.
    """
    coords = list(observation)
    named = [f.of for f in factors]

    if sorted(named) != sorted(coords):
        raise ModelCompileError(
            f"the factorisation must have exactly one factor per observation "
            f"coordinate; got factors for {sorted(named)} and observation "
            f"{sorted(coords)}"
        )
    if len(set(named)) != len(named):
        raise ModelCompileError("a coordinate is factorised more than once")

    # The declared factor order IS the chain order.
    order = tuple(named)
    independences: List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = []
    for j, f in enumerate(factors):
        expected = set(order[:j])
        stray = sorted(set(f.given) - expected)
        if stray:
            raise ModelCompileError(
                f"factor p({f.of} | {', '.join(f.given)}) conditions on {stray}, "
                f"which do not precede {f.of} in the declared factor order "
                f"({' → '.join(order)}). The factor order is the model's "
                f"topological order: a factor may condition only on coordinates "
                f"listed before it."
            )
        if set(f.given) != expected:
            if not declared_independence:
                raise ModelCompileError(
                    f"factor p({f.of} | {', '.join(f.given) or '∅'}) must condition "
                    f"on exactly the preceding coordinates "
                    f"{sorted(expected) or '∅'}. Conditioning on a strict subset "
                    f"declares a conditional independence, which is a different and "
                    f"smaller model whose tangent space is not the telescoping sum "
                    f"of a chain. It is compiled only when the independence is "
                    f"declared explicitly (declared_independence=True; in a spec, "
                    f"model.conditional_independence: \"declared\"); written "
                    f"without that declaration it is refused rather than read as a "
                    f"model nobody declared."
                )
            independences.append(
                (f.of, tuple(c for c in order[:j] if c not in f.given), tuple(f.given)))
        if f.status not in FACTOR_STATUSES:
            raise ModelCompileError(
                f"unknown factor status {f.status!r}; supported: "
                f"{sorted(FACTOR_STATUSES)}"
            )
        if f.status == "parametric" and not f.generators:
            raise ModelCompileError(
                f"factor p({f.of} | …) is declared parametric but names no score "
                f"generators; without them its contribution to T is undefined"
            )
        if f.status != "parametric" and f.generators:
            raise ModelCompileError(
                f"factor p({f.of} | …) is {f.status!r} but names score "
                f"generators; those are meaningful only for 'parametric'"
            )
        for _name, mono in f.generators:
            for c, _e in mono:
                if c not in coords:
                    raise ModelCompileError(
                        f"score generator for p({f.of} | …) mentions coordinate "
                        f"{c!r}, which is not in the observation"
                    )

    # An all-known factorisation is supported. A singleton model {P} has NO
    # nonconstant submodel, so it has no scores, so T = {0} — a perfectly
    # well-defined tangent space. Pathwise differentiability on {0} is VACUOUS,
    # not failed: every functional has the zero derivative there, and the
    # efficient influence function is identically 0, since 0 is the only element
    # of T. The pinned StatLean records the same degenerate behaviour
    # (`TangentAbstract.tangentSpace`: "a vacuous tangent set yields the
    # trivial tangent space"). What it buys is a refusal: a nonzero candidate
    # cannot be the EIF of a model that asserts P is already known.
    tangent = FactorizedTangent(factors=tuple(factors), order=order,
                                independences=tuple(independences))
    if tangent.is_full:
        # T = ⊕_j T_j = L²₀(P) is the telescoping identity, which is proved:
        # `AutoEIF.FactorizedTangent.block_sum_eq_centred`.
        status = "TANGENT_PROVED"
    elif tangent.is_zero:
        # "no factor varies ⟹ no score" is immediate from the definition of a
        # submodel; there is no decomposition theorem to formalise.
        status = "TANGENT_STRUCTURAL"
    else:
        # A restricted chain (some factor known or parametric) rests on the orthogonal
        # decomposition theorem. Its PIECES are proved (block
        # orthogonality, block membership of each telescoped summand,
        # known-factor exclusion — see lean/proofs/FactorizedTangent.lean), but
        # the step from "these blocks are orthogonal" to "these are exactly the
        # model's scores" — score attainability — is NOT, so the status does
        # not move. A declared conditional independence stays here too: its
        # decomposition is proved for specific models only, by their routes.
        status = "TANGENT_UNVERIFIED"
    return FactorizedTangent(factors=tuple(factors), order=order, status=status,
                             independences=tuple(independences))
