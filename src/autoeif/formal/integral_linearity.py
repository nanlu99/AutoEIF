"""Integral linearity as a generated, *proved* Lean step.

Why this module exists
----------------------
The representer route certifies a candidate by proving it equal to ``h − ∫h``.
That final step is closed by ``ring``, which treats every ``∫…`` as an opaque
atom. It therefore only works when the candidate's centring term *is* the single
atom ``E[h]``.

Derivations routinely produce the centring distributed instead. For
``Ψ = Cov(Y, Z)`` the representer is

    h(ω) = Y(ω)·Z(ω) − E[Y]·Z(ω) − E[Z]·Y(ω)

while the derived candidate carries ``−E[YZ] + 2·E[Y]·E[Z]``. Those agree, but
only *because the integral is linear* — and linearity is a theorem with
integrability side conditions, not an algebraic identity ``ring`` knows.

What is generated
-----------------
For a representer written as a sum of summands, each a product of ω-free
factors (numerals, ``E[·]`` atoms, scalar parameters) and an ω-dependent
kernel::

    h = Σᵢ cᵢ · kᵢ(ω)          ⟹        ∫h = Σᵢ cᵢ · ∫kᵢ

this module emits a Lean theorem stating exactly that, proved from Mathlib's
``integral_add`` / ``integral_const_mul`` / ``integral_const``. The
integrability of each distinct kernel is an explicit hypothesis of the
generated theorem and is surfaced to the user as a REGULARITY assumption — it
is never quietly assumed, and it says nothing about the candidate.

Trust boundary
--------------
Python decides *how to split* the representer. Lean decides whether the split
is correct: the generated theorem is checked by the kernel, so a wrong
decomposition fails to compile rather than certifying something false.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

from ..ir import (
    Add,
    Const,
    Density,
    Exp,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
    Step,
    StrictStep,
)
from .lean_codegen import DEFAULT_COORDS, CoordMap, lean_expr


class LinearityError(Exception):
    """The representer cannot be decomposed into a linear combination."""


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------
def is_omega_free(node: IRNode) -> bool:
    """Is ``node`` constant in the observation ω?

    An ``Expectation`` is ω-free by construction: its own binder shadows the
    outer one, so ``E[Y]`` is a number, not a function of ω.
    """
    if isinstance(node, Obs):
        return False
    if isinstance(node, Expectation):
        return True
    if isinstance(node, (Const, ScalarParam)):
        return True
    if isinstance(node, Nuisance):
        return all(is_omega_free(a) for a in node.args)
    if isinstance(node, Indicator):
        return is_omega_free(node.target)
    if isinstance(node, (Step, StrictStep)):
        return is_omega_free(node.arg)
    if isinstance(node, Exp):
        return is_omega_free(node.arg)
    if isinstance(node, Density):
        # A marginal density is a fixed function of P; it depends on ω only
        # through the point it is evaluated at.
        return is_omega_free(node.at)
    if isinstance(node, (Add, Mul)):
        return all(is_omega_free(a) for a in node.args)
    if isinstance(node, Pow):
        return is_omega_free(node.base)
    raise LinearityError(f"unknown IR node for ω-dependence: {type(node).__name__}")


@dataclass(frozen=True)
class Summand:
    """One term ``coeff · kernel`` of a linear decomposition.

    ``kernel`` is ``None`` for a summand that does not depend on ω at all; its
    integral is then ``coeff`` itself, because P is a probability measure.
    """

    coeff: IRNode                 # ω-free
    kernel: Optional[IRNode]      # ω-dependent, or None


def decompose(h: IRNode) -> List[Summand]:
    """Split ``h`` into ``Σ coeffᵢ · kernelᵢ``.

    No attempt is made to expand products of sums. A factor such as
    ``(Y − E[Y])²`` stays whole and becomes a kernel in its own right; the
    hypothesis then asks for *its* integrability, which is exactly the side
    condition linearity needs at that granularity.
    """
    terms = h.args if isinstance(h, Add) else (h,)
    out: List[Summand] = []
    for term in terms:
        factors = term.args if isinstance(term, Mul) else (term,)
        const = [f for f in factors if is_omega_free(f)]
        kern = [f for f in factors if not is_omega_free(f)]
        coeff = (
            Const(Fraction(1)) if not const
            else const[0] if len(const) == 1
            else Mul(tuple(const))
        )
        kernel = (
            None if not kern
            else kern[0] if len(kern) == 1
            else Mul(tuple(kern))
        )
        out.append(Summand(coeff=coeff, kernel=kernel))
    return out


def distributed_integral(h: IRNode) -> IRNode:
    """The IR for ``∫h`` with the integral pushed onto each kernel."""
    parts = []
    for s in decompose(h):
        if s.kernel is None:
            parts.append(s.coeff)
        else:
            parts.append(Mul((s.coeff, Expectation(s.kernel))))
    return parts[0] if len(parts) == 1 else Add(tuple(parts))


def distinct_kernels(h: IRNode) -> List[IRNode]:
    """Every ω-dependent kernel appearing in the decomposition, deduplicated."""
    seen, out = set(), []
    for s in decompose(h):
        if s.kernel is None:
            continue
        key = s.kernel.serialize()
        if key not in seen:
            seen.add(key)
            out.append(s.kernel)
    return out


# ---------------------------------------------------------------------------
# Lean emission
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LinearityArtifact:
    """The generated linearity theorems plus how to apply them."""

    source: str                 # all theorem blocks, concatenated
    theorem_names: Tuple[str, ...]
    rw_chain: str               # "linint0 P Y hk0 hk1, linint1 P Y hk0"
    hyp_binders: str            # " (hk0 : Integrable …) (hk1 : …)"
    hyp_args: str               # " hk0 hk1"
    assumptions: Tuple[str, ...]
    n_lemmas: int
    #: Every distinct kernel whose integral is an atom of the rewritten identity,
    #: in first-seen order: those of the generated lemmas and those of the
    #: expectations left whole because they are already a single kernel.
    atom_kernels: Tuple[IRNode, ...] = ()


def _hyp_name(i: int) -> str:
    return f"hk{i}"


def is_trivial(body: IRNode) -> bool:
    """Is ``∫ body`` already an atom that linearity cannot usefully split?"""
    ss = decompose(body)
    return len(ss) == 1 and ss[0].kernel is not None and ss[0].coeff == Const(Fraction(1))


def expectation_bodies(node: IRNode) -> List[IRNode]:
    """Every ``Expectation`` body inside ``node``, outermost first, deduplicated."""
    seen, out = set(), []

    def walk(n: IRNode) -> None:
        if isinstance(n, Expectation):
            key = n.body.serialize()
            if key not in seen:
                seen.add(key)
                out.append(n.body)
        for c in n.children():
            walk(c)

    walk(node)
    return out


ATOM_PREFIX = "ιa"


def atom_var(i: int) -> str:
    """The free variable that stands for the i-th integral atom."""
    return f"{ATOM_PREFIX}{i}"


def atoms_as_variables(text: str, atoms: Sequence[str]) -> str:
    """``text`` with each rendered integral atom replaced by its variable."""
    for i in sorted(range(len(atoms)), key=lambda n: -len(atoms[n])):
        if atoms[i]:
            text = text.replace(atoms[i], atom_var(i))
    return text


def balanced_sum(terms: Sequence[str], leaf_names: Sequence[str], prefix: str,
                 inline: bool = False,
                 ) -> Tuple[str, List[Tuple[str, str, str, str]], List[Tuple[str, str]]]:
    """A sum of ``terms`` associated as a balanced binary tree.

    Returns the text of the whole sum, the internal nodes in dependency order as
    ``(name, text, left, right)`` (``left`` and ``right`` are leaf or node
    names), and the ``(left, right)`` pairs in the order a rewrite has to split
    them, root first. A left-nested chain states every prefix of the sum, so
    the statements grow quadratically with the number of terms; a balanced tree
    states each term once per level. With ``inline`` a node is named by the
    proof term ``(left.fun_add right)`` built from its children, so that no
    statement is written at all and the rewrite takes the terms themselves.
    """
    nodes: List[Tuple[str, str, str, str]] = []
    children: dict = {}

    def build(lo: int, hi: int) -> Tuple[str, str]:
        if hi - lo == 1:
            return terms[lo], leaf_names[lo]
        mid = (lo + hi) // 2
        left_text, left = build(lo, mid)
        right_text, right = build(mid, hi)
        text = f"({left_text} + {right_text})"
        name = f"({left}.fun_add {right})" if inline else f"{prefix}{len(nodes)}"
        nodes.append((name, text, left, right))
        children[name] = (left, right)
        return text, name

    text, root = build(0, len(terms))
    order: List[Tuple[str, str]] = []

    def walk(name: str) -> None:
        if name in children:
            left, right = children[name]
            order.append((left, right))
            walk(left)
            walk(right)

    walk(root)
    return text, nodes, order


def integral_atoms(body: IRNode, coords: CoordMap) -> List[str]:
    """Every distinct integral atom of ``∫ body = <distributed body>``, as rendered.

    The integrals of the kernels of ``body`` itself and of every expectation
    nested in its coefficients.
    """
    seen, atoms = set(), []
    for source in [body] + expectation_bodies(body):
        for k in distinct_kernels(source):
            if k.serialize() not in seen:
                seen.add(k.serialize())
                atoms.append(lean_expr(Expectation(k), coords=coords))
    return atoms


def _one_lemma(
    body: IRNode,
    name: str,
    kidx: dict,
    coord: str,
    coords: CoordMap,
    space: str = "Ω",
    generalise: bool = False,
) -> str:
    """The Lean block proving ``∫ body = <distributed body>``.

    With ``generalise`` every integral atom is first replaced by a free real
    variable, keeping the equation `∫ k = variable` as a hypothesis, so that the
    coefficients of the summands, which repeat in every integrability statement
    below, are short polynomials in variables instead of integrals; the
    equations restore the kernel integrals once the integral has been split.
    """
    summands = decompose(body)
    atoms = integral_atoms(body, coords) if generalise else []

    def v(text: str) -> str:
        return atoms_as_variables(text, atoms)

    # With `generalise`, each coefficient that mentions an atom is one more free
    # variable once the integrand has been put in canonical form, so that the
    # integrability statements below, which repeat the coefficients, stay short.
    coeff_texts = [v(lean_expr(s.coeff, coords=coords)) for s in summands]
    gamma: dict = {}
    if generalise:
        for text in coeff_texts:
            if ATOM_PREFIX in text and text not in gamma:
                gamma[text] = f"ιg{len(gamma)}"

    canon_terms, short_terms, integrable_haves, hnames, justs = [], [], [], [], []
    for j, s in enumerate(summands):
        c = coeff_texts[j]
        c_short = gamma.get(c, c)
        if s.kernel is None:
            term, short = f"{c} * (1 : ℝ)", f"{c_short} * (1 : ℝ)"
            just = "(integrable_const (1 : ℝ)).const_mul _"
        else:
            kernel = lean_expr(s.kernel, coords=coords)
            term, short = f"{c} * ({kernel})", f"{c_short} * ({kernel})"
            just = f"{_hyp_name(kidx[s.kernel.serialize()])}.const_mul _"
        canon_terms.append(term)
        short_terms.append(short)
        hn = f"hs{j}"
        hnames.append(hn)
        justs.append(just)
        integrable_haves.append(
            f"  have {hn} : Integrable (fun ω => {short}) P := {just}"
        )

    canon = " + ".join(canon_terms)

    prefix_haves, rw_steps = [], []
    if generalise and len(canon_terms) > 1:
        # A balanced tree of sums, written as proof terms: no statement repeats
        # the coefficients, and the rewrites unify them with the goal.
        canon, _, _ = balanced_sum(canon_terms, hnames, "hp")
        leaf_terms = [f"({j})" for j in justs]
        _, _, order = balanced_sum(short_terms, leaf_terms, "hp", inline=True)
        integrable_haves = []
        rw_steps = [f"integral_add {left} {right}" for left, right in order]
    elif len(canon_terms) > 1:
        # `a + b + c` associates left, so peel from the outside in: the
        # integrability witness for each prefix is built cumulatively.
        for j in range(1, len(canon_terms) - 1):
            prefix = " + ".join(short_terms[: j + 1])
            prev = f"hp{j - 1}" if j > 1 else hnames[0]
            prefix_haves.append(
                f"  have hp{j} : Integrable (fun ω => {prefix}) P := "
                f"{prev}.add {hnames[j]}"
            )
        for j in range(len(canon_terms) - 1, 0, -1):
            left = f"hp{j - 1}" if j > 1 else hnames[0]
            rw_steps.append(f"integral_add {left} {hnames[j]}")

    kernels = distinct_kernels(body)
    binders = [
        f"({_hyp_name(kidx[k.serialize()])} : "
        f"Integrable (fun ω => {lean_expr(k, coords=coords)}) P)"
        for k in kernels
    ]
    lhs = lean_expr(body, coords=coords)
    dist_term = lean_expr(distributed_integral(body), coords=coords)

    lines = [
        "/-- **Integral linearity.** `∫` distributed over a sum of",
        "`coefficient × kernel` terms. Every hypothesis is an integrability side",
        "condition of linearity; none mentions the candidate. -/",
        f"theorem {name} (P : Measure {space}) [IsProbabilityMeasure P]",
        f"    ({coord} : {space} → ℝ)"
        + ("" if not binders else "\n    " + " ".join(binders)),
        f"    : (∫ ω, {lhs} ∂P) = {dist_term} := by",
    ]
    for i, atom in enumerate(atoms):
        lines.append(f"  generalize ha{i} : {atom} = {atom_var(i)}")
    lines.append(f"  have hcanon : ∀ ω : {space}, {v(lhs)} = {canon} := by")
    lines.append("    intro ω; ring")
    # `hcanon` is emitted unconditionally, and applied with `try`:
    # `*` is left-associative, so a flat `Mul` and a nested one can render to the
    # SAME parsed Lean term while differing as IR nodes, and `simp only` errors
    # with "made no progress" on the resulting no-op. `try` is safe because this
    # step only normalises the integrand -- the goal is still closed below by
    # `integral_add` / `integral_const_mul` / `ring`, which would fail if the
    # normalisation had been wrongly skipped.
    lines.append("  try simp only [hcanon]")
    for text in sorted(gamma, key=len, reverse=True):
        lines.append(f"  generalize {gamma[text]}def : {text} = {gamma[text]}")
    if len(canon_terms) > 1:
        lines.extend(integrable_haves)
        lines.extend(prefix_haves)
    if rw_steps:
        lines.append("  rw [" + ", ".join(rw_steps) + "]")
    # Every summand is now `∫ coeff * kernel`; pull each coefficient out. `simp
    # only` rather than N × `rw`, because `rw` fires on all occurrences at once
    # and repeated identical summands would exhaust the chain early.
    lines.append("  try simp only [integral_const_mul]")
    # Only an ω-free summand leaves an `∫ ω, c ∂P` behind; emitting the
    # cleanup unconditionally makes `simp` fail with "made no progress".
    if any(x.kernel is None for x in summands):
        lines.append(
            "  try simp only [integral_const, probReal_univ, smul_eq_mul]")
    # `try`, because a short representer can be fully discharged by the simp
    # steps above, leaving `ring` with "No goals to be solved". An open goal
    # still fails the declaration, so this cannot hide an unproved step.
    if atoms:
        lines.append("  try simp only [" + ", ".join(f"ha{i}" for i in range(len(atoms))) + "]")
    lines.append("  try ring")
    return "\n".join(lines) + "\n"


def linearity_artifact(
    *integrands: IRNode,
    scan: Tuple[IRNode, ...] = (),
    prefix: str = "linint",
    coord: str = "Y",
    coords: CoordMap = DEFAULT_COORDS,
    space: str = "Ω",
    generalise: bool = False,
) -> LinearityArtifact:
    """Emit one linearity theorem per decomposable expectation body.

    Positional arguments are expressions that are themselves integrated (the
    representer: ``∫h`` appears in the goal). ``scan`` holds expressions that are
    not — the candidate — from which only the ``Expectation`` atoms inside are
    collected. Each collected body whose integrand is a non-trivial linear
    combination gets its own generated-and-proved theorem. Rewriting with all of
    them puts both sides of ``φ = h − ∫h`` over the *same* atoms, which is
    exactly what `ring` needs and what it could not supply on its own.
    """
    todo: List[IRNode] = []
    seen = set()
    atom_kernels: List[IRNode] = []
    atom_keys = set()
    sources = [(b, True) for b in integrands if b is not None]
    sources += [(b, False) for b in scan if b is not None]
    for b, integrated in sources:
        # An `integrand` is itself integrated (`∫h` appears in the goal), so it
        # needs its own lemma. A `scan` target is not — only the expectation
        # atoms *inside* it are ever integrated.
        cands = ([b] if integrated else []) + expectation_bodies(b)
        for c in cands:
            for k in distinct_kernels(c):
                if k.serialize() not in atom_keys:
                    atom_keys.add(k.serialize())
                    atom_kernels.append(k)
            key = c.serialize()
            if key in seen or is_trivial(c):
                continue
            seen.add(key)
            todo.append(c)

    # One shared kernel registry, so a hypothesis is declared once even when
    # several lemmas need it.
    kernels: List[IRNode] = []
    kidx: dict = {}
    for body in todo:
        for k in distinct_kernels(body):
            if k.serialize() not in kidx:
                kidx[k.serialize()] = len(kernels)
                kernels.append(k)

    blocks, names, chain = [], [], []
    for i, body in enumerate(todo):
        name = f"{prefix}{i}"
        names.append(name)
        blocks.append(_one_lemma(body, name, kidx, coord, coords, space, generalise))
        args = " ".join(
            _hyp_name(kidx[k.serialize()]) for k in distinct_kernels(body)
        )
        chain.append(f"{name} P {coord}{' ' + args if args else ''}")

    binders = [
        f"({_hyp_name(i)} : Integrable (fun ω => {lean_expr(k, coords=coords)}) P)"
        for i, k in enumerate(kernels)
    ]
    assumptions = tuple(
        f"The kernel `{lean_expr(k, coords=coords)}` is P-integrable (side "
        f"condition of linearity of the integral; it constrains the model, not "
        f"the candidate)."
        for k in kernels
    )
    return LinearityArtifact(
        source="\n".join(blocks),
        theorem_names=tuple(names),
        rw_chain=", ".join(chain),
        hyp_binders=("" if not binders else " " + " ".join(binders)),
        hyp_args=("" if not kernels else " " + " ".join(_hyp_name(i) for i in range(len(kernels)))),
        assumptions=assumptions,
        n_lemmas=len(todo),
        atom_kernels=tuple(atom_kernels),
    )
