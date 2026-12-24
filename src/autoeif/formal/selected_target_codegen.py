"""Definition-backed rendering and independent selected-source statement inputs.

This module supplies no derivative formula, proof or route admission. Its
external statement contract keeps analytic obligations explicit rather than
discharging them. Callers freeze actual DSL declarations from one derivation
before candidate overrides. Names identify those declarations; they never
establish their meaning. No live symbol registry is consulted here.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

import sympy as sp

from .. import dsl
from .._pipeline.refolder import _safe_funcname
from ..conditional_closure import definitions_from_nuisances
from ..ir import (
    Add,
    CondExp,
    Const,
    EventCondExp,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
)
from ..spec import ProblemSpec
from ..target import FixedLaw, Node, TargetProgram
from .lean_codegen import CoordMap, lean_expr
from .lean_names import lean_name, lean_names, naming_scope

if TYPE_CHECKING:
    from .routes import TargetDerivativeContract


class SelectedSourceUnsupported(ValueError):
    """A source declaration or supplied IR lacks this bounded interpretation."""


@dataclass(frozen=True)
class SelectedSource:
    """Source-only view, not a claim that overlap or integrability holds."""

    outcome: str
    indicator: str
    given: tuple[str, ...]
    observation: tuple[str, ...]
    level: Fraction = Fraction(1)
    scalar: str = "psi_plug"
    law: str = "P"
    event_measure: str = "counting"

    def __post_init__(self) -> None:
        names = (self.outcome, self.indicator, *self.given)
        if (not isinstance(self.given, tuple) or not isinstance(self.observation, tuple)
                or not self.given or len(set(names)) != len(names)
                or self.given != tuple(sorted(self.given))
                or len(set(self.observation)) != len(self.observation)
                or not set(names).issubset(self.observation)):
            raise SelectedSourceUnsupported("invalid selected source coordinate scope/order")
        if any(not name.isascii() or not name.isidentifier()
               for name in (*self.observation, self.scalar)):
            raise SelectedSourceUnsupported("selected source needs plain identifiers")
        if (not isinstance(self.level, Fraction) or self.law != "P"
                or self.event_measure != "counting"):
            raise SelectedSourceUnsupported(
                "only current-P fixed discrete event sources are supported")

    @property
    def event(self) -> Indicator:
        return Indicator(Obs(self.indicator), self.level)

    @property
    def propensity(self) -> CondExp:
        return CondExp(self.event, self.given)

    @property
    def numerator(self) -> CondExp:
        return CondExp(Mul((self.event, Obs(self.outcome))), self.given)

    @property
    def regression(self) -> EventCondExp:
        return EventCondExp(Obs(self.outcome), ((self.indicator, Const(self.level)),), self.given)

    @property
    def target(self) -> Expectation:
        return Expectation(self.regression)


@dataclass(frozen=True)
class SelectedProgram:
    """Original TargetProgram plus fixed-event leaf denotations, not a new AST."""

    program: TargetProgram
    leaves: tuple[tuple[Node, SelectedSource], ...]
    observation: tuple[str, ...]
    scalar: str


def _selected_program_for(spec: ProblemSpec) -> SelectedProgram:
    observation = tuple(spec.model.observation)
    if spec.estimand.kind in {"ate", "potential_outcome_mean"}:
        p = spec.estimand.params
        indicator, outcome, given = p["treatment"], p["outcome"], p["covariate"]
        levels = p["levels"] if spec.estimand.kind == "ate" else (p["level"],)
        conditional = Node("conditional_expectation", (Node("coord", name=outcome),),
                           given=tuple(sorted((indicator, given))))
        fixed_laws, arms = [], []
        for i, level in enumerate(levels):
            name = f"selectedAtom{i}"
            fixed_laws.append(FixedLaw(name, (indicator,), ((level,),), (Fraction(1),)))
            arms.append(Node("expectation", (Node("expectation", (conditional,),
                             over=(indicator,), law=name),), over=(given,)))
        body = arms[0] if len(arms) == 1 else Node("sub", tuple(arms))
        program = TargetProgram(1, (), body, tuple(fixed_laws))
    elif spec.estimand.kind == "expression":
        program = spec.estimand.params["program"]
    else:
        raise SelectedSourceUnsupported(
            "selected composition requires a named selected mean/contrast or an expression TargetProgram")
    definitions, laws = dict(program.definitions), {law.name: law for law in program.laws}
    leaves: list[tuple[Node, SelectedSource]] = []
    used_laws: set[str] = set()

    def expand(node: Node) -> Node:
        while node.op == "ref":
            node = definitions[node.name]
        return node

    def visit(original: Node) -> None:
        node = expand(original)
        if node.op == "const":
            return
        if node.op in {"add", "sub", "mul"}:
            for child in node.args:
                visit(child)
            return
        if node.op != "expectation" or node.law != "P" or len(node.over) != 1:
            raise SelectedSourceUnsupported("only constants/references/selected leaves/+/-/* are supported")
        fixed = expand(node.args[0])
        if fixed.op != "expectation" or fixed.law == "P" or len(fixed.over) != 1:
            raise SelectedSourceUnsupported("selected leaf needs one explicit fixed discrete event")
        law = laws.get(fixed.law)
        if (law is None or law.coords != fixed.over or len(law.support) != 1
                or law.probs != (Fraction(1),)):
            raise SelectedSourceUnsupported("only a singleton event law is supported, not arbitrary fixed Q")
        conditional = expand(fixed.args[0])
        body = expand(conditional.args[0]) if conditional.args else conditional
        indicator, = fixed.over
        if (conditional.op != "conditional_expectation" or conditional.law != "P"
                or conditional.given != tuple(sorted((*node.over, indicator)))
                or body.op != "coord"):
            raise SelectedSourceUnsupported("selected leaf requires a fixed outcome and exact event/given scope")
        if spec.estimand.kind == "expression" and indicator not in spec.model.discrete_coordinates:
            raise SelectedSourceUnsupported("fixed-atom selection requires an explicit discrete declaration")
        level = law.support[0][0]
        tag = (str(level.numerator) if level.denominator == 1
               else f"{level.numerator}_{level.denominator}").replace("-", "neg")
        scalar = (f"psi_{tag}" if spec.estimand.kind in {"ate", "potential_outcome_mean"}
                  else f"selected_value_{len(leaves)}")
        source = SelectedSource(body.name, indicator, node.over, observation, level=level, scalar=scalar)
        used_laws.add(fixed.law)
        if not any(existing == node for existing, _ in leaves):
            leaves.append((node, source))

    visit(program.body)
    if not leaves or set(laws) != used_laws:
        raise SelectedSourceUnsupported("selected program has no selected leaf or an unrelated fixed law")
    return SelectedProgram(program, tuple(leaves), observation, spec.estimand.parameter_name)


def selected_source_supported(spec: ProblemSpec) -> bool:
    try:
        selected_source_for(spec)
    except SelectedSourceUnsupported:
        return False
    return True


def selected_source_for(spec: ProblemSpec) -> SelectedSource | SelectedProgram:
    """Adapt the selected-mean/contrast macros; adds no user grammar."""
    if spec.model.kind != "nonparametric":
        raise SelectedSourceUnsupported("the selected-source certificate requires the nonparametric model")
    if spec.estimand.kind != "mar_mean":
        return _selected_program_for(spec)
    params = spec.estimand.params
    return SelectedSource(params["outcome"], params["indicator"], (params["covariate"],),
                          tuple(spec.model.observation), scalar=spec.estimand.parameter_name)


@dataclass(frozen=True)
class _Alias:
    heads: tuple[str, ...]
    arguments: tuple[str, ...]
    definition: IRNode | None  # None: captured declaration deliberately remains unsupported.


@dataclass(frozen=True)
class SelectedBindings:
    """Immutable view of actual declarations, local to one source/derivation."""

    source: SelectedSource | SelectedProgram
    aliases: tuple[_Alias, ...]


def _symbol(value: object) -> object:
    return value.symbol() if isinstance(value, dsl.RV) else value


def _definition(source: SelectedSource, nuisance: dsl.Nuisance) -> IRNode | None:
    if nuisance.params:
        raise SelectedSourceUnsupported("parameterized aliases are outside this fixed event scope")
    expression = nuisance.expr
    event = sp.Eq(sp.Symbol(source.indicator, real=True),
                  sp.Rational(source.level.numerator, source.level.denominator))
    given = tuple(sp.Symbol(name, real=True) for name in source.given)
    if isinstance(expression, dsl.Prob):
        actual_given = tuple(_symbol(value) for value in expression.given)
        if expression.event != event or actual_given != given:
            raise SelectedSourceUnsupported("propensity definition has wrong event/given source")
        return source.propensity
    if isinstance(expression, dsl.Expectation):
        definitions = definitions_from_nuisances((nuisance,))
        if len(definitions) != 1:
            raise SelectedSourceUnsupported("regression alias lacks a supported typed definition")
        definition = definitions[0]
        # The cosmetic refolder's mean-call slots are its literal free Symbol
        # conditions. Refuse a different positional convention rather than
        # silently assigning canonical source arguments to that head.
        actual_arguments = tuple(value for value in expression.given
                                 if isinstance(value, sp.Symbol))
        if (definition.kind != "mean" or expression.over
                or definition.target != sp.Symbol(source.outcome, real=True)
                or definition.free != given
                or actual_arguments != given
                or definition.fixed != ((event.lhs, event.rhs),)):
            raise SelectedSourceUnsupported(
                "regression definition has wrong outcome/event/given scope")
        return source.regression
    # The ordinary named constructor also declares fZ. It is not interpreted as
    # a probability or silently discarded if it survives in the supplied IR.
    if (isinstance(expression, tuple) and len(expression) == 2
            and expression[0] == "marginal" and isinstance(expression[1], tuple)
            and tuple(_symbol(value) for value in expression[1]) == given):
        return None
    raise SelectedSourceUnsupported("alias has no supported current-P typed source definition")


def bind_selected_source(source: SelectedSource | SelectedProgram,
                         nuisances: tuple[dsl.Nuisance, ...]) -> SelectedBindings:
    """Snapshot meanings from supplied declarations, never a global registry."""
    if not isinstance(nuisances, tuple):
        raise SelectedSourceUnsupported("supply a frozen tuple of actual nuisance declarations")
    aliases: list[_Alias] = []
    seen: dict[str, _Alias] = {}
    for nuisance in nuisances:
        if not isinstance(nuisance, dsl.Nuisance):
            raise SelectedSourceUnsupported(
                "aliases must be actual current-P DSL Nuisance declarations")
        # Both spellings are associated with THIS declaration by the
        # compiler/refolder, not guessed from a mathematical-looking head name.
        heads = tuple(sorted({nuisance._atom_func.__name__, _safe_funcname(nuisance.name)}))
        if isinstance(source, SelectedProgram):
            matches = []
            for _, leaf in source.leaves:
                try:
                    matches.append((leaf.given, _definition(leaf, nuisance)))
                except SelectedSourceUnsupported:
                    continue
            if not matches or any(match != matches[0] for match in matches):
                raise SelectedSourceUnsupported("alias has no unique original selected-leaf definition")
            arguments, definition = matches[0]
        else:
            arguments, definition = source.given, _definition(source, nuisance)
        alias = _Alias(heads, arguments, definition)
        for head in heads:
            if head in seen and (seen[head].arguments, seen[head].definition) != (
                    alias.arguments, alias.definition):
                raise SelectedSourceUnsupported(
                    f"conflicting actual definitions for alias {head!r}")
            seen[head] = alias
        aliases.append(alias)
    return SelectedBindings(source, tuple(aliases))


def _alias(view: SelectedBindings, node: Nuisance) -> _Alias:
    found = [alias for alias in view.aliases if node.name in alias.heads]
    if not found or found[0].definition is None:
        raise SelectedSourceUnsupported(f"unbound or unsupported source alias {node.name!r}")
    alias = found[0]
    if node.args != tuple(Obs(name) for name in alias.arguments):
        raise SelectedSourceUnsupported(f"alias {node.name!r} has wrong argument scope/order")
    return alias


def _is_propensity(view: SelectedBindings, node: IRNode) -> bool:
    meaning = _alias(view, node).definition if isinstance(node, Nuisance) else node
    sources = [leaf for _, leaf in view.source.leaves] if isinstance(view.source, SelectedProgram) else [view.source]
    return any(meaning == source.propensity for source in sources)


def validate_selected_ir(view: SelectedBindings, node: IRNode) -> None:
    """Fail before CoordMap's opaque-function fallbacks; this is not a proof."""
    source = view.source
    sources = [leaf for _, leaf in source.leaves] if isinstance(source, SelectedProgram) else [source]
    if isinstance(node, Nuisance):
        _alias(view, node)
        return
    if isinstance(node, ScalarParam):
        if node.name not in {source.scalar, *(leaf.scalar for leaf in sources)}:
            raise SelectedSourceUnsupported(f"unknown source scalar {node.name!r}")
        return
    if isinstance(node, Obs):
        if node.name not in source.observation:
            raise SelectedSourceUnsupported(f"undeclared observation {node.name!r}")
        return
    if isinstance(node, EventCondExp):
        if not any(node == leaf.regression for leaf in sources):
            raise SelectedSourceUnsupported(
                "event conditional has wrong source/outcome/event/given")
        return
    if isinstance(node, CondExp):
        if not any(node in (leaf.propensity, leaf.numerator) for leaf in sources):
            raise SelectedSourceUnsupported(
                "conditional kernel is outside the selected source scope")
        return
    if isinstance(node, Indicator):
        if not any(node == leaf.event for leaf in sources):
            raise SelectedSourceUnsupported("indicator is not the original selected event")
        return
    if not isinstance(node, (Const, Add, Mul, Pow, Expectation)):
        raise SelectedSourceUnsupported(f"unsupported selected-source IR {type(node).__name__}")
    if isinstance(node, Pow) and node.exp < 0:
        if node.exp not in {-1, -2} or not _is_propensity(view, node.base):
            raise SelectedSourceUnsupported("inverse lacks the original propensity-domain binding")
    for child in node.children():
        validate_selected_ir(view, child)


def selected_ir_view(view: SelectedBindings, node: IRNode) -> IRNode:
    """The selected-IR form of an actual node; raw counting IR is normalized.

    Compact selected IR is returned unchanged. Raw counting IR passes through
    the symbolic (not Lean-proved) normalization in :mod:`.selected_raw_normalization`, whose
    provenance the pipeline records separately; it is never Lean-proved.
    """
    from .selected_raw_normalization import normalize_selected_raw

    return normalize_selected_raw(view, node).node


def _source_coords(source: SelectedSource | SelectedProgram, measure: str) -> CoordMap:
    sources = [leaf for _, leaf in source.leaves] if isinstance(source, SelectedProgram) else [source]
    sigma = {leaf.given: f"(MeasurableSpace.comap {lean_name(leaf.given[0])} "
             "(inferInstance : MeasurableSpace ℝ))" for leaf in sources if len(leaf.given) == 1}
    coords = CoordMap(sigma=sigma)

    def conditional(node: CondExp, omega: str) -> str:
        inner = omega + "'"
        body = lean_expr(node.body, omega=inner, coords=coords)
        given = coords.render_sigma(node.given, inner)
        return f"((({measure})[fun {inner} => {body} | {given}]) {omega})"

    def selected(node: EventCondExp, omega: str) -> str:
        found = [leaf for leaf in sources if node == leaf.regression]
        if not found:
            raise SelectedSourceUnsupported("event renderer received an unbound selected source")
        leaf = found[0]
        return f"({conditional(leaf.numerator, omega)} / {conditional(leaf.propensity, omega)})"

    coords.condexp, coords.event = conditional, selected
    return coords


def selected_source_term(source: SelectedSource | SelectedProgram, measure: str = "Q") -> str:
    """Original source expression; takes no candidate, derivative or alias view."""
    if isinstance(source, SelectedProgram):
        definitions = dict(source.program.definitions)
        leaves = dict(source.leaves)

        def render(node: Node) -> str:
            if node.op == "ref":
                return render(definitions[node.name])
            if node in leaves:
                return selected_source_term(leaves[node], measure)
            if node.op == "const":
                return lean_expr(Const(node.value))
            operator = {"add": " + ", "sub": " - ", "mul": " * "}[node.op]
            return "(" + operator.join(render(child) for child in node.args) + ")"

        return render(source.program.body)
    mean = lean_expr(source.regression, coords=_source_coords(source, measure))
    return f"(∫ ω, {mean} ∂({measure}))"


def render_selected_ir(view: SelectedBindings, node: IRNode, *, omega: str = "ω") -> str:
    """Render the actual supplied IR, with every alias bound to its source."""
    validate_selected_ir(view, node)
    coords = _source_coords(view.source, "P")
    for alias in view.aliases:
        if alias.definition is not None:
            template = lean_expr(alias.definition, omega="ξ", coords=coords).replace("ξ", "{o}")
            for head in alias.heads:
                coords.nuisance[head] = template
    coords.param[view.source.scalar] = selected_source_term(view.source, "P")
    if isinstance(view.source, SelectedProgram):
        for _, leaf in view.source.leaves:
            coords.param[leaf.scalar] = selected_source_term(leaf, "P")
    return lean_expr(node, omega=omega, coords=coords)


def _validate_selected_bindings(view: SelectedBindings) -> None:
    """Check the frozen interpretation, including explicitly constructed views."""
    if (not isinstance(view, SelectedBindings) or not isinstance(view.source, (SelectedSource, SelectedProgram))
            or not isinstance(view.aliases, tuple)):
        raise SelectedSourceUnsupported("supply immutable selected bindings from actual declarations")
    seen: dict[str, IRNode | None] = {}
    leaves = [leaf for _, leaf in view.source.leaves] if isinstance(view.source, SelectedProgram) else [view.source]
    for alias in view.aliases:
        if (not isinstance(alias, _Alias) or not isinstance(alias.heads, tuple)
                or not alias.heads or any(not isinstance(head, str) for head in alias.heads)
                or not isinstance(alias.arguments, tuple) or not any(alias.arguments == leaf.given for leaf in leaves)):
            raise SelectedSourceUnsupported("selected bindings have invalid frozen alias scope")
        if alias.definition is not None and not any(alias.definition in (leaf.propensity, leaf.regression) for leaf in leaves):
            raise SelectedSourceUnsupported("selected alias lacks its original source definition")
        for head in alias.heads:
            if head in seen and seen[head] != alias.definition:
                raise SelectedSourceUnsupported("conflicting actual definitions in selected bindings")
            seen[head] = alias.definition


def selected_requires_binary(bindings: SelectedBindings, *nodes: IRNode) -> bool:
    """Whether actual IR uses raw R rather than the original event 1{R=1}.

    Supported conditional atoms and definition-backed aliases already denote
    the event-selected source. Their internal indicator coordinate does not
    add a binary-support premise. This detects a domain obligation, never
    equality to a proposed gradient. Validate every node before short-circuiting.
    """
    _validate_selected_bindings(bindings)
    if not nodes or any(not isinstance(node, IRNode) for node in nodes):
        raise SelectedSourceUnsupported("supply actual selected-source IR nodes")
    for node in nodes:
        validate_selected_ir(bindings, node)

    def raw_indicator(node: IRNode) -> bool:
        if isinstance(node, (Indicator, CondExp, EventCondExp, Nuisance, ScalarParam)):
            return False
        if isinstance(node, Obs):
            leaves = [leaf for _, leaf in bindings.source.leaves] if isinstance(bindings.source, SelectedProgram) else [bindings.source]
            return any(node.name == leaf.indicator for leaf in leaves)
        return any(raw_indicator(child) for child in node.children())

    return any(raw_indicator(node) for node in nodes)


def _bounded_path_statement(two_clause: str, source: "SelectedSource | SelectedProgram",
                            args: str) -> str:
    """Append the bounded-score path-class clause to the two-clause statement.

    The functional is the ORIGINAL selected source at an arbitrary measure; no
    regularity premise is added, because the affine-path clause of this family
    asks nothing per score beyond the score itself.
    """
    from .bounded_path_contract import bounded_path_clause, bridged_statement

    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    return bridged_statement(two_clause, bounded_path_clause(
        f"fun Q : Measure Ω => {selected_source_term(source, 'Q')}",
        f"(deriv {args} {top})", f"(candidate {args}).toL2ZeroMean"))


#: The routes whose certificates these contracts are rendered for; the contracts
#: spell names by the same map as the certificate of the route that carries them.
_FULL_ROUTE = "expression_target_derivative_full_tangent"
_CORE_ROUTE = "selected_composition_core"


def selected_target_derivative_contract(
    spec: ProblemSpec, candidate: IRNode, derivative: IRNode | None,
    bindings: SelectedBindings, *, bridged: bool = True,
) -> TargetDerivativeContract:
    """The full contract, spelled for the opt-in source-derivative certificate."""
    with naming_scope(_FULL_ROUTE):
        return _selected_target_derivative_contract(
            spec, candidate, derivative, bindings, bridged=bridged)


def _selected_target_derivative_contract(
    spec: ProblemSpec, candidate: IRNode, derivative: IRNode | None,
    bindings: SelectedBindings, *, bridged: bool = True,
) -> TargetDerivativeContract:
    """Reconstruct the full source proposition and four external IR bindings.

    The caller supplies the actual immutable declaration snapshot and a
    separately retained compiler derivative. No registry, derivation, proposed
    proof, source-gradient formula or proposition string is consulted. Sharing
    the source/IR renderers supplies denotations, not a proof of their equality.
    """
    from .routes import TargetDerivativeContract

    source = selected_source_for(spec)
    _validate_selected_bindings(bindings)
    if bindings.source != source:
        raise SelectedSourceUnsupported("selected bindings do not belong to the supplied source")
    if derivative is None:
        raise SelectedSourceUnsupported("a separately retained compiled derivative is required")
    candidate = selected_ir_view(bindings, candidate)
    derivative = selected_ir_view(bindings, derivative)
    if isinstance(source, SelectedProgram):
        return _selected_program_contract(spec, candidate, derivative, bindings,
                                          bridged=bridged)
    if len(source.given) != 1:
        raise SelectedSourceUnsupported("this selected contract requires one conditioning coordinate")
    binary = selected_requires_binary(bindings, candidate, derivative)
    coord = lean_names(sorted(source.observation))
    indicator, outcome = lean_name(source.indicator), lean_name(source.outcome)
    given = lean_name(source.given[0])
    event = render_selected_ir(bindings, source.event)
    denominator = render_selected_ir(bindings, source.propensity)
    raw = f"(fun ω => {render_selected_ir(bindings, candidate)})"
    retained = f"(fun ω => {render_selected_ir(bindings, derivative)})"
    prefix = ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) "
              f"[IsProbabilityMeasure P] ({coord} : Ω → ℝ)")
    regularity = (f"\n    (hR : Measurable {indicator}) (hZ : Measurable {given})"
                  + (f"\n    (hbinary : ∀ ω, {indicator} ω = 0 ∨ {indicator} ω = 1)"
                     if binary else "")
                  + f"\n    (hIg : Integrable (fun ω => {event} * {outcome} ω) P)"
                  + "\n    (ε : ℝ) (hε : 0 < ε)"
                  + f" (hD : ∀ᵐ ω ∂P, ε ≤ {denominator})"
                  + f"\n    (hh : MemLp (hRepr P {coord}) 2 P)")
    args = (f"P {coord} hR hZ" + (" hbinary" if binary else "")
            + " hIg ε hε hD hh")
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    curve = selected_source_term(source, "AutoEIF.PsiDeriv.affinePath P s t")
    expected = (
        prefix + regularity + ",\n"
        f"  Pathwise.IsEfficientInfluenceFunction P {top}\n"
        f"    (deriv {args} {top}) (candidate {args}).toL2ZeroMean ∧\n"
        f"  ∀ (g : ↥{top}) (s : Ω → ℝ)\n"
        "    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)\n"
        "    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)\n"
        "    (hmeas : Measurable s) (hintegrable : Integrable s P)\n"
        "    (hzero : ∫ ω, s ω ∂P = 0),\n"
        "    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧\n"
        "    (∀ t : ℝ, |t| < 1 / cM →\n"
        "      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧\n"
        "      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧\n"
        f"    HasDerivAt (fun t => {curve})\n"
        f"      (deriv {args} {top} g) 0"
    )
    if bridged:
        expected = _bounded_path_statement(expected, source, args)
    external_bindings = (
        prefix + regularity + f",\n  (candidate {args}).raw = {raw}",
        prefix + regularity + " (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        + f"  deriv {args} T = (_root_.innerSL ℝ (hh.toLp (hRepr P {coord}))).comp\n"
        + "      ((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        prefix + f",\n  hRepr P {coord} = {retained}",
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
        f"  psiFun Q {coord} = {selected_source_term(source, 'Q')}",
    )
    return TargetDerivativeContract(expected, external_bindings, ("psiFun",))


def selected_program_domain(bindings: SelectedBindings, candidate: IRNode,
                            derivative: IRNode) -> tuple[str, str, str, str, str]:
    """Source-derived regularity binders; never candidate-equality hypotheses."""
    _validate_selected_bindings(bindings)
    source = bindings.source
    if not isinstance(source, SelectedProgram):
        raise SelectedSourceUnsupported("a selected TargetProgram is required")
    binary = selected_requires_binary(bindings, candidate, derivative)
    coord = lean_names(sorted(source.observation))
    base = f"(P : Measure Ω) [IsProbabilityMeasure P] ({coord} : Ω → ℝ)"
    regularity, arguments = "", f"P {coord}"
    for i, (_, leaf) in enumerate(source.leaves):
        event = render_selected_ir(bindings, leaf.event)
        denominator = render_selected_ir(bindings, leaf.propensity)
        indicator, outcome = lean_name(leaf.indicator), lean_name(leaf.outcome)
        regularity += (f"\n    (hR_{i} : Measurable {indicator})"
                       f" (hZ_{i} : Measurable {lean_name(leaf.given[0])})")
        arguments += f" hR_{i} hZ_{i}"
        if binary:
            regularity += (f"\n    (hbinary_{i} : ∀ ω, {indicator} ω = 0 ∨ {indicator} ω = 1)")
            arguments += f" hbinary_{i}"
        regularity += (f"\n    (hIg_{i} : Integrable (fun ω => {event} * {outcome} ω) P)"
                       f"\n    (ε_{i} : ℝ) (hε_{i} : 0 < ε_{i})"
                       f" (hD_{i} : ∀ᵐ ω ∂P, ε_{i} ≤ {denominator})")
        arguments += f" hIg_{i} ε_{i} hε_{i} hD_{i}"
    signature = base + regularity + f"\n    (hh : MemLp (hRepr P {coord}) 2 P)"
    return base, regularity, arguments, signature, arguments + " hh"


def _selected_program_contract(spec: ProblemSpec, candidate: IRNode, derivative: IRNode,
                               bindings: SelectedBindings, *,
                               bridged: bool = True) -> TargetDerivativeContract:
    from .routes import TargetDerivativeContract

    source = bindings.source
    assert isinstance(source, SelectedProgram)
    base, regularity, _, _, args = selected_program_domain(bindings, candidate, derivative)
    coord = lean_names(sorted(source.observation))
    prefix = "∀ {Ω : Type*} [MeasurableSpace Ω] " + base
    hypotheses = regularity + f"\n    (hh : MemLp (hRepr P {coord}) 2 P)"
    top = "(⊤ : Submodule ℝ ↥(L2ZeroMean P))"
    curve = selected_source_term(source, "AutoEIF.PsiDeriv.affinePath P s t")
    expected = (prefix + hypotheses + ",\n"
        f"  Pathwise.IsEfficientInfluenceFunction P {top}\n"
        f"    (deriv {args} {top}) (candidate {args}).toL2ZeroMean ∧\n"
        f"  ∀ (g : ↥{top}) (s : Ω → ℝ)\n"
        "    (hrep : (((g : ↥(L2ZeroMean P)) : Lp ℝ 2 P) : Ω → ℝ) =ᵐ[P] s)\n"
        "    (cM : ℝ) (hpositive : 0 < cM) (hbound : ∀ ω, |s ω| ≤ cM)\n"
        "    (hmeas : Measurable s) (hintegrable : Integrable s P)\n"
        "    (hzero : ∫ ω, s ω ∂P = 0),\n"
        "    AutoEIF.PsiDeriv.affinePath P s 0 = P ∧ 0 < 1 / cM ∧\n"
        "    (∀ t : ℝ, |t| < 1 / cM →\n"
        "      IsProbabilityMeasure (AutoEIF.PsiDeriv.affinePath P s t) ∧\n"
        "      Measure.AbsolutelyContinuous (AutoEIF.PsiDeriv.affinePath P s t) P) ∧\n"
        f"    HasDerivAt (fun t => {curve}) (deriv {args} {top} g) 0")
    if bridged:
        expected = _bounded_path_statement(expected, source, args)
    external = (
        prefix + hypotheses + f",\n  (candidate {args}).raw = (fun ω => {render_selected_ir(bindings, candidate)})",
        prefix + hypotheses + " (T : Submodule ℝ ↥(L2ZeroMean P)),\n"
        + f"  deriv {args} T = (_root_.innerSL ℝ (hh.toLp (hRepr P {coord}))).comp\n"
        + "      ((L2ZeroMean P).subtypeL.comp T.subtypeL)",
        prefix + f",\n  hRepr P {coord} = (fun ω => {render_selected_ir(bindings, derivative)})",
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
        f"  psiFun Q {coord} = {selected_source_term(source, 'Q')}",
    )
    return TargetDerivativeContract(expected, external, ("psiFun",))


def selected_core_contract(
    spec: ProblemSpec, candidate: IRNode, derivative: IRNode | None,
    bindings: SelectedBindings,
) -> TargetDerivativeContract:
    """The mandatory core statement and its three external IR bindings.

    Reconstructed from the same frozen inputs as the stronger contract: the
    EIF clause relative to the separately retained compiled derivative, plus
    the candidate, derivative-map and retained-derivative equations. The
    source-functional equation and the source-path derivative clause belong to
    the target-derivative certificate and are absent here.
    """
    from .routes import TargetDerivativeContract

    with naming_scope(_CORE_ROUTE):
        full = _selected_target_derivative_contract(spec, candidate, derivative, bindings,
                                                    bridged=False)
    marker = " ∧\n  ∀ (g : "
    if full.expected_type.count(marker) != 1 or len(full.bindings) != 4:
        raise SelectedSourceUnsupported("selected contract has an unexpected statement shape")
    return TargetDerivativeContract(full.expected_type.split(marker)[0], full.bindings[:3], ())
