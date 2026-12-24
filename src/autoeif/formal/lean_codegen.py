"""Deterministic canonical-IR → Lean source generation.

The Lean term for the candidate is rendered **from the IR**, never retyped by
hand. That is the whole point: the expression the report shows, the expression
the numerical verifier stress-tests, and the expression inside the Lean theorem
are all renderings of one canonical node, and the certificate quotes that
node's hash.

Generation is deterministic — same IR in, byte-identical Lean out — so a
certificate can be regenerated and rechecked independently.
"""
from __future__ import annotations

from fractions import Fraction

from ..ir import (
    Add,
    BoundVar,
    CondExp,
    Const,
    Density,
    EventCondExp,
    Exp,
    Expectation,
    Indicator,
    IRNode,
    ModifiedMeasureIntegral,
    Mul,
    Nuisance,
    Obs,
    Pow,
    RawBound,
    RawDensity,
    RawIntegral,
    ScalarParam,
    Select,
    Step,
    StieltjesIntegral,
    StrictStep,
    candidate_hash,
    serialize,
)
from .lean_names import lean_function_name, lean_name


class RouteRefusal(Exception):
    """A proof route declines THIS candidate before any proof exists.

    Raised by a route's request-side contract or generator when the checked
    candidate is outside what the route can state or render: an IR node it has
    no Lean spelling for, a denominator of a form its proof does not cover. It is
    raised only while the artifact is being built, never by Lean, a numerical
    layer or the output gate, so no verdict has been decided yet. The pipeline
    reports it as the ordinary "no proof route for this candidate" outcome
    (:attr:`autoeif.pipeline.PipelineResult.route_unsupported_reason`), never as
    a certificate and never as a crash.

    ``code`` is a stable upper-case slug naming the exact refusal and ``summary``
    is a candidate-free sentence for the report; the exception MESSAGE is for
    developers and may quote the candidate, so the pipeline never prints it.
    """

    code = "ROUTE_REFUSED_CANDIDATE"
    summary = "the proof route cannot render this candidate"

    def __init__(self, message: str = "", *, code: "str | None" = None,
                 summary: "str | None" = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        if summary is not None:
            self.summary = summary


class LeanRenderError(RouteRefusal):
    """The IR contains a node with no Lean rendering."""

    code = "LEAN_RENDER_UNSUPPORTED"
    summary = "the candidate contains a construct the proof route has no Lean rendering for"


class DenominatorFormUnsupported(RouteRefusal, ValueError):
    """A denominator of the candidate is outside the form a route's proof covers.

    Raised by the incremental-propensity generators, whose proofs rewrite every
    denominator to a constant multiple of a product of powers of ``D = δπ + 1 − π``
    and assume no positivity of ``π``. A candidate that divides by ``π``, ``1 − π``
    or any other function of the propensity can equal the prelude's candidate only
    where ``π`` is in ``(0, 1)``, so it is not proved. (Also a ``ValueError``.)
    """

    code = "DENOMINATOR_FORM_UNSUPPORTED"
    summary = "a denominator of the candidate is outside the form the proof route covers"


def _rat(v: Fraction) -> str:
    if v.denominator == 1:
        return f"({v.numerator} : ℝ)"
    return f"(({v.numerator} : ℝ) / ({v.denominator} : ℝ))"


class CoordMap:
    """How IR atoms are spelled in a particular Lean formalisation.

    The default renders an observation coordinate as a function applied to the
    observation (``Y ω``), which suits a generated file that takes the
    coordinates as variables. Adapting to an existing StatLean model instead
    means spelling coordinates as that model's field accessors — for
    ``MARObs X`` the outcome is ``o.ry``, the indicator ``ind o.r``, the
    covariate ``o.x`` — so the mapping is a parameter rather than hard-coded.
    """

    def __init__(self, obs=None, nuisance=None, param=None, indicator_eq=None,
                 sigma=None, density=None, event=None, condexp=None, integral=None,
                 measure=None):
        self.obs = obs or {}
        # Optional: how raw counting IR (``RawIntegral``/``RawDensity``/
        # ``RawBound``) is spelled. ``None`` keeps it
        # unrenderable. A route that supplies it binds the
        # density head it renders by a hypothesis in its theorem -- see the DAG
        # block-projection route, which spells a counting integral as a `tsum`
        # and the joint pmf `f` as a function parameter tied to `P` by `hpmf`.
        self.raw = None
        # Optional: how a REGISTERED measure on the time axis (``StieltjesIntegral``)
        # is spelled, by measure name -- e.g. ``{"Lambda": "Λ"}``. ``None`` keeps
        # the node unrenderable. A route that supplies it binds the measure in its
        # theorem (the Cox score-operator route: the baseline-hazard measure of
        # van der Vaart's model, with ``Registered.origin`` placing it on [0, ∞)).
        self.measure = dict(measure or {})
        # Optional: how a conditional expectation given COORDINATES (``CondExp``)
        # is spelled. ``None`` (the default) keeps the literal reading, Mathlib's
        # ``condExp`` applied to the observation. A route that supplies it states,
        # in its theorem, the hypothesis that makes its spelling that conditional
        # expectation almost surely -- see the continuous shifted-policy route,
        # which spells E[Y | σ(A, L)] as the regression `m (A ω) (L ω)` bound by the
        # law's `nuis : P[Y | mSub] =ᵐ m(A, L)`.
        self.condexp = condexp
        # Optional: how an integral against a MODIFIED measure
        # (``ModifiedMeasureIntegral``) is spelled. ``None`` keeps it
        # unrenderable. A route that supplies it checks the node's whole
        # structure -- the law it redraws from, the shifts, the held coordinates,
        # the integrand -- before naming the prelude definition it denotes (the
        # shifted-policy route's `target`, the very iterated integral).
        self.integral = integral
        # Optional: how a conditional expectation at a FIXED event is spelled
        # (``EventCondExp``). ``None`` keeps it unrenderable. A route that
        # supplies it states, in its theorem, the hypothesis that makes the
        # spelling the conditional expectation -- see the modified-treatment-
        # policy route, which spells E[Y | A = a, L = l] as the regression
        # table `m a l` bound by the law's `hnuis`.
        self.event = event
        # Optional: how a marginal density at a point is spelled. ``None`` (the
        # default) keeps `Density` unrenderable. A route that supplies this
        # takes on the obligation of stating, in its theorem, the hypotheses
        # under which its spelling IS the density -- see the scalar
        # estimating-equation route, which spells it as the derivative of the
        # CDF and binds that derivative by a `HasDerivAt` hypothesis.
        self.density = density
        self.nuisance = nuisance or {}
        self.param = param or {}
        # Optional: render Indicator(target, 1) specially (e.g. `ind o.r`)
        # instead of as an `if … then 1 else 0`.
        self.indicator_eq = indicator_eq or {}
        # Optional: how a tuple of conditioning coordinates spells its
        # sub-sigma-algebra. Keyed by the sorted coordinate tuple. An adapter
        # for an existing StatLean model supplies its own measurable-space
        # term; the default below generates one by comap.
        self.sigma = dict(sigma or {})

    def render_obs(self, name: str, omega: str) -> str:
        tmpl = self.obs.get(name)
        return tmpl.format(o=omega) if tmpl else f"({lean_name(name)} {omega})"

    def render_nuisance(self, name: str, args, omega: str) -> str:
        tmpl = self.nuisance.get(name)
        if tmpl:
            return tmpl.format(o=omega, args=" ".join(args))
        joined = " ".join(args)
        return f"({lean_function_name(name)}{' ' + joined if joined else ''})"

    def render_param(self, name: str) -> str:
        return self.param.get(name, f"({lean_function_name(name)})")

    def render_indicator(self, target_name, value, omega: str):
        tmpl = self.indicator_eq.get((target_name, value))
        return tmpl.format(o=omega) if tmpl else None

    def render_sigma(self, given, binder: str) -> str:
        """The sub-sigma-algebra generated by the conditioning coordinates.

        `sigma(Z, W)` is `MeasurableSpace.comap (fun x => (Z x, W x))`, the
        pullback of the Borel structure along the coordinate map — which is the
        definition of "generated by those coordinates", not an approximation of
        it. Rendering it as a comap rather than as a supremum of single-
        coordinate comaps matters: the supremum would be the same sigma-algebra
        but Mathlib's `condExp` lemmas are stated against a single
        `MeasurableSpace`, and the comap is the form that discharges
        `m ≤ m₀` by `Measurable.comap_le`.
        """
        key = tuple(given)
        if key in self.sigma:
            return self.sigma[key]
        parts = [self.render_obs(c, binder) for c in key]
        body = parts[0] if len(parts) == 1 else "(" + ", ".join(parts) + ")"
        return f"(MeasurableSpace.comap (fun {binder} => {body}) inferInstance)"


DEFAULT_COORDS = CoordMap()


def lean_expr(node: IRNode, *, omega: str = "ω", coords: CoordMap = DEFAULT_COORDS,
              bvar: "str | None" = None) -> str:
    """Render an IR node as a Lean real-valued term in the observation ``omega``.

    Expectations render as Bochner integrals against the ambient measure ``P``.
    ``bvar`` is the Lean name of the enclosing Stieltjes integral's variable, the
    spelling of :class:`~autoeif.ir.BoundVar` inside that integrand.
    """
    rec = lambda n, w=omega: lean_expr(n, omega=w, coords=coords, bvar=bvar)  # noqa: E731
    if isinstance(node, BoundVar):
        if bvar is None:
            raise LeanRenderError("an integration variable outside the Stieltjes integral "
                                  "that binds it has no Lean rendering")
        return bvar
    if isinstance(node, StieltjesIntegral):
        meas = coords.measure.get(node.measure)
        if meas is None:
            raise LeanRenderError(
                f"no Lean spelling for the registered measure {node.measure!r}: a route "
                f"that renders a Stieltjes integral names the measure it binds")
        # One variable name suffices: a Stieltjes integrand contains no second
        # Stieltjes integral (the IR refuses it), so `t` cannot be shadowed, and the
        # observation binder and every coordinate spelling are different names.
        var = "t"
        body = lean_expr(node.integrand, omega=omega, coords=coords, bvar=var)
        dom = (f"Set.Ici {rec(node.lower)}" if node.upper is None
               else f"Set.Icc {rec(node.lower)} {rec(node.upper)}")
        return f"(∫ {var} in {dom}, {body} ∂{meas})"
    if isinstance(node, Const):
        return _rat(node.value)
    if isinstance(node, Obs):
        return coords.render_obs(node.name, omega)
    if isinstance(node, ScalarParam):
        return coords.render_param(node.name)
    if isinstance(node, Nuisance):
        return coords.render_nuisance(node.name, [rec(a) for a in node.args], omega)
    if isinstance(node, Indicator):
        if isinstance(node.target, Obs):
            special = coords.render_indicator(node.target.name, node.value, omega)
            if special is not None:
                return special
        tgt = rec(node.target)
        return f"(if {tgt} = {_rat(node.value)} then (1 : ℝ) else (0 : ℝ))"
    if isinstance(node, Exp):
        return f"(Real.exp {rec(node.arg)})"
    if isinstance(node, Step):
        # `1{arg >= 0}`. Rendered as a branch rather than `Set.indicator` so it
        # is an ordinary real-valued term that `ring` can treat as an atom on
        # both sides of an equation; the measurability it would otherwise need
        # is carried by the MemLp hypothesis instead.
        return f"(if (0 : ℝ) ≤ {rec(node.arg)} then (1 : ℝ) else (0 : ℝ))"
    if isinstance(node, Select):
        # Lean's lattice `max`/`min` on ℝ, folded left. `max a b` is the term
        # `AutoEIF.SelectedMaximum.plugIn` unfolds to, so a selector route can
        # reconcile the two by `rfl`-level unfolding rather than a lemma.
        fn = "max" if node.op == "max" else "min"
        acc = rec(node.args[0])
        for a in node.args[1:]:
            acc = f"({fn} {acc} {rec(a)})"
        return acc
    if isinstance(node, StrictStep):
        # `1{arg > 0}`: the strict convention, rendered with `<` so it is a
        # different term from Step's `≤`. Without a rendering, a candidate
        # carrying it could not reach the kernel at all; with one, the kernel
        # decides whether it equals the declared representer (it does not when
        # the tie event has positive probability).
        return f"(if (0 : ℝ) < {rec(node.arg)} then (1 : ℝ) else (0 : ℝ))"
    if isinstance(node, Expectation):
        # Fresh binder so a nested expectation cannot capture the outer one.
        return f"(∫ {omega}', {rec(node.body, omega + chr(39))} ∂P)"
    if isinstance(node, CondExp) and coords.condexp is not None:
        return coords.condexp(node, omega)
    if isinstance(node, CondExp):
        # `E_P[body | sigma(given)]` is a FUNCTION; the Lean term is Mathlib's
        # `condExp` APPLIED to the current observation. Dropping the
        # application would silently render a function where the surrounding
        # expression expects a real number — and Lean would report a type
        # error only if the surrounding context happened to be rigid, which is
        # not a guarantee worth relying on.
        #
        # The body gets a fresh binder, as `Expectation` does, because it is
        # integrated; the comap lambda gets its own binder of the same name,
        # which cannot capture anything since the two lambdas are disjoint.
        inner = omega + chr(39)
        sigma = coords.render_sigma(node.given, inner)
        return (f"((P[fun {inner} => {rec(node.body, inner)} | {sigma}]) "
                f"{omega})")
    if isinstance(node, Add):
        return "(" + " + ".join(rec(a) for a in node.args) + ")"
    if isinstance(node, Mul):
        return "(" + " * ".join(rec(a) for a in node.args) + ")"
    if isinstance(node, Pow):
        base = rec(node.base)
        if node.exp == -1:
            return f"({base})⁻¹"
        if node.exp < 0:
            return f"(({base}) ^ ({node.exp} : ℤ))"
        return f"(({base}) ^ ({node.exp} : ℕ))"
    if isinstance(node, EventCondExp) and coords.event is not None:
        return coords.event(node, omega)
    if (isinstance(node, (RawIntegral, RawDensity, RawBound))
            and getattr(coords, "raw", None) is not None):
        return coords.raw(node, omega)
    if isinstance(node, ModifiedMeasureIntegral) and coords.integral is not None:
        return coords.integral(node, omega)
    if isinstance(node, Density) and coords.density is not None:
        return coords.density(node.coord, rec(node.at), omega)
    if isinstance(node, Density):
        raise LeanRenderError(
            f"no Lean rendering for a marginal density at a point ({node}): no "
            f"proof route reaches this node, and rendering it as an opaque "
            f"function would hide the density-positivity hypothesis the "
            f"functional needs",
            code="LEAN_RENDER_UNSUPPORTED_MARGINAL_DENSITY_AT_POINT",
            summary="the candidate contains a marginal density at a point, which no proof "
                    "route renders (an opaque spelling would hide the density-positivity "
                    "hypothesis the functional needs)",
        )
    raise LeanRenderError(
        f"no Lean rendering for {type(node).__name__}: {node}",
        code="LEAN_RENDER_UNSUPPORTED_" + type(node).__name__.upper(),
        summary=f"the candidate contains a node of type {type(node).__name__} that the "
                f"proof route has no Lean rendering for",
    )


def lean_lambda(node: IRNode, *, binder: str = "ω",
                coords: CoordMap = DEFAULT_COORDS) -> str:
    """Render the candidate as ``fun ω => …``, or ``fun _ => …`` if constant."""
    body = lean_expr(node, omega=binder, coords=coords)
    used = binder if binder in body else "_"
    return f"fun {used} => {body}"


def provenance_block(node: IRNode, *, estimand: str, model: str, route: str,
                     statlean_rev: str) -> str:
    """A provenance block naming the candidate this artifact was made for.

    NOT a binding: the kernel never reads a comment. Its absence is
    conclusive — `verify_bundle.sh` refuses a certificate that does not
    carry the hash — and its presence says only which candidate the file
    was generated for.
    """
    return "\n".join([
        "/-",
        "  AUTOMATICALLY GENERATED BY AutoEIF — DO NOT EDIT BY HAND.",
        "",
        f"  Estimand      : {estimand}",
        f"  Model         : {model}",
        f"  Proof route   : {route}",
        f"  StatLean rev  : {statlean_rev}",
        "",
        "  Canonical candidate (IR S-expression):",
        f"    {serialize(node)}",
        "",
        f"  Candidate hash (SHA-256): {candidate_hash(node)}",
        "",
        "  The Lean term below is RENDERED from the canonical IR above rather",
        "  than transcribed, so the two were produced together by one generator",
        "  in one run. This records how the file was made; it is a comment and",
        "  the kernel never reads it.",
        "",
        "  What ties the definition to the term above is the structural binding",
        "  the audit elaborates OUTSIDE this artifact, where the route supplies",
        "  one. The report records whether that happened, as `candidate_bound`.",
        "-/",
    ])
