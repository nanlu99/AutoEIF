"""Typed bridge for an explicitly selected univariate dominated derivation.

The source is the existing raw integral IR, including its creation-time density
declarations. The representer comes from differentiating that source, before a
candidate is formed. Neither source text nor hashes execute or authorize meaning.
"""
from __future__ import annotations

from dataclasses import dataclass

from .density_binding import DensityBinding
from .ir import (
    Add,
    Const,
    Density,
    Expectation,
    IRNode,
    Mul,
    Obs,
    Pow,
    RawBound,
    RawDensity,
    RawIntegral,
    candidate_hash,
)


def source_integrand(source: RawIntegral, coordinate: str) -> IRNode:
    """Re-express the single bound coordinate without losing density meaning."""
    if (not isinstance(source, RawIntegral) or source.coordinate != coordinate
            or source.reference_measure != "Lebesgue"
            or source.lower is not None or source.upper is not None
            or source.finite_domain is not None):
        raise ValueError("density-functional source needs one full Lebesgue coordinate")

    def visit(node: IRNode) -> IRNode:
        if isinstance(node, Const):
            return node
        if isinstance(node, RawBound):
            if (node.binder, node.coordinate) != (source.binder, coordinate):
                raise ValueError("density-functional source has a foreign coordinate binder")
            return Obs(coordinate)
        if isinstance(node, RawDensity):
            binding, joint = node.binding, node.source_binding
            if (binding.coordinates != (coordinate,) or joint.coordinates != (coordinate,)
                    or binding.reference_measure() != ("Lebesgue",)
                    or joint.reference_measure() != ("Lebesgue",)
                    or binding.integrated_out or joint.integrated_out
                    or not binding.perturbed or not joint.perturbed
                    or node.source_law != "P"
                    or node.args != (RawBound(source.binder, coordinate),)):
                raise ValueError("source density is not the declared current-law Lebesgue density")
            return Density(coordinate, Obs(coordinate))
        if isinstance(node, (Add, Mul)):
            return type(node)(tuple(visit(arg) for arg in node.args))
        if isinstance(node, Pow) and node.exp >= 0:
            return Pow(visit(node.base), node.exp)
        raise ValueError("density-functional source requires polynomial G(f(z), z)")

    return visit(source.body)


def validate_density_ir(node: IRNode, coordinate: str, *, expectations: bool) -> None:
    """Validate syntax and dependency scope, never candidate correctness."""
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, Obs):
            if current.name != coordinate:
                raise ValueError("density-functional IR mentions an undeclared coordinate")
        elif isinstance(current, Density):
            if current.coord != coordinate or current.at != Obs(coordinate):
                raise ValueError("density-functional IR has a different density binding")
        elif isinstance(current, Pow):
            if current.exp < 0:
                raise ValueError("negative density powers need additional domain obligations")
        elif isinstance(current, Expectation):
            if not expectations:
                raise ValueError("source integrand and compiled K cannot contain expectations")
        elif not isinstance(current, (Const, Add, Mul)):
            raise ValueError(f"unsupported density-functional IR: {type(current).__name__}")
        stack.extend(current.children())


@dataclass(frozen=True)
class DensityFunctional:
    """The original source, compiled K, and emitted phi, each independently bound.

    ``input_srepr`` is inert source provenance. Mathematical interpretation uses
    ``source`` and the typed density declarations inside it, never that string.
    No theorem here asserts that the compiler computed the derivative (no end-to-end certificate for this route).
    """

    coordinate: str
    source: RawIntegral
    integrand: IRNode
    representer: IRNode
    candidate: IRNode
    input_srepr: str
    density_bindings: tuple[DensityBinding, ...]

    def __post_init__(self):
        if self.integrand != source_integrand(self.source, self.coordinate):
            raise ValueError("source integral and compact integrand disagree")
        validate_density_ir(self.integrand, self.coordinate, expectations=False)
        validate_density_ir(self.representer, self.coordinate, expectations=False)
        validate_density_ir(self.candidate, self.coordinate, expectations=True)
        if (not self.density_bindings
                or len({b.name for b in self.density_bindings}) != len(self.density_bindings)
                or any(b.coordinates != (self.coordinate,) or b.integrated_out
                       or not b.perturbed or b.reference_measure() != ("Lebesgue",)
                       for b in self.density_bindings)):
            raise ValueError("density declarations disagree with the univariate source")
        stack = [self.source]
        while stack:
            node = stack.pop()
            if isinstance(node, RawDensity) and (node.binding not in self.density_bindings
                                                or node.source_binding not in self.density_bindings):
                raise ValueError("source density differs from the captured density declarations")
            stack.extend(node.children())

    @property
    def second_moment_integrand(self) -> IRNode:
        """Typed integrand of ∫K(f(z),z)² f(z) dz, an OPEN L² requirement."""
        return Mul((Pow(self.representer, 2), Density(self.coordinate, Obs(self.coordinate))))

    def to_dict(self) -> dict:
        return {
            "coordinate": self.coordinate,
            "reference_measure": "Lebesgue",
            "source_law": "P",
            "input_srepr": self.input_srepr,
            "density_bindings": [b.to_json() for b in self.density_bindings],
            "analytic_requirements": {
                "source_integrable": self.source.serialize(),
                "representer_second_moment_integrand": self.second_moment_integrand.serialize(),
                "reference_measure": "Lebesgue", "status": "OPEN",
            },
            **{label: {"canonical_ir": node.serialize(), "sha256": candidate_hash(node)}
               for label, node in (("source", self.source), ("integrand", self.integrand),
                                   ("representer", self.representer),
                                   ("candidate", self.candidate))},
        }
