"""The target-derivative proof task: the system writes the theorem, an external prover writes the proof.

A default certificate proves that the candidate φ represents, on the tangent
space, the functional ``s ↦ ⟨h, s⟩`` produced by the symbolic differentiation
step. It does not prove that this functional is the derivative
of the target Ψ. For four typed kinds this package emits that missing theorem
as a FROZEN Lean statement (the default certificate verbatim, Ψ as a functional
of the measure, the theorem with ``sorry``, the joined theorem, the bridge to
the bounded-score affine paths where the model is nonparametric), accepts a
proof of it from any source (an LLM, a human, another prover), and accepts the
proof only if the Lean kernel does, under the same audit the ordinary
certificates face. See ``docs/llm-assistance.md`` ("Target-derivative proof").

Nothing here inspects what the proposer is. The Lean certificate is the gate.
"""
from __future__ import annotations
