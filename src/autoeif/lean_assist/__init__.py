"""``autoeif lean-assist``: a language model writes the Lean statement AND its proof for a problem the system has no proof route for.

This is the LLM-assisted path, not the deterministic certificate path. The system first derives and checks the candidate by
its normal pipeline and proceeds only when it has no Lean certificate for it. A model then writes a Lean theorem statement (of a fixed
form, for nonparametric models) and, after the user has confirmed that statement, its proof. The Lean kernel
checks the proof; the system checks the file, the axioms and the headline. What stays unchecked, and what the
reports and the bundle say so in their first lines, is whether the statement is the right one: only the user can
judge that. Nothing in this package changes a verdict, an exit code of another command, or the acceptance rule
of the certificate path (see ``docs/llm-assistance.md``, slot 7).

Modules: ``cli`` (the command), ``run`` (orchestration), ``prompts`` (every prompt text), ``statement`` (file layout
and static checks), ``library`` (the frozen library block), ``signatures`` (library signatures shown to the model),
``lean_io`` (contained Lean runs), ``model`` (provider calls and metering), ``pricing``, ``statement_stage``,
``proof`` (the accumulating proof loop), ``accept`` (the system's acceptance), ``records`` (report and bundle).
"""
from __future__ import annotations
