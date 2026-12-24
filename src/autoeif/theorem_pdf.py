"""The mathematical result, as a paper would state it.

`report_pdf` answers "what did the machine check, and how far does that go?" --
proof scope, axiom audit, hashes, the generated Lean text. That document is for
someone auditing the pipeline. It is *not* for a statistician who wants to know
what was proved, and a reader looking for the theorem cannot find it stated as
one.

This module writes that second document: Setup, Theorem, Proof, and a short
note on what the machine checked. One or two pages, ordinary notation, no Lean
identifiers in the statement.

WHAT IT MAY CLAIM, AND WHEN. A theorem is typeset only when the run earned one
--- `scope.certification_basis` is COMPILED_DERIVATIVE, or ESTIMAND_TEMPLATE,
in which case the theorem is stated relative to the template-defined
derivative and every passage about the derivative says so. Otherwise the
document says what *was* established (a candidate was derived; numerical
falsification did or did not refute it) and explicitly does not assert the
result. That is the same rule the rest of the pipeline follows, and it is the
reason this module exists as a generator rather than a template: a template
would happily typeset a theorem nobody proved.

THE CLOSING NOTE. The proof shown summarises the argument; its machine-checked
form is the Lean certificate. The closing note says which part the kernel
checked: in the core certificate the Psi -> DPsi step is the symbolic
compiler's, checked numerically and not proved in Lean (the target-derivative
certificate proves it where it is obtained), while the representation and
membership steps are machine-checked. See `docs/trust-model.md`.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

from .pipeline import PipelineResult
from .report import LIMITS_HEADING, NO_LIMITS_TEXT, resolve_scope
from .report_pdf import (
    _ENGINES,
    PdfUnavailable,
    _font_setup,
    _tex_escape,
    _tex_prose,
    _typeset,
    _verbatim,
    with_glyph_fallbacks,
)
from .withheld_view import is_withheld, published_view, withheld_note

__all__ = ["to_theorem_document", "render_theorem_pdf", "PdfUnavailable"]


# `amsthm` is what `report_pdf`'s preamble lacks, and the macros are the standard
# ones for the project's notation.
_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.4cm]{geometry}
\usepackage{fontspec}
\usepackage{amsmath,amssymb,amsthm}
% `fancyvrb` provides the \begin{Verbatim}[...] environment that
% `report_pdf._verbatim` emits.
\usepackage{fancyvrb}
\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=black,urlcolor=blue]{hyperref}
\usepackage{parskip}

""" + _font_setup("0.85") + r"""
\theoremstyle{plain}
\newtheorem{theorem}{Theorem}
\theoremstyle{definition}
\newtheorem{assumptionblock}{Setup}

\newcommand{\Ltwo}{L^2_0(P)}
\newcommand{\dd}{\,\mathrm{d}}
\newcommand{\EIF}{\mathrm{EIF}}

\setcounter{secnumdepth}{0}
"""


#: Title of the section listing what the certificate leaves unproved (the
#: items of :meth:`ProofScope.undischarged`). It begins with "Proof scope"
#: because the target-derivative paragraph shared with the report refers the
#: reader to the proof scope.
_SCOPE_SECTION = "Proof scope: " + LIMITS_HEADING[0].lower() + LIMITS_HEADING[1:]


def _assumption_items(result: PipelineResult) -> List[str]:
    """Assumptions as (A1), (A2), ... so the theorem can cite them."""
    out: List[str] = []
    for i, a in enumerate(result.assumptions or (), start=1):
        out.append(r"\item[(A%d)] %s" % (i, _tex_prose(str(a))))
    return out


def _candidate_latex(result: PipelineResult) -> str:
    """The candidate, rendered for a reader rather than for SymPy.

    `result.candidate_latex` is bare ``sp.latex`` and prints ``Y_{star}``;
    `codegen.to_latex` maps the point-mass marker to ``Y^{\\ast}``, which is
    what the notation means and what a reader expects.
    """
    try:
        from .codegen import to_latex
        if result.candidate_sympy is not None:
            return to_latex(result.candidate_sympy)
    except Exception:
        pass
    return result.candidate_latex or ""


def to_theorem_document(result: PipelineResult) -> str:
    """The LaTeX source of the theorem document."""
    # Output gate: a withheld run states no theorem and prints no candidate.
    withheld = is_withheld(result)
    if withheld:
        result = published_view(result)
    scope = resolve_scope(result)
    spec = result.spec
    certified = bool(not withheld and scope is not None
                     and scope.certification_basis != "NONE")
    declared = bool(scope is not None and scope.tangent_connection == "DECLARED")

    parts: List[str] = [_PREAMBLE, r"\begin{document}"]

    # ---- title ----------------------------------------------------------
    parts.append(r"\begin{center}")
    title = ("Conditional representation on a declared span" if declared
             else "The efficient influence function")
    parts.append(r"{\LARGE\bfseries " + title + r"}\\[6pt]")
    parts.append(r"{\large " + _tex_escape(spec.estimand.describe()) + r"}")
    parts.append(r"\end{center}")
    parts.append(r"\vspace{6pt}")

    # ---- setup ----------------------------------------------------------
    parts.append(r"\section{Setup}")
    parts.append((
        r"\noindent Let $O \sim P$ be a single observation from the model "
        r"$\mathcal{M}$ below. Write $T \subseteq \Ltwo$ for the declared "
        r"geometric span supplied by the route. Identification of $T$ with "
        r"the full model tangent space, including score attainability and closure, "
        r"is not established. Write $\langle u,v\rangle = \int uv\dd P$ for "
        r"the $L^2(P)$ inner product."
    ) if declared else (
        r"\noindent Let $O \sim P$ be a single observation, and let "
        r"$\mathcal{M}$ be the model below. Write $T \subseteq \Ltwo$ for the "
        r"tangent space of $\mathcal{M}$ at $P$, and $\langle u, v\rangle = "
        r"\int u v \dd P$ for the $L^2(P)$ inner product."
    ))
    parts.append(r"\begin{description}")
    parts.append(r"\item[Estimand] " + _tex_escape(spec.estimand.describe()))
    parts.append(r"\item[Model] " + _tex_escape(spec.model.describe()))
    parts.append(r"\end{description}")

    items = _assumption_items(result)
    if items:
        parts.append(r"\noindent The following are assumed throughout:")
        parts.append(r"\begin{description}\setlength\itemsep{2pt}")
        parts.extend(items)
        parts.append(r"\end{description}")
        parts.append(
            r"\noindent These are model and regularity conditions. None of "
            r"them asserts the conclusion."
        )

    # ---- theorem --------------------------------------------------------
    cand = _candidate_latex(result)
    cites = ", ".join("(A%d)" % i for i in range(1, len(items) + 1))
    under = ("Under " + cites + ", " if items else "")

    if certified:
        parts.append(r"\section{Result}")
        parts.append(r"\begin{theorem}")
        derivative = ("compiled" if scope is not None
                      and scope.certification_basis == "COMPILED_DERIVATIVE"
                      else "template-defined")
        parts.append((
            under + r"the following candidate is a mean-zero, square-integrable "
            r"representer on the declared span $T$, relative to the " + derivative
            + r" derivative $D_P$. This is a conditional statement on $T$; "
            r"it does not establish full-model efficiency:"
        ) if declared else (
            under + r"the efficient influence function of $\Psi$ over "
            r"$\mathcal{M}$ at $P$" + _relative_to(scope) + r" is"
        ))
        parts.append(r"\begin{equation*}")
        parts.append(r"\varphi(O) \;=\; " + cand)
        parts.append(r"\end{equation*}")
        parts.append((
            r"that is, $\varphi \in T$ and $D_P(g) = \langle\varphi,g\rangle$ "
            r"for every $g\in T$."
        ) if declared else (
            r"that is, $\varphi \in T$ and $\dot\Psi_P(g) = \langle \varphi, "
            r"g\rangle$ for every $g \in T$."
        ))
        _fdl_here = scope.functional_derivative_lean if scope is not None else "NONE"
        if declared and derivative == "compiled" and _fdl_here in ("NONE", "PROVED_NAMED_PATH_CLASS"):
            parts.append(
                r"Here $D_P(g)=\langle h,g\rangle$ uses the separately retained "
                r"compiled derivative $h$. The statement does not rest on a "
                r"Lean proof of the step $\Psi\mapsto D_P$: that step is "
                r"symbolic compilation, not proved by this Lean certificate."
            )
        elif declared and derivative == "compiled":
            parts.append(
                r"Here $D_P(g)=\langle h,g\rangle$ uses the separately retained "
                r"compiled derivative $h$. For the step $\Psi\mapsto D_P$ see "
                r"the derivative item under ``What was checked by machine'' "
                r"below."
            )
        parts.append(r"\end{theorem}")

        parts.append(r"\begin{proof}")
        proof = _route_proof(result)
        parts.append(proof if proof else _generic_proof())
        parts.append(r"\end{proof}")
    else:
        # No theorem. Say what there is, and say plainly what there is not.
        parts.append(r"\section{Status: no theorem is claimed}")
        if withheld:
            parts.append(
                r"\noindent This run did \emph{not} establish an efficient "
                r"influence function, so no theorem is stated here. "
                + _tex_escape(withheld_note(result)))
            parts.append(r"\noindent\textbf{Candidate SHA-256 (identity only):} "
                         r"\texttt{" + _tex_escape(result.candidate_sha or "(none)") + r"}")
        else:
            parts.append(
                r"\noindent AutoEIF derived the candidate below for this "
                r"estimand, but this run did \emph{not} establish that it is the "
                r"efficient influence function, so no theorem is stated here."
            )
            parts.append(r"\begin{equation*}")
            parts.append(r"\varphi(O) \;=\; " + cand)
            parts.append(r"\end{equation*}")
        if scope is not None:
            parts.append(r"\noindent " + _tex_prose(scope.headline()))

    from .target_derivative_request import rendered_record, tex_text

    target_request = rendered_record(result)
    if target_request:
        # Only for a run that requested the target-derivative proof
        # (and not for a verdict decided before any candidate existed):
        # stated beside the theorem (or its absence), never left to the scope
        # table alone.
        parts.append(r"\par\vspace{4pt}")
        parts.append(tex_text(target_request, _tex_prose))

    # ---- what the machine checked ---------------------------------------
    parts.append(r"\section{What was checked by machine}")
    parts.extend(_verification_note(result, scope, certified))

    # ---- and what it did NOT ---------------------------------------------
    #
    # On a CERTIFIED run this is the section a reader most needs and is least
    # likely to go looking for, so it is not optional and not a footnote. The
    # items come from `scope.undischarged()` -- every dimension not at its
    # strongest value -- so the list cannot quietly shrink as claims grow.
    # Present whenever a scope exists, under the name the shared
    # target-derivative paragraph refers to ("Proof scope").
    if scope is not None:
        missing = list(scope.undischarged() or ())
        parts.append(r"\section{" + _tex_escape(_SCOPE_SECTION) + r"}")
        if not missing:
            parts.append(r"\noindent " + _tex_escape(NO_LIMITS_TEXT))
        else:
            parts.append(
                r"\noindent The theorem above is exactly as strong as its "
                r"proof, and no stronger. Each item states what the "
                r"certificate leaves unproved:" if certified else
                r"\noindent Each item states what the certificate leaves "
                r"unproved:"
            )
            parts.append(r"\begin{itemize}\setlength\itemsep{3pt}")
            for m in missing:
                parts.append(r"\item " + _tex_prose(str(m)))
            parts.append(r"\end{itemize}")
        if missing and certified:
            # This closing paragraph must branch on the same field as the bullet
            # above: saying the derivative is the compiler's, not the kernel's,
            # would contradict the link-by-link bullet on a
            # PROVED_DECLARED_MODEL run, where the derivative was
            # machine-checked. One document cannot say both.
            fdl_ = str(scope.functional_derivative_lean)
            if scope.certification_basis == "ESTIMAND_TEMPLATE":
                parts.append(
                    r"\noindent In particular the derivative $\Psi \to "
                    r"\dot\Psi_P$ is not the kernel's, and here "
                    r"there is \emph{no} independently compiled derivative. "
                    r"$\dot\Psi_P$ is the coordinate the route's estimand "
                    r"template assigns on the model's generators, keyed by "
                    r"\texttt{rfl} to the estimand's own declarations; the "
                    r"theorem says $\varphi$ is the efficient influence "
                    r"function \emph{relative to that template-defined "
                    r"derivative}, not relative to a compiled one. That the "
                    r"template is the estimand's pathwise derivative is part "
                    r"of the route's stated design (\texttt{docs/trust-model.md}), "
                    r"not machine-checked."
                )
            elif fdl_ == "PROVED_DECLARED_MODEL":
                parts.append(
                    r"\noindent The derivative $\Psi \to \dot\Psi_P$ is "
                    r"not in this list: it was machine-checked over "
                    r"every path the declared model admits. What is not "
                    r"machine-checked is the rendering of the estimand into "
                    r"that declaration --- that the $\Psi$ Lean reasons about "
                    r"is the $\Psi$ stated at the top of this document. That "
                    r"step is the symbolic compiler's, and the statement it "
                    r"produced is quoted above so it can be read and compared."
                )
            elif fdl_ == "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL":
                parts.append(
                    r"\noindent Along the bounded-score affine paths "
                    r"$dP_t = (1 + t g)\,dP$ that stay inside the declared "
                    r"model, the derivative $\Psi \to \dot\Psi_P$ was "
                    r"machine-checked from $\Psi$ itself, by a proof written "
                    r"by an external prover and accepted by the Lean kernel; "
                    r"the item on \texttt{functional\_derivative\_lean} above "
                    r"states what that leaves out. The theorem statement was "
                    r"instantiated from a fixed template and is quoted in the "
                    r"certificate so it can be read."
                )
            elif fdl_ == "PROVED_BOUNDED_SCORE_PATH_CLASS" or (
                    fdl_ == "PROVED_NAMED_PATH_CLASS"
                    and scope.functional_derivative_statement_bound):
                parts.append(
                    r"\noindent Along the bounded-score affine paths "
                    r"$dP_t = (1 + t g)\,dP$ the derivative $\Psi \to "
                    r"\dot\Psi_P$ was machine-checked from $\Psi$ itself; the "
                    r"item on \texttt{functional\_derivative\_lean} above "
                    r"states which paths that leaves out. The rendering of the "
                    r"estimand into the Lean $\Psi$ is not machine-checked; it "
                    r"is quoted in the certificate so it can be read and "
                    r"compared."
                )
            elif fdl_ == "PROVED_NAMED_PATH_CLASS":
                parts.append(
                    r"\noindent In particular the theorem says $\varphi$ is the "
                    r"efficient influence function \emph{relative to the "
                    r"compiled derivative}. The certificate also carries a "
                    r"bridge declaration that derives this derivative from "
                    r"$\Psi$ along bounded affine paths; the kernel replays it, "
                    r"so a derivative that disagreed with $\Psi$ along those "
                    r"paths would fail to compile. The bridge's statement is not "
                    r"re-elaborated outside the artifact and the theorem above "
                    r"does not quote it, so the theorem does not rest on it."
                )
            else:
                parts.append(
                    r"\noindent In particular the derivative $\Psi \to "
                    r"\dot\Psi_P$ is the symbolic compiler's, not the "
                    r"kernel's: the theorem says $\varphi$ is the efficient "
                    r"influence function \emph{relative to that derivative}. "
                    r"If the derivative were wrong, the Lean proof would still "
                    r"check; the independent numerical check is what tests it."
                )

    parts.append(r"\end{document}")
    return with_glyph_fallbacks("\n".join(parts))


#: The bounded-score affine paths, as the theorem document writes them.
_AFFINE_PATHS = r"the bounded-score affine paths $dP_t = (1 + t g)\,dP$"


def _relative_to(scope) -> str:
    """The qualifier of the (non-declared) theorem: what the EIF is relative to.

    Read off the same scope properties as ``ProofScope.headline``, so the theorem
    box is never stronger than the headline. Only ``PROVED_DECLARED_MODEL``
    leaves the theorem unqualified; otherwise it names the template-defined
    derivative, the bounded-score path class Lean proved it for, or the compiled
    derivative. The text is spliced between "at $P$" and "is".
    """
    if scope is None:
        return ""
    if scope.certification_basis == "ESTIMAND_TEMPLATE":
        return r", relative to the template-defined derivative $\dot\Psi_P$ (see below),"
    if scope.functional_derivative_lean == "PROVED_DECLARED_MODEL":
        return ""
    if scope.end_to_end_relative_to_bounded_score_paths:
        return ", relative to " + _AFFINE_PATHS + ","
    if scope.end_to_end_relative_to_bounded_score_paths_in_model:
        return (", relative to " + _AFFINE_PATHS
                + " that stay inside the declared model,")
    if scope.functional_derivative_statement_bound:
        return (r", relative to the compiled derivative $\dot\Psi_P$, which Lean also "
                r"proved to be the derivative of $\Psi$ along " + _AFFINE_PATHS
                + " (see below),")
    return (r", relative to the compiled derivative $\dot\Psi_P$ (the symbolic "
            r"compiler's; see below),")


def _route_proof(result: PipelineResult) -> str:
    """The proof prose the route supplies, or ``""``.

    It lives on the route (`Route.proof_latex`) rather than in a table here,
    so it cannot drift from the certificate it describes.
    """
    try:
        from .formal.dag_projection_codegen import DAGBlockProjection
        from .formal.retained_projection_codegen import RetainedChainProjection
        from .formal.routes import ALL_ROUTES
        # These routes are inserted dynamically by the planner, outside ALL_ROUTES.
        for r in [*ALL_ROUTES, RetainedChainProjection(), DAGBlockProjection()]:
            if r.name == result.route:
                return r.proof_latex or ""
    except Exception:
        pass
    return ""


def _generic_proof() -> str:
    """Fallback: the argument every route shares, with no route specifics."""
    return (
        r"By definition $\varphi$ is the efficient influence function when it "
        r"represents the pathwise derivative on the tangent space, "
        r"$\dot\Psi_P(g) = \langle \varphi, g\rangle$ for all $g \in T$, and "
        r"additionally lies in $T$. Both were established for this candidate; "
        r"the route-specific argument is recorded with the certificate."
    )


def _verification_note(result, scope, certified: bool) -> List[str]:
    """What the kernel checked, read off the scope rather than asserted.

    Every sentence here is generated from a `ProofScope` field or from the
    `LeanResult`, so the note cannot drift from the run it describes. In
    particular `PROVED_NAMED_PATH_CLASS` reads differently with and without
    `functional_derivative_statement_bound`: statement-bound, the derivative
    clause is part of the externally re-elaborated headline; otherwise the
    bridge is not re-elaborated outside the artifact and the headline does not
    quote it.
    """
    out: List[str] = []
    f = result.formal
    if f is None or getattr(f, "status", "") != "VERIFIED":
        out.append(
            r"\noindent No Lean certificate accompanies this run, so nothing "
            r"above was machine-checked."
        )
        return out

    # ---- the statement the kernel actually accepted ---------------------
    out.append(
        r"\noindent The proof above summarises the argument; its "
        r"machine-checked form is the Lean certificate. This section says which "
        r"parts a machine checked, and the next one which it did not."
        if certified else
        r"\noindent No theorem is stated above. This section says what the "
        r"kernel did check, and the next one what was not established."
    )
    et = str(getattr(f, "expected_type", "") or "").strip()
    if et:
        out.append(
            r"\vspace{4pt}\noindent\textbf{The statement Lean accepted.} "
            r"Re-elaborated outside the certificate, in an environment rebuilt "
            r"from the pinned imports, so the file cannot supply its own "
            r"verdict:"
        )
        out.append(_verbatim(et))

    # ---- link by link, from the scope ------------------------------------
    if scope is not None:
        out.append(r"\vspace{2pt}\noindent\textbf{Link by link.}")
        out.append(r"\begin{itemize}\setlength\itemsep{3pt}")

        out.append(
            r"\item \textbf{The candidate represents the derivative on $T$, and "
            r"lies in $T$} --- \texttt{candidate\_representation = " +
            _tex_escape(str(scope.candidate_representation)) +
            r"}, \texttt{candidate\_membership = " +
            _tex_escape(str(scope.candidate_membership)) + r"}. This is the "
            r"part of the theorem the kernel establishes."
        )

        fdl = str(scope.functional_derivative_lean)
        if scope.certification_basis == "ESTIMAND_TEMPLATE":
            out.append(
                r"\item \textbf{The derivative $\Psi \to \dot\Psi_P$ is "
                r"template-defined, not compiled} (\texttt{"
                r"ESTIMAND\_TEMPLATE\_BY\_DESIGN}): "
                r"there is \emph{no} independently compiled derivative. "
                    r"$\dot\Psi_P$ is the coordinate the route's estimand "
                    r"template assigns on the model's generators, keyed by "
                    r"\texttt{rfl} to the estimand's own declarations; the "
                    r"theorem says $\varphi$ is the efficient influence "
                    r"function \emph{relative to that template-defined "
                    r"derivative}, not relative to a compiled one. That the "
                    r"template is the estimand's pathwise derivative is part "
                    r"of the route's stated design (\texttt{docs/trust-model.md}), "
                    r"not machine-checked."
            )
        elif fdl == "PROVED_DECLARED_MODEL":
            out.append(
                r"\item \textbf{The derivative $\Psi \to \dot\Psi_P$ was also "
                r"machine-checked}, over every path the declared model admits "
                r"(\texttt{" + _tex_escape(fdl) + r"}). This is the only state "
                r"in which ``Lean verified the derivation from the input "
                r"estimand'' is accurate, and it holds here."
            )
        elif fdl == "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL":
            out.append(
                r"\item \textbf{The derivative $\Psi \to \dot\Psi_P$ was also "
                r"machine-checked, relative to the bounded-score affine paths "
                r"that stay inside the declared model} (\texttt{" + _tex_escape(fdl)
                + r"}): a proof written by an external prover (\texttt{proof\_body: "
                r"proposal}) of a theorem the system instantiated from a fixed template "
                r"was accepted by the Lean kernel; it shows that $\varphi$ is the "
                r"efficient influence function of $\Psi$ relative to those "
                r"submodels $dP_t = (1 + t g)\,dP$, under the regularity "
                r"hypotheses the theorem lists. Not covered: that these are all "
                r"the bounded-score affine paths inside the model (maximality), "
                r"other paths with the same score, unbounded-score paths, general "
                r"quadratic-mean-differentiable paths; nothing is claimed about "
                r"an efficiency bound."
            )
        elif fdl == "PROVED_BOUNDED_SCORE_PATH_CLASS":
            out.append(
                r"\item \textbf{The derivative $\Psi \to \dot\Psi_P$ was also "
                r"machine-checked, relative to the bounded-score affine "
                r"paths} (\texttt{" + _tex_escape(fdl) + r"}): the externally "
                r"bound Lean theorem proves, from $\Psi$ itself, that $\Psi$ is "
                r"pathwise differentiable at $P$ relative to the submodels "
                r"$dP_t = (1 + t g)\,dP$ with bounded mean-zero $g$ (van der "
                r"Vaart, \S 25.3, with the submodels of Example 25.16), whose "
                r"scores are dense in $L^2_0(P)$, and that $\varphi$ is the "
                r"efficient influence function of that pathwise derivative, "
                r"under the regularity hypotheses the theorem lists. "
                r"Not covered: other paths with the same score (e.g.\ "
                r"exponential tilts), unbounded-score paths, general "
                r"quadratic-mean-differentiable paths and restricted models; "
                r"nothing is claimed about an efficiency bound."
            )
        elif fdl == "PROVED_NAMED_PATH_CLASS" and scope.functional_derivative_statement_bound:
            out.append(
                r"\item \textbf{The derivative $\Psi \to \dot\Psi_P$ was also "
                r"machine-checked along the bounded-score affine paths} "
                r"(\texttt{" + _tex_escape(fdl) + r"}, statement-bound): the "
                r"derivative clause is part of the headline re-elaborated "
                r"outside the artifact, which binds $\Psi$, the compiled "
                r"derivative and $\varphi$, and it proves, from $\Psi$ itself, "
                r"the derivative of $\Psi$ along $dP_t = (1 + t g)\,dP$ with "
                r"bounded mean-zero $g$. It is one path class, not every "
                r"quadratic-mean-differentiable path or every path the model "
                r"admits."
            )
        elif fdl == "PROVED_NAMED_PATH_CLASS":
            out.append(
                r"\item \textbf{The derivative $\Psi \to \dot\Psi_P$ was "
                r"machine-checked only along one named path class} "
                r"(\texttt{" + _tex_escape(fdl) + r"}) --- bounded affine "
                r"paths --- \emph{not} over every path the model admits. That "
                r"bridge is kernel-checked and axiom-audited, but it is not "
                r"re-elaborated outside the artifact and the statement above "
                r"does not quote it, so the result does not rest on it. For "
                r"the general step the derivative is the symbolic compiler's "
                r"(\texttt{docs/trust-model.md}), checked by an independent "
                r"numerical falsifier --- evidence, not proof."
            )
        else:
            out.append(
                r"\item \textbf{The derivative $\Psi \to \dot\Psi_P$ was not "
                r"machine-checked} (\texttt{" + _tex_escape(fdl) + r"}). It is "
                r"produced by the symbolic compiler and no target-derivative "
                r"certificate was obtained on this run "
                r"(\texttt{docs/trust-model.md}); it is checked by an "
                r"independent numerical falsifier --- evidence, not proof. So "
                r"the theorem holds \emph{relative to that compiled "
                r"derivative}."
            )

        tc_ = str(scope.tangent_connection)
        if tc_ != "PROVED" and getattr(scope, "tangent_derivation",
                                       "") == "FACTORISATION_COMPILER":
            # T came out of the factorisation compiler at
            # TANGENT_PROVED, so "no theorem is claimed" would misstate it.
            out.append(
                r"\item \textbf{The tangent space was not derived by proof in "
                r"this certificate} (\texttt{tangent\_connection = " +
                _tex_escape(tc_) + r"}). $T$ follows from the model "
                r"declaration: the factorisation compiler derives it, every "
                r"factor unrestricted, as $L^2_0(P)$ (status "
                r"\texttt{TANGENT\_PROVED}, by the machine-checked "
                r"\texttt{FactorizedTangent.block\_sum\_eq\_centred}); that "
                r"theorem is not part of this certificate and is not replayed "
                r"here."
            )
        elif tc_ != "PROVED":
            out.append(
                r"\item \textbf{The tangent space was not derived by proof} "
                r"(\texttt{tangent\_connection = " + _tex_escape(tc_) +
                r"}). $T$ follows from the model declaration; the compiler "
                r"concludes it and no theorem is claimed for it."
            )
        out.append(r"\end{itemize}")

    # ---- provenance ------------------------------------------------------
    tc = _tex_escape(str(getattr(f, "lean_toolchain", "") or "?"))
    rev = _tex_escape(str(getattr(f, "statlean_rev", "") or "?")[:12])
    axioms = ", ".join(_tex_escape(a) for a in (getattr(f, "axioms", []) or []))
    bound = []
    if getattr(f, "candidate_bound", False):
        bound.append("the candidate")
    if getattr(f, "derivative_bound", False):
        bound.append("the derivative")
    bound_txt = (
        r" Both " + _tex_escape(" and ".join(bound)) +
        r" are additionally pinned by structural equations elaborated outside "
        r"the artifact, so the statement is about the formulas printed here "
        r"and not merely about definitions the file chose."
        if len(bound) == 2 else ""
    )
    out.append(
        r"\vspace{4pt}\noindent Checked with Lean \texttt{" + tc +
        r"} against StatLean \texttt{" + rev + r"}, resting on no axioms "
        r"beyond the standard" +
        (r" (\texttt{" + axioms + r"})" if axioms else "") +
        r" and using no \texttt{sorry}." + bound_txt +
        r" A proof bundle (\texttt{derive-report --bundle}) ships the "
        r"certificate and a script that re-checks it without trusting this "
        r"document (\texttt{certificate.lean}, \texttt{verify\_bundle.sh})."
    )
    if not certified:
        out.append(
            r"\vspace{4pt}\noindent\emph{Note.} The kernel accepted a theorem, "
            r"but not one that establishes the claim for this candidate --- "
            r"which is why no theorem is stated above."
        )
    return out


def render_theorem_pdf(result: PipelineResult, out_path: Path | str,
                       keep_tex: bool = True) -> Path:
    """Write the theorem document to ``out_path``.

    Same engine policy as `report_pdf.render_pdf`: XeLaTeX or LuaLaTeX, never
    pdflatex alone, because the estimand descriptions carry Unicode maths.
    """
    engine = next((e for e in _ENGINES if shutil.which(e)), None)
    if engine is None:
        raise PdfUnavailable(
            "no Unicode-capable LaTeX engine found (looked for: "
            + ", ".join(_ENGINES) + ")"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path = out_path.with_suffix(".tex")
    tex_path.write_text(to_theorem_document(result), encoding="utf-8")

    # Two passes: the second settles the theorem counter.
    try:
        return _typeset(engine, tex_path, out_path, passes=2)
    finally:
        if not keep_tex and tex_path.exists():
            tex_path.unlink()
