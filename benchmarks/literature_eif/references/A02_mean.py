"""Reference EIF for Ψ(P) = E_P[Y] — the corpus's calibration anchor.

This is the simplest possible case, and it is here to make failures elsewhere
interpretable: if this one does not come out clean, nothing further in the
corpus should be believed.

Source
------
van der Vaart (1998), *Asymptotic Statistics*, Cambridge University Press,
§25.3 "Efficient influence functions" — the mean functional is the running
example, and the influence function of a linear functional
``Ψ(P) = ∫ h dP`` is ``h(O) − Ψ(P)``, the centred integrand. For the mean,
``h(y) = y``.

Both conventions appear in the literature for the mean: some texts state the
*uncentred* influence curve ``h(O)`` and note ``E[h] = Ψ``. This file records
the CENTRED form, which is the one that satisfies ``E_P[φ] = 0``, and the
manifest's ``reference_eif.centered`` flag says so. Getting that flag wrong
manufactures a spurious mismatch of exactly Ψ.
"""
from __future__ import annotations

import sympy as sp

__all__ = ["CANONICAL", "REFERENCE", "LATEX", "CENTERED"]

#: The canonical alphabet this case's comparison is conducted in. Every atom of
#: AutoEIF's output must map into it, or the harness reports it as unmapped.
Y = sp.Symbol("Y")        # the observed outcome at the point-mass observation
E_Y = sp.Symbol("E_Y")    # E_P[Y] = Ψ(P)

CANONICAL = {"Y": Y, "E_Y": E_Y}

#: φ(O) = Y − E_P[Y]
REFERENCE = Y - E_Y

LATEX = r"\phi_P(O) = Y - E_P[Y]"

CENTERED = True
