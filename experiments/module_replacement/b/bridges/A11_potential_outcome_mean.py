DOC = """A11: treatment-specific mean (potential_outcome_mean.json; kernel nuisances pi1, m1, plug-in psi_1). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
X -> KroneckerDelta(1, X_star); m0_Z = E[Y | X=0, Z] is not a registered nuisance of this problem -> generic event-conditional expectation.
Y1 (the unobservable potential outcome) has no counterpart in an observed-data problem."""
BRIDGE = {"Y": "Y_star", "X": "KroneckerDelta(1, X_star)", "pi1_Z": "pi1(Z_star)", "m1_Z": "m1(Z_star)",
          "m0_Z": "Expectation(Y, Eq(X, 0), Eq(Z, Z_star))", "psi": "psi_1"}
NOT_EXPRESSIBLE = {"Y1": "unobservable potential outcome Y(1); not a function of the observed data"}
# level indicators of the binary observed atom (bridge variant "cells", bridge_lib._cell_rewrite)
CELLS = {"X": {1: "KroneckerDelta(1, X_star)", 0: "KroneckerDelta(0, X_star)"}}
