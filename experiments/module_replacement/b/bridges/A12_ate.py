DOC = """A12: ATE (ate_aipw.json; kernel nuisances pi0, pi1, m0, m1, plug-ins psi_1, psi_0). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
X -> KroneckerDelta(1, X_star); psi (TARGET) by the module identity ate_definition: psi1 - psi0."""
BRIDGE = {"Y": "Y_star", "X": "KroneckerDelta(1, X_star)", "pi1_Z": "pi1(Z_star)", "pi0_Z": "pi0(Z_star)",
          "m1_Z": "m1(Z_star)", "m0_Z": "m0(Z_star)", "psi1": "psi_1", "psi0": "psi_0", "psi": "psi_1 - psi_0"}
NOT_EXPRESSIBLE = {}
# level indicators of the binary observed atom (bridge variant "cells", bridge_lib._cell_rewrite)
CELLS = {"X": {1: "KroneckerDelta(1, X_star)", 0: "KroneckerDelta(0, X_star)"}}
# Secondary variant: "compl" reads 1 - pi1_Z as the kernel's pi0 (module identity propensity_complement, reversed)
COMPLEMENTS = {"1 - pi1_Z": "pi0_Z"}
