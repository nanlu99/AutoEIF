DOC = """B02: MAR mean, Frangakis notation (DSL lift to mar_mean; kernel nuisances pi, mu1 on covariate X; plug-in psi_plug). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
y_X -> mu1(X_star); e_X -> pi(X_star); tau -> psi_plug; R -> KroneckerDelta(1, R_star)."""
BRIDGE = {"Y": "Y_star", "R": "KroneckerDelta(1, R_star)", "y_X": "mu1(X_star)", "e_X": "pi(X_star)", "tau": "psi_plug"}
VARIANTS = {"v2": {"R": "R_star"}}
NOT_EXPRESSIBLE = {}
# level indicators of the binary observed atom (bridge variant "cells", bridge_lib._cell_rewrite)
CELLS = {"R": {1: "KroneckerDelta(1, R_star)", 0: "KroneckerDelta(0, R_star)"}}
