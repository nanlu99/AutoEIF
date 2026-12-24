DOC = """A10: MAR mean (mar_mean_aipw.json; kernel nuisances pi, mu1, plug-in psi_plug). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
R -> KroneckerDelta(1, R_star) (the kernel's idiom for 1{R=1}); pi_Z -> pi(Z_star); mu_Z -> mu1(Z_star); psi -> psi_plug.
VARIANT v2: R -> R_star (the raw coordinate)."""
BRIDGE = {"Y": "Y_star", "R": "KroneckerDelta(1, R_star)", "pi_Z": "pi(Z_star)", "mu_Z": "mu1(Z_star)", "psi": "psi_plug"}
VARIANTS = {"v2": {"R": "R_star"}}
NOT_EXPRESSIBLE = {}
# level indicators of the binary observed atom (bridge variant "cells", bridge_lib._cell_rewrite)
CELLS = {"R": {1: "KroneckerDelta(1, R_star)", 0: "KroneckerDelta(0, R_star)"}}
