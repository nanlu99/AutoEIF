DOC = """B03: MAR mean, typed (same spec file as A10). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition. mu1_Z -> mu1(Z_star); pi_Z -> pi(Z_star); psi -> psi_plug."""
BRIDGE = {"Y": "Y_star", "R": "KroneckerDelta(1, R_star)", "mu1_Z": "mu1(Z_star)", "pi_Z": "pi(Z_star)", "psi": "psi_plug"}
VARIANTS = {"v2": {"R": "R_star"}}
NOT_EXPRESSIBLE = {}
# level indicators of the binary observed atom (bridge variant "cells", bridge_lib._cell_rewrite)
CELLS = {"R": {1: "KroneckerDelta(1, R_star)", 0: "KroneckerDelta(0, R_star)"}}
