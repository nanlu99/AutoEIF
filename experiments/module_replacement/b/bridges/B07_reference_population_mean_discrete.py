DOC = """B07: fixed-reference selected mean, discrete X (DSL lift; same kernel vocabulary as B01). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
g0_X -> p_0(X_star); p_X = pr(X = x) -> f_X(X_star); e_X -> f_X_R(X_star, 1)/f_X(X_star); w_X by identity;
tau = sum_x y(x) g0(x) -> Integral(y(X)*p_0(X), (X, -oo, oo)) (counting measure on a discrete coordinate)."""
BRIDGE = {"Y": "Y_star", "R": "KroneckerDelta(1, R_star)", "y_X": "y(X_star)", "g0_X": "p_0(X_star)",
          "p_X": "f_X(X_star)", "e_X": "f_X_R(X_star, 1)/f_X(X_star)", "w_X": "p_0(X_star)/f_X(X_star)",
          "tau": "Integral(y(X)*p_0(X), (X, -oo, oo))"}
NOT_EXPRESSIBLE = {}
# level indicators of the binary observed atom (bridge variant "cells", bridge_lib._cell_rewrite)
CELLS = {"R": {1: "KroneckerDelta(1, R_star)", 0: "KroneckerDelta(0, R_star)"}}
# logged alternative for tau (importance-weighted rewriting, valid under the model's support condition):
VARIANTS = {"tauE": {"tau": "Expectation(y(X)*p_0(X)/f_X(X))"}}
