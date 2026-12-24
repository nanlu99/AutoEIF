DOC = """B01: fixed-reference selected mean, continuous X (DSL lift; kernel nuisances p_0, y; bound densities f_X, f_X_R). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
R -> KroneckerDelta(1, R_star); y_X -> y(X_star); p0_X -> p_0(X_star); p_X -> f_X(X_star);
e_X = pr(R=1|X) -> f_X_R(X_star, 1)/f_X(X_star) (f_X_R(x, 1) is the joint density of (X, R=1) = e(x) p(x));
w_X by the module identity density_ratio; tau = int y dG0 -> Integral(y(X)*p_0(X), (X, -oo, oo))."""
BRIDGE = {"Y": "Y_star", "R": "KroneckerDelta(1, R_star)", "y_X": "y(X_star)", "p0_X": "p_0(X_star)",
          "p_X": "f_X(X_star)", "e_X": "f_X_R(X_star, 1)/f_X(X_star)", "w_X": "p_0(X_star)/f_X(X_star)",
          "tau": "Integral(y(X)*p_0(X), (X, -oo, oo))"}
NOT_EXPRESSIBLE = {}
# level indicators of the binary observed atom (bridge variant "cells", bridge_lib._cell_rewrite)
CELLS = {"R": {1: "KroneckerDelta(1, R_star)", 0: "KroneckerDelta(0, R_star)"}}
# logged alternative for tau (importance-weighted rewriting, valid under the model's domination p0 <= M p):
VARIANTS = {"tauE": {"tau": "Expectation(y(X)*p_0(X)/f_X(X))"}}
