DOC = """D01: incremental propensity score intervention (DSL lift to incremental_propensity_mean; kernel nuisances pi, mu1, mu0;
parameters delta, psi_plug). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition. A -> A_star (the kernel writes the binary treatment as the raw coordinate);
pi_X -> pi(X_star); mu1_X -> mu1(X_star); mu0_X -> mu0(X_star); delta -> delta; psi -> psi_plug."""
BRIDGE = {"Y": "Y_star", "A": "A_star", "pi_X": "pi(X_star)", "mu1_X": "mu1(X_star)", "mu0_X": "mu0(X_star)",
          "delta": "delta", "psi": "psi_plug"}
NOT_EXPRESSIBLE = {}
