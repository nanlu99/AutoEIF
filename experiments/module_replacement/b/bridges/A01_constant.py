DOC = """A01: Psi(P) = c. Reference spec examples/specs/constant_functional.json states the constant as E_P[1], i.e. c = 1.
Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
c -> 1 (the value the reference problem fixes); mu -> E_P[Y]."""
BRIDGE = {"Y": "Y_star", "c": "1", "mu": "Expectation(Y)"}
NOT_EXPRESSIBLE = {}
