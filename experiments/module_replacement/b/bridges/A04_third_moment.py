DOC = """A04: third moment. Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition. kappa3 = E[(Y - EY)^3] by its definition."""
BRIDGE = {"Y": "Y_star", "psi": "Expectation(Y**3)", "mu": "Expectation(Y)",
          "kappa3": "Expectation((Y - Expectation(Y))**3)"}
NOT_EXPRESSIBLE = {}
