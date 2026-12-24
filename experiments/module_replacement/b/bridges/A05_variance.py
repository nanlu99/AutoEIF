DOC = """A05: variance. Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition. sigma2 (TARGET) by the module identity variance_raw_moments: m2 - mu^2.
VARIANT v2 (logged alternative): sigma2 -> the kernel's own centring term E[Y^2 - 2 Y E Y + (E Y)^2]."""
BRIDGE = {"Y": "Y_star", "mu": "Expectation(Y)", "m2": "Expectation(Y**2)",
          "sigma2": "Expectation(Y**2) - Expectation(Y)**2"}
VARIANTS = {"v2": {"sigma2": "Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)"}}
NOT_EXPRESSIBLE = {}
