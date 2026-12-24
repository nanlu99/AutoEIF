DOC = """A08: F(y0), y0 = 1/2 in the reference spec (cdf_at_point.json). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
I_le = 1{Y <= 1/2} -> the kernel's Heaviside(1/2 - Y_star, 1) (value 1 at equality); I_lt = 1{Y < 1/2} -> Heaviside(1/2 - Y_star, 0);
F -> the kernel's centring term E[1{Y <= 1/2}]; f_y0 -> registered marginal density f_Y at 1/2."""
BRIDGE = {"I_le": "Heaviside(Rational(1,2) - Y_star, 1)", "I_lt": "Heaviside(Rational(1,2) - Y_star, 0)",
          "F": "Expectation(Heaviside(Rational(1,2) - Y, 1))", "f_y0": "f_Y(Rational(1,2))"}
NOT_EXPRESSIBLE = {}
