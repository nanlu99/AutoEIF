DOC = """A09: quantile at level 1/3 (quantile_estimating_equation.json). Rules: observed atom -> the kernel's own idiom for that coordinate in its candidate for the reference problem; TARGET atom -> the kernel's own centring term / plug-in scalar; an atom with a defining identity in the reference module -> that identity; nuisance atom -> the kernel object with the same definition.
I_le = 1{Y <= q_P} -> Heaviside(q - Y_star, 1); q -> the kernel's root parameter q; f_q -> f_Y(q); tau -> 1/3 (stated value)."""
BRIDGE = {"I_le": "Heaviside(q - Y_star, 1)", "q": "q", "f_q": "f_Y(q)", "tau": "Rational(1,3)"}
NOT_EXPRESSIBLE = {}
