"""Closed-form Gaussian-linear DGPs for DML / orthogonalised-moment tests.

Each DGP exposes:
  - ``sample(rng, n) -> dict[str, np.ndarray]`` — observations.
  - ``true_params`` — the structural parameters used to generate the data.
  - ``analytic`` — closed-form nuisance functions and moments needed to
    score the symbolic EIF numerically (``m0``, ``l0``, ``fX``,
    plus any expected integrals required by the engine output).

The Gaussian-linear PLR DGP is the canonical Robinson setup:

    X ~ N(0, 1)
    V ~ N(0, σ_V²)        independent of X
    A  = m₀(X) + V         m₀(X) = α₀ + α₁·X
    U ~ N(0, σ_U²)        independent of (X, V)
    Y  = β·A + g₀(X) + U  g₀(X) = γ₀ + γ₁·X

so the partial-linear coefficient is β, with
    l₀(X) = E[Y|X] = β·m₀(X) + g₀(X) = (β·α₀+γ₀) + (β·α₁+γ₁)·X
    Y − l₀(X) = β·V + U
    A − m₀(X) = V
    D = E[(A − m₀(X))²] = σ_V²
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianLinearPLR:
    """Closed-form Gaussian-linear partially linear regression DGP."""
    beta: float = 1.5
    alpha0: float = 0.3
    alpha1: float = 0.7
    gamma0: float = -0.2
    gamma1: float = 0.4
    sigma_V: float = 0.8
    sigma_U: float = 0.5

    # ----- closed-form nuisance functions ----------------------------
    def m0(self, x: np.ndarray) -> np.ndarray:
        return self.alpha0 + self.alpha1 * x

    def l0(self, x: np.ndarray) -> np.ndarray:
        return (self.beta * self.alpha0 + self.gamma0) + (
            self.beta * self.alpha1 + self.gamma1
        ) * x

    def fX(self, x: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)

    # ----- closed-form scalar moments under N(0,1) X -----------------
    @property
    def D(self) -> float:
        """E[(A − m₀(X))²] = σ_V²."""
        return self.sigma_V ** 2

    @property
    def N(self) -> float:
        """E[(A − m₀(X))(Y − l₀(X))] = β σ_V²."""
        return self.beta * self.sigma_V ** 2

    @property
    def E_m0_sq(self) -> float:
        """E[m₀(X)²] = α₀² + α₁² (since E[X]=0, E[X²]=1)."""
        return self.alpha0 ** 2 + self.alpha1 ** 2

    @property
    def E_A_sq(self) -> float:
        return self.E_m0_sq + self.sigma_V ** 2

    @property
    def E_m0_g0(self) -> float:
        """E[m₀(X)·g₀(X)] = α₀γ₀ + α₁γ₁."""
        return self.alpha0 * self.gamma0 + self.alpha1 * self.gamma1

    @property
    def E_AY(self) -> float:
        """E[A·Y] = β·E[A²] + E[A·g₀(X)] = β(α₀²+α₁²+σ_V²) + α₀γ₀ + α₁γ₁."""
        return self.beta * self.E_A_sq + self.E_m0_g0

    @property
    def E_A_l0(self) -> float:
        """E[A·l₀(X)] = β·E[m₀²] + E[m₀·g₀] = β(α₀²+α₁²) + α₀γ₀ + α₁γ₁."""
        return self.beta * self.E_m0_sq + self.E_m0_g0

    @property
    def E_Y_m0(self) -> float:
        """E[Y·m₀(X)] = β·E[m₀²] + E[m₀·g₀]. Same as E[A·l₀] under this DGP."""
        return self.beta * self.E_m0_sq + self.E_m0_g0

    @property
    def E_l0_m0(self) -> float:
        """E[l₀(X)·m₀(X)] = β·E[m₀²] + E[m₀·g₀]."""
        return self.beta * self.E_m0_sq + self.E_m0_g0

    @property
    def E_A_sq_m0(self) -> float:
        """E[A²·m₀(X)] — used by the implicit-form denominator components.

        E[A²·m₀] = E[(m₀+V)²·m₀] = E[m₀³] + 2E[m₀²V] + E[V²·m₀]
                = E[m₀³]                       (V ⟂ X, E[V]=0)
        For α₀+α₁X with X~N(0,1):
            E[m₀³] = α₀³ + 3α₀α₁²        (odd moments of X = 0)
        """
        return self.alpha0 ** 3 + 3.0 * self.alpha0 * self.alpha1 ** 2

    @property
    def E_A_m0(self) -> float:
        """E[A·m₀(X)] = E[m₀(X)²] (since V ⟂ X)."""
        return self.E_m0_sq

    # ----- sampling --------------------------------------------------
    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        x = rng.standard_normal(n)
        v = self.sigma_V * rng.standard_normal(n)
        a = self.m0(x) + v
        u = self.sigma_U * rng.standard_normal(n)
        y = self.beta * a + self.gamma0 + self.gamma1 * x + u
        return {"X": x, "A": a, "Y": y, "V": v, "U": u}

    # ----- canonical Robinson EIF at a star observation --------------
    def canonical_eif(
        self, x_star: np.ndarray, a_star: np.ndarray, y_star: np.ndarray
    ) -> np.ndarray:
        """φ(O*; β) = (A* − m₀(X*))·[(Y* − l₀(X*)) − β·(A* − m₀(X*))] / D."""
        v_star = a_star - self.m0(x_star)
        y_resid = y_star - self.l0(x_star)
        return v_star * (y_resid - self.beta * v_star) / self.D

    # ----- analytic efficient information (independent of estimated φ) ---
    @property
    def fisher_eff(self) -> float:
        """Robinson efficient information for β:

            Ĩ_β = E[V²]/σ_U² = σ_V² / σ_U²,

        derived from the orthogonal-moment Hessian at the truth, where
        the residuals are V = A − m₀(X) and U = Y − l₀(X) − β·V.

        Var(φ) = σ_U²/σ_V² ⇒ Var(φ)·Ĩ_β = 1.
        """
        return (self.sigma_V ** 2) / (self.sigma_U ** 2)

    @property
    def var_eff_analytic(self) -> float:
        return (self.sigma_U ** 2) / (self.sigma_V ** 2)


# ---------------------------------------------------------------------------
# DGP registry — analytic DGPs for symbolic + Bartlett + efficiency (S+B+E) verification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GaussianDensitySquaredDGP:
    """Y ~ N(μ, σ²). Ψ = ∫ p(y)² dy = 1 / (2σ√π). EIF: φ = 2(p(Y)−Ψ)."""
    mu: float = 0.0
    sigma: float = 1.0

    @property
    def psi(self) -> float:
        return 1.0 / (2.0 * self.sigma * np.sqrt(np.pi))

    def density(self, y: np.ndarray) -> np.ndarray:
        return (
            np.exp(-0.5 * ((y - self.mu) / self.sigma) ** 2)
            / (self.sigma * np.sqrt(2.0 * np.pi))
        )

    @property
    def var_eff_analytic(self) -> float:
        # Var(φ) = 4·(E[p(Y)²] − Ψ²) = 4·(∫p³ − Ψ²).
        # For N(μ,σ²):
        #   ∫p³ dy = 1 / (2π·σ²·√3),  Ψ² = 1/(4π·σ²)
        psi3 = 1.0 / (2.0 * np.pi * (self.sigma ** 2) * np.sqrt(3.0))
        return 4.0 * (psi3 - self.psi ** 2)

    @property
    def fisher_eff(self) -> float:
        return 1.0 / self.var_eff_analytic

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        return {"Y": self.mu + self.sigma * rng.standard_normal(n)}


@dataclass(frozen=True)
class BivariateGaussianCov:
    """X, Y bivariate Gaussian with means (μ_X, μ_Y), variances (σ_X², σ_Y²),
    correlation ρ. Ψ = Cov(X, Y) = ρ·σ_X·σ_Y.

    Var(φ) = (1+ρ²)·σ_X²·σ_Y²  (Isserlis on E[(X−μ_X)²(Y−μ_Y)²] = (1+2ρ²)σ_X²σ_Y²
    minus Ψ² = ρ²σ_X²σ_Y²).
    """
    mu_X: float = 0.0
    mu_Y: float = 0.0
    sigma_X: float = 1.0
    sigma_Y: float = 1.0
    rho: float = 0.3

    @property
    def psi(self) -> float:
        return self.rho * self.sigma_X * self.sigma_Y

    @property
    def var_eff_analytic(self) -> float:
        return (1.0 + self.rho ** 2) * (self.sigma_X * self.sigma_Y) ** 2

    @property
    def fisher_eff(self) -> float:
        return 1.0 / self.var_eff_analytic

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        z1 = rng.standard_normal(n)
        z2 = rng.standard_normal(n)
        x = self.mu_X + self.sigma_X * z1
        y = self.mu_Y + self.sigma_Y * (
            self.rho * z1 + np.sqrt(1.0 - self.rho ** 2) * z2
        )
        return {"X": x, "Y": y}


@dataclass(frozen=True)
class LogisticAIPW:
    """ATE / treated-arm AIPW DGP.
        Z ~ N(0,1), A | Z ~ Bernoulli(expit(α₀ + α₁ Z)),
        Y | A=1, Z ~ N(μ₁(Z), σ²) with μ₁(Z) = β₁₀ + β₁₁ Z,
        Y | A=0, Z ~ N(μ₀(Z), σ²) with μ₀(Z) = β₀₀ + β₀₁ Z.
    Ψ_a = E[μ_a(Z)].

    Robins-Rotnitzky (1995) variance for the treated arm under correctly-
    specified nuisances:
        Var(φ_1) = E[σ²/π(Z)] + Var(μ_1(Z))
                = E[σ²/π(Z)] + β₁₁².
    """
    alpha0: float = 0.5
    alpha1: float = 0.7
    beta10: float = 1.0
    beta11: float = 0.5
    beta00: float = 0.0
    beta01: float = -0.3
    sigma: float = 0.6
    arm: int = 1

    def _expit(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def pi(self, z: np.ndarray) -> np.ndarray:
        return self._expit(self.alpha0 + self.alpha1 * z)

    def mu1(self, z: np.ndarray) -> np.ndarray:
        return self.beta10 + self.beta11 * z

    def mu0(self, z: np.ndarray) -> np.ndarray:
        return self.beta00 + self.beta01 * z

    @property
    def psi(self) -> float:
        # E[β_a0 + β_a1·Z] = β_a0 since E[Z]=0.
        return self.beta10 if self.arm == 1 else self.beta00

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        z = rng.standard_normal(n)
        pz = self.pi(z)
        a = (rng.uniform(size=n) < pz).astype(int)
        eps = self.sigma * rng.standard_normal(n)
        y = np.where(a == 1, self.mu1(z) + eps, self.mu0(z) + eps)
        return {"Z": z, "A": a, "Y": y}

    def var_eff_analytic(self, sample: dict[str, np.ndarray]) -> float:
        z = sample["Z"]
        pz = self.pi(z)
        if self.arm == 1:
            # Var(φ_1) = E[σ²/π(Z) + (μ_1(Z) − Ψ_1)²].
            return float(np.mean(self.sigma ** 2 / pz + (self.mu1(z) - self.psi) ** 2))
        return float(
            np.mean(self.sigma ** 2 / (1.0 - pz) + (self.mu0(z) - self.psi) ** 2)
        )

    def fisher_eff(self, sample: dict[str, np.ndarray]) -> float:
        return 1.0 / self.var_eff_analytic(sample)


@dataclass(frozen=True)
class GaussianLocationFamily:
    """X = θ + ε, ε ~ N(0, σ²). Symmetric location vdV §25.27 / §25.15.

    Score = (X−θ)/σ², Fisher info I_η = 1/σ². EIF = (X−θ).
    """
    theta: float = 0.0
    sigma: float = 1.0

    @property
    def fisher_eff(self) -> float:
        # I_η = 1/σ² so Var(φ)·I_η = σ²·(1/σ²) = 1.
        return 1.0 / (self.sigma ** 2)

    @property
    def var_eff_analytic(self) -> float:
        return self.sigma ** 2

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        return {"X": self.theta + self.sigma * rng.standard_normal(n)}


@dataclass(frozen=True)
class WeightedGaussianRegression:
    """Y = θ·X + ε, X ~ N(0,1), ε ~ N(0,σ²) ⫫ X. vdV §25.28.

    g_θ(X) = θX, ġ_θ = X, σ²(X) ≡ σ².
    Efficient score ℓ̃ = (Y−θX)·X / σ². Ĩ = E[X²/σ²] = 1/σ².
    EIF = ℓ̃ / Ĩ = (Y−θX)·X. Var(EIF) = E[X²ε²] = σ².
    """
    theta: float = 1.5
    sigma: float = 0.7

    @property
    def fisher_eff(self) -> float:
        return 1.0 / (self.sigma ** 2)

    @property
    def var_eff_analytic(self) -> float:
        return self.sigma ** 2

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        x = rng.standard_normal(n)
        y = self.theta * x + self.sigma * rng.standard_normal(n)
        return {"X": x, "Y": y}


@dataclass(frozen=True)
class HeteroskedasticGaussianDGP:
    """Y | X ~ N(μ(X), σ²(X)) with μ(X) = a + bX, σ²(X) = c + dX², X ~ N(0,1).
    Estimand: Ψ = E[Var(Y|X)] = E[c + dX²] = c + d.
    EIF: φ(X*, Y*) = (Y* − μ(X*))² − Ψ.

    Var(φ) = E[(Y−μ)⁴] − (E[(Y−μ)²])² = E[3σ⁴(X)] − E[σ²(X)]²
           = 3·E[(c+dX²)²] − (c+d)²
           = 3·(c² + 2cd + 3d²) − (c+d)²    (since E[X²]=1, E[X⁴]=3)
           = 3c² + 6cd + 9d² − (c² + 2cd + d²)
           = 2c² + 4cd + 8d².
    """
    a: float = 0.5
    b: float = 0.4
    c: float = 0.6   # baseline variance
    d: float = 0.3   # variance heteroskedasticity coefficient

    def mu(self, x: np.ndarray) -> np.ndarray:
        return self.a + self.b * x

    def sigma2(self, x: np.ndarray) -> np.ndarray:
        return self.c + self.d * x * x

    @property
    def psi(self) -> float:
        return self.c + self.d

    @property
    def var_eff_analytic(self) -> float:
        c, d = self.c, self.d
        return 2.0 * c ** 2 + 4.0 * c * d + 8.0 * d ** 2

    @property
    def fisher_eff(self) -> float:
        return 1.0 / self.var_eff_analytic

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        x = rng.standard_normal(n)
        s = np.sqrt(self.sigma2(x))
        y = self.mu(x) + s * rng.standard_normal(n)
        return {"X": x, "Y": y}


@dataclass(frozen=True)
class WeightedECCGaussianDGP:
    """X, Y ~ Bivariate Gaussian conditional on Z ~ N(0,1).
    Y | Z ~ N(μ_Y(Z), σ_Y²), X | Z ~ N(μ_X(Z), σ_X²), residuals independent.
    Ψ_w = E[w(Z)·(Y−μ_Y(Z))(X−μ_X(Z))] = 0  (residuals indep ⇒ Ψ=0).
    But the EIF carries information when w(Z) ≠ const.

    EIF: φ = w(Z*)·(Y*−μ_Y(Z*))(X*−μ_X(Z*)) − Ψ_w.
    Var(φ) = E[w(Z)²]·σ_X²·σ_Y².
    """
    sigma_X: float = 1.0
    sigma_Y: float = 1.2

    def mu_X(self, z: np.ndarray) -> np.ndarray:
        return 0.3 * z

    def mu_Y(self, z: np.ndarray) -> np.ndarray:
        return -0.4 * z

    def w(self, z: np.ndarray) -> np.ndarray:
        return 1.0 + z * z

    @property
    def E_w_sq(self) -> float:
        # E[(1+Z²)²] = 1 + 2·E[Z²] + E[Z⁴] = 1 + 2 + 3 = 6.
        return 6.0

    @property
    def psi(self) -> float:
        return 0.0

    @property
    def var_eff_analytic(self) -> float:
        return self.E_w_sq * (self.sigma_X * self.sigma_Y) ** 2

    @property
    def fisher_eff(self) -> float:
        return 1.0 / self.var_eff_analytic

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        z = rng.standard_normal(n)
        x = self.mu_X(z) + self.sigma_X * rng.standard_normal(n)
        y = self.mu_Y(z) + self.sigma_Y * rng.standard_normal(n)
        return {"Z": z, "X": x, "Y": y}


@dataclass(frozen=True)
class DiscreteXConditionalMeanDGP:
    """Discrete-X version of the conditional-mean example (E[Y | X = x_0]).

    X ∈ {0, 1, …, K-1} with pmf π_k. Y | X=k ~ N(μ_k, σ²).
    Estimand: Ψ = E[Y | X = x_0] = μ_{x_0}.
    EIF (KroneckerDelta form):
        φ = 1{X*=x_0} · (Y* − μ_{x_0}) / π_{x_0}.

    Var(φ) = E[1{X=x_0}·(Y−μ_{x_0})²] / π_{x_0}² = σ²/π_{x_0}.
    Ĩ = 1/Var(φ) = π_{x_0}/σ².
    """
    pmf: tuple[float, ...] = (0.3, 0.5, 0.2)
    mus: tuple[float, ...] = (-0.5, 0.4, 1.2)
    sigma: float = 0.7
    x0: int = 1

    @property
    def psi(self) -> float:
        return self.mus[self.x0]

    @property
    def var_eff_analytic(self) -> float:
        return (self.sigma ** 2) / self.pmf[self.x0]

    @property
    def fisher_eff(self) -> float:
        return self.pmf[self.x0] / (self.sigma ** 2)

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        K = len(self.pmf)
        x = rng.choice(K, size=n, p=np.asarray(self.pmf))
        mus = np.asarray(self.mus)
        y = mus[x] + self.sigma * rng.standard_normal(n)
        return {"X": x.astype(int), "Y": y}


@dataclass(frozen=True)
class BinaryInstrumentDGP:
    """LATE / Wald instrumental-variable DGP.

    Γ ~ Bern(0.5) (instrument), X ~ N(0,1) (covariate),
    A | Γ, X ~ Bern(expit(γ_A·Γ + α_X·X)) (treatment),
    Y | A, X ~ N(β·A + γ·X, σ²).

    Under monotonicity / no-defiers assumption (with γ_A > 0 the
    instrument-treatment gradient is monotone), the LATE equals β.

    Estimand: LATE = E[μ_Y(1,X)−μ_Y(0,X)] / E[μ_A(1,X)−μ_A(0,X)] = β.
    """
    gamma_A: float = 1.5
    alpha_X: float = 0.6
    beta: float = 1.0
    gamma: float = 0.4
    sigma: float = 0.5

    def _expit(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def mu_A(self, gam: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self._expit(self.gamma_A * gam + self.alpha_X * x)

    def mu_Y(self, gam: np.ndarray, x: np.ndarray) -> np.ndarray:
        # E[Y | Γ, X] = β·E[A|Γ,X] + γ·X.
        return self.beta * self.mu_A(gam, x) + self.gamma * x

    @property
    def psi(self) -> float:
        return self.beta

    def first_stage(self, sample: dict[str, np.ndarray]) -> float:
        x = sample["X"]
        return float(np.mean(self.mu_A(np.ones_like(x), x) - self.mu_A(np.zeros_like(x), x)))

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        gam = (rng.uniform(size=n) < 0.5).astype(int)
        x = rng.standard_normal(n)
        pA = self.mu_A(gam, x)
        a = (rng.uniform(size=n) < pA).astype(int)
        y = self.beta * a + self.gamma * x + self.sigma * rng.standard_normal(n)
        return {"Gamma": gam, "X": x, "A": a, "Y": y}

    def fisher_eff_from_sample(self, sample: dict[str, np.ndarray]) -> float:
        # Use Var(φ_LATE) computed pointwise from φ̂ (efficiency-bound holds
        # only in expectation under correctly-specified nuisances; we treat
        # the empirical variance as the analytic variance for this DGP).
        # Defer to the test caller, which can compute Var(φ) from the
        # closed-form influence function.
        raise NotImplementedError(
            "BinaryInstrumentDGP needs a sample-dependent analytic variance; "
            "compute it via canonical_eif and pass var_eff_analytic="
            "phi_truth.var(ddof=1) to the witness with the closed-form φ."
        )

    def canonical_eif(
        self, sample: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Closed-form LATE EIF on the sample under correctly-specified
        nuisances. Used as the analytic variance reference (the engine's
        EIF should match this pointwise to machine precision).
        """
        gam = sample["Gamma"].astype(float)
        x = sample["X"]
        a = sample["A"].astype(float)
        y = sample["Y"]
        pi_gam = 0.5  # P(Γ=1).
        muA1 = self.mu_A(np.ones_like(x), x)
        muA0 = self.mu_A(np.zeros_like(x), x)
        muY1 = self.mu_Y(np.ones_like(x), x)
        muY0 = self.mu_Y(np.zeros_like(x), x)
        first = float(np.mean(muA1 - muA0))
        # ITT-Y AIPW.
        phi_Y = (
            (gam / pi_gam) * (y - muY1)
            - ((1 - gam) / (1 - pi_gam)) * (y - muY0)
            + muY1 - muY0
        )
        psi_Y = float(np.mean(muY1 - muY0))
        # ITT-A AIPW.
        phi_A = (
            (gam / pi_gam) * (a - muA1)
            - ((1 - gam) / (1 - pi_gam)) * (a - muA0)
            + muA1 - muA0
        )
        psi_A = first
        return (phi_Y - (psi_Y / psi_A) * phi_A) / first


@dataclass(frozen=True)
class GaussianQTEDGP:
    """Quantile Treatment Effect DGP.

    X ~ N(0,1), A ~ Bern(π) ⫫ X (constant propensity for simplicity),
    Y | A=1, X ~ N(μ_1(X), σ²) with μ_1(X) = β₁₀ + β₁₁·X.

    Target the τ-th quantile of Y(1):
      Y(1) ~ N(β₁₀ + β₁₁·X(scaled), σ²) ⇒
      Y(1) ~ N(β₁₀, β₁₁² + σ²) marginal,
      so q_{1,τ} = β₁₀ + Φ⁻¹(τ) · √(β₁₁² + σ²).

    EIF (vdV form, simplified for arm 1, π constant):
      φ_q(O) = − (1/f_{Y(1)}(q)) · [
                   1{A=1}/π · (1{Y ≤ q} − F(q | X)) + F(q|X) − τ
               ].
    """
    pi: float = 0.6
    beta10: float = 0.5
    beta11: float = 1.2
    sigma: float = 0.4
    tau: float = 0.5  # median

    def _phi_pdf(self, z: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)

    def _Phi_cdf(self, z: np.ndarray) -> np.ndarray:
        from scipy.stats import norm
        return norm.cdf(z)

    def _Phi_inv(self, p: float) -> float:
        from scipy.stats import norm
        return float(norm.ppf(p))

    @property
    def total_sd(self) -> float:
        return float(np.sqrt(self.beta11 ** 2 + self.sigma ** 2))

    @property
    def q_target(self) -> float:
        return self.beta10 + self._Phi_inv(self.tau) * self.total_sd

    @property
    def f_Y1_at_q(self) -> float:
        # Marginal density of Y(1) at q: N(β₁₀, total_sd²) at quantile τ.
        return float(self._phi_pdf(np.array(self._Phi_inv(self.tau))) / self.total_sd)

    def F_cond(self, q: float, x: np.ndarray) -> np.ndarray:
        # F(q | X=x, A=1) = Φ((q − μ_1(x))/σ).
        z = (q - (self.beta10 + self.beta11 * x)) / self.sigma
        return self._Phi_cdf(z)

    @property
    def psi(self) -> float:
        return self.q_target

    @property
    def fisher_eff(self) -> float:
        # Closed-form inverse of Var(φ_q):
        # Var(φ_q) = (1/f²) · [E[(1{Y≤q}−F(q|X))²/π] + Var(F(q|X)−τ)]
        # We compute it numerically from a large reference draw in tests
        # rather than analytically — so this property is approximate.
        # Tests pass var_eff_analytic computed on the same sample for
        # scale matching.
        return float("nan")  # placeholder; tests use var_eff_analytic instead.

    def canonical_eif(self, sample: dict[str, np.ndarray]) -> np.ndarray:
        a = sample["A"].astype(float)
        x = sample["X"]
        y = sample["Y"]
        q = self.q_target
        F_q_X = self.F_cond(q, x)
        residual = (a == 1.0).astype(float) / self.pi * (
            (y <= q).astype(float) - F_q_X
        ) + F_q_X - self.tau
        return -residual / self.f_Y1_at_q

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        x = rng.standard_normal(n)
        a = (rng.uniform(size=n) < self.pi).astype(int)
        y = (
            self.beta10 + self.beta11 * x + self.sigma * rng.standard_normal(n)
        )
        return {"X": x, "A": a, "Y": y}


@dataclass(frozen=True)
class GaussianPartialCorrDGP:
    """Trivariate Gaussian DGP for partial correlation.

    (X, Y, Z) jointly Gaussian with E[X|Z]=ρ_XZ·Z, E[Y|Z]=ρ_YZ·Z,
    Var(X|Z) = 1−ρ_XZ², Var(Y|Z) = 1−ρ_YZ².
    Conditional covariance: Cov(X,Y|Z) = ρ_XY − ρ_XZ·ρ_YZ.
    Partial correlation:
        ρ = (ρ_XY − ρ_XZ·ρ_YZ) / sqrt((1−ρ_XZ²)·(1−ρ_YZ²)).
    """
    rho_XY: float = 0.5
    rho_XZ: float = 0.3
    rho_YZ: float = 0.4

    @property
    def N(self) -> float:  # numerator: E[(Y−μ_Y(Z))(X−μ_X(Z))]
        return self.rho_XY - self.rho_XZ * self.rho_YZ

    @property
    def D_X(self) -> float:  # E[(X−μ_X(Z))²]
        return 1.0 - self.rho_XZ ** 2

    @property
    def D_Y(self) -> float:  # E[(Y−μ_Y(Z))²]
        return 1.0 - self.rho_YZ ** 2

    @property
    def psi(self) -> float:
        return self.N / np.sqrt(self.D_X * self.D_Y)

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        cov = np.array(
            [
                [1.0, self.rho_XY, self.rho_XZ],
                [self.rho_XY, 1.0, self.rho_YZ],
                [self.rho_XZ, self.rho_YZ, 1.0],
            ]
        )
        L = np.linalg.cholesky(cov)
        z = rng.standard_normal((n, 3))
        out = z @ L.T
        return {"X": out[:, 0], "Y": out[:, 1], "Z": out[:, 2]}


@dataclass(frozen=True)
class ExponentialCoxDGP:
    """Cox PH with constant baseline λ_T. Z ~ N(0,1).
    T | Z ~ Exp(λ_T·exp(β·Z)), C | Z ~ Exp(λ_C) ⫫ T, Y = T∧C, Δ = 1{T≤C}.

    Cumulative baseline hazard Λ_0(t) = λ_T·t. Used in the per-s
    integration test in test_textbook_monte_carlo.py:test_cox_per_s_*.
    """
    beta: float = 0.3
    lam_T: float = 0.5
    lam_C: float = 0.4

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        z = rng.standard_normal(n)
        rate_T = self.lam_T * np.exp(self.beta * z)
        t = rng.exponential(scale=1.0 / rate_T)
        c = rng.exponential(scale=1.0 / self.lam_C, size=n)
        y = np.minimum(t, c)
        delta = (t <= c).astype(float)
        return {"Z": z, "T": t, "C": c, "Y": y, "Delta": delta}

    def fisher_eff_analytic(self, n_ref: int = 200_000, seed: int = 1234) -> float:
        """Efficient information Ĩ_β under this DGP: a closed-form integral
        over s whose Z-averages M_k(s) come from a large independent
        Monte-Carlo draw over Z (NOT from the sample used to evaluate φ).

        Ĩ_β = ∫_0^∞ [M₂(s)/M₀(s) − (M₁/M₀)²(s)] · M₀(s) · dΛ_0(s)
            = λ_T · ∫_0^∞ (M₀·M₂ − M₁²)/M₀ ds.

        We integrate on a fine grid up to 30/(λ_T+λ_C) where survival is
        negligible.
        """
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(n_ref)
        ebz = np.exp(self.beta * z)
        s_max = 30.0 / (self.lam_T + self.lam_C)
        s_grid = np.linspace(0.0, s_max, 4096)
        ds = s_grid[1] - s_grid[0]
        # M_k(s) = E[Z^k · e^{βZ} · exp(−(λ_T·e^{βZ} + λ_C)·s)].
        s_col = s_grid[:, None]
        survival = np.exp(-(self.lam_T * ebz + self.lam_C) * s_col)
        M0 = (ebz * survival).mean(axis=1)
        M1 = (z * ebz * survival).mean(axis=1)
        M2 = (z * z * ebz * survival).mean(axis=1)
        eps = 1e-12
        integrand = (M0 * M2 - M1 ** 2) / np.maximum(M0, eps)
        return float(self.lam_T * integrand.sum() * ds)


@dataclass(frozen=True)
class LinearIVControlDGP:
    """Linear IV with a control function — closed-form Gaussian DGP.

    Structural equations:
        Z ~ N(0, 1)
        Γ | Z ~ Bern(π(Z))               π(Z) = expit(α₀ + α₁·Z)
        A | Γ, Z ~ N(γ₀ + γ₁·Γ + γ₂·Z, σ_A²)
        Y | A, Z ~ N(β·A + δ₀ + δ₁·Z, σ_Y²)

    Implicit IV moment:
        E[(Y − β·A − g(Z))·(Γ − π(Z))] = 0
    with g(Z) = E[Y − β·A | Z] = δ₀ + δ₁·Z under correct specification
    (the β·A piece partials out exactly because A enters linearly).

    The EIF is
        φ_β(O) = ε_Y·(Γ − π(Z)) / (γ₁·E[π(Z)·(1 − π(Z))])
    where ε_Y = Y − β·A − δ₀ − δ₁·Z. Hence
        Var(φ_β) = σ_Y² / (γ₁²·E[π(1−π)]),
        Ĩ_β     = 1/Var(φ_β) = γ₁²·E[π(1−π)] / σ_Y².

    ``E[π(1−π)]`` is non-elementary in α₁; we compute it with a fixed-seed
    high-density reference draw at construction time and cache it on
    first access via ``_e_pi_one_minus_pi``.
    """
    alpha0: float = 0.2
    alpha1: float = 1.0
    gamma0: float = 0.1
    gamma1: float = 0.8
    gamma2: float = 0.4
    delta0: float = -0.3
    delta1: float = 0.5
    beta: float = 1.2
    sigma_A: float = 0.6
    sigma_Y: float = 0.5

    def _expit(self, u: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-u))

    def pi(self, z: np.ndarray) -> np.ndarray:
        return self._expit(self.alpha0 + self.alpha1 * z)

    def g_of_Z(self, z: np.ndarray) -> np.ndarray:
        # g(Z) = E[Y − β·A | Z] under correct specification.
        return self.delta0 + self.delta1 * z

    def E_A_given_Z(self, z: np.ndarray) -> np.ndarray:
        # E[A | Z] = γ₀ + γ₁·π(Z) + γ₂·Z.
        return self.gamma0 + self.gamma1 * self.pi(z) + self.gamma2 * z

    def _E_pi_one_minus_pi(self, n_ref: int = 200_000, seed: int = 9876) -> float:
        rng = np.random.default_rng(seed)
        z_ref = rng.standard_normal(n_ref)
        pi_ref = self.pi(z_ref)
        return float(np.mean(pi_ref * (1.0 - pi_ref)))

    @property
    def fisher_eff(self) -> float:
        return (self.gamma1 ** 2) * self._E_pi_one_minus_pi() / (self.sigma_Y ** 2)

    @property
    def var_eff_analytic(self) -> float:
        return 1.0 / self.fisher_eff

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        z = rng.standard_normal(n)
        pi_z = self.pi(z)
        gam = (rng.uniform(size=n) < pi_z).astype(int)
        a = (
            self.gamma0 + self.gamma1 * gam + self.gamma2 * z
            + self.sigma_A * rng.standard_normal(n)
        )
        y = (
            self.beta * a + self.delta0 + self.delta1 * z
            + self.sigma_Y * rng.standard_normal(n)
        )
        return {"Z": z, "Gamma": gam, "A": a, "Y": y}

    def canonical_eif(self, sample: dict[str, np.ndarray]) -> np.ndarray:
        z = sample["Z"]
        gam = sample["Gamma"].astype(float)
        a = sample["A"]
        y = sample["Y"]
        eps_Y = y - self.beta * a - self.delta0 - self.delta1 * z
        denom = self.gamma1 * self._E_pi_one_minus_pi()
        return eps_Y * (gam - self.pi(z)) / denom


__all__ = [
    "GaussianLinearPLR",
    "GaussianDensitySquaredDGP",
    "BivariateGaussianCov",
    "LogisticAIPW",
    "GaussianLocationFamily",
    "WeightedGaussianRegression",
    "HeteroskedasticGaussianDGP",
    "WeightedECCGaussianDGP",
    "DiscreteXConditionalMeanDGP",
    "BinaryInstrumentDGP",
    "GaussianQTEDGP",
    "GaussianPartialCorrDGP",
    "ExponentialCoxDGP",
    "LinearIVControlDGP",
]
