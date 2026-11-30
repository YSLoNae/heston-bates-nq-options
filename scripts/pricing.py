"""European option pricing and implied volatility.

Conventions
-----------
S0, K : positive spot and strike prices.
r, q : continuously compounded annual rates.
T : time to maturity in years.
sigma : annualized volatility (not variance).
v0, theta : initial and long-run annualized variance.
kappa : variance mean-reversion speed.
xi : volatility of variance (vol-of-vol).
rho : spot/variance Brownian correlation.
Prices are in currency units; IVs are decimal annualized volatilities.
"""

from functools import partial

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Black-Scholes
# ---------------------------------------------------------------------------

def bs_call(K, S0, r, q, T, sigma):
    """European Black-Scholes call price (scalar inputs)."""
    if K <= 0 or S0 <= 0 or T < 0 or sigma < 0:
        raise ValueError("Invalid Black-Scholes inputs.")
    A = S0 * np.exp(-q * T)
    B = K * np.exp(-r * T)
    if T == 0 or sigma == 0:
        return max(A - B, 0.0)
    s = sigma * np.sqrt(T)
    d1 = (np.log(S0 / K) + (r - q) * T) / s + 0.5 * s
    d2 = d1 - s
    return A * norm.cdf(d1) - B * norm.cdf(d2)


def bs_put(K, S0, r, q, T, sigma):
    """European Black-Scholes put price (scalar inputs)."""
    if K <= 0 or S0 <= 0 or T < 0 or sigma < 0:
        raise ValueError("Invalid Black-Scholes inputs.")
    A = S0 * np.exp(-q * T)
    B = K * np.exp(-r * T)
    if T == 0 or sigma == 0:
        return max(B - A, 0.0)
    s = sigma * np.sqrt(T)
    d1 = (np.log(S0 / K) + (r - q) * T) / s + 0.5 * s
    d2 = d1 - s
    return B * norm.cdf(-d2) - A * norm.cdf(-d1)


def bs_iv(K, S0, r, q, T, op, is_call=True, *, xtol=1e-12):
    """Invert a European option price using Brent's method."""
    if not np.all(np.isfinite([K, S0, r, q, T, op])):
        raise ValueError("Inputs must be finite.")
    if K <= 0 or S0 <= 0 or T <= 0:
        raise ValueError("K, S0 and T must be positive.")
    A = S0 * np.exp(-q * T)
    B = K * np.exp(-r * T)
    lower = max(A - B, 0.0) if is_call else max(B - A, 0.0)
    upper = A if is_call else B
    if op < lower or op >= upper:
        raise ValueError("Option price outside finite-IV bounds.")
    if op == lower:
        return 0.0
    price_fn = bs_call if is_call else bs_put

    def objective(sigma):
        return price_fn(K, S0, r, q, T, sigma) - op

    hi = 1.0
    while objective(hi) < 0 and hi < 128.0:
        hi *= 2.0
    return brentq(objective, 0.0, hi, xtol=xtol)


# ---------------------------------------------------------------------------
# Generic CF-based European call pricing
# ---------------------------------------------------------------------------

def cf_call(K, S0, r, q, T, cf, *,
            epsabs=1.49e-8, epsrel=1.49e-8, limit=50):
    """Return (C, P1, P2) by Gil-Pelaez inversion.

    cf(u) describes ln(S_T) and must have a finite first exponential
    moment. S0 and q are retained for backward compatibility.
    For non-martingale models C is a discounted expected payoff,
    not necessarily an arbitrage-free price. At atoms, inversion
    returns midpoint tail probabilities.
    """
    if not np.isfinite(K) or K <= 0:
        raise ValueError("K must be positive and finite.")
    log_K = np.log(K)
    phi_mi = complex(cf(-1j))
    if (not np.isfinite(phi_mi) or phi_mi.real <= 0
            or not np.isclose(phi_mi.imag, 0.0, atol=1e-10)):
        raise ValueError("Invalid first moment: cf(-1j).")
    phi_mi = phi_mi.real

    def f2(u):
        return np.imag(np.exp(-1j * u * log_K) * cf(u)) / u

    def f1(u):
        return np.imag(np.exp(-1j * u * log_K)
                       * cf(u - 1j) / phi_mi) / u

    quad_kwargs = dict(epsabs=epsabs, epsrel=epsrel, limit=limit)
    I2, _ = quad(f2, 0, np.inf, **quad_kwargs)
    I1, _ = quad(f1, 0, np.inf, **quad_kwargs)
    p2 = 0.5 + I2 / np.pi
    p1 = 0.5 + I1 / np.pi
    C = np.exp(-r * T) * (phi_mi * p1 - K * p2)
    return C, p1, p2


# ---------------------------------------------------------------------------
# Generic model implied volatility smile
# ---------------------------------------------------------------------------

def model_smile(K_array, params, call_fn):
    """Return OTM implied volatilities for a martingale model.

    call_fn(K) returns (C, P1, P2). Invalid prices or failed IV
    inversions return np.nan; programming errors are not suppressed.
    """
    S0, r, q, T = (params[k] for k in ('S0', 'r', 'q', 'T'))
    F = S0 * np.exp((r - q) * T)
    spot_pv = S0 * np.exp(-q * T)
    discount = np.exp(-r * T)
    result = []

    for K in K_array:
        is_call = K >= F
        try:
            price = call_fn(K)[0]
            if not is_call:
                price -= spot_pv - K * discount
            if not np.isfinite(price):
                raise ValueError("Invalid option price.")
            iv = bs_iv(K=K, op=price, is_call=is_call, **params)
        except ValueError:
            iv = np.nan
        result.append(iv)
    return np.array(result)


# ---------------------------------------------------------------------------
# Heston characteristic function
# ---------------------------------------------------------------------------

def _heston_cf_regular(u, S0, r, q, T, v0,
                       kappa, theta, xi, rho):
    """
    Shared formula for scalar and array inputs
    away from special points.
    """
    # Deterministic variance limit.
    if xi == 0:
        V = (
            v0 * T if kappa == 0 else
            theta * T
            + (v0 - theta)
            * (-np.expm1(-kappa * T)) / kappa
        )

        return np.exp(
            1j * u * (
                np.log(S0) + (r - q) * T - 0.5 * V
            )
            - 0.5 * u**2 * V
        )

    # Little Heston Trap.
    b = kappa - rho * xi * u * 1j
    d = np.sqrt(b**2 + xi**2 * (1j * u + u**2))
    g = (b - d) / (b + d)

    E = np.exp(-d * T)

    C = (
        (r - q) * u * T * 1j
        + kappa * theta / xi**2
        * (
            (b - d) * T
            - 2 * np.log((1 - g * E) / (1 - g))
        )
    )

    D = (
        (b - d) / xi**2
        * (1 - E) / (1 - g * E)
    )

    return np.exp(C + D * v0 + 1j * u * np.log(S0))

def heston_cf(u, S0, r, q, T, v0, kappa, theta, xi, rho):
    """
    CF of ln(S_T), Little Heston Trap;
    scalar or array input.

    Scalars bypass array allocation and masking.
    Arrays preserve shape and handle exact values
    at 0 and -i by masking.

    xi=0 uses deterministic variance.
    """

    # --------------------------------------------------
    # Scalar fast path
    # --------------------------------------------------
    if np.isscalar(u):

        if u == 0:
            return 1.0 + 0j

        if u == -1j:
            return complex(S0 * np.exp((r - q) * T))

        return _heston_cf_regular(
            u, S0, r, q, T, v0, kappa, theta, xi, rho
        )

    # --------------------------------------------------
    # Array path
    # --------------------------------------------------
    u = np.asarray(u, dtype=np.complex128)

    # Handle zero-dimensional NumPy arrays.
    if u.ndim == 0:
        return heston_cf(
            u.item(), S0, r, q, T,
            v0, kappa, theta, xi, rho
        )

    out = np.empty_like(u)

    zero = u == 0
    minus_i = u == -1j
    regular = ~(zero | minus_i)

    out[zero] = 1.0 + 0j
    out[minus_i] = S0 * np.exp((r - q) * T)

    if np.any(regular):
        out[regular] = _heston_cf_regular(
            u[regular], S0, r, q, T,
            v0, kappa, theta, xi, rho
        )

    return out


# ---------------------------------------------------------------------------
# Heston thin wrappers
# ---------------------------------------------------------------------------

def heston_call(K, S0, r, q, T, v0, kappa, theta, xi, rho,
                **quad_kwargs):
    """Return (C, P1, P2) under Heston."""
    cf = partial(heston_cf, S0=S0, r=r, q=q, T=T,
                 v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho)
    return cf_call(K, S0, r, q, T, cf, **quad_kwargs)


def heston_smile(K_array, params, heston_params, **quad_kwargs):
    """Return Heston implied volatilities for K_array."""
    call_fn = partial(heston_call, **params, **heston_params, **quad_kwargs)
    return model_smile(K_array, params, call_fn)

# ---------------------------------------------------------------------------
# Bates thin wrappers
# ---------------------------------------------------------------------------

def bates_cf(u, S0, r, q, T, v0, kappa, theta, xi, rho, lam, mu_J, sigma_J):
    h_cf = heston_cf(
        u=u, S0=S0, r=r, q=q, T=T, v0=v0,
        kappa=kappa, theta=theta, xi=xi, rho=rho
    )

    k_bar = np.exp(mu_J + 0.5 * sigma_J ** 2) - 1
    jump_one = np.exp(1j * u * mu_J - 0.5 * (sigma_J**2) * (u**2))
    jump_cf = np.exp(lam * T * (jump_one - 1 - 1j * u * k_bar))

    return h_cf * jump_cf

def bates_call(K, S0, r, q, T, v0, kappa, theta, xi, rho, lam, mu_J, sigma_J,
                **quad_kwargs):
    cf = partial(bates_cf, S0=S0, r=r, q=q, T=T, v0=v0,
                kappa=kappa, theta=theta, xi=xi, rho=rho,
                lam=lam, mu_J=mu_J, sigma_J=sigma_J)
    return cf_call(K, S0, r, q, T, cf, **quad_kwargs)

def bates_smile(K_array, params, heston_params, bates_params, **quad_kwargs):
    call_fn = partial(bates_call, **params, **heston_params, **bates_params, **quad_kwargs)
    return model_smile(K_array, params, call_fn)

# ---------------------------------------------------------------------------
# Fast smile pricing: one characteristic-function evaluation per expiry
# ---------------------------------------------------------------------------
#
# cf_call above integrates with quad, one strike at a time. That is fine for
# single prices, but slow and noisy inside a calibration:
#
#   1. Speed: cf(u) does not depend on the strike K, yet quad recomputes it
#      for every strike.
#   2. Noise: quad is adaptive. When a parameter changes slightly, quad may
#      split the integration range differently, so the price jumps by up to
#      its tolerance (about 1e-8 relative). The optimizer's finite differences
#      see these jumps as noise (see CALIBRATION.md, section 3).
#
# The functions below use one fixed set of Gauss-Legendre nodes per expiry:
# cf is evaluated once on those nodes and reused for every strike, and the
# result changes smoothly with the parameters.
#
# Implied vols are inverted with a vectorized Newton / bisection method
# (bs_iv_vec), which handles all strikes of an expiry at once.

def _integration_limit(cf, phi_mi, log_tol, u_cap=1e4):
    """Upper limit u_max of the Gil-Pelaez integrals.

    Beyond u_max both integrands are smaller than exp(-log_tol), i.e.
    negligible. The limit is found by doubling u until the characteristic
    function is small enough, then refined with brentq, so that it moves
    smoothly when the parameters change.
    """
    def log_size(u):
        size = max(abs(cf(u)), abs(cf(u - 1j)) / phi_mi)
        return np.log(size + 1e-300) + log_tol      # 1e-300 avoids log(0)

    u = 1.0
    while log_size(u) > 0:
        u *= 2.0
        if u >= u_cap:
            return u_cap
    if u == 1.0:
        return 1.0
    return brentq(log_size, u / 2, u, xtol=1e-10, rtol=1e-12)


def _integration_nodes(u_max, max_abs_log_K, nodes_per_panel, panels_per_period):
    """Composite Gauss-Legendre nodes and weights on [0, u_max].

    The integrands oscillate like exp(-iu lnK): one full wave every
    2 pi / |lnK| in u. A single polynomial rule cannot follow hundreds of
    waves, so [0, u_max] is cut into equal panels, each covering at most
    1 / panels_per_period of a wave, with nodes_per_panel nodes in each.
    """
    waves = u_max * max_abs_log_K / (2 * np.pi)
    n_panels = max(8, int(np.ceil(panels_per_period * waves)))
    x, w = np.polynomial.legendre.leggauss(nodes_per_panel)   # on [-1, 1]
    edges = np.linspace(0.0, u_max, n_panels + 1)
    half = 0.5 * np.diff(edges)                                # half panel widths
    mid = 0.5 * (edges[:-1] + edges[1:])                       # panel centres
    u = (mid[:, None] + half[:, None] * x[None, :]).ravel()
    weights = (half[:, None] * w[None, :]).ravel()
    return u, weights


def cf_call_grid(K_array, S0, r, q, T, cf, *, log_tol=40.0,
                 nodes_per_panel=16, panels_per_period=2.0):
    """Return (C, P1, P2) arrays for all strikes, by Gil-Pelaez inversion.

    Same formula as cf_call, but all strikes share one fixed set of
    Gauss-Legendre nodes on [0, u_max]:

        P2 = 1/2 + 1/pi * integral of Im[exp(-iu lnK) cf(u)] / u
        P1 = 1/2 + 1/pi * integral of Im[exp(-iu lnK) cf(u - i) / cf(-i)] / u
        C  = exp(-rT) * (cf(-i) * P1 - K * P2)

    Call it with S0 = 1 and strikes divided by S0 (see model_smile_fast):
    then lnK is small and exp(-iu lnK) and cf(u) have small phases.
    """
    K = np.asarray(K_array, dtype=float)
    phi_mi = complex(cf(-1j))
    if (not np.isfinite(phi_mi) or phi_mi.real <= 0
            or not np.isclose(phi_mi.imag, 0.0, atol=1e-10)):
        raise ValueError("Invalid first moment: cf(-1j).")
    phi_mi = phi_mi.real

    log_K = np.log(K)
    u_max = _integration_limit(cf, phi_mi, log_tol)
    u, w = _integration_nodes(u_max, max(np.abs(log_K).max(), 0.05),
                              nodes_per_panel, panels_per_period)

    # The characteristic function, evaluated once for all strikes.
    phi = cf(u)
    phi_shift = cf(u - 1j) / phi_mi

    # One row per strike, one column per node.
    phase = np.exp(-1j * np.outer(log_K, u))
    I2 = (np.imag(phase * phi) / u) @ w
    I1 = (np.imag(phase * phi_shift) / u) @ w

    p2 = 0.5 + I2 / np.pi
    p1 = 0.5 + I1 / np.pi
    C = np.exp(-r * T) * (phi_mi * p1 - K * p2)
    return C, p1, p2


def bs_price_vec(K, S0, r, q, T, sigma, is_call):
    """Black-Scholes prices and vegas for arrays (sigma > 0)."""
    A = S0 * np.exp(-q * T)
    B = K * np.exp(-r * T)
    s = sigma * np.sqrt(T)
    d1 = np.log(A / B) / s + 0.5 * s
    d2 = d1 - s
    call = A * ndtr(d1) - B * ndtr(d2)
    put = B * ndtr(-d2) - A * ndtr(-d1)
    vega = A * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * np.sqrt(T)
    return np.where(is_call, call, put), vega


def bs_iv_vec(K, S0, r, q, T, op, is_call, *, xtol=1e-12, max_iter=200):
    """Vectorized implied volatility; same result as bs_iv, element by element.

    Each strike keeps a bracket [lo, hi] that contains its implied vol.
    A Newton step is taken when it stays inside the bracket, otherwise
    the bracket is halved (bisection). Prices outside the range where an
    implied vol exists give np.nan.
    """
    K = np.asarray(K, dtype=float)
    op = np.asarray(op, dtype=float)
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), K.shape)

    A = S0 * np.exp(-q * T)
    B = K * np.exp(-r * T)
    lower = np.where(is_call, np.maximum(A - B, 0.0), np.maximum(B - A, 0.0))
    upper = np.where(is_call, A, B)
    valid = np.isfinite(op) & (op > lower) & (op < upper)

    # Initial bracket: lo = 0, hi doubled until it is above the implied vol.
    lo = np.zeros_like(K)
    hi = np.ones_like(K)
    for _ in range(7):                                  # up to hi = 128
        too_low = valid & (bs_price_vec(K, S0, r, q, T, hi, is_call)[0] < op)
        if not too_low.any():
            break
        hi = np.where(too_low, 2 * hi, hi)

    # Start where vega is largest, sqrt(2 |ln(F/K)| / T), kept inside the bracket.
    sigma = np.sqrt(2 * np.abs(np.log(A / B)) / T)
    sigma = np.clip(sigma, 0.05, 0.5 * hi)

    for _ in range(max_iter):
        price, vega = bs_price_vec(K, S0, r, q, T, sigma, is_call)
        diff = price - op
        hi = np.where(diff > 0, sigma, hi)
        lo = np.where(diff <= 0, sigma, lo)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = sigma - diff / vega
        use_newton = (vega > 0) & (newton > lo) & (newton < hi)
        new_sigma = np.where(use_newton, newton, 0.5 * (lo + hi))
        done = np.abs(new_sigma - sigma) < xtol
        sigma = new_sigma
        if np.all(done | ~valid):
            break

    return np.where(valid, sigma, np.nan)


def model_smile_fast(K_array, params, cf_unit_spot):
    """OTM implied volatilities for all strikes of one expiry.

    cf_unit_spot(u) is the model's characteristic function with S0 = 1.
    Heston and Bates prices scale with the spot (doubling S0 and K doubles
    the price), so we price strikes K / S0 with spot 1 and multiply by S0.
    This keeps the phases inside the integral small, which avoids rounding
    errors when S0 is large (NQ is about 30,000).
    """
    S0, r, q, T = (params[k] for k in ('S0', 'r', 'q', 'T'))
    K = np.asarray(K_array, dtype=float)
    F = S0 * np.exp((r - q) * T)
    is_call = K >= F

    calls = S0 * cf_call_grid(K / S0, 1.0, r, q, T, cf_unit_spot)[0]
    # Out-of-the-money puts from put-call parity: P = C - (S0 e^{-qT} - K e^{-rT}).
    prices = np.where(is_call, calls, calls - (S0 * np.exp(-q * T) - K * np.exp(-r * T)))
    return bs_iv_vec(K, S0, r, q, T, prices, is_call)


def heston_smile_fast(K_array, params, heston_params):
    """Heston implied volatilities for K_array; fast version of heston_smile."""
    cf = partial(heston_cf, S0=1.0, r=params['r'], q=params['q'], T=params['T'],
                 **heston_params)
    return model_smile_fast(K_array, params, cf)


def bates_smile_fast(K_array, params, heston_params, bates_params):
    """Bates implied volatilities for K_array; fast version of bates_smile."""
    cf = partial(bates_cf, S0=1.0, r=params['r'], q=params['q'], T=params['T'],
                 **heston_params, **bates_params)
    return model_smile_fast(K_array, params, cf)
