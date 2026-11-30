"""
Monte Carlo simulation of the Heston model (used in notebooks/04_monte_carlo.ipynb).

An independent check of the Fourier prices in pricing.py, and a direct look at
the return distribution behind the smiles.

Scheme: log-Euler for the price, full-truncation Euler for the variance
(v+ = max(v, 0) inside the square roots), both updated with the variance at
the start of each step. Correlated shocks: Z_S = Z1, Z_v = rho Z1 + sqrt(1 - rho^2) Z2.
"""

import numpy as np


def heston_mc(params, heston_params, n_paths=100_000, n_steps=252, n_save=10, seed=42):
    """Simulate Heston paths.

    Returns (S_T, s_path, v_path): the terminal prices of all paths, and the
    full price and variance paths of the first n_save paths (for plotting).
    """
    dt = params['T'] / n_steps
    rng = np.random.default_rng(seed)
    s_path = np.empty((n_steps + 1, n_save))
    v_path = np.empty((n_steps + 1, n_save))

    S = np.full(n_paths, params['S0'], dtype=float)
    v = np.full(n_paths, heston_params['v0'], dtype=float)
    s_path[0] = S[:n_save]
    v_path[0] = v[:n_save]

    for i in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)

        z_s = z1
        z_v = heston_params['rho'] * z1 + np.sqrt(1 - heston_params['rho'] ** 2) * z2

        v_pos = np.maximum(v, 0)

        S *= np.exp((params['r'] - params['q'] - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z_s)
        v += (
            heston_params['kappa'] * (heston_params['theta'] - v_pos) * dt
            + heston_params['xi'] * np.sqrt(v_pos * dt) * z_v
        )

        s_path[i + 1] = S[:n_save]
        v_path[i + 1] = v[:n_save]

    return S, s_path, v_path


def mc_price(S_T, K, params, is_call=True):
    """Discounted average payoff and its standard error, from simulated terminal prices."""
    if is_call:
        payoff = np.maximum(S_T - K, 0)
    else:
        payoff = np.maximum(K - S_T, 0)

    discounted_payoff = payoff * np.exp(-params['r'] * params['T'])
    price = np.mean(discounted_payoff)
    se = np.std(discounted_payoff, ddof=1) / np.sqrt(len(S_T))
    return price, se
