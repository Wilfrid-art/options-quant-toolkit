# Binomial tree models for American and European option pricing
# Reference: Hull, Chapter 13 (10th ed.)

import numpy as np
from typing import Optional
from .black_scholes import bsm_price


def crr_binomial(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    N: int,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
) -> float:
    """
    Cox-Ross-Rubinstein binomial tree for option pricing.

    Parameters
    ----------
    S : float - Spot price
    K : float - Strike price
    T : float - Time to expiration (years)
    r : float - Risk-free rate (continuous)
    sigma : float - Volatility
    N : int - Number of time steps
    q : float - Continuous dividend yield
    option_type : str - 'call' or 'put'
    american : bool - True for American, False for European

    Returns
    -------
    float - Option price

    Reference: Hull 10th ed., Section 13.6-13.8
    """
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))       # Up factor
    d = 1.0 / u                            # Down factor
    disc = np.exp(-r * dt)                 # Discount per step
    p = (np.exp((r - q) * dt) - d) / (u - d)  # Risk-neutral probability

    if p < 0 or p > 1:
        raise ValueError(f"Arbitrage: p={p:.4f} outside [0,1]. Check parameters.")

    # Build price tree at maturity (only need terminal payoffs)
    # Use vectorized approach for efficiency
    j = np.arange(N + 1)
    ST = S * u ** (N - j) * d ** j  # Terminal stock prices

    if option_type == "call":
        values = np.maximum(ST - K, 0.0)
    else:
        values = np.maximum(K - ST, 0.0)

    # Backward induction
    for i in range(N - 1, -1, -1):
        values = disc * (p * values[:-1] + (1 - p) * values[1:])
        if american:
            # Stock prices at step i
            Si = S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
            if option_type == "call":
                exercise = np.maximum(Si - K, 0.0)
            else:
                exercise = np.maximum(K - Si, 0.0)
            values = np.maximum(values, exercise)

    return float(values[0])


def binomial_convergence(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    american: bool = False,
    N_max: int = 500,
    step: int = 5,
) -> dict:
    """
    Study convergence of binomial tree to BSM price.

    Returns dict with 'steps' and 'prices' arrays.
    """
    bsm = bsm_price(S, K, T, r, sigma, q, option_type) if not american else None
    steps = np.arange(5, N_max + 1, step, dtype=np.int64)
    prices = np.array([crr_binomial(S, K, T, r, sigma, int(n), q, option_type, american)
                       for n in steps])
    return {
        "steps": steps,
        "prices": prices,
        "bsm_price": bsm,
    }
