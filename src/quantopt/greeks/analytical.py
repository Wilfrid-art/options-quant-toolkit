# Analytical Greeks for Black-Scholes-Merton model
# Reference: Hull, Chapter 19 (10th ed.)

from typing import Union

import numpy as np
from scipy.stats import norm

# Functions broadcast over spot price — S can be scalar or np.ndarray
_S = Union[float, np.ndarray]


def delta(
    S: _S, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> _S:
    """Rate of change of option price with respect to underlying."""
    if T <= 0:
        # np.where is safe for both scalar and array S (avoids truth-value ambiguity)
        S = np.asarray(S)
        if option_type == "call":
            return np.where(S > K, np.exp(-q * T), 0.0)
        else:
            return np.where(S < K, -np.exp(-q * T), 0.0)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    if option_type == "call":
        return np.exp(-q * T) * norm.cdf(d1)
    else:
        return np.exp(-q * T) * (norm.cdf(d1) - 1.0)


def gamma(
    S: _S, K: float, T: float, r: float, sigma: float, q: float = 0.0,
) -> _S:
    """Rate of change of delta with respect to underlying (same for call/put)."""
    if T <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def theta(
    S: _S, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> _S:
    """Rate of change of option price with respect to time (per year)."""
    if T <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    term1 = -S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    if option_type == "call":
        term2 = q * S * np.exp(-q * T) * norm.cdf(d1)
        term3 = -r * K * np.exp(-r * T) * norm.cdf(d2)
    else:
        term2 = -q * S * np.exp(-q * T) * norm.cdf(-d1)
        term3 = r * K * np.exp(-r * T) * norm.cdf(-d2)

    return term1 + term2 + term3


def vega(
    S: _S, K: float, T: float, r: float, sigma: float, q: float = 0.0,
) -> _S:
    """Rate of change of option price with respect to volatility (same for call/put)."""
    if T <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def rho(
    S: _S, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> _S:
    """Rate of change of option price with respect to interest rate."""
    if T <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2)
    else:
        return -K * T * np.exp(-r * T) * norm.cdf(-d2)


def all_greeks(
    S: _S, K: float, T: float, r: float, sigma: float,
    q: float = 0.0, option_type: str = "call",
) -> dict:
    """Compute all Greeks at once, sharing d1/d2 computation (no redundant recomputes)."""
    if T <= 0:
        return {
            "delta": delta(S, K, T, r, sigma, q, option_type),
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "rho": 0.0,
        }

    sqrt_T = np.sqrt(T)
    d1_val = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2_val = d1_val - sigma * sqrt_T
    exp_qT = np.exp(-q * T)
    exp_rT = np.exp(-r * T)
    pdf_d1 = norm.pdf(d1_val)

    gamma_v = exp_qT * pdf_d1 / (S * sigma * sqrt_T)
    vega_v  = S * exp_qT * pdf_d1 * sqrt_T
    term1   = -S * exp_qT * pdf_d1 * sigma / (2 * sqrt_T)

    if option_type == "call":
        delta_v = exp_qT * norm.cdf(d1_val)
        theta_v = term1 + q * S * exp_qT * norm.cdf(d1_val) - r * K * exp_rT * norm.cdf(d2_val)
        rho_v   = K * T * exp_rT * norm.cdf(d2_val)
    else:
        delta_v = exp_qT * (norm.cdf(d1_val) - 1.0)
        theta_v = term1 - q * S * exp_qT * norm.cdf(-d1_val) + r * K * exp_rT * norm.cdf(-d2_val)
        rho_v   = -K * T * exp_rT * norm.cdf(-d2_val)

    return {
        "delta": delta_v,
        "gamma": gamma_v,
        "theta": theta_v,
        "vega": vega_v,
        "rho": rho_v,
    }
