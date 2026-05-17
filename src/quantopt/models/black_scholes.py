# Core pricing models: Black-Scholes-Merton, Black model for futures
# Reference: Hull, Chapters 13-15

import numpy as np
from scipy.stats import norm
from typing import Optional


def bsm_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
) -> float:
    """
    Black-Scholes-Merton price for European option.

    Parameters
    ----------
    S : float - Spot price of underlying
    K : float - Strike price
    T : float - Time to expiration (years)
    r : float - Risk-free rate (annual, continuous)
    sigma : float - Volatility (annual)
    q : float - Continuous dividend yield (default 0)
    option_type : str - 'call' or 'put'

    Returns
    -------
    float - Option price

    Reference: Hull 10th ed., Eq. 15.20
    """
    if T <= 0:
        if option_type == "call":
            return max(S - K, 0.0)
        else:
            return max(K - S, 0.0)

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

    return price


def black_price(
    F: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """
    Black (1976) model for pricing options on futures.

    Parameters
    ----------
    F : float - Futures price
    K : float - Strike price
    T : float - Time to expiration (years)
    r : float - Risk-free rate (annual, continuous)
    sigma : float - Volatility (annual)
    option_type : str - 'call' or 'put'

    Returns
    -------
    float - Option price

    Reference: Hull 10th ed., Chapter 28
    """
    if T <= 0:
        if option_type == "call":
            return max(F - K, 0.0)
        else:
            return max(K - F, 0.0)

    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        price = np.exp(-r * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))

    return price


def implied_vol(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    tol: float = 1e-8,
    max_iter: int = 200,
) -> Optional[float]:
    """
    Compute implied volatility using Brent's method via scipy.optimize.brentq.

    Parameters
    ----------
    market_price : float - Observed market price of the option
    S, K, T, r, q : float - Standard BSM parameters
    option_type : str - 'call' or 'put'
    tol : float - Convergence tolerance
    max_iter : int - Maximum iterations

    Returns
    -------
    float or None - Implied volatility, or None if not converged

    Reference: Hull 10th ed., Section 15.12
    """
    from scipy.optimize import brentq

    if T <= 1e-10:
        return None

    # Intrinsic value check
    if option_type == "call":
        intrinsic = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
    else:
        intrinsic = max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)

    if market_price <= intrinsic + 1e-12:
        return None

    def objective(sigma):
        return bsm_price(S, K, T, r, sigma, q, option_type) - market_price

    try:
        root = brentq(objective, 1e-6, 10.0, xtol=tol, maxiter=max_iter)
        return float(root)
    except ValueError:
        return None


def bsm_vega(S: float, K: float, T: float, r: float, q: float, sigma: float) -> float:
    """Vega of a European option (same for call and put)."""
    if T <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)
