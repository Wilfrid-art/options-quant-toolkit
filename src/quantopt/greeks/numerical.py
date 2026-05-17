# Numerical Greeks via finite differences
# Reference: Hull, Chapter 19

import numpy as np
from typing import Any, Callable


def numerical_delta(price_func: Callable, S: float, dS_rel: float = 1e-4, **kwargs: Any) -> float:
    """Central finite difference delta. Bump size = S * dS_rel (relative)."""
    dS = max(S * dS_rel, 1e-6)
    return (price_func(S + dS, **kwargs) - price_func(S - dS, **kwargs)) / (2 * dS)


def numerical_gamma(price_func: Callable, S: float, dS_rel: float = 1e-3, **kwargs: Any) -> float:
    """Central finite difference gamma. Bump size = S * dS_rel (relative)."""
    dS = max(S * dS_rel, 1e-6)
    return (price_func(S + dS, **kwargs) - 2 * price_func(S, **kwargs) + price_func(S - dS, **kwargs)) / (dS**2)


def numerical_theta(price_func: Callable, T: float, dT: float = 1 / 365, **kwargs: Any) -> float:
    """Forward finite difference theta (per year)."""
    return (price_func(T=T - dT, **kwargs) - price_func(T=T, **kwargs)) / dT


def numerical_vega(price_func: Callable, sigma: float, dsig: float = 0.001, **kwargs: Any) -> float:
    """Central finite difference vega."""
    return (price_func(sigma=sigma + dsig, **kwargs) - price_func(sigma=sigma - dsig, **kwargs)) / (2 * dsig)


def numerical_rho(price_func: Callable, r: float, dr: float = 0.0001, **kwargs: Any) -> float:
    """Central finite difference rho."""
    return (price_func(r=r + dr, **kwargs) - price_func(r=r - dr, **kwargs)) / (2 * dr)
