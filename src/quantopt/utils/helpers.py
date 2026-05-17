# Utility functions

from datetime import datetime
from typing import Optional, Union

import numpy as np
from scipy.stats import norm


def d1(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """BSM d1 term."""
    denom = sigma * np.sqrt(T)
    if np.any(denom <= 0):
        raise ValueError(f"sigma={sigma}, T={T} — denominator <= 0 (need sigma>0 and T>0)")
    return (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / denom


def d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """BSM d2 term."""
    return d1(S, K, T, r, sigma, q) - sigma * np.sqrt(T)


def forward_price(S: float, T: float, r: float, q: float = 0.0) -> float:
    """Forward price of underlying."""
    return S * np.exp((r - q) * T)


def time_to_expiry(
    expiration_date: Union[str, datetime],
    current_date: Optional[datetime] = None,
) -> float:
    """Compute time to expiry in years. Strips timezone info if present."""
    if current_date is None:
        current_date = datetime.now()
    if isinstance(expiration_date, str):
        expiration_date = datetime.strptime(expiration_date, "%Y-%m-%d")
    if getattr(expiration_date, "tzinfo", None) is not None:
        expiration_date = expiration_date.replace(tzinfo=None)
    if getattr(current_date, "tzinfo", None) is not None:
        current_date = current_date.replace(tzinfo=None)
    return (expiration_date - current_date).days / 365.25


def annualize_vol(daily_vol: float, trading_days: int = 252) -> float:
    """Annualize daily volatility."""
    return daily_vol * np.sqrt(trading_days)


def daily_vol(annual_vol: float, trading_days: int = 252) -> float:
    """De-annualize volatility."""
    return annual_vol / np.sqrt(trading_days)
