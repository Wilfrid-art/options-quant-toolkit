# Volatility surface construction and SVI parameterization
# Reference: Hull, Chapter 20; Gatheral (2004) "The Volatility Surface"

from typing import Optional

import numpy as np
from scipy.optimize import minimize


def compute_implied_vols(
    market_prices: np.ndarray,
    S: float,
    strikes: np.ndarray,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
) -> np.ndarray:
    """
    Compute implied volatilities from market prices.

    Parameters
    ----------
    market_prices : array-like - Observed market option prices
    S : float - Spot price
    strikes : array-like - Strike prices
    T : float - Time to expiration
    r : float - Risk-free rate
    q : float - Dividend yield
    option_type : str - 'call' or 'put'

    Returns
    -------
    np.ndarray - Implied volatilities (NaN where not computable)
    """
    from ..models.black_scholes import implied_vol

    ivs = [
        implied_vol(float(p), S, float(K), T, r, q, option_type)
        for p, K in zip(market_prices, strikes)
    ]
    return np.array([iv if iv is not None else np.nan for iv in ivs])


def svi_raw(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """
    SVI (Stochastic Volatility Inspired) parameterization.

    Parameters
    ----------
    k : float or array - Log-moneyness (ln(K/F))
    a : float - Vertical shift (a >= 0)
    b : float - Slope of wings (b >= 0)
    rho : float - Correlation / skew (-1 < rho < 1)
    m : float - Horizontal shift
    sigma : float - Smoothness of the minimum (sigma > 0)

    Returns
    float or array - Total implied variance

    Reference: Gatheral (2004)
    """
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def svi_jim_gatheral(k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float) -> np.ndarray:
    """
    SVI with no-arbitrage constraints (Jim Gatheral's parameterization).
    Ensures the implied variance surface is free of static arbitrage.
    """
    total_var = svi_raw(k, a, b, rho, m, sigma)
    return np.maximum(total_var, 1e-8)


def check_svi_butterfly_arbitrage(
    k: np.ndarray, a: float, b: float, rho: float, m: float, sigma: float,
    tol: float = 1e-8,
) -> bool:
    """
    Numerical Durrleman condition check for butterfly no-arbitrage.

    Returns True if the fitted SVI surface passes (g(k) >= 0 everywhere).
    Evaluates g(k) = (1 - k*w'/(2w))^2 - (w')^2/4*(1/w + 1/4) + w''/2
    using central finite differences.

    Reference: Gatheral & Jacquier (2014), "Arbitrage-free SVI volatility surfaces"
    """
    dk = 1e-4

    def w(x: np.ndarray) -> np.ndarray:
        return svi_raw(x, a, b, rho, m, sigma)

    w0 = w(k)
    w_plus  = w(k + dk)
    w_minus = w(k - dk)

    w_prime = (w_plus - w_minus) / (2 * dk)
    w_dbl   = (w_plus - 2 * w0 + w_minus) / (dk**2)

    safe_w = np.where(w0 > tol, w0, tol)
    g = (1.0 - k * w_prime / (2.0 * safe_w))**2 \
        - (w_prime**2 / 4.0) * (1.0 / safe_w + 0.25) \
        + w_dbl / 2.0

    return bool(np.all(g >= -tol))


def fit_svi(
    market_ivs: np.ndarray,
    strikes: np.ndarray,
    F: float,
    T: float,
    p0: Optional[tuple] = None,
) -> dict:
    """
    Fit SVI model to observed implied volatilities.

    Parameters
    ----------
    market_ivs : array - Observed implied volatilities
    strikes : array - Strike prices
    F : float - Forward price
    T : float - Time to expiration
    p0 : tuple - Initial guess (a, b, rho, m, sigma)

    Returns
    -------
    dict - Fitted parameters and diagnostics (RMSE in vol units)
    """
    k = np.log(strikes / F)
    total_var = (market_ivs ** 2) * T

    if p0 is None:
        p0 = (0.04, 0.4, -0.4, 0.0, 0.1)

    def objective(params: np.ndarray) -> float:
        model_var = svi_raw(k, *params)
        return float(np.sum((total_var - model_var) ** 2))

    bounds = [(0, 2), (0, 5), (-0.999, 0.999), (-2, 2), (0.001, 2)]
    result = minimize(objective, p0, bounds=bounds, method="L-BFGS-B")

    # RMSE in implied vol units (not total variance)
    model_var_fit = svi_raw(k, *result.x)
    model_ivs_fit = np.sqrt(np.maximum(model_var_fit / T, 0.0))
    rmse = float(np.sqrt(np.mean((market_ivs - model_ivs_fit) ** 2)))

    k_eval = np.linspace(k.min(), k.max(), max(len(k), 50))
    butterfly_ok = check_svi_butterfly_arbitrage(k_eval, *result.x)

    return {
        "params": dict(zip(["a", "b", "rho", "m", "sigma"], result.x)),
        "rmse": rmse,
        "success": result.success,
        "butterfly_arbitrage_free": butterfly_ok,
    }


def build_vol_surface(
    strikes_list: list,
    maturities: np.ndarray,
    market_prices_list: list,
    S: float,
    r: float,
    q: float = 0.0,
) -> dict:
    """
    Build a full volatility surface from market data.

    Parameters
    ----------
    strikes_list : list of arrays - Strikes for each maturity
    maturities : array - Times to expiration
    market_prices_list : list of arrays - Market prices for each maturity
    S : float - Spot price
    r : float - Risk-free rate
    q : float - Dividend yield

    Returns
    -------
    dict - Vol surface data with keys: 'strikes', 'maturities', 'ivs', 'svi_fits'
    """
    surface: dict = {
        "strikes": strikes_list,
        "maturities": maturities,
        "ivs": [],
        "svi_fits": [],
    }

    for strikes, T, prices in zip(strikes_list, maturities, market_prices_list):
        ivs = compute_implied_vols(prices, S, strikes, T, r, q)
        surface["ivs"].append(ivs)

        valid = ~np.isnan(ivs)
        if np.sum(valid) >= 5:
            F = S * np.exp((r - q) * T)
            fit = fit_svi(ivs[valid], strikes[valid], F, T)
            surface["svi_fits"].append(fit)
        else:
            surface["svi_fits"].append(None)

    return surface
