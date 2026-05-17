# Model calibration: SABR and least-squares calibration
# Reference: Hagan et al. (2002), Hilpisch Chapter 11

from typing import Union

import numpy as np
from scipy.optimize import minimize


def sabr_vol(
    K: Union[float, np.ndarray],
    F: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> Union[float, np.ndarray]:
    """
    SABR implied volatility approximation (Hagan et al. 2002).
    Fully vectorized — K can be scalar or array.

    Parameters
    ----------
    K : float or array - Strike price(s)
    F : float - Forward price
    T : float - Time to expiration
    alpha : float - Initial volatility
    beta : float - Elasticity parameter (0 <= beta <= 1)
    rho : float - Correlation between spot and vol
    nu : float - Volatility of volatility

    Returns
    -------
    float or array - Implied volatility

    Reference: Hagan, Kumar, Lesniewski, Woodward (2002)
    """
    scalar_input = np.ndim(K) == 0
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))

    log_FK = np.log(F / K_arr)                            # log(F/K), 0 at ATM
    FK_mid = (F * K_arr) ** ((1 - beta) / 2)              # geometric mean factor

    # Time-dependent correction (same formula for ATM and non-ATM)
    time_correction = 1 + T * (
        (1 - beta) ** 2 * alpha ** 2 / (24 * (F * K_arr) ** (1 - beta))
        + rho * beta * nu * alpha / (4 * FK_mid)
        + (2 - 3 * rho ** 2) * nu ** 2 / 24
    )

    # ATM vol (K → F limit of the full formula)
    atm_vol = (alpha / F ** (1 - beta)) * (
        1 + T * (
            (1 - beta) ** 2 * alpha ** 2 / (24 * F ** (2 - 2 * beta))
            + rho * beta * nu * alpha / (4 * F ** (1 - beta))
            + (2 - 3 * rho ** 2) * nu ** 2 / 24
        )
    )

    # Non-ATM smile term
    z = (nu / alpha) * FK_mid * log_FK
    sqrt_term = np.sqrt(1 - 2 * rho * z + z ** 2)
    x_z = np.log((sqrt_term + z - rho) / (1 - rho))

    # z/x(z) → 1 as z → 0 (L'Hôpital); safe_x_z avoids 0/0 before np.where selects
    safe_x_z = np.where(np.abs(x_z) < 1e-14, 1.0, x_z)
    zx_ratio = np.where(np.abs(z) < 1e-10, 1.0, z / safe_x_z)

    series_denom = 1 + (1 - beta) ** 2 / 24 * log_FK ** 2 + (1 - beta) ** 4 / 1920 * log_FK ** 4
    term1 = alpha / (FK_mid * series_denom)

    smile_vol = term1 * zx_ratio * time_correction

    # Use ATM formula where K ≈ F
    result = np.where(np.abs(K_arr - F) < 1e-10, atm_vol, smile_vol)
    return float(result[0]) if scalar_input else result


def calibrate_sabr(
    market_ivs: np.ndarray,
    strikes: np.ndarray,
    F: float,
    T: float,
    beta: float = 0.5,
) -> dict:
    """
    Calibrate SABR model to observed implied volatilities.

    Parameters
    ----------
    market_ivs : array - Observed implied vols
    strikes : array - Strike prices
    F : float - Forward price
    T : float - Time to expiration
    beta : float - Fixed beta (common practice: 0.5 for rates, 0.0-1.0 for equities)

    Returns
    -------
    dict - Calibrated parameters and diagnostics
    """
    valid = ~np.isnan(market_ivs)
    market_ivs = market_ivs[valid]
    strikes = strikes[valid]

    def objective(params: np.ndarray) -> float:
        alpha, rho, nu = params
        model_ivs = sabr_vol(strikes, F, T, alpha, beta, rho, nu)
        return float(np.sum((market_ivs - model_ivs) ** 2))

    bounds = [(0.001, 2.0), (-0.999, 0.999), (0.001, 2.0)]

    # Multi-start: grid of initial guesses to avoid local minima on skewed surfaces
    _starts = [
        [0.2, -0.3, 0.4],
        [0.4, -0.5, 0.6],
        [0.1, 0.0,  0.3],
        [0.5, -0.1, 0.8],
        [0.3, 0.3,  0.2],
    ]
    best_result = None
    for x0 in _starts:
        res = minimize(objective, x0=x0, bounds=bounds, method="L-BFGS-B")
        if best_result is None or res.fun < best_result.fun:
            best_result = res

    result = best_result
    alpha, rho, nu = result.x
    model_ivs = sabr_vol(strikes, F, T, alpha, beta, rho, nu)
    rmse = float(np.sqrt(np.mean((market_ivs - model_ivs) ** 2)))

    return {
        "alpha": alpha,
        "beta": beta,
        "rho": rho,
        "nu": nu,
        "rmse": rmse,
        "success": result.success,
    }
