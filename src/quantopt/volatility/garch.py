# GARCH(1,1) and EWMA volatility models
# Reference: Hull, Chapter 23 (10th ed.)

import numpy as np
from scipy.optimize import minimize

try:
    from numba import njit as _njit
except ImportError:
    def _njit(f):  # type: ignore[misc]
        return f


@_njit
def _ewma_loop(returns: np.ndarray, lambda_: float) -> np.ndarray:
    n = len(returns)
    var = np.empty(n)
    var[0] = returns[0] ** 2
    for t in range(1, n):
        var[t] = lambda_ * var[t - 1] + (1 - lambda_) * returns[t - 1] ** 2
    return np.sqrt(var)


@_njit
def _garch11_loop(
    returns: np.ndarray, omega: float, alpha: float, beta: float
) -> np.ndarray:
    n = len(returns)
    var = np.empty(n)
    # Unconditional variance as seed
    s = 0.0
    for i in range(n):
        s += returns[i] ** 2
    var[0] = s / n
    for t in range(1, n):
        var[t] = omega + alpha * returns[t - 1] ** 2 + beta * var[t - 1]
    return np.sqrt(var)


def ewma_vol(returns: np.ndarray, lambda_: float = 0.94) -> np.ndarray:
    """
    Exponentially Weighted Moving Average volatility.

    Parameters
    ----------
    returns : np.ndarray - Asset returns (log or simple)
    lambda_ : float - Decay factor (RiskMetrics: 0.94 for daily)

    Returns
    -------
    np.ndarray - Conditional volatility series

    Reference: Hull 10th ed., Section 23.2
    """
    return _ewma_loop(returns, lambda_)


def garch11_vol(
    returns: np.ndarray,
    omega: float = 0.000001,
    alpha: float = 0.1,
    beta: float = 0.85,
) -> np.ndarray:
    """
    GARCH(1,1) conditional volatility.

    Parameters
    ----------
    returns : np.ndarray - Asset returns
    omega : float - Long-run variance component
    alpha : float - ARCH effect (reaction to shocks)
    beta : float - GARCH effect (persistence)

    Returns
    -------
    np.ndarray - Conditional volatility series

    Reference: Hull 10th ed., Section 23.3
    """
    return _garch11_loop(returns, omega, alpha, beta)


@_njit
def _garch11_nll(returns: np.ndarray, omega: float, alpha: float, beta: float) -> float:
    """JIT-compiled GARCH(1,1) negative log-likelihood kernel.
    Called hundreds of times during MLE — must not contain Python overhead.
    """
    n = len(returns)
    var_sum = 0.0
    for i in range(n):
        var_sum += returns[i] ** 2
    var_t = var_sum / n  # unconditional variance as seed

    nll = 0.0
    for t in range(n):
        if t > 0:
            var_t = omega + alpha * returns[t - 1] ** 2 + beta * var_t
        if var_t <= 0.0:
            return 1e10
        nll += np.log(var_t) + returns[t] ** 2 / var_t
    return 0.5 * (nll + n * np.log(2.0 * np.pi))


def garch11_likelihood(params: np.ndarray, returns: np.ndarray) -> float:
    """Negative log-likelihood for GARCH(1,1) MLE estimation."""
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
        return 1e10
    return float(_garch11_nll(returns, omega, alpha, beta))


def fit_garch11(returns: np.ndarray) -> dict:
    """
    Fit GARCH(1,1) via Maximum Likelihood Estimation.

    Returns dict with parameters, volatility series, and diagnostics.
    """
    import warnings

    result = minimize(
        garch11_likelihood,
        x0=[0.000001, 0.1, 0.85],
        args=(returns,),
        bounds=[(1e-8, 0.01), (0.001, 0.5), (0.5, 0.999)],
        method="L-BFGS-B",
    )

    if not result.success:
        warnings.warn(
            f"GARCH(1,1) MLE did not converge: {result.message}. "
            "Parameters may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )

    omega, alpha, beta = result.x
    vol = garch11_vol(returns, omega, alpha, beta)

    long_run_var = omega / (1 - alpha - beta)
    half_life = np.log(0.5) / np.log(alpha + beta)

    return {
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "long_run_vol": float(np.sqrt(long_run_var)),
        "half_life": float(half_life),
        "persistence": float(alpha + beta),
        "volatility": vol,
        "success": result.success,
        "message": result.message,
    }


def garch11_forecast(vol_model: dict, returns: np.ndarray, horizon: int = 10) -> np.ndarray:
    """
    Forecast future volatility using fitted GARCH(1,1).

    Parameters
    ----------
    vol_model : dict - Output from fit_garch11
    returns : np.ndarray - Return series (for last observed values)
    horizon : int - Forecast horizon in periods

    Returns
    -------
    np.ndarray - Forecasted volatility for each step ahead
    """
    omega = vol_model["omega"]
    alpha = vol_model["alpha"]
    beta = vol_model["beta"]

    forecasts = np.empty(horizon)
    last_var = omega + alpha * returns[-1] ** 2 + beta * vol_model["volatility"][-1] ** 2

    for h in range(horizon):
        if h > 0:
            last_var = omega + (alpha + beta) * last_var
        forecasts[h] = np.sqrt(last_var)

    return forecasts
