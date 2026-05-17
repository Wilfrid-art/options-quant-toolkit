# Value at Risk and Expected Shortfall
# Reference: Hull, Chapter 22 (10th ed.)

import numpy as np
from scipy.stats import norm, t, chi2


def var_historical(returns: np.ndarray, confidence: float = 0.95) -> float:
    """
    Historical simulation VaR.

    Parameters
    ----------
    returns : np.ndarray - Historical returns
    confidence : float - Confidence level (e.g., 0.95 or 0.99)

    Returns
    -------
    float - VaR as a positive number (loss amount)
    """
    return float(-np.percentile(returns, (1 - confidence) * 100))


def es_historical(returns: np.ndarray, confidence: float = 0.95) -> float:
    """
    Historical simulation Expected Shortfall (CVaR).
    Returns VaR itself if no observations fall below the threshold.
    """
    var = var_historical(returns, confidence)
    tail = returns[returns <= -var]
    return float(-tail.mean()) if len(tail) > 0 else var


def var_parametric(returns: np.ndarray, confidence: float = 0.95,
                   method: str = "normal") -> float:
    """
    Parametric VaR.

    Parameters
    ----------
    method : str - 'normal' or 't-distribution'
    """
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)

    if method == "normal":
        z = norm.ppf(confidence)
        return float(-(mu - z * sigma))
    elif method == "t-distribution":
        # Fit t-distribution to returns (loc and scale in returns space)
        df, loc, scale = t.fit(returns)
        # VaR = -q_{1-confidence} where q is the (1-c) quantile of the fitted distribution
        q_low = t.ppf(1.0 - confidence, df, loc, scale)
        return float(-q_low)
    else:
        raise ValueError(f"Unknown method: {method}")


def var_monte_carlo(
    returns: np.ndarray,
    confidence: float = 0.95,
    M: int = 100_000,
    horizon: int = 1,
    seed: int = 42,
    method: str = "normal",
) -> float:
    """
    Monte Carlo VaR.

    Parameters
    ----------
    method : str - 'normal' or 't-distribution' (fits t-dist to returns)
    """
    rng = np.random.default_rng(seed)
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)

    if method == "normal":
        simulated = rng.normal(mu * horizon, sigma * np.sqrt(horizon), M)
    elif method == "t-distribution":
        df, loc, scale = t.fit(returns)
        from scipy.stats import t as t_dist
        simulated = t_dist.rvs(df, loc=loc * horizon, scale=scale * np.sqrt(horizon),
                               size=M, random_state=rng.integers(2**31))
    else:
        raise ValueError(f"Unknown method: {method}")

    return float(-np.percentile(simulated, (1 - confidence) * 100))


def var_portfolio(returns_matrix: np.ndarray, weights: np.ndarray,
                 confidence: float = 0.95, method: str = "historical") -> dict:
    """
    Portfolio VaR with correlation structure.

    Parameters
    ----------
    returns_matrix : np.ndarray - (T x N) matrix of asset returns
    weights : np.ndarray - Portfolio weights (sum to 1)
    confidence : float - VaR confidence level
    method : str - 'historical', 'parametric', or 'cornish-fisher'

    Returns
    -------
    dict - VaR, ES, and component contributions
    """
    portfolio_returns = returns_matrix @ weights

    if method == "historical":
        var = var_historical(portfolio_returns, confidence)
        es = es_historical(portfolio_returns, confidence)
    elif method == "parametric":
        var = var_parametric(portfolio_returns, confidence)
        mu = np.mean(portfolio_returns)
        sigma = np.std(portfolio_returns, ddof=1)
        es = float(-(mu - sigma * norm.pdf(norm.ppf(confidence)) / (1 - confidence)))
    else:
        raise ValueError(f"Unknown method: {method}")

    # Component VaR via Euler decomposition (always parametric normal).
    # For method="historical" the portfolio VaR/ES are correct but the
    # component split uses a normal-covariance approximation.
    if method == "historical":
        import warnings
        warnings.warn(
            "component_var uses parametric normal decomposition even with "
            "method='historical'. For non-parametric components use method='parametric'.",
            stacklevel=2,
        )
    cov = np.cov(returns_matrix.T)
    port_sigma = np.sqrt(weights @ cov @ weights)
    marginal_var = (cov @ weights) / port_sigma * norm.ppf(confidence)
    component_var = weights * marginal_var

    return {
        "var": var,
        "es": es,
        "component_var": component_var,
        "diversification_benefit": var - np.sum(np.abs(component_var)),
    }


def backtest_var(returns: np.ndarray, var_series: np.ndarray,
                 confidence: float = 0.95) -> dict:
    """
    Backtest VaR using Kupiec unconditional coverage test and
    Christoffersen independence test.

    Returns dict with violation ratio and test statistics.
    """
    violations = returns < -var_series
    v = violations.astype(np.int8)
    violation_rate = np.mean(violations)
    expected_rate = 1 - confidence

    n = len(returns)
    x = int(np.sum(violations))

    # ── Kupiec unconditional coverage (LR ~ chi2(1) under H0) ───────────────
    if x > 0 and x < n:
        lr_uc = -2 * (
            x * np.log(expected_rate) + (n - x) * np.log(1 - expected_rate)
            - x * np.log(violation_rate) - (n - x) * np.log(1 - violation_rate)
        )
    else:
        lr_uc = 0.0

    # ── Christoffersen independence test (LR ~ chi2(1) under H0) ────────────
    # Count first-order Markov transitions in the violations sequence
    n00 = int(np.sum((v[:-1] == 0) & (v[1:] == 0)))
    n01 = int(np.sum((v[:-1] == 0) & (v[1:] == 1)))
    n10 = int(np.sum((v[:-1] == 1) & (v[1:] == 0)))
    n11 = int(np.sum((v[:-1] == 1) & (v[1:] == 1)))

    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi2  = (n01 + n11) / (n00 + n01 + n10 + n11) if n > 1 else 0.0

    def _safe_log(val: float) -> float:
        return np.log(val) if val > 0 else 0.0

    ll1 = (n00 * _safe_log(1 - pi01) + n01 * _safe_log(pi01)
           + n10 * _safe_log(1 - pi11) + n11 * _safe_log(pi11))
    ll0 = ((n00 + n10) * _safe_log(1 - pi2) + (n01 + n11) * _safe_log(pi2))
    lr_ind = float(2 * (ll1 - ll0)) if (pi01 != pi11) else 0.0

    # ── Joint test (Christoffersen 1998) ─────────────────────────────────────
    lr_cc = lr_uc + lr_ind

    return {
        "violation_rate": violation_rate,
        "expected_rate": expected_rate,
        "n_violations": x,
        "n_observations": n,
        "kupiec_stat": lr_uc,
        "kupiec_pvalue": float(1 - chi2.cdf(lr_uc, df=1)),
        "christoffersen_stat": lr_ind,
        "christoffersen_pvalue": float(1 - chi2.cdf(lr_ind, df=1)),
        "joint_stat": lr_cc,
        "joint_pvalue": float(1 - chi2.cdf(lr_cc, df=2)),
    }
