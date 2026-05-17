# Monte Carlo simulation for option pricing
# Reference: Hull, Chapter 14 (10th ed.) & Hilpisch, Chapter 10

import numpy as np
from typing import Optional, Callable


def simulate_gbm_paths(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    N: int,
    M: int,
    q: float = 0.0,
    antithetic: bool = True,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Simulate Geometric Brownian Motion paths.

    Parameters
    ----------
    S0 : float - Initial spot price
    r : float - Risk-free rate (continuous)
    sigma : float - Volatility
    T : float - Time horizon (years)
    N : int - Number of time steps
    M : int - Number of simulations
    q : float - Continuous dividend yield
    antithetic : bool - Use antithetic variates for variance reduction
    seed : int - Random seed for reproducibility

    Returns
    -------
    np.ndarray - Shape (M, N+1) of simulated paths

    Reference: Hull 10th ed., Section 14.3
    """
    rng = np.random.default_rng(seed)
    dt = T / N
    drift = (r - q - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    if antithetic:
        M_half = M // 2
        Z = rng.standard_normal((M_half, N))
        Z = np.vstack([Z, -Z])
    else:
        Z = rng.standard_normal((M, N))

    # Build paths using log-returns for numerical stability
    log_returns = drift + vol * Z
    log_paths = np.zeros((M, N + 1))
    log_paths[:, 1:] = np.cumsum(log_returns, axis=1)
    paths = S0 * np.exp(log_paths)

    return paths


def mc_european(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    M: int = 100_000,
    q: float = 0.0,
    option_type: str = "call",
    antithetic: bool = True,
    seed: int = 42,
) -> tuple:
    """
    Monte Carlo pricing of European options.

    Returns (price, std_error).
    """
    paths = simulate_gbm_paths(S, r, sigma, T, 1, M, q, antithetic, seed)
    ST = paths[:, -1]

    if option_type == "call":
        payoffs = np.maximum(ST - K, 0.0)
    else:
        payoffs = np.maximum(K - ST, 0.0)

    disc = np.exp(-r * T)
    price = disc * np.mean(payoffs)
    std_error = disc * np.std(payoffs) / np.sqrt(M)

    return float(price), float(std_error)


def mc_barrier(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    barrier: float,
    barrier_type: str = "up-and-out",
    M: int = 100_000,
    N: int = 252,
    q: float = 0.0,
    option_type: str = "call",
    seed: int = 42,
) -> tuple:
    """
    Monte Carlo pricing of barrier options.

    Parameters
    ----------
    barrier_type : str - 'up-and-out', 'up-and-in', 'down-and-out', 'down-and-in'

    Returns (price, std_error).
    """
    paths = simulate_gbm_paths(S, r, sigma, T, N, M, q, antithetic=True, seed=seed)

    if "up" in barrier_type:
        knocked = np.any(paths >= barrier, axis=1)
    else:
        knocked = np.any(paths <= barrier, axis=1)

    ST = paths[:, -1]
    if option_type == "call":
        payoffs = np.maximum(ST - K, 0.0)
    else:
        payoffs = np.maximum(K - ST, 0.0)

    if "out" in barrier_type:
        payoffs[knocked] = 0.0
    else:
        payoffs[~knocked] = 0.0

    disc = np.exp(-r * T)
    price = disc * np.mean(payoffs)
    std_error = disc * np.std(payoffs) / np.sqrt(M)

    return float(price), float(std_error)


def mc_asian(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    M: int = 100_000,
    N: int = 252,
    q: float = 0.0,
    option_type: str = "call",
    avg_type: str = "arithmetic",
    seed: int = 42,
) -> tuple:
    """
    Monte Carlo pricing of Asian (average price) options.

    Returns (price, std_error).
    """
    paths = simulate_gbm_paths(S, r, sigma, T, N, M, q, antithetic=True, seed=seed)

    if avg_type == "arithmetic":
        avg_price = np.mean(paths, axis=1)
    else:
        avg_price = np.exp(np.mean(np.log(paths), axis=1))

    if option_type == "call":
        payoffs = np.maximum(avg_price - K, 0.0)
    else:
        payoffs = np.maximum(K - avg_price, 0.0)

    disc = np.exp(-r * T)
    price = disc * np.mean(payoffs)
    std_error = disc * np.std(payoffs) / np.sqrt(M)

    return float(price), float(std_error)


def mc_lookback(
    S: float,
    T: float,
    r: float,
    sigma: float,
    M: int = 100_000,
    N: int = 252,
    q: float = 0.0,
    option_type: str = "call",
    seed: int = 42,
) -> tuple:
    """
    Monte Carlo pricing of lookback options (floating strike).

    Returns (price, std_error).
    """
    paths = simulate_gbm_paths(S, r, sigma, T, N, M, q, antithetic=True, seed=seed)

    if option_type == "call":
        payoffs = paths[:, -1] - np.min(paths, axis=1)
    else:
        payoffs = np.max(paths, axis=1) - paths[:, -1]

    disc = np.exp(-r * T)
    price = disc * np.mean(payoffs)
    std_error = disc * np.std(payoffs) / np.sqrt(M)

    return float(price), float(std_error)
