# Dynamic hedging simulation
# Reference: Hull, Chapter 19 (10th ed.)

import numpy as np
from typing import Optional
from ..greeks.analytical import delta as analytical_delta


def delta_hedge_simulation(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "put",
    N_steps: int = 252,
    N_sims: int = 1000,
    rebalance_freq: int = 1,
    transaction_cost: float = 0.0,
    seed: int = 42,
) -> dict:
    """
    Simulate delta hedging of a short option position.

    Parameters
    ----------
    S0 : float - Initial spot price
    K : float - Strike price
    T : float - Time to expiration
    r : float - Risk-free rate
    sigma : float - Volatility (true realized vol)
    q : float - Dividend yield
    option_type : str - 'call' or 'put'
    N_steps : int - Number of time steps
    N_sims : int - Number of Monte Carlo paths
    rebalance_freq : int - Rebalance every N steps (1 = daily)
    transaction_cost : float - Proportional transaction cost (e.g., 0.001 = 10bps)
    seed : int - Random seed

    Returns
    -------
    dict - Hedging P&L analysis
    """
    rng = np.random.default_rng(seed)
    dt = T / N_steps

    # Simulate price paths — vectorized, shape (N_sims, N_steps+1)
    Z = rng.standard_normal((N_sims, N_steps))
    log_ret = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.zeros((N_sims, N_steps + 1))
    log_paths[:, 1:] = np.cumsum(log_ret, axis=1)
    paths = S0 * np.exp(log_paths)

    from ..models.black_scholes import bsm_price
    option_price = bsm_price(S0, K, T, r, sigma, q, option_type)

    stock_positions = np.zeros((N_sims, N_steps + 1))
    cash_positions = np.zeros((N_sims, N_steps + 1))
    transaction_costs = np.zeros((N_sims, N_steps + 1))

    # Vectorized initial delta across all sims (analytical_delta broadcasts over S array)
    d0 = analytical_delta(paths[:, 0], K, T, r, sigma, q, option_type)
    stock_positions[:, 0] = d0
    cash_positions[:, 0] = option_price - d0 * paths[:, 0]

    # Rebalance loop — only over time steps, vectorized across simulations
    for t in range(1, N_steps + 1):
        time_to_exp = T - t * dt
        cash_positions[:, t] = cash_positions[:, t - 1] * np.exp(r * dt)

        if t % rebalance_freq == 0 and time_to_exp > 0:
            d_new = analytical_delta(paths[:, t], K, time_to_exp, r, sigma, q, option_type)
            trade = d_new - stock_positions[:, t - 1]
            cost = np.abs(trade) * paths[:, t] * transaction_cost

            stock_positions[:, t] = d_new
            cash_positions[:, t] -= trade * paths[:, t] + cost
            transaction_costs[:, t] = cost
        else:
            stock_positions[:, t] = stock_positions[:, t - 1]

    # Terminal P&L
    ST = paths[:, -1]
    if option_type == "call":
        option_payoff = np.maximum(ST - K, 0.0)
    else:
        option_payoff = np.maximum(K - ST, 0.0)

    final_portfolio = stock_positions[:, -1] * ST + cash_positions[:, -1] - option_payoff
    total_transaction_costs = np.sum(transaction_costs, axis=1)

    return {
        "option_price": option_price,
        "pnl_mean": float(np.mean(final_portfolio)),
        "pnl_std": float(np.std(final_portfolio)),
        "pnl_median": float(np.median(final_portfolio)),
        "pnl_5pct": float(np.percentile(final_portfolio, 5)),
        "pnl_95pct": float(np.percentile(final_portfolio, 95)),
        "hedging_error": float(np.std(final_portfolio)),
        "mean_transaction_costs": float(np.mean(total_transaction_costs)),
        "paths": paths,
        "final_pnl": final_portfolio,
    }
