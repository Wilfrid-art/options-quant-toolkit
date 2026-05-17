# Plotting utilities for options analysis

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


def plot_option_price_vs_spot(
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    S_range: Optional[tuple] = None,
    ax: Optional[plt.Axes] = None,
):
    """Plot option price as a function of spot price."""
    from ..models.black_scholes import bsm_price

    if S_range is None:
        S_range = (K * 0.5, K * 1.5)

    S_vals = np.linspace(S_range[0], S_range[1], 200)
    prices = [bsm_price(s, K, T, r, sigma, q, option_type) for s in S_vals]

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(S_vals, prices, label=f"BSM {option_type}", linewidth=2)

    # Intrinsic value
    if option_type == "call":
        intrinsic = np.maximum(S_vals - K, 0)
    else:
        intrinsic = np.maximum(K - S_vals, 0)
    ax.plot(S_vals, intrinsic, "--", alpha=0.5, label="Intrinsic")

    ax.axvline(K, color="gray", linestyle=":", alpha=0.5, label=f"Strike={K}")
    ax.set_xlabel("Spot Price")
    ax.set_ylabel("Option Price")
    ax.set_title(f"{option_type.capitalize()} Option Price (T={T}y, σ={sigma:.0%})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def plot_greeks_vs_spot(
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    S_range: Optional[tuple] = None,
):
    """Plot all Greeks as a function of spot price."""
    from ..greeks.analytical import delta, gamma, theta, vega, rho

    if S_range is None:
        S_range = (K * 0.5, K * 1.5)

    S_vals = np.linspace(S_range[0], S_range[1], 200)

    greeks = {
        "Delta": [delta(s, K, T, r, sigma, q, option_type) for s in S_vals],
        "Gamma": [gamma(s, K, T, r, sigma, q) for s in S_vals],
        "Theta": [theta(s, K, T, r, sigma, q, option_type) / 365 for s in S_vals],
        "Vega": [vega(s, K, T, r, sigma, q) / 100 for s in S_vals],
        "Rho": [rho(s, K, T, r, sigma, q, option_type) / 100 for s in S_vals],
    }

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, (name, values) in enumerate(greeks.items()):
        axes[i].plot(S_vals, values, linewidth=2)
        axes[i].axvline(K, color="gray", linestyle=":", alpha=0.5)
        axes[i].set_title(name)
        axes[i].set_xlabel("Spot Price")
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_visible(False)
    fig.suptitle(f"Greeks vs Spot ({option_type}, T={T}y, σ={sigma:.0%})", fontsize=14)
    fig.tight_layout()

    return fig


def plot_vol_surface_3d(
    strikes: np.ndarray,
    maturities: np.ndarray,
    ivs: np.ndarray,
    title: str = "Implied Volatility Surface",
):
    """Plot 3D implied volatility surface."""
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    K, T = np.meshgrid(strikes, maturities)

    ax.plot_surface(K, T, ivs, cmap="viridis", alpha=0.8)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Time to Expiry")
    ax.set_zlabel("Implied Vol")
    ax.set_title(title)

    return fig


def plot_convergence(steps: list, prices: list, bsm_price: float = None):
    """Plot binomial tree convergence to BSM price."""
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(steps, prices, "b.-", label="Binomial Tree", markersize=4)

    if bsm_price is not None:
        ax.axhline(bsm_price, color="red", linestyle="--", label=f"BSM = {bsm_price:.4f}")

    ax.set_xlabel("Number of Steps")
    ax.set_ylabel("Option Price")
    ax.set_title("Binomial Tree Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig


def plot_hedging_pnl(pnl: np.ndarray, title: str = "Delta Hedging P&L Distribution"):
    """Plot histogram of hedging P&L."""
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(pnl, bins=50, density=True, alpha=0.7, edgecolor="black")
    ax.axvline(np.mean(pnl), color="red", linestyle="--", label=f"Mean: {np.mean(pnl):.2f}")
    ax.axvline(0, color="black", linestyle="-", alpha=0.3)

    ax.set_xlabel("P&L")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig
