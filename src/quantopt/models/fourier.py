# Fourier-based option pricing using Carr-Madan formula
# Reference: Carr & Madan (1999), Hilpisch Chapter 6

import numpy as np
from scipy.fft import fft
from .black_scholes import bsm_price


def carr_madan_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    alpha: float = 1.5,
    N: int = 4096,
    eta: float = 0.25,
) -> float:
    """
    Carr-Madan FFT method for European option pricing.

    Uses the characteristic function of the log-price under BSM
    and the FFT to compute option prices for a range of strikes efficiently.

    Parameters
    ----------
    S : float - Spot price
    K : float - Strike price
    T : float - Time to expiration
    r : float - Risk-free rate
    sigma : float - Volatility
    q : float - Dividend yield
    option_type : str - 'call' or 'put'
    alpha : float - Damping factor (must be > 0 for calls, < 0 for puts)
    N : int - FFT size (power of 2)
    eta : float - Grid spacing in log-strike space

    Returns
    -------
    float - Option price at strike K

    Reference: Carr & Madan (1999), "Option Valuation Using the FFT"
    """
    k0 = np.log(K / S)
    lambda_ = 2 * np.pi / (N * eta)
    b = N * lambda_ / 2

    # Grid in log-strike space
    v = np.arange(N) * eta
    u = v - (alpha + 1) * 1j

    # CF of log(S_T/S) (log-return) — grid is in log-moneyness space k=log(K/S)
    # mu is the drift of the log-return, no log(S) offset; prices are recovered as S * formula
    mu = (r - q - 0.5 * sigma**2) * T
    char_func = np.exp(1j * u * mu - 0.5 * u**2 * sigma**2 * T)

    # Modified call price integrand
    numerator = np.exp(-r * T) * char_func
    denominator = alpha**2 + alpha - v**2 + 1j * (2 * alpha + 1) * v

    integrand = numerator / denominator
    integrand *= np.exp(1j * v * b) * eta

    # Simpson's rule weights
    simpson = np.ones(N)
    simpson[1:-1:2] = 4
    simpson[2:-1:2] = 2
    simpson *= 1.0 / 3.0

    integrand *= simpson

    # FFT
    fft_result = fft(integrand)

    # Log-moneyness grid k=log(K/S); formula gives C/S, multiply by S to recover price
    ku = -b + lambda_ * np.arange(N)
    call_prices = S * np.maximum(np.real(np.exp(-alpha * ku) / np.pi * fft_result), 0.0)

    # Linear interpolation between the two adjacent grid points straddling k0
    idx = int(np.searchsorted(ku, k0))
    idx = np.clip(idx, 1, N - 1)
    w = (k0 - ku[idx - 1]) / (ku[idx] - ku[idx - 1])
    call = float((1.0 - w) * call_prices[idx - 1] + w * call_prices[idx])
    call = max(call, 0.0)

    if option_type == "call":
        return call
    else:
        put = call - S * np.exp(-q * T) + K * np.exp(-r * T)
        return put


def carr_madan_surface(
    S: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    K_min_factor: float = 0.5,
    K_max_factor: float = 1.5,
    N: int = 4096,
    eta: float = 0.25,
) -> tuple:
    """
    Compute option prices for a range of strikes using FFT.

    Returns (strikes, call_prices, put_prices).
    """
    lambda_ = 2 * np.pi / (N * eta)
    b = N * lambda_ / 2
    v = np.arange(N) * eta
    alpha = 1.5

    u = v - (alpha + 1) * 1j
    mu = (r - q - 0.5 * sigma**2) * T  # log-return drift; grid is in log-moneyness space
    char_func = np.exp(1j * u * mu - 0.5 * u**2 * sigma**2 * T)

    numerator = np.exp(-r * T) * char_func
    denominator = alpha**2 + alpha - v**2 + 1j * (2 * alpha + 1) * v
    integrand = numerator / denominator * np.exp(1j * v * b) * eta

    simpson = np.ones(N)
    simpson[1:-1:2] = 4
    simpson[2:-1:2] = 2
    simpson *= 1.0 / 3.0
    integrand *= simpson

    fft_result = fft(integrand)
    ku = -b + lambda_ * np.arange(N)
    strikes = S * np.exp(ku)

    # Formula gives C/S; multiply by S to recover monetary prices
    call_prices = S * np.maximum(np.real(np.exp(-alpha * ku) / np.pi * fft_result), 0.0)

    # Filter to desired range
    mask = (strikes >= S * K_min_factor) & (strikes <= S * K_max_factor)
    strikes = strikes[mask]
    call_prices = call_prices[mask]
    put_prices = call_prices - S * np.exp(-q * T) + strikes * np.exp(-r * T)

    return strikes, call_prices, put_prices
