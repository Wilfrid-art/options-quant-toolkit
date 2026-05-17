# options-quant-toolkit

Options pricing and risk management library built from first principles in Python. Every model is implemented directly from equations (Hull, Hagan, Gatheral, Carr-Madan) — not wrapped from an external pricer. Includes a PyQt6 desktop app and 8 research notebooks.

## Prerequisites

- Python 3.10+
- TWS or IB Gateway (optional — only for live IBKR data)

## Installation

```bash
git clone https://github.com/Wilfrid-art/options-quant-toolkit.git
cd options-quant-toolkit

python -m venv env
# Windows:
env\Scripts\activate
# Linux/Mac:
source env/bin/activate

# Editable install — makes quantopt importable from any directory
pip install -e ".[dev]"
```

> `pip install -r requirements.txt` also works if you don't need the editable install.

## Usage

```python
from quantopt.models.black_scholes import bsm_price, implied_vol
from quantopt.greeks.analytical import all_greeks
from quantopt.risk.var import var_historical, var_portfolio
from quantopt.volatility.garch import fit_garch11

# Price
call = bsm_price(S=100, K=100, T=1.0, r=0.05, sigma=0.2, option_type="call")

# Greeks
greeks = all_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.2)

# Implied vol round-trip
iv = implied_vol(price=call, S=100, K=100, T=1.0, r=0.05, option_type="call")
```

```bash
# Desktop app (PyQt6, dark theme)
python -m quantopt.app.app

# Research notebooks
jupyter notebook notebooks/
```

## Tests

```bash
pytest tests/ -v

# Single file
pytest tests/test_black_scholes.py -v

# By keyword
pytest tests/ -k "parity"
```

59 tests across 7 files. Tests rely on financial identities (put-call parity, barrier in/out parity, MC convergence to BSM within 3σ, SABR calibration round-trip) rather than hard-coded floats.

| File | What's tested |
|------|--------------|
| `test_black_scholes.py` | BSM at expiry, put-call parity, IV round-trip, Black-76 |
| `test_greeks.py` | Ranges, relations, analytical vs numerical cross-validation |
| `test_monte_carlo.py` | GBM properties, antithetic reduction, barrier in/out parity |
| `test_var.py` | VaR monotonicity, ES ≥ VaR, portfolio decomposition |
| `test_garch.py` | EWMA smoothing, GARCH stationarity, forecast mean-reversion |
| `test_calibration.py` | SABR round-trip, array K, ATM continuity |
| `test_hedging.py` | Simulation shape, P&L near zero, transaction cost accounting |

## Architecture

Shared parameter convention: `(S, K, T, r, sigma, q=0.0, option_type='call'|'put')` — consistent across all pricing and Greeks functions.

| Path | Role |
|------|------|
| `models/black_scholes.py` | BSM, Black-76, implied vol via `brentq` |
| `models/binomial.py` | CRR backward induction — European and American |
| `models/monte_carlo.py` | GBM paths (antithetic variates), European / barrier / Asian / lookback |
| `models/fourier.py` | Carr-Madan FFT: Simpson weights → FFT → interpolate to target K |
| `greeks/analytical.py` | Closed-form Δ, Γ, Θ, ν, ρ — broadcast-safe over array S |
| `greeks/numerical.py` | Central finite differences with relative bump (`dS = S × dS_rel`) |
| `volatility/garch.py` | EWMA and GARCH(1,1) MLE; hot loops JIT-compiled via `numba.njit` |
| `volatility/calibration.py` | SABR (Hagan 2002) — vectorized over K array; fixes β, optimizes (α, ρ, ν) |
| `volatility/surface.py` | SVI fit (L-BFGS-B), multi-expiry surface builder; RMSE in IV units |
| `risk/var.py` | Historical / parametric / MC VaR and ES; Kupiec backtest with χ²(1) p-value |
| `risk/hedging.py` | Delta-hedge simulation vectorized across N_sims — only the time loop is Python |
| `data/market_data.py` | Yahoo Finance: spot history, option chains, 3m T-bill rate |
| `data/ibkr_client.py` | IB Gateway/TWS via `ib_insync` — port 7497 (paper) / 7496 (live) |
| `utils/helpers.py` | `d1()`, `d2()` (raises on σ=0 or T=0), `time_to_expiry()`, vol scaling |
| `utils/plotting.py` | Price curve, 5-panel Greeks, 3D vol surface, convergence, P&L histogram |
| `app/app.py` | PyQt6 GUI: Pricer / Greeks / Volatility / Risk / Market tabs |
| `notebooks/` | 8 notebooks: BSM → binomial → Greeks → vol surface → VaR → exotics → SABR → hedging |

## Data sources

**Yahoo Finance** (default, no config needed):

```python
from quantopt.data.market_data import get_spot_history, get_option_chain, get_risk_free_rate

prices = get_spot_history("AAPL", period="1y")
chain  = get_option_chain("AAPL")          # nearest expiry
rate   = get_risk_free_rate()              # 3m T-bill via ^IRX, falls back to 0.05
```

**Interactive Brokers** (optional, requires TWS/IB Gateway):

```python
from quantopt.data.ibkr_client import IBKRClient

with IBKRClient() as client:
    client.connect("127.0.0.1", 7497, clientId=1)
    chain = client.get_option_chain("AAPL")
```

Enable API in TWS: `Edit → Global Configuration → API → Settings → Enable ActiveX and Socket Clients`.

## References

| Source | Chapters used |
|--------|--------------|
| Hull, *Options, Futures, and Other Derivatives* (10th ed.) | 13-15 (BSM/binomial), 19 (Greeks), 20 (vol surface), 22 (VaR), 23 (GARCH), 27 (exotics) |
| Hilpisch, *Derivatives Analytics with Python* | Ch. 6 (Fourier), 10 (MC), 11 (calibration), 13 (hedging) |
| Gatheral, *The Volatility Surface* | SVI parameterization |
| Hagan et al. (2002), "Managing Smile Risk" | SABR model |
| Carr & Madan (1999), "Option Valuation Using the FFT" | Fourier pricing |
| Bollerslev (1986) + RiskMetrics (1996) | GARCH(1,1), EWMA |
