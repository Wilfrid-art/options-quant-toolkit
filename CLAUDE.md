# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install package in editable mode (preferred — makes quantopt importable everywhere)
pip install -e .

# Run all tests
pytest tests/ -v

# Run a single test file
pytest tests/test_black_scholes.py -v

# Run tests matching a keyword
pytest tests/ -k "parity"

# Launch the PyQt6 desktop app
python -m quantopt.app.app

# Start Jupyter notebooks
jupyter notebook notebooks/
```

The virtual environment lives in `env/`. Tests use `tests/conftest.py` to add `src/` to `sys.path`, so `pytest` works without `pip install -e .`.

## Architecture

`src/quantopt/` is a pure-Python options analytics library. Every model is implemented from equations (Hull, Hagan, Gatheral, Carr-Madan), not wrapped from an external pricer.

**Shared parameter convention across all pricing/Greeks functions:**
```
S=spot, K=strike, T=time_to_expiry (years), r=risk-free (continuous), sigma=vol, q=div_yield, option_type='call'|'put'
```

**Module map and what lives where:**

| Module | Role |
|--------|------|
| `models/black_scholes.py` | BSM closed-form, Black-76 (futures), implied vol via `scipy.optimize.brentq` |
| `models/binomial.py` | CRR backward induction — also handles American early exercise |
| `models/monte_carlo.py` | GBM path generation + European/barrier/asian/lookback pricers; antithetic variates built in |
| `models/fourier.py` | Carr-Madan FFT: Simpson-weighted integrand → FFT → interpolate to target K |
| `greeks/analytical.py` | Closed-form Δ, Γ, Θ, ν, ρ; all support array S (broadcast-safe) |
| `greeks/numerical.py` | Central finite-difference Greeks; bump is **relative** (`dS = S × dS_rel`) |
| `volatility/garch.py` | EWMA and GARCH(1,1); hot loops JIT-compiled with `numba.njit` (falls back gracefully if numba absent) |
| `volatility/calibration.py` | SABR (Hagan 2002) — fully vectorized over K; `calibrate_sabr` fixes β and optimizes (α, ρ, ν) |
| `volatility/surface.py` | SVI parameterization and multi-expiry surface builder; RMSE reported in **IV units** (not variance units) |
| `risk/var.py` | Historical / parametric (normal + t-dist) / MC VaR and ES; Kupiec backtest with correct χ²(1) p-value |
| `risk/hedging.py` | Delta-hedge simulation — vectorized across N_sims (only the time loop is Python) |
| `data/market_data.py` | Yahoo Finance via `yfinance`: spot, option chains, 3m T-bill rate |
| `data/ibkr_client.py` | IB Gateway / TWS via `ib_insync` — optional, requires TWS running on port 7497 |
| `utils/helpers.py` | `d1()`, `d2()` (raise on σ=0 or T=0), `time_to_expiry()` (strips tzinfo), vol annualization |
| `utils/plotting.py` | Matplotlib helpers: price curve, 5-panel Greeks, 3D vol surface, convergence, P&L histogram |
| `app/app.py` | PyQt6 GUI with tabs: Pricer / Greeks / Volatility / Risk / Market |

## Key design constraints

**Numerical stability guards:**
- `bsm_price` at T≤0 returns intrinsic value `max(S-K, 0)` directly (no discount factor).
- `d1()` / `d2()` in `helpers.py` raise `ValueError` if σ·√T ≤ 0.
- `es_historical` returns VaR itself (not NaN) when the tail is empty.
- SABR `zx_ratio` uses a safe denominator to avoid 0/0 at ATM before `np.where` selects.
- Carr-Madan call prices are clipped to ≥ 0 before returning.

**Vectorization rules:**
- All Greeks in `analytical.py` broadcast over array S — used by `hedging.py` to eliminate the inner sim-loop.
- `sabr_vol` accepts scalar or array K; ATM branch selected via `np.where`, not `if F == K`.
- `garch.py` recursive kernels are decorated with `@numba.njit`; if numba is unavailable, a plain-Python fallback is used transparently.
- `var_parametric` with `method="t-distribution"` fits `scipy.stats.t` (df, loc, scale) and returns `-t.ppf(1-confidence, df, loc, scale)` — do **not** mix the fitted quantile with `np.std`.

## Testing conventions

Tests rely on financial identities (put-call parity, barrier in/out parity, MC convergence to BSM within 3σ, SABR calibration round-trip) rather than hard-coded floats. Parametric and heavy-tailed VaR tests verify ordering, not exact values.

Coverage: `test_black_scholes`, `test_greeks`, `test_monte_carlo`, `test_var`, `test_garch`, `test_calibration`, `test_hedging`.
