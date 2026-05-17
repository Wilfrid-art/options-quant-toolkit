# Methodology

## Approach

This project implements derivatives pricing and risk management from **first principles**.
Every model is built from scratch, based on the theoretical foundations from John C. Hull's
*Options, Futures, and Other Derivatives* (10th ed.) and Yves Hilpisch's
*Derivatives Analytics with Python*.

The code follows a **research-driven structure**:

1. **Hypothesis** — What property of the model are we testing?
2. **Implementation** — Built from scratch with minimal dependencies
3. **Verification** — Against known values, numerical approximations, or market data
4. **Conclusion** — What does the data tell us?

## Design Principles

### From Scratch
All pricing engines implement the mathematics directly — no black-box solvers.
Binomial trees use explicit backward induction. Monte Carlo simulates GBM paths.
Fourier pricing uses FFT directly. This demonstrates understanding at the implementation level,
not just API-level usage.

### Numerical Robustness
- Implied volatility uses `scipy.optimize.brentq` (bounded Brent's method) instead of Newton-Raphson
  for guaranteed convergence even in extreme cases
- Greeks available both analytically (closed-form) and numerically (finite differences) for cross-verification
- Monte Carlo uses antithetic variates for variance reduction as default

### Modularity
- Each model is a standalone module with a clean interface
- Models share a common parameter signature (S, K, T, r, sigma, q) for interchangeability
- Data sources are swappable: Yahoo Finance for research, TWS API for live trading

### Validation Architecture

```
Unit Tests → Smoke Tests → Notebooks → Dashboard
   (24+)      (7 modules)   (8 topics)  (CLI demo)
```

## Key Equations

### Black-Scholes-Merton (Hull, Eq. 15.20)

$$c = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$$
$$p = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$

$$d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2)T}{\sigma \sqrt{T}}, \quad d_2 = d_1 - \sigma \sqrt{T}$$

### Put-Call Parity (Hull, Eq. 10.9)

$$c - p = S e^{-qT} - K e^{-rT}$$

### Greeks (Hull, Chapter 19)

| Greek | Definition | Call | Put |
|-------|-----------|------|-----|
| Δ | ∂V/∂S | e^{-qT}N(d₁) | e^{-qT}(N(d₁)-1) |
| Γ | ∂²V/∂S² | e^{-qT}N'(d₁) / (S σ √T) | Same |
| Θ | ∂V/∂T | -Se^{-qT}N'(d₁)σ / (2√T) + ... | ... |
| ν | ∂V/∂σ | Se^{-qT}N'(d₁)√T | Same |
| ρ | ∂V/∂r | KTe^{-rT}N(d₂) | -KTe^{-rT}N(-d₂) |

### CRR Binomial Tree (Hull, Section 13.6)

$$u = e^{\sigma \sqrt{\Delta t}}, \quad d = 1/u$$
$$p = \frac{e^{(r-q)\Delta t} - d}{u - d}$$

### SVI Parameterization (Gatheral, 2004)

$$w(k) = a + b\left(\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right)$$

### GARCH(1,1) (Hull, Section 23.3)

$$\sigma_t^2 = \omega + \alpha u_{t-1}^2 + \beta \sigma_{t-1}^2$$

## References

1. Hull, J.C. (2018). *Options, Futures, and Other Derivatives* (10th ed.). Pearson.
2. Hilpisch, Y. (2014). *Derivatives Analytics with Python*. Wiley Finance.
3. Gatheral, J. (2006). *The Volatility Surface*. Wiley.
4. Hagan, P. et al. (2002). "Managing Smile Risk." *Wilmott Magazine*.
5. Carr, P. & Madan, D. (1999). "Option Valuation Using the Fast Fourier Transform."
   *Journal of Computational Finance*.