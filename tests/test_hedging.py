# Tests for delta hedging simulation

import numpy as np
import pytest
from quantopt.risk.hedging import delta_hedge_simulation


class TestDeltaHedge:
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2

    def test_return_keys(self):
        result = delta_hedge_simulation(self.S0, self.K, self.T, self.r, self.sigma, seed=42, N_sims=200)
        expected = {"option_price", "pnl_mean", "pnl_std", "pnl_median",
                    "pnl_5pct", "pnl_95pct", "hedging_error", "mean_transaction_costs",
                    "paths", "final_pnl"}
        assert expected.issubset(result.keys())

    def test_option_price_positive(self):
        result = delta_hedge_simulation(self.S0, self.K, self.T, self.r, self.sigma, seed=42, N_sims=200)
        assert result["option_price"] > 0

    def test_paths_shape(self):
        result = delta_hedge_simulation(self.S0, self.K, self.T, self.r, self.sigma,
                                        N_steps=50, N_sims=100, seed=0)
        assert result["paths"].shape == (100, 51)

    def test_pnl_mean_near_zero(self):
        """Under BSM assumptions, mean hedging error should be ~0."""
        result = delta_hedge_simulation(self.S0, self.K, self.T, self.r, self.sigma,
                                        N_steps=252, N_sims=2000, seed=1)
        assert abs(result["pnl_mean"]) < 0.5  # within 50 cents for $100 underlying

    def test_transaction_costs_zero_by_default(self):
        result = delta_hedge_simulation(self.S0, self.K, self.T, self.r, self.sigma,
                                        transaction_cost=0.0, N_sims=100, seed=42)
        assert result["mean_transaction_costs"] == pytest.approx(0.0)

    def test_transaction_costs_positive(self):
        result = delta_hedge_simulation(self.S0, self.K, self.T, self.r, self.sigma,
                                        transaction_cost=0.001, N_sims=100, seed=42)
        assert result["mean_transaction_costs"] > 0
