# Tests for GARCH and EWMA volatility models

import numpy as np
import pytest
from quantopt.volatility.garch import ewma_vol, garch11_vol, fit_garch11, garch11_forecast


@pytest.fixture
def returns():
    rng = np.random.default_rng(0)
    return rng.normal(0.0, 0.01, 500)


class TestEWMA:
    def test_shape(self, returns):
        vol = ewma_vol(returns)
        assert vol.shape == returns.shape

    def test_positive(self, returns):
        vol = ewma_vol(returns)
        assert np.all(vol >= 0)

    def test_higher_lambda_smoother(self, returns):
        """Higher λ → slower decay → smoother vol series."""
        vol_lo = ewma_vol(returns, lambda_=0.70)
        vol_hi = ewma_vol(returns, lambda_=0.97)
        assert np.std(vol_hi) < np.std(vol_lo)


class TestGARCH11:
    def test_shape(self, returns):
        vol = garch11_vol(returns)
        assert vol.shape == returns.shape

    def test_positive(self, returns):
        vol = garch11_vol(returns)
        assert np.all(vol >= 0)

    def test_fit_keys(self, returns):
        model = fit_garch11(returns)
        assert {"omega", "alpha", "beta", "long_run_vol", "half_life", "persistence", "volatility"}.issubset(
            model.keys()
        )

    def test_persistence_lt_one(self, returns):
        """Stationarity requires alpha + beta < 1."""
        model = fit_garch11(returns)
        assert model["persistence"] < 1.0

    def test_forecast_shape(self, returns):
        model = fit_garch11(returns)
        fc = garch11_forecast(model, returns, horizon=10)
        assert fc.shape == (10,)

    def test_forecast_positive(self, returns):
        model = fit_garch11(returns)
        fc = garch11_forecast(model, returns, horizon=10)
        assert np.all(fc > 0)

    def test_forecast_mean_reverts(self, returns):
        """Long-horizon forecast should converge toward long-run vol."""
        model = fit_garch11(returns)
        fc = garch11_forecast(model, returns, horizon=500)
        assert fc[-1] == pytest.approx(model["long_run_vol"], rel=0.05)
