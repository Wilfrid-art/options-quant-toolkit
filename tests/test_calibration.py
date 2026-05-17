# Tests for SABR model calibration

import numpy as np
import pytest
from quantopt.volatility.calibration import sabr_vol, calibrate_sabr


PARAMS = dict(F=100.0, T=1.0, alpha=0.3, beta=0.5, rho=-0.3, nu=0.4)


class TestSABRVol:
    def test_scalar_atm(self):
        """SABR ATM scalar should be positive."""
        vol = sabr_vol(K=100.0, **PARAMS)
        assert isinstance(vol, float)
        assert vol > 0

    def test_array_k(self):
        """SABR should handle array K without crash."""
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        vols = sabr_vol(K=strikes, **PARAMS)
        assert vols.shape == (5,)
        assert np.all(vols > 0)

    def test_atm_continuity(self):
        """SABR vol at K=F should be close to vol at K=F+ε."""
        atm = sabr_vol(K=100.0, **PARAMS)
        near_atm = sabr_vol(K=100.001, **PARAMS)
        assert atm == pytest.approx(near_atm, abs=1e-4)

    def test_smile_shape(self):
        """Typical SABR with rho<0 produces left-skewed smile (lower strike → higher vol)."""
        low = sabr_vol(K=85.0, **PARAMS)
        atm = sabr_vol(K=100.0, **PARAMS)
        high = sabr_vol(K=115.0, **PARAMS)
        assert low > atm > 0
        _ = high  # shape check only (rho=-0.3: wing asymmetry exists)

    def test_positive_vol(self):
        """Vol must be strictly positive for all strikes."""
        strikes = np.linspace(60, 140, 50)
        vols = sabr_vol(K=strikes, **PARAMS)
        assert np.all(vols > 0)


class TestCalibrateSABR:
    def test_calibrate_roundtrip(self):
        """Generate synthetic market IVs from known params, calibrate, recover params."""
        true_alpha, true_rho, true_nu = 0.25, -0.2, 0.35
        strikes = np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0])
        market_ivs = sabr_vol(strikes, F=100.0, T=1.0, alpha=true_alpha, beta=0.5, rho=true_rho, nu=true_nu)

        result = calibrate_sabr(market_ivs, strikes, F=100.0, T=1.0, beta=0.5)

        assert result["success"]
        assert result["rmse"] < 1e-4
        assert result["alpha"] == pytest.approx(true_alpha, abs=0.01)
        assert result["rho"] == pytest.approx(true_rho, abs=0.02)

    def test_calibrate_handles_nans(self):
        """calibrate_sabr should skip NaN entries gracefully."""
        strikes = np.array([85.0, 90.0, 95.0, 100.0, 105.0])
        ivs = np.array([0.28, 0.25, np.nan, 0.22, 0.23])
        result = calibrate_sabr(ivs, strikes, F=100.0, T=1.0)
        assert "alpha" in result
