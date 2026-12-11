"""Test suite for Black-Scholes model"""

import pytest
import numpy as np
from src.models.black_scholes import BlackScholes


class TestBlackScholesInitialization:
    """Test Black-Scholes initialization and validation."""
    
    def test_valid_initialization(self):
        """Test valid parameter initialization."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        assert bs.S == 100
        assert bs.K == 100
        assert bs.T == 1.0
        assert bs.r == 0.05
        assert bs.sigma == 0.2
    
    def test_invalid_stock_price(self):
        """Test that negative stock price raises error."""
        with pytest.raises(ValueError):
            BlackScholes(S=-100, K=100, T=1.0, r=0.05, sigma=0.2)
    
    def test_invalid_strike_price(self):
        """Test that invalid strike price raises error."""
        with pytest.raises(ValueError):
            BlackScholes(S=100, K=0, T=1.0, r=0.05, sigma=0.2)
    
    def test_invalid_time(self):
        """Test that invalid time to expiration raises error."""
        with pytest.raises(ValueError):
            BlackScholes(S=100, K=100, T=-1.0, r=0.05, sigma=0.2)
    
    def test_invalid_volatility(self):
        """Test that zero/negative volatility raises error."""
        with pytest.raises(ValueError):
            BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0)


class TestBlackScholespPricing:
    """Test option pricing functionality."""
    
    def test_atm_call_put_prices(self):
        """Test ATM call and put pricing."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        call = bs.call_price()
        put = bs.put_price()
        
        # For ATM options with no dividend, call should be more expensive
        assert call > 0
        assert put > 0
        assert call > put
    
    def test_put_call_parity(self):
        """Test put-call parity: C - P = S - K*e^(-rT)."""
        S = 100
        K = 105
        T = 1.0
        r = 0.05
        sigma = 0.2
        
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma)
        call = bs.call_price()
        put = bs.put_price()
        
        lhs = call - put
        rhs = S - K * np.exp(-r * T)
        
        assert np.isclose(lhs, rhs, rtol=1e-10)
    
    def test_itm_call_vs_otm_call(self):
        """Test that ITM call > OTM call."""
        sigma = 0.2
        T = 1.0
        r = 0.05
        
        # ITM call
        bs_itm = BlackScholes(S=110, K=100, T=T, r=r, sigma=sigma)
        call_itm = bs_itm.call_price()
        
        # OTM call
        bs_otm = BlackScholes(S=90, K=100, T=T, r=r, sigma=sigma)
        call_otm = bs_otm.call_price()
        
        assert call_itm > call_otm
    
    def test_zero_time_to_expiration(self):
        """Test pricing with very small time to expiration."""
        S = 100
        K = 95
        r = 0.05
        sigma = 0.2
        T = 0.0001  # Nearly expired
        
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma)
        call = bs.call_price()
        
        # Call should be close to intrinsic value
        intrinsic = max(S - K, 0)
        assert np.isclose(call, intrinsic, rtol=0.01)


class TestBlackScholesGreeks:
    """Test Greeks calculations."""
    
    def test_call_delta_bounds(self):
        """Test that call delta is between 0 and 1."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        delta = bs.call_delta()
        
        assert 0 <= delta <= 1
    
    def test_put_delta_bounds(self):
        """Test that put delta is between -1 and 0."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        delta = bs.put_delta()
        
        assert -1 <= delta <= 0
    
    def test_gamma_positive(self):
        """Test that gamma is always positive."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        gamma = bs.gamma()
        
        assert gamma > 0
    
    def test_vega_positive(self):
        """Test that vega is positive for European options."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        vega = bs.vega()
        
        assert vega > 0
    
    def test_delta_put_call_relationship(self):
        """Test that call_delta - put_delta = 1 approximately."""
        bs = BlackScholes(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        call_delta = bs.call_delta()
        put_delta = bs.put_delta()
        
        # For European options without dividends
        assert np.isclose(call_delta - put_delta, 1.0, rtol=1e-10)
    
    def test_theta_negative_long_option(self):
        """Test that theta is typically negative for long options."""
        bs = BlackScholes(S=100, K=100, T=0.1, r=0.05, sigma=0.2)
        call_theta = bs.call_theta()
        
        # Theta should be negative (time decay for long options)
        assert call_theta < 0


class TestBlackScholesMoneyness:
    """Test pricing across different moneyness levels."""
    
    def test_deep_itm_call(self):
        """Test deep ITM call pricing."""
        bs = BlackScholes(S=200, K=100, T=1.0, r=0.05, sigma=0.2)
        call = bs.call_price()
        
        # Should be close to S - K*e^(-rT)
        expected = 200 - 100 * np.exp(-0.05)
        assert call > 90  # Roughly the intrinsic value
    
    def test_deep_otm_call(self):
        """Test deep OTM call pricing."""
        bs = BlackScholes(S=50, K=100, T=1.0, r=0.05, sigma=0.2)
        call = bs.call_price()
        
        # Should be close to zero
        assert call < 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
