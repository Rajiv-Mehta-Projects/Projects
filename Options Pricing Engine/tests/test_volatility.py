"""Test suite for Volatility calculations"""

import pytest
import numpy as np
from src.volatility.historical import HistoricalVolatility
from src.volatility.implied import ImpliedVolatility
from src.models.black_scholes import BlackScholes


class TestHistoricalVolatility:
    """Test historical volatility calculations."""
    
    def test_valid_initialization(self):
        """Test valid initialization."""
        prices = np.array([100, 101, 102, 103, 104])
        hv = HistoricalVolatility(prices)
        assert len(hv.prices) == 5
    
    def test_insufficient_data(self):
        """Test that at least 2 prices are needed."""
        with pytest.raises(ValueError):
            HistoricalVolatility([100])
    
    def test_log_returns_calculation(self):
        """Test log returns calculation."""
        prices = np.array([100, 110, 120])
        hv = HistoricalVolatility(prices)
        returns = hv.log_returns()
        
        expected = [np.log(110/100), np.log(120/110)]
        np.testing.assert_array_almost_equal(returns, expected)
    
    def test_volatility_positive(self):
        """Test that calculated volatility is positive."""
        prices = 100 * np.exp(np.cumsum(np.random.randn(252) * 0.02))
        hv = HistoricalVolatility(prices)
        vol = hv.calculate()
        
        assert vol > 0
    
    def test_rolling_volatility(self):
        """Test rolling volatility calculation."""
        prices = 100 * np.exp(np.cumsum(np.random.randn(252) * 0.02))
        hv = HistoricalVolatility(prices)
        rolling_vol = hv.rolling_volatility(window=30)
        
        assert len(rolling_vol) == 252 - 30 + 1
        assert all(v > 0 for v in rolling_vol)
    
    def test_ewma_volatility(self):
        """Test EWMA volatility calculation."""
        prices = 100 * np.exp(np.cumsum(np.random.randn(252) * 0.02))
        hv = HistoricalVolatility(prices)
        ewma_vol = hv.ewma_volatility(alpha=0.06)
        
        assert len(ewma_vol) == len(prices)
        assert all(v > 0 for v in ewma_vol)


class TestImpliedVolatility:
    """Test implied volatility calculations."""
    
    def test_valid_initialization(self):
        """Test valid initialization."""
        iv = ImpliedVolatility(S=100, K=100, T=1.0, r=0.05, 
                              market_price=10.0, option_type='call')
        assert iv.S == 100
        assert iv.market_price == 10.0
    
    def test_invalid_option_type(self):
        """Test that invalid option type raises error."""
        with pytest.raises(ValueError):
            ImpliedVolatility(S=100, K=100, T=1.0, r=0.05, 
                            market_price=10.0, option_type='invalid')
    
    def test_recover_volatility(self):
        """Test that IV recovers the true volatility."""
        S, K, T, r = 100, 105, 1.0, 0.05
        true_sigma = 0.25
        
        # Generate market price using true volatility
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=true_sigma)
        market_price = bs.call_price()
        
        # Recover IV
        iv = ImpliedVolatility(S=S, K=K, T=T, r=r, 
                              market_price=market_price, 
                              option_type='call')
        recovered_sigma = iv.calculate()
        
        assert np.isclose(recovered_sigma, true_sigma, rtol=1e-4)
    
    def test_put_iv_recovery(self):
        """Test IV recovery for puts."""
        S, K, T, r = 100, 100, 0.5, 0.05
        true_sigma = 0.20
        
        # Generate market price using true volatility
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=true_sigma)
        market_price = bs.put_price()
        
        # Recover IV
        iv = ImpliedVolatility(S=S, K=K, T=T, r=r, 
                              market_price=market_price, 
                              option_type='put')
        recovered_sigma = iv.calculate()
        
        assert np.isclose(recovered_sigma, true_sigma, rtol=1e-4)
    
    def test_vega_calculation(self):
        """Test vega calculation at given volatility."""
        iv = ImpliedVolatility(S=100, K=100, T=1.0, r=0.05, 
                              market_price=10.0, option_type='call')
        vega = iv.vega(sigma=0.2)
        
        assert vega > 0  # Vega should be positive


class TestVolatilityConsistency:
    """Test consistency of volatility calculations."""
    
    def test_constant_volatility_prices(self):
        """Test that constant vol prices are consistent."""
        # If we have constant returns, historical vol should be stable
        constant_vol = 0.20
        daily_return = constant_vol / np.sqrt(252)
        
        prices = [100]
        for _ in range(252):
            prices.append(prices[-1] * np.exp(daily_return))
        
        hv = HistoricalVolatility(prices)
        calculated_vol = hv.calculate()
        
        # Should be close to true vol
        assert np.isclose(calculated_vol, constant_vol, rtol=0.1)
    
    def test_iv_put_call_consistency(self):
        """Test that IV is consistent between puts and calls."""
        S, K, T, r = 100, 105, 1.0, 0.05
        true_sigma = 0.22
        
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=true_sigma)
        call_price = bs.call_price()
        put_price = bs.put_price()
        
        # Recover IV from call
        iv_call = ImpliedVolatility(S=S, K=K, T=T, r=r, 
                                   market_price=call_price, 
                                   option_type='call')
        sigma_call = iv_call.calculate()
        
        # Recover IV from put
        iv_put = ImpliedVolatility(S=S, K=K, T=T, r=r, 
                                  market_price=put_price, 
                                  option_type='put')
        sigma_put = iv_put.calculate()
        
        # Should be very close
        assert np.isclose(sigma_call, sigma_put, rtol=1e-4)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
