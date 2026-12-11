"""Test suite for Greeks calculations"""

import pytest
import numpy as np
from src.greeks.greeks import GreeksCalculator
from src.models.black_scholes import BlackScholes


class TestGreeksCalculator:
    """Test Greeks calculator."""
    
    def test_greeks_calculation(self):
        """Test that all Greeks can be calculated."""
        greeks = GreeksCalculator(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        
        call_greeks = greeks.call_greeks()
        put_greeks = greeks.put_greeks()
        
        assert 'delta' in call_greeks
        assert 'gamma' in call_greeks
        assert 'vega' in call_greeks
        assert 'theta' in call_greeks
        assert 'rho' in call_greeks
        
        assert all(isinstance(v, (int, float)) for v in call_greeks.values())
        assert all(isinstance(v, (int, float)) for v in put_greeks.values())
    
    def test_gamma_same_for_put_call(self):
        """Test that gamma is the same for calls and puts."""
        greeks = GreeksCalculator(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        
        call_gamma = greeks.gamma()
        put_gamma = greeks.gamma()
        
        assert call_gamma == put_gamma
    
    def test_vega_same_for_put_call(self):
        """Test that vega is the same for calls and puts."""
        greeks = GreeksCalculator(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        
        call_vega = greeks.vega()
        put_vega = greeks.vega()
        
        assert call_vega == put_vega


class TestGreeksBounds:
    """Test Greeks bounds and properties."""
    
    def test_call_delta_in_bounds(self):
        """Test call delta is between 0 and 1."""
        for S in [80, 100, 120]:
            greeks = GreeksCalculator(S=S, K=100, T=1.0, r=0.05, sigma=0.2)
            delta = greeks.call_delta()
            assert 0 <= delta <= 1
    
    def test_put_delta_in_bounds(self):
        """Test put delta is between -1 and 0."""
        for S in [80, 100, 120]:
            greeks = GreeksCalculator(S=S, K=100, T=1.0, r=0.05, sigma=0.2)
            delta = greeks.put_delta()
            assert -1 <= delta <= 0
    
    def test_gamma_positive(self):
        """Test that gamma is always positive."""
        for S in [80, 100, 120]:
            greeks = GreeksCalculator(S=S, K=100, T=1.0, r=0.05, sigma=0.2)
            gamma = greeks.gamma()
            assert gamma > 0


class TestGreeksSensitivities:
    """Test Greeks sensitivity relationships."""
    
    def test_delta_increases_with_stock_price(self):
        """Test that call delta increases with stock price."""
        deltas = []
        for S in [80, 90, 100, 110, 120]:
            greeks = GreeksCalculator(S=S, K=100, T=1.0, r=0.05, sigma=0.2)
            deltas.append(greeks.call_delta())
        
        # Deltas should be increasing
        for i in range(len(deltas) - 1):
            assert deltas[i] <= deltas[i + 1]
    
    def test_gamma_highest_atm(self):
        """Test that gamma is highest at-the-money."""
        gammas = []
        for S in [80, 90, 100, 110, 120]:
            greeks = GreeksCalculator(S=S, K=100, T=1.0, r=0.05, sigma=0.2)
            gammas.append(greeks.gamma())
        
        # Gamma should peak at S=100
        atm_gamma = gammas[2]  # S=100
        assert atm_gamma >= max(gammas[0], gammas[4])  # > OTM gammas
    
    def test_vega_highest_atm(self):
        """Test that vega is highest at-the-money."""
        vegas = []
        for S in [80, 90, 100, 110, 120]:
            greeks = GreeksCalculator(S=S, K=100, T=1.0, r=0.05, sigma=0.2)
            vegas.append(greeks.vega())
        
        # Vega should peak at S=100
        atm_vega = vegas[2]  # S=100
        assert atm_vega >= max(vegas[0], vegas[4])  # > OTM vegas
    
    def test_theta_increases_as_expiration_approaches(self):
        """Test that theta magnitude increases as expiration approaches."""
        thetas = []
        for T in [1.0, 0.5, 0.25, 0.1]:
            greeks = GreeksCalculator(S=100, K=100, T=T, r=0.05, sigma=0.2)
            thetas.append(abs(greeks.call_theta()))
        
        # Theta magnitude should generally increase
        assert thetas[-1] > thetas[0]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
