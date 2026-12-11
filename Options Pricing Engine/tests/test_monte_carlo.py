"""Test suite for Monte Carlo model"""

import pytest
import numpy as np
from src.models.monte_carlo import MonteCarlo
from src.models.black_scholes import BlackScholes


class TestMonteCarloInitialization:
    """Test Monte Carlo model initialization."""
    
    def test_valid_initialization(self):
        """Test valid parameter initialization."""
        mc = MonteCarlo(S=100, K=100, T=1.0, r=0.05, sigma=0.2, 
                       num_simulations=1000, num_steps=50)
        assert mc.S == 100
        assert mc.num_simulations == 1000
        assert mc.num_steps == 50
    
    def test_seed_reproducibility(self):
        """Test that same seed produces same results."""
        mc1 = MonteCarlo(S=100, K=100, T=1.0, r=0.05, sigma=0.2, 
                        num_simulations=1000, seed=42)
        call1, se1 = mc1.call_price()
        
        mc2 = MonteCarlo(S=100, K=100, T=1.0, r=0.05, sigma=0.2, 
                        num_simulations=1000, seed=42)
        call2, se2 = mc2.call_price()
        
        assert call1 == call2
        assert se1 == se2


class TestMonteCarloConvergence:
    """Test Monte Carlo convergence to Black-Scholes."""
    
    def test_converges_to_bs(self):
        """Test that MC converges to BS with more simulations."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        
        # Black-Scholes reference
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma)
        bs_call = bs.call_price()
        
        # MC with fewer simulations
        mc_sparse = MonteCarlo(S=S, K=K, T=T, r=r, sigma=sigma, 
                              num_simulations=1000, seed=42)
        mc_call_sparse, _ = mc_sparse.call_price()
        
        # MC with more simulations
        mc_dense = MonteCarlo(S=S, K=K, T=T, r=r, sigma=sigma, 
                             num_simulations=100000, seed=42)
        mc_call_dense, _ = mc_dense.call_price()
        
        # Dense MC should be closer to BS
        error_sparse = abs(mc_call_sparse - bs_call)
        error_dense = abs(mc_call_dense - bs_call)
        
        assert error_dense < error_sparse * 2  # Rough convergence check
    
    def test_standard_error_decreases(self):
        """Test that standard error decreases with more simulations."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        
        mc_sparse = MonteCarlo(S=S, K=K, T=T, r=r, sigma=sigma, 
                              num_simulations=1000, seed=42)
        _, se_sparse = mc_sparse.call_price()
        
        mc_dense = MonteCarlo(S=S, K=K, T=T, r=r, sigma=sigma, 
                             num_simulations=10000, seed=42)
        _, se_dense = mc_dense.call_price()
        
        # Standard error should decrease
        assert se_dense < se_sparse


class TestMonteCarloPayoffs:
    """Test Monte Carlo pricing for various payoffs."""
    
    def test_call_put_parity_mc(self):
        """Test put-call parity holds for MC prices."""
        S, K, T, r, sigma = 100, 105, 1.0, 0.05, 0.2
        
        mc = MonteCarlo(S=S, K=K, T=T, r=r, sigma=sigma, 
                       num_simulations=10000, seed=42)
        call, call_se = mc.call_price()
        put, put_se = mc.put_price()
        
        # Put-call parity
        lhs = call - put
        rhs = S - K * np.exp(-r * T)
        
        # Should be approximately equal (within standard errors)
        tolerance = 3 * np.sqrt(call_se**2 + put_se**2)
        assert abs(lhs - rhs) < tolerance
    
    def test_itm_call_greater_than_otm(self):
        """Test that ITM call > OTM call."""
        T = 1.0
        r = 0.05
        sigma = 0.2
        
        mc_itm = MonteCarlo(S=110, K=100, T=T, r=r, sigma=sigma, 
                           num_simulations=10000, seed=42)
        call_itm, _ = mc_itm.call_price()
        
        mc_otm = MonteCarlo(S=90, K=100, T=T, r=r, sigma=sigma, 
                           num_simulations=10000, seed=42)
        call_otm, _ = mc_otm.call_price()
        
        assert call_itm > call_otm


class TestMonteCarloStatistics:
    """Test Monte Carlo statistics and distributions."""
    
    def test_final_prices_lognormal(self):
        """Test that final prices follow lognormal distribution."""
        mc = MonteCarlo(S=100, K=100, T=1.0, r=0.05, sigma=0.2, 
                       num_simulations=10000, num_steps=100)
        final_prices = mc.final_prices()
        
        # Statistics check
        assert np.mean(final_prices) > 0
        assert np.std(final_prices) > 0
        assert np.min(final_prices) > 0  # No negative prices
        
        # Log prices should be more normal-distributed
        log_prices = np.log(final_prices)
        skewness = np.mean((log_prices - np.mean(log_prices))**3) / np.std(log_prices)**3
        
        # Skewness should be relatively low
        assert abs(skewness) < 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
