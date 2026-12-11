"""Test suite for Trinomial tree model"""

import pytest
import numpy as np
from src.models.trinomial import TrinomialTree
from src.models.black_scholes import BlackScholes


class TestTrinomialTreeInitialization:
    """Test Trinomial tree model initialization."""
    
    def test_valid_initialization(self):
        """Test valid parameter initialization."""
        tt = TrinomialTree(S=100, K=100, T=1.0, r=0.05, sigma=0.2, num_steps=50)
        assert tt.S == 100
        assert tt.K == 100
        assert tt.num_steps == 50


class TestTrinomialTreeConvergence:
    """Test Trinomial tree convergence properties."""
    
    def test_converges_to_bs_with_steps(self):
        """Test that trinomial tree converges to BS as steps increase."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        
        # Black-Scholes reference
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma)
        bs_call = bs.call_price()
        
        # Trinomial with fewer steps
        tt_sparse = TrinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=20)
        tt_call_sparse = tt_sparse.call_price()
        
        # Trinomial with more steps
        tt_dense = TrinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=100)
        tt_call_dense = tt_dense.call_price()
        
        # Dense should be closer to BS
        error_sparse = abs(tt_call_sparse - bs_call)
        error_dense = abs(tt_call_dense - bs_call)
        
        assert error_dense < error_sparse
    
    def test_put_call_parity_trinomial(self):
        """Test put-call parity holds for trinomial tree."""
        S, K, T, r, sigma = 100, 105, 1.0, 0.05, 0.2
        
        tt = TrinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=50)
        call = tt.call_price()
        put = tt.put_price()
        
        # Put-call parity
        lhs = call - put
        rhs = S - K * np.exp(-r * T)
        
        # Should be approximately equal
        assert np.isclose(lhs, rhs, rtol=1e-5)


class TestTrinomialTreePricing:
    """Test Trinomial tree pricing properties."""
    
    def test_itm_call_greater_than_otm(self):
        """Test that ITM call > OTM call."""
        T = 1.0
        r = 0.05
        sigma = 0.2
        
        tt_itm = TrinomialTree(S=110, K=100, T=T, r=r, sigma=sigma, num_steps=30)
        call_itm = tt_itm.call_price()
        
        tt_otm = TrinomialTree(S=90, K=100, T=T, r=r, sigma=sigma, num_steps=30)
        call_otm = tt_otm.call_price()
        
        assert call_itm > call_otm
    
    def test_american_vs_european(self):
        """Test that American options are worth at least as much as European."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        
        tt = TrinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=50)
        
        # Calls
        eu_call = tt.call_price()
        am_call = tt.american_call_price()
        assert am_call >= eu_call
        
        # Puts
        eu_put = tt.put_price()
        am_put = tt.american_put_price()
        assert am_put >= eu_put


class TestTrinomialTreeComparison:
    """Test Trinomial tree comparison with other models."""
    
    def test_closer_to_bs_than_simple_binomial(self):
        """Test that trinomial converges faster than binomial."""
        from src.models.binomial import BinomialTree
        
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma)
        bs_call = bs.call_price()
        
        # Same number of steps
        steps = 50
        
        bt = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=steps)
        bt_call = bt.call_price()
        
        tt = TrinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=steps)
        tt_call = tt.call_price()
        
        # Trinomial error should be smaller or comparable
        bt_error = abs(bt_call - bs_call)
        tt_error = abs(tt_call - bs_call)
        
        # Trinomial typically converges faster
        assert tt_error < bt_error * 1.5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
