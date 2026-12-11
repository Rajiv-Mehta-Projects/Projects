"""Test suite for Binomial tree model"""

import pytest
import numpy as np
from src.models.binomial import BinomialTree
from src.models.black_scholes import BlackScholes


class TestBinomialTreeInitialization:
    """Test Binomial tree model initialization."""
    
    def test_valid_initialization(self):
        """Test valid parameter initialization."""
        bt = BinomialTree(S=100, K=100, T=1.0, r=0.05, sigma=0.2, num_steps=50)
        assert bt.S == 100
        assert bt.K == 100
        assert bt.num_steps == 50


class TestBinomialTreeConvergence:
    """Test Binomial tree convergence to Black-Scholes."""
    
    def test_converges_to_bs_with_steps(self):
        """Test that binomial tree converges to BS as steps increase."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        
        # Black-Scholes reference
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma)
        bs_call = bs.call_price()
        
        # Binomial with fewer steps
        bt_sparse = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=10)
        bt_call_sparse = bt_sparse.call_price()
        
        # Binomial with more steps
        bt_dense = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=100)
        bt_call_dense = bt_dense.call_price()
        
        # Dense should be closer to BS
        error_sparse = abs(bt_call_sparse - bs_call)
        error_dense = abs(bt_call_dense - bs_call)
        
        assert error_dense < error_sparse
    
    def test_put_call_parity_binomial(self):
        """Test put-call parity holds for binomial tree."""
        S, K, T, r, sigma = 100, 105, 1.0, 0.05, 0.2
        
        bt = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=100)
        call = bt.call_price()
        put = bt.put_price()
        
        # Put-call parity
        lhs = call - put
        rhs = S - K * np.exp(-r * T)
        
        # Should be approximately equal
        assert np.isclose(lhs, rhs, rtol=1e-5)


class TestBinomialTreePricing:
    """Test Binomial tree pricing properties."""
    
    def test_itm_call_greater_than_otm(self):
        """Test that ITM call > OTM call."""
        T = 1.0
        r = 0.05
        sigma = 0.2
        
        bt_itm = BinomialTree(S=110, K=100, T=T, r=r, sigma=sigma, num_steps=50)
        call_itm = bt_itm.call_price()
        
        bt_otm = BinomialTree(S=90, K=100, T=T, r=r, sigma=sigma, num_steps=50)
        call_otm = bt_otm.call_price()
        
        assert call_itm > call_otm
    
    def test_american_vs_european(self):
        """Test that American options are worth at least as much as European."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        
        bt = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=50)
        
        # Calls (American >= European)
        eu_call = bt.call_price()
        am_call = bt.american_call_price()
        assert am_call >= eu_call
        
        # Puts (American >= European)
        eu_put = bt.put_price()
        am_put = bt.american_put_price()
        assert am_put >= eu_put
    
    def test_american_put_early_exercise(self):
        """Test that American put has value from early exercise."""
        # Deep ITM put should have early exercise value
        S, K, T, r, sigma = 50, 100, 1.0, 0.05, 0.2
        
        bt = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=100)
        
        eu_put = bt.put_price()
        am_put = bt.american_put_price()
        
        # American should be worth more
        assert am_put > eu_put


class TestBinomialTreeBounds:
    """Test Binomial tree price bounds."""
    
    def test_call_intrinsic_bound(self):
        """Test that call price >= intrinsic value."""
        S, K, T, r, sigma = 110, 100, 1.0, 0.05, 0.2
        
        bt = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=50)
        call = bt.call_price()
        intrinsic = max(S - K, 0)
        
        assert call >= intrinsic
    
    def test_put_intrinsic_bound(self):
        """Test that put price >= intrinsic value."""
        S, K, T, r, sigma = 90, 100, 1.0, 0.05, 0.2
        
        bt = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=50)
        put = bt.put_price()
        intrinsic = max(K - S, 0)
        
        assert put >= intrinsic


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
