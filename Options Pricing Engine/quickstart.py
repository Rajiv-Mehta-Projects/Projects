"""
QUICKSTART GUIDE - Options Pricing Engine

Run this file to test the basic functionality of the engine
"""

def main():
    print("=" * 70)
    print("OPTIONS PRICING ENGINE - QUICK START")
    print("=" * 70)
    
    # Test 1: Black-Scholes Pricing
    print("\n[1] Black-Scholes Option Pricing")
    print("-" * 70)
    try:
        from src.models.black_scholes import BlackScholes
        
        bs = BlackScholes(S=100, K=105, T=1.0, r=0.05, sigma=0.2)
        call_price = bs.call_price()
        put_price = bs.put_price()
        
        print(f"✓ Black-Scholes module loaded successfully")
        print(f"  Stock Price: $100")
        print(f"  Strike Price: $105")
        print(f"  Time to Expiration: 1 year")
        print(f"  Risk-free Rate: 5%")
        print(f"  Volatility: 20%")
        print(f"\n  Call Price: ${call_price:.4f}")
        print(f"  Put Price: ${put_price:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Test 2: Monte Carlo Pricing
    print("\n[2] Monte Carlo Option Pricing")
    print("-" * 70)
    try:
        from src.models.monte_carlo import MonteCarlo
        
        mc = MonteCarlo(S=100, K=105, T=1.0, r=0.05, sigma=0.2, 
                       num_simulations=10000, seed=42)
        mc_call, mc_se = mc.call_price()
        
        print(f"✓ Monte Carlo module loaded successfully")
        print(f"  Simulations: 10,000")
        print(f"  Call Price (MC): ${mc_call:.4f} ± ${mc_se:.4f}")
        print(f"  Difference from BS: ${abs(mc_call - call_price):.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Test 3: Greeks Calculation
    print("\n[3] Greeks Calculation")
    print("-" * 70)
    try:
        from src.greeks.greeks import GreeksCalculator
        
        greeks = GreeksCalculator(S=100, K=105, T=1.0, r=0.05, sigma=0.2)
        call_greeks = greeks.call_greeks()
        
        print(f"✓ Greeks module loaded successfully")
        print(f"  Call Option Greeks:")
        for greek_name, value in call_greeks.items():
            print(f"    {greek_name.capitalize():10s}: {value:10.6f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Test 4: Binomial Tree Pricing
    print("\n[4] Binomial Tree Option Pricing")
    print("-" * 70)
    try:
        from src.models.binomial import BinomialTree
        
        bt = BinomialTree(S=100, K=105, T=1.0, r=0.05, sigma=0.2, num_steps=100)
        bt_call = bt.call_price()
        bt_put = bt.put_price()
        
        print(f"✓ Binomial Tree module loaded successfully")
        print(f"  Steps: 100")
        print(f"  Call Price: ${bt_call:.4f}")
        print(f"  Put Price: ${bt_put:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Test 5: Historical Volatility
    print("\n[5] Historical Volatility Calculation")
    print("-" * 70)
    try:
        from src.volatility.historical import HistoricalVolatility
        import numpy as np
        
        # Generate synthetic price data
        np.random.seed(42)
        prices = 100 * np.exp(np.cumsum(np.random.randn(252) * 0.02))
        
        hv = HistoricalVolatility(prices, periods=252)
        hist_vol = hv.calculate()
        
        print(f"✓ Historical Volatility module loaded successfully")
        print(f"  Number of prices: {len(prices)}")
        print(f"  Historical Volatility (annualized): {hist_vol:.2%}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Test 6: Implied Volatility
    print("\n[6] Implied Volatility Estimation")
    print("-" * 70)
    try:
        from src.volatility.implied import ImpliedVolatility
        
        # Use the market price we calculated earlier
        iv = ImpliedVolatility(S=100, K=105, T=1.0, r=0.05, 
                              market_price=call_price, option_type='call')
        implied_sigma = iv.calculate()
        
        print(f"✓ Implied Volatility module loaded successfully")
        print(f"  Market Price: ${call_price:.4f}")
        print(f"  Implied Volatility: {implied_sigma:.2%}")
        print(f"  True Volatility: 20.00%")
        print(f"  Recovery Error: {abs(implied_sigma - 0.2):.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Test 7: Model Comparison
    print("\n[7] Pricing Model Comparison")
    print("-" * 70)
    try:
        from src.utils.helpers import compare_pricing_models
        
        prices = compare_pricing_models(S=100, K=105, T=1.0, r=0.05, 
                                       sigma=0.2, option_type='call', 
                                       num_steps=100, num_simulations=10000)
        
        print(f"✓ Model Comparison utility loaded successfully")
        print(f"  Pricing Model Comparison:")
        for model, price in sorted(prices.items()):
            if model != 'MC Std Error':
                se = prices.get('MC Std Error', '')
                if model == 'Monte Carlo' and se:
                    print(f"    {model:20s}: ${price:.4f} ± ${se:.4f}")
                else:
                    print(f"    {model:20s}: ${price:.4f}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    # Success summary
    print("\n" + "=" * 70)
    print("✓ ALL TESTS PASSED - ENGINE IS READY!")
    print("=" * 70)
    
    print("\nNext Steps:")
    print("  1. Run examples:")
    print("     - python examples/basic_pricing.py")
    print("     - python examples/greeks_calculation.py")
    print("     - python examples/volatility_analysis.py")
    print("\n  2. Run test suite:")
    print("     - pytest tests/ -v")
    print("\n  3. Read DEVELOPMENT.md for detailed documentation")
    print("\n" + "=" * 70)
    
    return True


if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)
