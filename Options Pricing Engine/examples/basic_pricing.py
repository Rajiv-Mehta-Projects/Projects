"""Basic Option Pricing Example

This example demonstrates how to use the Options Pricing Engine
to calculate option prices using different models.
"""

from src.models.black_scholes import BlackScholes
from src.models.monte_carlo import MonteCarlo
from src.models.binomial import BinomialTree
from src.models.trinomial import TrinomialTree
from src.utils.helpers import compare_pricing_models


def example_black_scholes():
    """Example: Black-Scholes pricing."""
    print("=" * 60)
    print("Black-Scholes Pricing Example")
    print("=" * 60)
    
    # Option parameters
    S = 100  # Stock price
    K = 105  # Strike price
    T = 1.0  # 1 year to expiration
    r = 0.05  # 5% risk-free rate
    sigma = 0.2  # 20% volatility
    
    # Create Black-Scholes pricer
    bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=sigma)
    
    # Calculate prices
    call_price = bs.call_price()
    put_price = bs.put_price()
    
    print(f"\nOption Parameters:")
    print(f"  Stock Price (S): ${S}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Time to Expiration (T): {T} year(s)")
    print(f"  Risk-free Rate (r): {r*100}%")
    print(f"  Volatility (σ): {sigma*100}%")
    
    print(f"\nPrices:")
    print(f"  Call Price: ${call_price:.4f}")
    print(f"  Put Price: ${put_price:.4f}")
    
    # Verify put-call parity
    parity_lhs = call_price - put_price
    parity_rhs = S - K * (1 / (1 + r) ** T)
    print(f"\nPut-Call Parity Check:")
    print(f"  C - P = {parity_lhs:.4f}")
    print(f"  S - K*e^(-rT) = {parity_rhs:.4f}")
    print(f"  Difference: {abs(parity_lhs - parity_rhs):.6f}")


def example_monte_carlo():
    """Example: Monte Carlo pricing."""
    print("\n" + "=" * 60)
    print("Monte Carlo Pricing Example")
    print("=" * 60)
    
    # Option parameters
    S = 100
    K = 105
    T = 1.0
    r = 0.05
    sigma = 0.2
    
    # Create Monte Carlo pricer
    mc = MonteCarlo(S=S, K=K, T=T, r=r, sigma=sigma, 
                   num_simulations=10000, num_steps=100, seed=42)
    
    # Calculate prices with standard errors
    call_price, call_se = mc.call_price()
    put_price, put_se = mc.put_price()
    
    print(f"\nOption Parameters:")
    print(f"  Stock Price (S): ${S}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Number of Simulations: 10,000")
    print(f"  Number of Steps: 100")
    
    print(f"\nPrices:")
    print(f"  Call Price: ${call_price:.4f} ± ${call_se:.4f}")
    print(f"  Put Price: ${put_price:.4f} ± ${put_se:.4f}")


def example_binomial():
    """Example: Binomial tree pricing."""
    print("\n" + "=" * 60)
    print("Binomial Tree Pricing Example")
    print("=" * 60)
    
    # Option parameters
    S = 100
    K = 105
    T = 1.0
    r = 0.05
    sigma = 0.2
    
    # Create Binomial pricer
    binomial = BinomialTree(S=S, K=K, T=T, r=r, sigma=sigma, num_steps=100)
    
    # European options
    call_price = binomial.call_price()
    put_price = binomial.put_price()
    
    # American options
    am_call_price = binomial.american_call_price()
    am_put_price = binomial.american_put_price()
    
    print(f"\nOption Parameters:")
    print(f"  Stock Price (S): ${S}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Number of Steps: 100")
    
    print(f"\nEuropean Prices:")
    print(f"  Call Price: ${call_price:.4f}")
    print(f"  Put Price: ${put_price:.4f}")
    
    print(f"\nAmerican Prices:")
    print(f"  Call Price: ${am_call_price:.4f} (Premium: ${am_call_price - call_price:.4f})")
    print(f"  Put Price: ${am_put_price:.4f} (Premium: ${am_put_price - put_price:.4f})")


def example_compare_models():
    """Example: Compare all pricing models."""
    print("\n" + "=" * 60)
    print("Model Comparison Example")
    print("=" * 60)
    
    # Option parameters
    S = 100
    K = 105
    T = 1.0
    r = 0.05
    sigma = 0.2
    
    print(f"\nOption Parameters:")
    print(f"  Stock Price (S): ${S}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Time to Expiration (T): {T} year(s)")
    print(f"  Risk-free Rate (r): {r*100}%")
    print(f"  Volatility (σ): {sigma*100}%")
    
    # Compare for call option
    prices = compare_pricing_models(S=S, K=K, T=T, r=r, sigma=sigma, 
                                   option_type='call', num_steps=100)
    
    print(f"\nCall Option Prices:")
    for model, price in sorted(prices.items()):
        if model != 'MC Std Error':
            se = prices.get('MC Std Error', '')
            if model == 'Monte Carlo' and se:
                print(f"  {model:20s}: ${price:.4f} ± ${se:.4f}")
            else:
                print(f"  {model:20s}: ${price:.4f}")


if __name__ == '__main__':
    example_black_scholes()
    example_monte_carlo()
    example_binomial()
    example_compare_models()
    
    print("\n" + "=" * 60)
    print("Examples completed successfully!")
    print("=" * 60)
