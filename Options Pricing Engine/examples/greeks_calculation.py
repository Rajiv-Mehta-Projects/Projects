"""Greeks Calculation Example

This example demonstrates how to calculate and analyze option Greeks.
"""

from src.greeks.greeks import GreeksCalculator
from src.visualization.greeks_plots import GreeksPlotter


def example_greeks_calculation():
    """Example: Calculate all Greeks for an option."""
    print("=" * 60)
    print("Greeks Calculation Example")
    print("=" * 60)
    
    # Option parameters
    S = 100  # Stock price
    K = 105  # Strike price
    T = 1.0  # 1 year to expiration
    r = 0.05  # 5% risk-free rate
    sigma = 0.2  # 20% volatility
    
    # Create Greeks calculator
    greeks = GreeksCalculator(S=S, K=K, T=T, r=r, sigma=sigma)
    
    print(f"\nOption Parameters:")
    print(f"  Stock Price (S): ${S}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Time to Expiration (T): {T} year(s)")
    print(f"  Risk-free Rate (r): {r*100}%")
    print(f"  Volatility (σ): {sigma*100}%")
    
    # Calculate call Greeks
    print(f"\nCall Option Greeks:")
    call_greeks = greeks.call_greeks()
    for greek_name, value in call_greeks.items():
        print(f"  {greek_name.capitalize():10s}: {value:8.4f}")
    
    # Calculate put Greeks
    print(f"\nPut Option Greeks:")
    put_greeks = greeks.put_greeks()
    for greek_name, value in put_greeks.items():
        print(f"  {greek_name.capitalize():10s}: {value:8.4f}")
    
    # Key interpretations
    print(f"\nGreeks Interpretation:")
    print(f"  Delta (Δ)    - Change in option price per $1 change in stock price")
    print(f"  Gamma (Γ)    - Change in delta per $1 change in stock price")
    print(f"  Vega (ν)     - Change in option price per 1% change in volatility")
    print(f"  Theta (Θ)    - Daily change in option price due to time decay")
    print(f"  Rho (ρ)      - Change in option price per 1% change in interest rate")


def example_greeks_across_prices():
    """Example: Analyze Greeks across different stock prices."""
    print("\n" + "=" * 60)
    print("Greeks Across Stock Prices Example")
    print("=" * 60)
    
    # Base option parameters
    K = 100  # Strike price
    T = 0.25  # 3 months to expiration
    r = 0.05  # 5% risk-free rate
    sigma = 0.2  # 20% volatility
    
    print(f"\nOption Parameters:")
    print(f"  Strike Price (K): ${K}")
    print(f"  Time to Expiration (T): {T} years (3 months)")
    print(f"  Risk-free Rate (r): {r*100}%")
    print(f"  Volatility (σ): {sigma*100}%")
    
    # Analyze Greeks at different stock prices
    stock_prices = [80, 90, 100, 110, 120]
    
    print(f"\nCall Option Greeks vs Stock Price:")
    print(f"{'Stock Price':>12} {'Delta':>10} {'Gamma':>10} {'Vega':>10} {'Theta':>10} {'Rho':>10}")
    print("-" * 62)
    
    for S in stock_prices:
        greeks = GreeksCalculator(S=S, K=K, T=T, r=r, sigma=sigma)
        call_greeks = greeks.call_greeks()
        
        print(f"${S:>11} {call_greeks['delta']:>10.4f} {call_greeks['gamma']:>10.6f} "
              f"{call_greeks['vega']:>10.4f} {call_greeks['theta']:>10.4f} "
              f"{call_greeks['rho']:>10.4f}")
    
    # Key observations
    print(f"\nKey Observations:")
    print(f"  - Delta changes (gamma) is highest near the strike price")
    print(f"  - Vega is highest near the strike price")
    print(f"  - Theta decay accelerates as expiration approaches")
    print(f"  - Put delta is always between -1 and 0")
    print(f"  - Call delta is always between 0 and 1")


def example_greeks_across_time():
    """Example: Analyze Greeks as expiration approaches."""
    print("\n" + "=" * 60)
    print("Greeks Over Time Example")
    print("=" * 60)
    
    # Option parameters
    S = 100  # Stock price (at the money)
    K = 100  # Strike price
    r = 0.05  # 5% risk-free rate
    sigma = 0.2  # 20% volatility
    
    print(f"\nOption Parameters (At-The-Money):")
    print(f"  Stock Price (S): ${S}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Risk-free Rate (r): {r*100}%")
    print(f"  Volatility (σ): {sigma*100}%")
    
    # Analyze Greeks at different times to expiration
    times = [1.0, 0.5, 0.25, 0.1, 0.01]
    
    print(f"\nCall Option Greeks vs Time to Expiration:")
    print(f"{'T (years)':>12} {'Delta':>10} {'Gamma':>10} {'Vega':>10} {'Theta':>10} {'Rho':>10}")
    print("-" * 62)
    
    for T in times:
        greeks = GreeksCalculator(S=S, K=K, T=T, r=r, sigma=sigma)
        call_greeks = greeks.call_greeks()
        
        print(f"{T:>12.4f} {call_greeks['delta']:>10.4f} {call_greeks['gamma']:>10.6f} "
              f"{call_greeks['vega']:>10.4f} {call_greeks['theta']:>10.4f} "
              f"{call_greeks['rho']:>10.4f}")
    
    print(f"\nKey Observations:")
    print(f"  - Gamma increases as expiration approaches (at-the-money)")
    print(f"  - Vega decreases as expiration approaches")
    print(f"  - Theta magnitude increases as expiration approaches")
    print(f"  - Rho decreases as expiration approaches")


if __name__ == '__main__':
    example_greeks_calculation()
    example_greeks_across_prices()
    example_greeks_across_time()
    
    print("\n" + "=" * 60)
    print("Greeks examples completed successfully!")
    print("=" * 60)
