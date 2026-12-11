"""Volatility Analysis Example

This example demonstrates volatility estimation and analysis.
"""

import numpy as np
from src.volatility.historical import HistoricalVolatility
from src.volatility.implied import ImpliedVolatility
from src.models.black_scholes import BlackScholes


def example_historical_volatility():
    """Example: Calculate historical volatility from price data."""
    print("=" * 60)
    print("Historical Volatility Example")
    print("=" * 60)
    
    # Generate synthetic price data
    np.random.seed(42)
    days = 252  # 1 year of trading days
    returns = np.random.normal(0.0005, 0.02, days)  # Daily returns
    prices = 100 * np.exp(np.cumsum(returns))  # Stock prices
    
    print(f"\nGenerated {len(prices)} price data points")
    print(f"First 5 prices: {prices[:5]}")
    
    # Calculate historical volatility
    hist_vol = HistoricalVolatility(prices, periods=252)
    vol = hist_vol.calculate()
    
    print(f"\nHistorical Statistics:")
    print(f"  Average Price: ${np.mean(prices):.2f}")
    print(f"  Min Price: ${np.min(prices):.2f}")
    print(f"  Max Price: ${np.max(prices):.2f}")
    print(f"  Historical Volatility (Annualized): {vol*100:.2f}%")
    
    # Calculate rolling volatility
    rolling_vol = hist_vol.rolling_volatility(window=30)
    print(f"\nRolling Volatility (30-day window):")
    print(f"  Average: {np.mean(rolling_vol)*100:.2f}%")
    print(f"  Min: {np.min(rolling_vol)*100:.2f}%")
    print(f"  Max: {np.max(rolling_vol)*100:.2f}%")
    
    # Calculate EWMA volatility
    ewma_vol = hist_vol.ewma_volatility(alpha=0.06)
    print(f"\nEWMA Volatility (α=0.06):")
    print(f"  Average: {np.mean(ewma_vol)*100:.2f}%")
    print(f"  Current: {ewma_vol[-1]*100:.2f}%")


def example_implied_volatility():
    """Example: Calculate implied volatility from option prices."""
    print("\n" + "=" * 60)
    print("Implied Volatility Example")
    print("=" * 60)
    
    # Option parameters
    S = 100  # Stock price
    K = 105  # Strike price
    T = 0.25  # 3 months
    r = 0.05  # 5% risk-free rate
    
    # True volatility
    true_sigma = 0.25  # 25%
    
    # Calculate market price using true volatility
    bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=true_sigma)
    market_price = bs.call_price()
    
    print(f"\nOption Parameters:")
    print(f"  Stock Price (S): ${S}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Time to Expiration (T): {T} years")
    print(f"  Risk-free Rate (r): {r*100}%")
    print(f"  True Volatility: {true_sigma*100}%")
    print(f"  Market Call Price: ${market_price:.4f}")
    
    # Estimate implied volatility
    iv = ImpliedVolatility(
        S=S, K=K, T=T, r=r, 
        market_price=market_price, 
        option_type='call'
    )
    
    implied_sigma = iv.calculate()
    
    print(f"\nImplied Volatility Estimation:")
    print(f"  Estimated IV: {implied_sigma*100:.2f}%")
    print(f"  True Volatility: {true_sigma*100:.2f}%")
    print(f"  Error: {abs(implied_sigma - true_sigma)*100:.4f}%")
    
    # Calculate vega for reference
    vega = iv.vega(sigma=implied_sigma)
    print(f"\nVega (at estimated IV): {vega:.4f}")
    print(f"  Interpretation: Price changes by ${vega*0.01:.4f} per 1% volatility change")


def example_volatility_term_structure():
    """Example: Analyze implied volatility across strikes and expirations."""
    print("\n" + "=" * 60)
    print("Volatility Term Structure Example")
    print("=" * 60)
    
    # Base parameters
    S = 100  # Stock price
    r = 0.05  # 5% risk-free rate
    
    print(f"\nOption Parameters:")
    print(f"  Stock Price (S): ${S}")
    print(f"  Risk-free Rate (r): {r*100}%")
    
    # Analyze IV across different strikes at same expiration
    print(f"\nImplied Volatility Smile (3-month options):")
    print(f"{'Strike':>10} {'Moneyness':>12} {'Market Price':>14} {'IV':>10}")
    print("-" * 50)
    
    T = 0.25  # 3 months
    strikes = [90, 95, 100, 105, 110, 115, 120]
    base_sigma = 0.20
    
    for K in strikes:
        # Simulate market prices with volatility smile
        # In practice, different strikes have different realized volatilities
        moneyness = S / K
        smile_sigma = base_sigma + 0.05 * (moneyness - 1) ** 2
        
        bs = BlackScholes(S=S, K=K, T=T, r=r, sigma=smile_sigma)
        market_price = bs.call_price()
        
        # Estimate IV (assuming flat vol)
        iv = ImpliedVolatility(S=S, K=K, T=T, r=r, 
                              market_price=market_price, 
                              option_type='call')
        try:
            implied_sigma = iv.calculate()
            print(f"${K:>9} {moneyness:>12.4f} ${market_price:>13.4f} {implied_sigma*100:>9.2f}%")
        except ValueError:
            print(f"${K:>9} {moneyness:>12.4f} ${market_price:>13.4f} {'N/A':>9}")
    
    print(f"\nNote: IV skew/smile is a characteristic feature of real option markets")
    print(f"      Not captured by the Black-Scholes model's constant volatility assumption")


if __name__ == '__main__':
    example_historical_volatility()
    example_implied_volatility()
    example_volatility_term_structure()
    
    print("\n" + "=" * 60)
    print("Volatility examples completed successfully!")
    print("=" * 60)
