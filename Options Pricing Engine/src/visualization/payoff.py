"""Option Payoff Diagrams"""

from typing import Union, List, Tuple
import numpy as np
import matplotlib.pyplot as plt


class PayoffDiagram:
    """
    Create payoff diagrams for options and option portfolios.
    
    Parameters:
    -----------
    stock_prices : array-like
        Range of stock prices at expiration
    """
    
    def __init__(self, stock_prices: Union[List[float], np.ndarray] = None):
        """Initialize payoff diagram calculator."""
        if stock_prices is None:
            self.stock_prices = np.linspace(50, 150, 101)
        else:
            self.stock_prices = np.asarray(stock_prices)
    
    def call_payoff(self, strike: float) -> np.ndarray:
        """Calculate call option payoff at expiration."""
        return np.maximum(self.stock_prices - strike, 0)
    
    def put_payoff(self, strike: float) -> np.ndarray:
        """Calculate put option payoff at expiration."""
        return np.maximum(strike - self.stock_prices, 0)
    
    def call_spread(self, strike_long: float, strike_short: float) -> np.ndarray:
        """Calculate call spread payoff."""
        long_call = self.call_payoff(strike_long)
        short_call = -self.call_payoff(strike_short)
        return long_call + short_call
    
    def put_spread(self, strike_long: float, strike_short: float) -> np.ndarray:
        """Calculate put spread payoff."""
        long_put = self.put_payoff(strike_long)
        short_put = -self.put_payoff(strike_short)
        return long_put + short_put
    
    def straddle(self, strike: float) -> np.ndarray:
        """Calculate straddle payoff (long call + long put at same strike)."""
        call = self.call_payoff(strike)
        put = self.put_payoff(strike)
        return call + put
    
    def strangle(self, call_strike: float, put_strike: float) -> np.ndarray:
        """Calculate strangle payoff (long call + long put at different strikes)."""
        call = self.call_payoff(call_strike)
        put = self.put_payoff(put_strike)
        return call + put
    
    def butterfly(self, low_strike: float, mid_strike: float, high_strike: float) -> np.ndarray:
        """Calculate butterfly spread payoff."""
        long_low = self.call_payoff(low_strike)
        short_mids = -2 * self.call_payoff(mid_strike)
        long_high = self.call_payoff(high_strike)
        return long_low + short_mids + long_high
    
    def plot_single_option(
        self,
        option_type: str = 'call',
        strike: float = 100,
        premium: float = 0,
        title: str = None,
        figsize: Tuple[int, int] = (10, 6)
    ) -> None:
        """
        Plot a single option payoff diagram.
        
        Parameters:
        -----------
        option_type : str
            'call' or 'put'
        strike : float
            Strike price
        premium : float
            Option premium paid/received
        title : str, optional
            Custom plot title
        figsize : tuple
            Figure size (width, height)
        """
        if option_type.lower() == 'call':
            payoff = self.call_payoff(strike)
        elif option_type.lower() == 'put':
            payoff = self.put_payoff(strike)
        else:
            raise ValueError("option_type must be 'call' or 'put'")
        
        # Adjust for premium
        profit_loss = payoff - premium
        
        plt.figure(figsize=figsize)
        plt.plot(self.stock_prices, profit_loss, 'b-', linewidth=2, label=f'{option_type.upper()} Payoff')
        plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        plt.axvline(x=strike, color='r', linestyle='--', linewidth=1, label=f'Strike: ${strike}')
        
        # Fill areas
        plt.fill_between(self.stock_prices, profit_loss, 0, where=(profit_loss >= 0), 
                        alpha=0.3, color='green', label='Profit')
        plt.fill_between(self.stock_prices, profit_loss, 0, where=(profit_loss < 0), 
                        alpha=0.3, color='red', label='Loss')
        
        plt.xlabel('Stock Price at Expiration', fontsize=12)
        plt.ylabel('Profit / Loss ($)', fontsize=12)
        plt.title(title or f'{option_type.upper()} Option Payoff Diagram', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def plot_portfolio(
        self,
        positions: List[Tuple[str, float, float]],
        title: str = None,
        figsize: Tuple[int, int] = (12, 7)
    ) -> None:
        """
        Plot multiple option positions together.
        
        Parameters:
        -----------
        positions : list of tuples
            Each tuple: (position_name, strike, premium)
            position_name can be 'call', 'put', 'long_call', 'short_call', etc.
        title : str, optional
            Custom plot title
        figsize : tuple
            Figure size (width, height)
        """
        plt.figure(figsize=figsize)
        total_payoff = np.zeros_like(self.stock_prices, dtype=float)
        
        for position_name, strike, premium in positions:
            if 'call' in position_name.lower():
                payoff = self.call_payoff(strike)
            elif 'put' in position_name.lower():
                payoff = self.put_payoff(strike)
            else:
                raise ValueError(f"Unknown position type: {position_name}")
            
            if 'short' in position_name.lower():
                payoff = -payoff
            
            profit_loss = payoff - premium
            total_payoff += profit_loss
            
            plt.plot(self.stock_prices, profit_loss, '--', linewidth=1.5, 
                    label=f'{position_name} (K=${strike})', alpha=0.7)
        
        # Plot total payoff
        plt.plot(self.stock_prices, total_payoff, 'r-', linewidth=2.5, 
                label='Total Payoff', zorder=5)
        
        plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        plt.fill_between(self.stock_prices, total_payoff, 0, where=(total_payoff >= 0), 
                        alpha=0.2, color='green')
        plt.fill_between(self.stock_prices, total_payoff, 0, where=(total_payoff < 0), 
                        alpha=0.2, color='red')
        
        plt.xlabel('Stock Price at Expiration', fontsize=12)
        plt.ylabel('Profit / Loss ($)', fontsize=12)
        plt.title(title or 'Option Portfolio Payoff Diagram', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
