# Options Pricing Engine

A comprehensive Python-based Options Pricing Engine supporting multiple pricing models, Greeks calculation, volatility modeling, and visualization.

## Features

- **Pricing Models**
  - Black-Scholes
  - Binomial Tree
  - Monte Carlo
  - Trinomial Tree

- **Greeks Calculation**
  - Delta, Gamma, Vega, Theta, Rho
  - Option Greeks for portfolio risk management

- **Volatility Modeling**
  - Historical volatility
  - Implied volatility
  - Stochastic volatility models

- **Visualization**
  - Option payoff diagrams
  - Greeks surface plots
  - Volatility smile/skew

- **Validation & Testing**
  - Known solutions validation
  - Convergence testing
  - Benchmarks against market data

## Project Structure

```
options-pricing-engine/
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── black_scholes.py      # Black-Scholes analytical model
│   │   ├── binomial.py            # Binomial tree model
│   │   ├── monte_carlo.py         # Monte Carlo simulation
│   │   └── trinomial.py           # Trinomial tree model
│   ├── greeks/
│   │   ├── __init__.py
│   │   └── greeks.py              # Greeks calculations
│   ├── volatility/
│   │   ├── __init__.py
│   │   ├── historical.py          # Historical volatility
│   │   ├── implied.py             # Implied volatility estimation
│   │   └── stochastic.py          # Stochastic volatility models
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── payoff.py              # Payoff diagrams
│   │   └── greeks_plots.py        # Greeks visualization
│   └── utils/
│       ├── __init__.py
│       └── helpers.py             # Utility functions
├── tests/
│   ├── __init__.py
│   ├── test_black_scholes.py
│   ├── test_binomial.py
│   ├── test_monte_carlo.py
│   ├── test_trinomial.py
│   ├── test_greeks.py
│   └── test_volatility.py
├── examples/
│   ├── basic_pricing.py           # Simple pricing example
│   ├── greeks_calculation.py      # Greeks calculation example
│   └── volatility_analysis.py     # Volatility modeling example
├── requirements.txt
├── setup.py
├── pyproject.toml
├── pytest.ini
└── README.md
```

## Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # Windows
   # or: source venv/bin/activate  # macOS/Linux
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Option Pricing

```python
from src.models.black_scholes import BlackScholes

# Create a Black-Scholes pricer
bs = BlackScholes(S=100, K=105, r=0.05, sigma=0.2, T=1.0)
call_price = bs.call_price()
put_price = bs.put_price()

print(f"Call Price: ${call_price:.2f}")
print(f"Put Price: ${put_price:.2f}")
```

### Calculate Greeks

```python
from src.greeks.greeks import GreeksCalculator

greeks = GreeksCalculator(S=100, K=105, r=0.05, sigma=0.2, T=1.0)
delta = greeks.call_delta()
gamma = greeks.gamma()
vega = greeks.vega()
theta = greeks.call_theta()
rho = greeks.call_rho()

print(f"Delta: {delta:.4f}")
print(f"Gamma: {gamma:.4f}")
print(f"Vega: {vega:.4f}")
print(f"Theta: {theta:.4f}")
print(f"Rho: {rho:.4f}")
```

## Testing

Run the test suite:

```bash
pytest
pytest -v              # Verbose output
pytest --cov         # With coverage report
```

## Development Roadmap

- [ ] Phase 1: Core pricing models (Black-Scholes, Monte Carlo)
- [ ] Phase 2: Greeks calculation
- [ ] Phase 3: Volatility modeling
- [ ] Phase 4: Visualization tools
- [ ] Phase 5: Performance optimization
- [ ] Phase 6: Web API (optional)

## References

- Hull, John C. - Options, Futures, and Other Derivatives
- Black, Fischer; Scholes, Myron - The pricing of options and corporate liabilities
- Cox, Ross, Rubinstein - Option pricing: A simplified approach
- Glasserman, Paul - Monte Carlo Methods in Financial Engineering

## License

MIT License

## Author

Created for education and research purposes
