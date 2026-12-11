# Financial Forecasting

A small, single-stock LSTM baseline for predicting the next trading day's
closing price from the previous 60 closes. It downloads the
[Massive Yahoo Finance Dataset](https://www.kaggle.com/datasets/iveeaten3223times/massive-yahoo-finance-dataset)
using `kagglehub`, as the starting data source. The published dataset is a
historical snapshot from 2023, not a live feed.

## Setup and run

Use Python 3.10 or later and run these commands from this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python forecast.py
```

By default this downloads the latest dataset version, trains on AAPL, and
writes results to `outputs\AAPL`. KaggleHub caches the download and may
require Kaggle authentication or acceptance of the dataset's terms. The first
download and PyTorch installation can take time.

If your network uses an HTTPS-inspection proxy, Python may report a certificate
verification error. Ask your IT team for the trusted CA bundle and set
`REQUESTS_CA_BUNDLE` to its path, or download the dataset separately and use
`--data-dir`. Do not disable certificate verification.

For example:

```powershell
.\.venv\Scripts\python forecast.py --ticker MSFT --window 30 --epochs 20
.\.venv\Scripts\python forecast.py --data-dir "C:\path\to\dataset" --ticker AAPL
.\.venv\Scripts\python -m unittest discover -s tests
```

`--data-dir` uses an existing dataset directory instead of downloading it.
Run `forecast.py --help` for all options. Re-running for the same ticker
overwrites that ticker's output files.

## Evaluation

Each ticker is sorted by date and split chronologically: 70% training, 15%
validation, and 15% test. The price scaling parameters are fitted only on the
training portion. Validation selects the best epoch; test results are evaluated
once after selection. Each forecast uses only earlier closes, including earlier
observations from the validation or test period.

The report compares the LSTM's MAE and RMSE with a naive forecast that repeats
the previous close. `predictions.csv` contains the dates, actual closes, and
both forecasts; `metrics.json` contains the split dates and metrics; and
`model.pt` contains the model weights and scaling settings.

This is an educational baseline, not investment advice. One historical split
and price-error metrics do not establish trading profitability or future
performance. Dataset prices may reflect vendor adjustments, and no transaction
costs, dividends, or corporate-action strategy are modeled.
