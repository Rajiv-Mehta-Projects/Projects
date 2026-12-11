"""Train a next-day close forecasting baseline on the Kaggle dataset."""

import argparse
import copy
import json
import random
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATASET = "iveeaten3223times/massive-yahoo-finance-dataset"
CSV_NAME = "stock_details_5_years.csv"


def load_prices(data_dir: Path, ticker: str) -> pd.DataFrame:
    csv_path = data_dir / CSV_NAME
    data = pd.read_csv(csv_path, usecols=["Date", "Close", "Company"])
    data = data.loc[
        data["Company"].astype(str).str.upper() == ticker.upper(), ["Date", "Close"]
    ].copy()
    if data.empty:
        raise ValueError(f"No data found for ticker {ticker!r} in {csv_path}")
    data["Date"] = pd.to_datetime(data["Date"], utc=True, errors="raise")
    data["Close"] = pd.to_numeric(data["Close"], errors="raise")
    if data["Date"].isna().any() or not np.isfinite(data["Close"]).all():
        raise ValueError(f"Missing or non-finite dates or prices for {ticker}")
    if (data["Close"] <= 0).any():
        raise ValueError(f"Closing prices must be positive for {ticker}")
    data = data.sort_values("Date").reset_index(drop=True)
    if data["Date"].duplicated().any():
        raise ValueError(f"Duplicate timestamps found for {ticker}")
    return data


def prepare_data(data: pd.DataFrame, window: int):
    if window < 1:
        raise ValueError("Window must be at least 1")
    prices = data["Close"].to_numpy(dtype=np.float64)
    train_end = int(len(prices) * 0.70)
    val_end = int(len(prices) * 0.85)
    if train_end <= window or val_end <= train_end or val_end >= len(prices):
        raise ValueError("Not enough rows for the window and chronological splits")
    minimum = float(prices[:train_end].min())
    scale = float(prices[:train_end].max() - minimum)
    if scale == 0:
        raise ValueError("Training prices are constant; cannot scale the data")
    scaled = (prices - minimum) / scale

    def make_split(start: int, end: int):
        indices = np.arange(start, end)
        x = np.stack([scaled[i - window : i] for i in indices]).astype(np.float32)
        y = scaled[indices].astype(np.float32)
        return torch.from_numpy(x[:, :, None]), torch.from_numpy(y[:, None])

    return (
        make_split(window, train_end),
        make_split(train_end, val_end),
        make_split(val_end, len(prices)),
        (train_end, val_end),
        (minimum, scale),
    )


class CloseLSTM(nn.Module):
    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1, :])


def train_model(train, validation, epochs: int, batch_size: int, seed: int):
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be at least 1")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = CloseLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(*train), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(validation[0]), validation[1]).item()
        if not np.isfinite(val_loss):
            raise ValueError("Validation loss is not finite")
        print(f"Epoch {epoch:3d}/{epochs}: validation MSE = {val_loss:.6f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
    if best_state is None:
        raise RuntimeError("Training did not produce a valid model")
    model.load_state_dict(best_state)
    return model, best_epoch


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    errors = predicted - actual
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="AAPL", help="Ticker symbol (default: AAPL)")
    parser.add_argument("--data-dir", type=Path, help="Existing extracted dataset directory")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    ticker = args.ticker.strip().upper()
    if not ticker or not all(c.isalnum() or c in ".-" for c in ticker):
        parser.error("Ticker must contain only letters, numbers, dots, or hyphens")
    if args.window < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("Window, epochs, and batch size must be positive")

    if args.data_dir is None:
        path = kagglehub.dataset_download(DATASET)
        print("Path to dataset files:", path)
        data_dir = Path(path)
    else:
        data_dir = args.data_dir
    data = load_prices(data_dir, ticker)
    train, validation, test, (train_end, val_end), (minimum, scale) = prepare_data(
        data, args.window
    )
    model, best_epoch = train_model(
        train, validation, args.epochs, args.batch_size, args.seed
    )
    model.eval()
    with torch.no_grad():
        prediction = model(test[0]).squeeze(1).numpy() * scale + minimum
    actual = data["Close"].to_numpy(dtype=np.float64)[val_end:]
    naive = data["Close"].to_numpy(dtype=np.float64)[val_end - 1 : -1]
    dates = data["Date"].dt.strftime("%Y-%m-%d")
    report = {
        "ticker": ticker,
        "dataset": DATASET,
        "window": args.window,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "train_dates": [dates.iloc[0], dates.iloc[train_end - 1]],
        "validation_dates": [dates.iloc[train_end], dates.iloc[val_end - 1]],
        "test_dates": [dates.iloc[val_end], dates.iloc[-1]],
        "test_samples": len(actual),
        "lstm": error_metrics(actual, prediction),
        "previous_close": error_metrics(actual, naive),
    }
    output = args.output_dir / ticker
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "date": dates.iloc[val_end:].to_numpy(),
        "actual_close": actual,
        "lstm_prediction": prediction,
        "previous_close_prediction": naive,
    }).to_csv(output / "predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    torch.save({
        "state_dict": model.state_dict(),
        "ticker": ticker,
        "window": args.window,
        "minimum": minimum,
        "scale": scale,
        "hidden_size": 32,
    }, output / "model.pt")
    print(json.dumps(report, indent=2))
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
