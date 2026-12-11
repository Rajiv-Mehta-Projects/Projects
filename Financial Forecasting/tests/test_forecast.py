import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import CSV_NAME, error_metrics, load_prices, prepare_data


class ForecastTests(unittest.TestCase):
    def test_splits_use_earlier_prices_and_training_only_scaling(self):
        prices = np.arange(1, 21, dtype=float)
        train, validation, test, boundaries, scaling = prepare_data(
            pd.DataFrame({"Close": prices}), window=3
        )
        self.assertEqual(boundaries, (14, 17))
        self.assertEqual(scaling, (1.0, 13.0))
        self.assertEqual(tuple(train[0].shape), (11, 3, 1))
        np.testing.assert_allclose(validation[0][0, :, 0], np.array([11, 12, 13]) / 13)
        self.assertAlmostEqual(validation[1][0, 0].item(), 14 / 13, places=6)
        np.testing.assert_allclose(test[0][0, :, 0], np.array([14, 15, 16]) / 13)
        self.assertAlmostEqual(test[1][-1, 0].item(), 19 / 13, places=6)

    def test_load_filters_ticker_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            pd.DataFrame({
                "Date": ["2023-01-03", "2023-01-02", "2023-01-02"],
                "Close": [2, 1, 99],
                "Company": ["AAPL", "AAPL", "MSFT"],
            }).to_csv(Path(tmp) / CSV_NAME, index=False)
            result = load_prices(Path(tmp), "aapl")
            self.assertEqual(result["Close"].tolist(), [1, 2])
            with self.assertRaisesRegex(ValueError, "No data found"):
                load_prices(Path(tmp), "UNKNOWN")

    def test_invalid_input_and_metrics(self):
        with self.assertRaisesRegex(ValueError, "Not enough rows"):
            prepare_data(pd.DataFrame({"Close": [1.0, 2.0]}), window=3)
        with self.assertRaisesRegex(ValueError, "constant"):
            prepare_data(pd.DataFrame({"Close": [1.0] * 20}), window=3)
        metrics = error_metrics(np.array([1.0, 3.0]), np.array([2.0, 1.0]))
        self.assertAlmostEqual(metrics["mae"], 1.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))


if __name__ == "__main__":
    unittest.main()
