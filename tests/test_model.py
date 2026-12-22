import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model import FEATURES, train


class RegressionTest(unittest.TestCase):
    def test_train_and_predict_with_synthetic_data(self):
        # Synthetic inputs validate software behaviour, not model performance on real startups.
        index = np.arange(30, dtype=float)
        frame = pd.DataFrame({
            "R&D Spend": 1000 + 200 * index,
            "Administration": 500 + 90 * (index % 4),
            "Marketing Spend": 200 + 80 * (index % 7),
            "State": [("California", "Florida", "New York")[i % 3] for i in range(30)],
            "Profit": 500 + 120 * index,
        })
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.csv"
            output = Path(directory) / "model.joblib"
            frame.to_csv(source, index=False)
            metrics = train(source, output)
            self.assertEqual(metrics["test_rows"], 6)
            self.assertTrue(output.is_file())
            pipeline = joblib.load(output)
            prediction = pipeline.predict(frame[FEATURES].iloc[:1])
            self.assertEqual(len(prediction), 1)
            self.assertTrue(np.isfinite(prediction[0]))


if __name__ == "__main__":
    unittest.main()
