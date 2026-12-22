import tempfile
import unittest
from pathlib import Path

from app import create_app


class AppTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.directory.name) / "missing.joblib")
        self.client = self.app.test_client()

    def tearDown(self):
        self.directory.cleanup()

    def test_home(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_invalid_inputs(self):
        self.assertEqual(self.client.post("/predict", data={"R&D Spend": "-10"}).status_code, 400)

    def test_missing_model(self):
        response = self.client.post("/predict", data={
            "R&D Spend": "100",
            "Administration": "200",
            "Marketing Spend": "300",
            "State": "Florida",
        })
        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
