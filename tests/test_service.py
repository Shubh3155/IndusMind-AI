import unittest

from fastapi.testclient import TestClient

from indusmind.api import app

client = TestClient(app)
sample = dict(pressure_bar=75, temperature_c=65, flow_lpm=35, vibration_mm_s=6)


class ServiceTests(unittest.TestCase):
    def test_health(self):
        self.assertEqual(client.get("/health").json()["status"], "ok")

    def test_fault(self):
        result = client.post("/predict", json=sample).json()
        self.assertEqual(result["classification"], "fault")
        self.assertTrue(0.5 <= result["fault_score"] <= 1)

    def test_normal(self):
        normal = dict(pressure_bar=50, temperature_c=45, flow_lpm=55, vibration_mm_s=2)
        self.assertEqual(client.post("/predict", json=normal).json()["classification"], "normal")

    def test_validation(self):
        for bad in [{}, dict(sample, flow_lpm=-1), dict(sample, pressure_bar="75")]:
            self.assertEqual(client.post("/predict", json=bad).status_code, 422)
