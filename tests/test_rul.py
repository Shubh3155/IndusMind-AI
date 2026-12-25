import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from indusmind.api import app

client = TestClient(app)
URL = "/v1/fd001/predict"


class RULTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(Path("docs/fd001/final/example.json").read_text())

    def test_release(self):
        response = client.post(URL, json=self.payload)
        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(response.json()["rul_cycles"], 122.90716, places=3)
        meta = client.get("/v1/fd001/model").json()
        self.assertEqual(response.json()["model_version"], meta["model_version"])
        self.assertEqual(len(meta["sensors"]), 12)

    def test_incomplete_or_reversed(self):
        rows = self.payload["readings"]
        for bad in [[], rows[1:], rows[::-1], rows[::2], [rows[0]] * 2]:
            self.assertEqual(client.post(URL, json=dict(engine=1, readings=bad)).status_code, 422)

    def test_bad_sensor(self):
        for value in [None, "42", 0, -1]:
            self.payload["readings"][0]["sensor_2"] = value
            self.assertEqual(client.post(URL, json=self.payload).status_code, 422)
        del self.payload["readings"][0]["sensor_2"]
        self.assertEqual(client.post(URL, json=self.payload).status_code, 422)

    def test_target_forbidden(self):
        self.payload["readings"][0]["rul"] = 100
        self.assertEqual(client.post(URL, json=self.payload).status_code, 422)
