"""Run against a local API server to verify all FD001 endpoint predictions."""
from time import perf_counter

import httpx
import numpy as np
import pandas as pd

from .cmapss import COLUMNS
from .features import SENSORS, OUT


def main():
    expected = pd.read_csv(OUT / "final/predictions.csv").set_index("engine")
    d = pd.read_csv("data/raw/test_FD001.txt", sep=r"\s+", names=COLUMNS)
    elapsed, errors = [], []
    with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as client:
        client.get("/v1/fd001/model").raise_for_status()
        for engine, g in d.groupby("engine"):
            body = dict(engine=int(engine), readings=g[["cycle", *SENSORS]].to_dict("records"))
            start = perf_counter()
            pred = client.post("/v1/fd001/predict", json=body).raise_for_status().json()
            elapsed.append(1000*(perf_counter()-start))
            assert pred["engine"] == engine and pred["cycle"] == len(g)
            errors.append(abs(pred["rul_cycles"] - expected.loc[engine, "capped"]))
    assert len(errors) == 100 and max(errors) < 1e-4
    print("100 matched, max difference", max(errors), "ms p50/p95", np.percentile(elapsed, [50,95]))


if __name__ == "__main__":
    main()
