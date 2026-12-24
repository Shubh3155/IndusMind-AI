"""Reproducible synthetic pipeline check."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train():
    rng = np.random.default_rng(42)
    # Pressure, temperature, flow and vibration in API order.
    labels = rng.integers(0, 2, 1600)
    means = np.array([[50, 45, 55, 2], [72, 65, 35, 6]])
    readings = rng.normal(means[labels], [10, 10, 10, 1.5])
    readings = readings.clip(min=0)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(readings[:1200], labels[:1200])
    score = f1_score(labels[1200:], model.predict(readings[1200:]), average="macro")
    print(f"Synthetic macro F1 = {score:.4f}")
    if not score >= 0.85:
        raise SystemExit("Below required macro F1 of 0.85")
    scaler, classifier = model.steps[0][1], model.steps[1][1]
    weights = classifier.coef_[0] / scaler.scale_
    params = dict(version="synthetic-v1", weights=weights.tolist(),
                  bias=float(classifier.intercept_[0] - weights @ scaler.mean_))
    logits = readings[1200:] @ weights + params["bias"]
    np.testing.assert_allclose((1 + np.tanh(logits / 2)) / 2,
                               model.predict_proba(readings[1200:])[:, 1], atol=1e-12)
    path = Path("artifacts")
    path.mkdir(exist_ok=True)
    (path / "model.json").write_text(json.dumps(params))
    (path / "metrics.json").write_text(json.dumps(dict(macro_f1=score, test_size=400)))


if __name__ == "__main__":
    train()
