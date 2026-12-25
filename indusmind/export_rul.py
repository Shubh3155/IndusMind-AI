"""Package the evaluated checkpoint in XGBoost native format for CPU inference."""
import json
from hashlib import sha256
from pathlib import Path

import joblib
import pandas as pd

from .features import OUT, SENSORS


def main():
    folder = Path(__file__).with_name("release")
    folder.mkdir(exist_ok=True)
    source = OUT / "optimization/capped.joblib"
    evaluated = (OUT / "final/checkpoints.txt").read_text().splitlines()
    if f"{sha256(source.read_bytes()).hexdigest()}  {source}" not in evaluated:
        raise ValueError("Checkpoint differs from the evaluated model")
    scores = pd.read_csv(OUT / "final/scores.csv", index_col=0)
    if scores.mae.idxmin() != "capped":
        raise ValueError("Review the selected release before export")
    bundle = joblib.load(source)
    path = folder / "fd001.ubj"
    bundle["model"].get_booster().save_model(path)
    meta = dict(version="fd001-xgb-cap125-v1", cap=bundle["cap"], sensors=SENSORS,
                columns=bundle["preprocessing"]["columns"],
                sha256=sha256(path.read_bytes()).hexdigest())
    (folder / "fd001.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
