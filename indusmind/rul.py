"""CPU inference for simulated FD001 trajectories."""
import json
from hashlib import sha256
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator
from xgboost import Booster

from .features import SENSORS, features

FOLDER = Path(__file__).with_name("release")
META = json.loads((FOLDER / "fd001.json").read_text())
PATH = FOLDER / "fd001.ubj"
if sha256(PATH.read_bytes()).hexdigest() != META["sha256"] or SENSORS != META["sensors"]:
    raise RuntimeError("FD001 release mismatch")
MODEL = Booster()
MODEL.load_model(PATH)
MODEL.set_param({"nthread": 1, "device": "cpu"})
router = APIRouter(prefix="/v1/fd001", tags=["FD001 remaining life"])
STRICT = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
Value = Annotated[float, Field(gt=0, le=1e9)]
Cycle = create_model("Cycle", __config__=STRICT, cycle=(int, Field(ge=1)),
                     **{s: (Value, ...) for s in SENSORS})


class History(BaseModel):
    model_config = STRICT
    engine: int = Field(ge=1, le=2147483647)
    readings: list[Cycle] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def ordered(self):
        if any(row.cycle != i for i, row in enumerate(self.readings, 1)):
            raise ValueError("Send consecutive cycles from 1 for one engine")
        return self


@router.get("/model")
def metadata():
    return {"model_version": META["version"], "sensors": SENSORS,
            "training_cap_cycles": META["cap"], "units": "operating cycles",
            "input": "One simulated FD001 engine, all cycles from 1 in order"}


@router.post("/predict")
def predict_rul(history: History):
    """Predict remaining cycles at the last observation. Simulation only.

    Supply all 12 named FD001 sensors for each cycle, beginning at cycle 1.
    The training label cap limits resolution of long remaining lifetimes.
    """
    df = pd.DataFrame([r.model_dump() for r in history.readings])
    df["engine"] = history.engine
    x = features(df)[META["columns"]].tail(1).to_numpy(dtype=np.float32)
    value = float(MODEL.inplace_predict(x)[0])
    return {"engine": history.engine, "cycle": len(df),
            "rul_cycles": max(0., value), "model_version": META["version"],
            "training_cap_cycles": META["cap"],
            "limitation": "Simulated FD001 only. Long remaining lifetimes may be underestimated."}
