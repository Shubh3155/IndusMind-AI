import json
from math import tanh
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from .rul import router

app = FastAPI(title="IndusMind AI", description="FD001 simulation and synthetic fault demo")
app.include_router(router)
model = json.loads(Path("artifacts/model.json").read_text())


class Reading(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    pressure_bar: float = Field(ge=0)
    temperature_c: float = Field(ge=-273.15)
    flow_lpm: float = Field(ge=0)
    vibration_mm_s: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": model["version"]}


@app.post("/predict")
def predict(reading: Reading):
    values = (reading.pressure_bar, reading.temperature_c,
              reading.flow_lpm, reading.vibration_mm_s)
    logit = model["bias"] + sum(w*x for w, x in zip(model["weights"], values, strict=True))
    score = (1 + tanh(logit / 2)) / 2
    return {"classification": "fault" if score >= 0.5 else "normal",
            "fault_score": score, "model_version": model["version"]}
