# IndusMind AI

[FD001 evaluation and API guide](docs/fd001/final/README.md) · [Example request](docs/fd001/final/example.json)

Use POST /v1/fd001/predict for remaining life in operating cycles and GET /v1/fd001/model for sensor names. The versioned XGBoost release is included. The separate /predict route serves the original synthetic demo.

Phase 1 tests the delivery pipeline with a synthetic binary fault classifier. The inputs represent pressure (bar), temperature (°C), flow (L/min) and vibration (mm/s). The output is a score for a single reading. It cannot predict failure time or diagnose real machinery.

## Existing local environment
From the repository root, run `source .venv/bin/activate` and continue to training.

## Fresh checkout
Use Python 3.12 from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

## Train, test and serve
```sh
python -m indusmind.train
python -m unittest discover -s tests -v
python -m uvicorn indusmind.api:app
```

Open http://127.0.0.1:8000/docs and try POST /predict.

```json
{"pressure_bar":75,"temperature_c":65,"flow_lpm":35,"vibration_mm_s":6}
```

Expect fault. Try 50, 45, 55 and 2 in the same order for normal. Stop with Ctrl+C.

## Delivery
After training, run `docker build -t indusmind:ci .` and
`docker run --rm -p 127.0.0.1:8000:8000 indusmind:ci` with port 8000 free.
Run `bash scripts/smoke.sh` in a second activated terminal.

Pull requests and main pushes train on 1,200 generated examples, require macro F1 ≥ 0.85 on 400 held-out examples, check exported coefficients, run API tests and smoke-test Docker. Successful main pushes publish the tested image to GHCR tagged by commit SHA. Package write permission is required. No cloud deployment is configured.

## Next experiment
On feat/real-sensor-data, select a dataset with machine IDs, timestamps and documented fault labels. Map units explicitly, check missing values and duplicates, and hold out machines or future periods before fitting preprocessing. Compare against a simple baseline and report missed faults and false alarms. Revisit the synthetic threshold for real data.

## Phase 2 — NASA C-MAPSS FD001
This benchmark simulates engine degradation. Download the [NASA archive](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) or [Kaggle mirror](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps). Place train_FD001.txt, test_FD001.txt and RUL_FD001.txt directly in data/raw/ and run:

```sh
python -m pip install -r requirements-dev.txt
python -m indusmind.cmapss
```

Each row has an engine ID, cycle, three operating settings and 21 sensor values.
Expect 20,631 training rows and 13,096 test rows across 100 engines per split.
IDs restart in each split. Training trajectories end at failure, so remaining useful life (RUL) equals the last cycle minus the current cycle. For truncated test trajectories add the supplied remaining cycles at the endpoint. Keep these labels for evaluation only. Split training engines before fitting any scaler.

[Read the FD001 training analysis and sensor findings](docs/fd001/README.md)

[FD001 feature examples and validation](docs/fd001/features.md)

[Prepare FD001 datasets and load aligned model inputs](docs/fd001/preparation.md)

[Phase 3 classical regression benchmark](docs/fd001/baselines.md)

[FD001 optimization experiments, plots and validation results](docs/fd001/optimization/README.md)

[Phase 3.3 sequence architectures, training curves and M4 benchmarks](docs/fd001/deep/README.md)

[Phase 4.1 · Zero-shot sensor forecasts with Chronos and TimesFM](docs/foundation/README.md)
