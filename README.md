# IndusMind AI
Phase 1 tests the delivery pipeline with a synthetic binary fault classifier. The inputs represent pressure (bar), temperature (°C), flow (L/min) and vibration (mm/s). The output is a score for a single reading. It cannot predict failure time or diagnose real machinery.

## Run on this Mac
From this folder, the environment created during development is available with
`source ../../work/env/bin/activate`. Then run the training, tests and server below.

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
