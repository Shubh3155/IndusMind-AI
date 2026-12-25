# FD001 release candidate · fd001-xgb-cap125-v1

Capped XGBoost ranked first on endpoint MAE (11.58 cycles), RMSE (15.31) and the NASA-style sum (376.23). It uses 74 engineered inputs from 12 sensors and elapsed cycle. Targets were capped at 125 for fitting only. Predictions use the existing model without refitting. The model is for simulated FD001 trajectories only.

## Evaluation protocol

The raw files were verified against the [NASA C-MAPSS archive](https://data.nasa.gov/docs/legacy/CMAPSSData.zip). Use each engine's final observed cycle from test_FD001.txt and the corresponding unmodified offset in RUL_FD001.txt. The 13,096 rows cover 100 engines. Every history contains at least 31 cycles. Each model makes one prediction for each engine, with negative estimates clipped to zero and no rounding before scoring. No model receives the test labels as inputs.

Models were trained on 80 development engines. The earlier GRU lead was measured on all eligible cycles from 20 validation engines, including long early-life trajectories. Here, 89 of 100 endpoints have fewer than 125 cycles remaining. This change in evaluation population helps explain the reversal. The primary selection criterion was lowest endpoint MAE. Selecting among nine models using these results means future performance needs independent confirmation.

![Errors in cycles for all nine models](models.png)

MAE is the average absolute error. RMSE squares each error before averaging and taking the square root, so large misses have more influence. For error e = predicted minus actual cycles, the [NASA-style score](https://doi.org/10.1088/2631-8695/aecc9f) sums exp(e/10) − 1 for overestimates and exp(−e/13) − 1 otherwise. Lower is better. This is a local benchmark, not a NASA certification. Scores from earlier per-cycle experiments use different sample counts and are not directly comparable.

![Errors at the last observed cycle for each engine](errors.png)

The diagonal is perfect agreement. Orange points above it overestimate life. The right plot uses zero as its reference. Engine 21 had 57 remaining cycles and received 96.22. Engine 45 had 114 and received 74.59. The overall signed bias of +0.33 hides these opposing errors. Of 100 predictions, 56 were within ten cycles and three overshot by more than 30. For the 25 engines below 30 RUL, MAE was 4.93. For the 11 at or above 125 it was 22.96, all underestimates.

[Scores](scores.csv) · [All predictions](predictions.csv) · [Checkpoint hashes](checkpoints.txt)

## API

Use the repository README setup, then start Uvicorn. GET /v1/fd001/model lists input names. POST /v1/fd001/predict accepts one engine and 1–1000 chronological readings starting at cycle 1. Each must contain all 12 positive sensor readings in FD001 units. Preserve the original initial cycle for drift. The endpoint rejects gaps and unknown fields. Only histories of at least 31 cycles occurred in the test benchmark.

```sh
curl -fsS http://127.0.0.1:8000/v1/fd001/predict -H 'Content-Type: application/json' --data-binary @docs/fd001/final/example.json
```

The synthetic three-row request is a wiring check. It returns about 122.91 cycles. The native XGBoost bundle and feature manifest are in indusmind/release. The API verifies the model digest and loads it once per worker. No PyTorch or pickle load is required for serving.

On the local M4, 100 sequential HTTP requests with actual test histories took 3.70 ms median and 4.86 ms at p95, including JSON serialization and feature generation. Worker resident memory after the run was about 103 MiB. These are local observations, not production limits.

## Reproduction

With requirements-deep.txt installed, use the existing trusted checkpoints from the baseline, optimization and deep training steps and the unmodified NASA test files in data/raw. Run the following from the repository root. Recreated checkpoints can vary across platforms. Compare hashes before treating results as identical.

```sh
python -m indusmind.final_eval
python -m indusmind.final_charts
python -m indusmind.export_rul
# With the API running on localhost port 8000
python -m indusmind.check_rul
```

The committed model already supports the API. Export is needed only when rebuilding a release. Do not use these estimates to schedule real equipment maintenance.
