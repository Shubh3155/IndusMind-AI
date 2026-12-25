# Phase 4.1 · Forecasting the next ten sensor readings

The trailing 10-cycle mean is the best overall point forecast in this FD001 experiment. Chronos-Bolt Tiny and TimesFM 2.5 both improved on repeating the last reading. Chronos also beat the moving mean for S11, S8, S4 and S13. Treat sensor-specific gains as exploratory.

## What was measured

Use train_FD001.txt only. The existing split supplies 80 reference engines for scale and 20 validation engines for forecasting. At cycles 64, 74, 84 and so on, take the previous 64 readings including the cutoff and forecast the next ten. Drop incomplete horizons. There are 271 origins across engines, 12 sensors per origin and 32,520 future readings. Earlier targets can enter later windows only once observed. No RUL, future cycles or official test examples enter the models.

Both pretrained models run locally on CPU without FD001 fine-tuning. For each sensor independently, use the median forecast for absolute error and the 10th–90th percentiles for a nominal 80% interval. Sort the three values to resolve crossing. Zero-shot here describes use without fitting. Pretraining data overlap was not assessed.

Divide each absolute error by that sensor's standard deviation across the 80 reference engines. Average within each validation engine, then equally across engines. This gives a dimensionless error. The single-sensor table also includes raw MAE. RUL errors have different units and targets.

![Errors by horizon and sensor](performance.png)

Lower is better on the left. On the right, positive bars mean the model improves on the 10-cycle average. Chronos reduced S11 error by 2.8%, but lost to that average on 15 of 20 engines across sensors. TimesFM lost on all 20. In 10,000 paired engine bootstrap draws, the 95% percentile interval for excess error versus the average was 0.0008 to 0.0072 for Chronos and 0.0112 to 0.0170 for TimesFM. These intervals are specific to this split.

![An observed history and two model forecasts](example.png)

The chart shows the last complete S11 window on engine 1. Only the last 20 of 64 input points are displayed. The dotted line marks the forecast boundary. The shaded bands describe future readings, not uncertainty in RUL. Chronos covered 82.8% with average interval width 1.62 training standard deviations. TimesFM covered 78.3% with width 1.47. Aggregate coverage can hide differences by sensor and horizon.

[Summary](summary.csv) · [By sensor](sensor.csv) · [By horizon](lead.csv) · [By engine](engines.csv) · [Paired differences](paired.csv)

## Reproduce

Use Python 3.12 from the project root. Place the FD001 training file in data/raw first. Weights are downloaded at pinned revisions from [Amazon Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny) and [Google TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch). The two weights total about 960 MB. The script checks the published SHA-256 digests. Model files and numeric prediction arrays remain in ignored artifacts/foundation.

```sh
source .venv/bin/activate
python -m pip install -r requirements-foundation.txt
python -m indusmind.prepare
python -m indusmind.foundation chronos --download
python -m indusmind.foundation timesfm --download
python -m indusmind.forecast_report chronos timesfm
python -m unittest discover -s tests
```

Omit --download on subsequent runs. The Phase 3 FastAPI model remains separate. Next, choose any sensor-specific routing or calibration rules on reference engines only, then validate on new trajectories.
