# FD001 optimization study

Keep tuned XGBoost as the reference for overall validation MAE and Random Forest as the reference for the last 30 cycles. Neither is ready for maintenance decisions. Random Forest actually achieved lower MAE in all five development folds, but its worst validation overestimate was 130 cycles. Tuned XGBoost's was 106.

## 1. Choose on training engines

Five GroupKFold splits each use 64 engines to fit and 16 to score. Standardization for linear models is fitted inside each fold. Optuna TPE ran 20 XGBoost trials with seed 42, minimizing the mean of five engine-weighted MAEs. Errors use uncapped remaining cycles throughout. The 20 validation engines were excluded from the search. Earlier EDA and baseline comparisons included those engines, so this is a development estimate. The official test data was excluded.

[Trial history](search.csv) · [Selected settings](best.json) · [Fold results](folds.csv)

## 2. Change one setting at a time

Each row below changes only one original XGBoost setting. Compare with the original five-fold MAE of 23.830 cycles. Lower is better.

| Change | MAE | Interpretation |
|---|---:|---|
| Trees 250 → 240 | 23.805 | Slightly shorter ensemble with almost unchanged error. |
| Depth 5 → 6 | 23.499 | More splits capture interactions. Final-30 MAE also improved. |
| Learning rate 0.05 → 0.02248 | 23.374 | Smaller updates helped overall most individually but raised final-30 error. |
| Minimum child weight 1 → 41 | 23.684 | Requires more support for a split, reducing sensitivity to small groups. |
| Row fraction 0.85 → 0.930 | 23.890 | More rows per tree slightly worsened MAE in isolation. |
| Column fraction 0.80 → 0.923 | 23.783 | More candidate features per tree gave a small gain. |
| L2 penalty 1 → 7.738 | 23.643 | More shrinkage of leaf predictions reduced overall error. |
| Combined | 23.290 | The settings interact. Their effects do not add up. |

[One-setting experiments](ablation.csv) · [Validation and five-fold summary](comparison.csv). In the summary, mean and std describe fold MAEs. Other columns use the 20 validation engines. MAE averages per-engine absolute error means and RMSE takes the square root of equally weighted engine MSEs. The PHM-style sum is the asymmetric penalty over all 4,070 readings, not an official test score.

## 3. Compare predictions with actual remaining cycles

![Predicted and actual remaining cycles](predictions.png)

Points above the diagonal overestimate remaining life. The capped model uses the same tuned settings but trains on min(RUL, 125). Its predictions flatten around 125 because it sees no larger target. The target cap reduced overestimates above 30 cycles from 617 to 108 readings compared with tuned XGBoost. It also pushed overall MAE from 21.44 to 25.54 cycles. Keep uncapped labels for full-life regression.

## 4. Separate error direction from magnitude

![Residual histogram and bias by life stage](errors.png)

The histogram counts readings in five-cycle bins. At right, positive bars indicate optimistic estimates. Tuned XGBoost overestimated by 16.03 cycles on average at 60–124 RUL and underestimated by 12.96 at 125+. The cap increased that early-life shortfall to 55.04 cycles. Bias can hide offsetting errors, so use the absolute-error results alongside this chart.

[Mean signed error by stage](bias.csv) · [MAE by engine](engine_mae.csv)

## 5. Test model reliance and stability

![Grouped permutation importance and fold MAE](importance.png)

Each sensor is shuffled with its five derived columns across readings, using a shared permutation. Drift and cycle are shuffled separately. Bars show the mean MAE increase over ten shuffles, with one standard deviation. Drift dominates at 25.46 cycles, followed by age at 5.23. Drift depends on first readings, so an unreliable starting measurement deserves a sensitivity test. Shuffling breaks temporal and cross-sensor relationships and leaves the aggregate drift intact when shuffling a sensor. This measures fitted-model reliance, not causality. Slightly negative importance for S8 and S13 does not prove that removal helps.

Tuned XGBoost improved on original XGBoost for 13 of 20 validation engines. Resampling entire paired engines 10,000 times gave a 95% percentile interval of −0.52 to +0.29 cycles for tuned minus original MAE. This includes zero and does not capture training variability. The gain is uncertain. The forest remains competitive and has lower average final-30 error. Avoid selecting a production model on this split alone.

[Permutation details](importance.csv) · [Paired bootstrap](paired.csv)

## Reproduce locally

Start in the repository root with the virtual environment active and the training file in data/raw. Run in order.

```sh
python -m pip install -r requirements-optimize.txt
python -m indusmind.prepare
python -m indusmind.optimize
python -m indusmind.ablation
python -m indusmind.diagnostics
python -m unittest discover -s tests
```

Local outputs go under artifacts/fd001/optimization. The two joblib bundles take 74 raw engineered columns in saved order. Clip predictions at zero. Load only locally generated or trusted bundles. The demo API is unchanged.
