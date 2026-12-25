# FD001 classical regression benchmark

XGBoost had the lowest engine-weighted MAE (21.58 cycles), narrowly ahead of Random Forest (21.75). The forest performed best in the final 30 cycles (4.08 versus 5.21). Compare both across more engine splits before promotion. Neither model is deployed.

## Reproduction

Activate the project environment and place train_FD001.txt in data/raw.

```sh
python -m pip install -r requirements-ml.txt
python -m indusmind.prepare
python -m indusmind.baselines
python -m unittest discover -s tests
```

Each local joblib bundle in artifacts/fd001/models contains a fitted estimator, the input representation and frozen preprocessing metadata. Reload checks cover predictions on all validation rows. Only load trusted bundles. Use the same causal features, apply the stored standardization for linear models, and clip negative predictions at zero. The validation predictions and scores are written beside the bundles. Full training needs local data and is separate from the synthetic API workflow.

## Reading the results

[Scores](baselines.csv) use 16,561 training rows and 4,070 validation rows on 80 and 20 separate engines. Models fit uncapped RUL using all 74 predictors. Ordinary least squares fits a weighted sum of standardized features. Ridge penalizes large coefficients. Random Forest averages trees and XGBoost successively fits trees to correct residual errors. Both tree models use unscaled features.

MAE averages per-engine absolute error means. RMSE takes the square root of the equally weighted engine MSEs. Final 30 uses RUL 0–29. Sequence endpoint MAE restricts evaluation to cycle 30 onward for later sequence comparisons. Single-row prediction times are medians of 11 warm local calls excluding feature generation. Sizes are compressed bundle bytes.

The [PHM08-style penalty](https://www.mdpi.com/2076-3417/15/18/9945) sums exp(error/10) − 1 for positive predicted-minus-actual error and exp(−error/13) − 1 otherwise. This diagnostic covers every validation cycle, not one endpoint per official test engine. Lower is better. The forest predicted 244 cycles remaining at engine 1 cycle 78 when 114 remained. That single error contributed about 12% of its penalty. Ridge had the lowest penalty despite higher typical error. Assess large overestimates separately before choosing a model.

Earlier sensor screening included validation engines. These are exploratory estimates on one split. The official test set was not used.
