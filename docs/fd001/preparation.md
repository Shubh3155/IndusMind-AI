# FD001 development datasets

From the repository root with the project environment activated, install requirements-dev.txt and place train_FD001.txt in data/raw. Run `python -m indusmind.prepare`. The script rebuilds causal features from source and writes three local files under artifacts/fd001/ready. It does not read the official test set.

## Choose the input for your model

| Key | Training shape | Validation shape | Use |
|---|---|---|---|
| raw | 16561 × 74 | 4070 × 74 | Unscaled engineered features for trees |
| standardized | 16561 × 74 | 4070 × 74 | Standardized features for Ridge or dense networks |
| sequences | 14241 × 30 × 12 | 3490 × 30 × 12 | Batch, time, sensor for recurrent models |

Use y for both tabular arrays and sequence_y for sequences. Both are uncapped remaining cycles. Store engine and cycle as metadata for evaluation. Cycle also appears as the first tabular predictor. Engine ID is never a predictor. Convert targets to float for neural regression. For a channels-first TCN, transpose sequences with (0, 2, 1).

## Why these transformations

1. GroupShuffleSplit with seed 42 reserves 20 whole engines for validation. Adjacent readings and overlapping histories would otherwise let nearly identical examples cross partitions. Keep preprocessing.json with the model to preserve exact IDs, feature order and statistics.
2. Trees can split directly on raw thresholds. For models sensitive to scale, subtract each training column mean and divide by its training population standard deviation. StandardScaler uses scale 1 for constant columns. This keeps large-unit features from dominating regularization or optimization. Validation may fall outside the training range. Never refit on validation.
3. The sequence input takes the 12 standardized sensor channels in JSON order. A 30-cycle history gives a temporal model context without duplicating all the rolling features. Stride is one. A window over cycles 1–30 predicts RUL at 30. No padding is used. The first 29 cycles have no sequence prediction. Window length is a starting choice.
4. The 12 channels and drift signs were selected during earlier EDA across all training engines. Validation is for development. Reserve official test results for final reporting.

## Load and compare

```python
import numpy as np

with np.load("artifacts/fd001/ready/validation.npz", allow_pickle=False) as data:
    rows = data["end"]
    x_tree = data["raw"][rows]
    x_linear = data["standardized"][rows]
    x_temporal = data["sequences"]
    target = data["sequence_y"]
    np.testing.assert_array_equal(target, data["y"][rows])
    engine = data["engine"][rows]
```

Compare models on these shared endpoints and average each engine's MAE equally. Use train.npz for fitting. For new data, apply features to an engine's complete observed history, then call transform with the saved JSON dictionary. Use the original cycle count and first readings for the engineered drift. The existing demo API does not serve an FD001 model yet.
