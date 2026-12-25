# FD001 feature engineering

Run `python -m indusmind.features` from the repository root after installing requirements-dev.txt and placing train_FD001.txt under data/raw. The command creates artifacts/fd001/training.csv.gz and validation.csv. Keep engine for grouping and rul for the target. Exclude both from the 74 predictors.

## Walk through one reading

Engine 1 at cycle 10 illustrates the difference between sensor level, noise and movement. The following values use S11 except for the final row.

| Input | Example | Interpretation |
|---|---:|---|
| Cycle | 10 | Elapsed age gives a reference for expected wear. |
| Current | 47.03 | Latest condition, including short-lived fluctuations. |
| Mean over 10 | 47.272 | Smoother estimate of recent level. |
| Population standard deviation over 10 | 0.137 | Spread around that mean, which can reflect instability or noise. |
| Change since previous cycle | −0.26 | Detects sudden jumps that averaging can hide. |
| Linear slope over 10 | −0.030 | Least-squares change per cycle distinguishes sustained movement from jumps. A rising long-term signal can still fall locally. |
| Lag of 5 | 47.28 | Earlier level lets the model compare now with five cycles ago. |
| Signed drift (%) | −0.031 | Average movement from the first reading across the 12 channels. Small negative drift is possible even on a degrading engine. |

All windows include the present and reset per engine. For the first nine cycles use available readings only. The first change, slope and spread are zero. Missing five-cycle history uses the first reading. Supply complete histories starting at cycle 1. A missing cycle triggers an error.

For each channel subtract its first reading from the trailing mean, divide by the absolute first reading and multiply by 100. Reverse the sign for S7, S12, S20 and S21. Keep the sign for S2, S3, S4, S8, S11, S13, S15 and S17. Average the signed percentages. This measures movement in the typical degradation direction. It is sensitive to a noisy first reading and does not measure percent life consumed.

## Compare against a common baseline

[Validation results in cycles](validation.csv). GroupKFold holds out complete engines in five folds. Each fold fits standardization and Ridge regression (alpha 10) on training rows only. Clip negative predictions to zero. Average absolute error within each engine, then average engines equally. The last30 column uses RUL 0 through 29.

Raw means cycle plus the 12 current channels. Each individual feature row adds just that family to raw. Drift_slope adds both drift and slopes. All includes every family. Drift alone added to raw gets within 0.15 cycles of the full model overall. Compare these two candidates before adopting the larger set.

Sensor selection and direction came from exploratory analysis of all training engines, including validation engines. Treat scores as development estimates. Early trajectories contribute many observations per engine and the final 30 cycles are a separate diagnostic. The official test file remains reserved for final evaluation.
