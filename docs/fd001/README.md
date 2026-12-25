# FD001 | How sensor readings change before failure

The clearest consistent trends are a rise in S11 and a fall in S12. These are candidates for a predictive model. Their accuracy on unseen engines remains untested.

## 1. Establish the observation window

The training file contains 20,631 cycles from 100 simulated engines, with no missing readings or duplicate engine-cycle pairs. All engines run to failure. Remaining useful life (RUL) is the number of cycles left after the current reading. At cycle 128 one engine has already reached failure while the longest-lived engine still has 234 cycles left. Age alone cannot distinguish these states.

![Histogram of cycles to failure](lifetimes.png)

## 2. Align readings by distance to failure

Read left to right. Every engine contributes ten readings to each bin. The solid lines show medians, and shading spans the 25th to 75th percentiles of readings, not uncertainty in the median. Axes use separate raw sensor scales. Both curves steepen near failure. Comparing the 100–119 RUL window with the last 20 cycles, median S11 rises from 47.45 to 48.03 and median S12 falls from 521.66 to 520.11. Individual readings can still fluctuate.

![S11 and S12 during the final 120 cycles](approach.png)

This alignment uses known failure times for analysis only. A live model cannot use RUL, final cycle, or future measurements as inputs.

## 3. Check each engine separately

![Per-engine correlations with RUL](directions.png)

Each dot represents a Pearson correlation over one engine's entire trajectory. Negative means higher values tend to accompany shorter remaining life. A diamond pools all cycles and therefore weights longer runs more heavily. These are descriptive associations, not causal effects.

- S2, S3, S4, S8, S11, S13, S15 and S17 trend upward toward failure on all engines. S7, S12, S20 and S21 trend downward on all engines.
- S9 rises toward failure on 71 engines and falls on 29. S14 splits 60 to 40. A single fleet-wide threshold would ignore these differences.
- S1, S5, S10, S16, S18 and S19 are constant. Omit these from the FD001 baseline. Setting 3 is also constant.
- S6 equals 21.61 in 20,225 rows and 21.60 in 406. It is constant on 38 engines. Compare models with and without it. Undefined correlations appear as NA in the tables.

## 4. Look for overlapping signals

![Pairwise Pearson correlations](pairs.png)

Blue means two sensors tend to move together and red means they move in opposite directions. S9 and S14 have r = 0.963 despite the inconsistent directions above. S11 and S12 have r near −0.85. Compare one sensor from each pair against both before dropping either. Shared trends can create high correlations.

## 5. Plan validation

Split training data by engine ID. Compare a cycle-only baseline, the 12 consistent sensors, and versions adding S9, S14 and S6. Fit scaling on each training fold only. Evaluate mean absolute error in cycles per engine and separately in the final 30 cycles. Keep the official test set untouched until the model is fixed.

[Sensor summary](sensors.csv) · [Engine correlations](engine_correlations.csv) · [Pairwise matrix](pairs.csv)

From the repository root with the virtual environment active and FD001 training file in data/raw, run the following. Generated files go to artifacts/fd001.

```sh
python -m pip install -r requirements-eda.txt
python -m indusmind.eda
```
